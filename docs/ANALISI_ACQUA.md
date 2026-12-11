# Servizio di analisi consumi idrici: metodologia

Pacchetto: `water/` (punto di ingresso `run.py`). Prende in ingresso i dati del sensore Eltek
(1 campione ogni ~1,2 s: portata, contatore volumetrico, pressione, temperatura, stato valvola)
salvati su MongoDB (`eltek.water-flow`) e restituisce:

1. **disaggregazione**: elenco degli usi (inizio, fine, litri, tipo, confidenza) e ripartizione per uso;
2. **leak detection**: allarmi con severità e perdita stimata in l/giorno;
3. **analisi aggiuntive**: profili, risparmio potenziale (acqua, energia, €), stato dell'impianto,
   giorni anomali, casa vuota, qualità del dato.

```
uv run run.py analyze   --device EWCA30196 --start 2026-03-01 --end 2026-03-15
uv run run.py validate  --device EWCA30196 --start 2026-03-06 --end 2026-03-12   # diario dal registro
uv run run.py validate  --device EWCA30197 --start 2026-03-07 --end 2026-03-12 --tol 600
uv run run.py synthetic --days 14 --drip 0.03 --flapper 30 --leak-day 7 [--random-house]
uv run run.py simulate  --houses 6 --days 14
uv run run.py mqtt      --devices EWCA30196 EWCA30197
uv run run.py devices
uv run pytest -q
```

In Python:

```python
from water.analysis import analyze_device
from water.reporting import log_analysis, save_analysis

res = analyze_device("EWCA30196", start, end)  # usa il questionario del device se noto
log_analysis(res)
save_analysis(res, Path("output/EWCA30196"))
report = res.report()  # AnalysisReport (Pydantic) -> JSON
```

**Abbinamento device ↔ utenza** (`water/sources/registry.py`):

| Device | Utenza | Diario | Questionario | Nota |
|---|---|---|---|---|
| EWCA30196 | DG | `DG Raccolta dati.xlsx` (06-11/03) | `DG Descrizione utenza.xlsx` (3+ adulti, 2 bagni, doppio tasto) | |
| EWCA30197 | L | `L Raccolta dati.csv`, trascritto dal PDF cartaceo (07-11/03) | — (single) | |
| EWCS30143 | B | `Raccolta dati_B.xlsx` (09-13/03) | `Descrizione utenza_B.xlsx` | Nel dump MongoDB i dati del device finiscono il 20/02: diario non validabile |

**Temperatura**: la sonda non misura in modo affidabile la temperatura dell'acqua. Le analisi termiche
(Legionella, gelo) sono quindi disattivate di default (`InsightConfig.use_water_temperature=False`) e la
temperatura non è usata come feature dal classificatore.

---

## 0. Cosa ho trovato nei dati (importante)

| Evidenza | Impatto | Azione nel codice |
|---|---|---|
| **Bug firmware del contatore**: i millilitri sono trasmessi senza zeri iniziali (`37503.099` → `37503.99`). ~10% dei campioni, salti spuri di +1 l / −0,8 l | Il volume da contatore risultava +25-35% rispetto al flusso | Riparazione con programmazione dinamica (Viterbi) su contatore monotono: 99,7% dei valori corretti, volume totale esatto. **Da segnalare a Eltek** |
| Pressione/temperatura ambiente = `2147483647` (INT32_MAX) | Codice di errore, non un valore | Rimosso e interpolato, conteggiato nella qualità del dato |
| Campionamento 1,18-1,29 s (manca ~1 campione su 4), buchi fino a 10-20 h | Copertura 92-98% | Integrazione con dt reale, buchi marcati, nessuna interpolazione del flusso |
| Il flussimetro **filtra** il segnale (rampe di 3-5 campioni) e ha soglia minima ~0,05 l/min | Un solo uso appare come una "scala" di gradini; gocciolii fini invisibili | Fusione dei transitori nella scomposizione; perdite sotto soglia viste dal contatore (risoluzione 1 mL) |
| Diari: DG ↔ EWCA30196 e L ↔ EWCA30197 validabili; B ↔ EWCS30143 senza dati nel periodo del diario | Ground truth (parziale) per 2 utenze | `evaluation.py`, `registry.py` |
| EWCA30196: 2 bagni con **cassette a doppio tasto da ~2,2-2,6 l** (molto sotto i 6-9 l della letteratura); tutti i punti di prelievo a ~4,5-5,5 l/min (portata limitata dall'impianto) | I prior di letteratura sbagliano: serve adattamento alla casa | Template mining + adattamento EM |
| EWCA30192, 07/03: flusso ininterrotto 0,47 l/min per 7,8 h. EWCA30197, 17/03: 10 h a 0,07-0,10 l/min + 81 min a 0,54 l/min | Probabili perdite/rubinetti aperti reali | Allarmi `low_flow_leak` |

---

## 1. Attività di consumo (domanda 1)

Oltre a doccia, WC, lavatrice/lavastoviglie e piccoli usi, il classificatore gestisce:

| Classe | Firma tipica | Note |
|---|---|---|
| `doccia` | 5-10 l/min, 3-10 min, portata stabile; spesso **interrotta** (insaponatura) | Ricostruzione delle "sessioni" doccia |
| `vasca` | 50-200 l, 10-12 l/min, continua | Picco serale |
| `wc` | 2-9 l, 20-120 s, coda decrescente (galleggiante) | Volume ricorrente identico ⇒ template |
| `bidet` | 2-6 l, 40-120 s, 3-5 l/min | Specifico Italia; confondibile con il lavandino |
| `rubinetto` | < 2 l, < 30 s (mani, bicchiere, denti) | Gli usi più numerosi |
| `rubinetto_prolungato` | 5-30 l, 1-10 min, portata variabile | Piatti a mano, pulizie, riempimento pentole/secchi |
| `lavatrice` | 4-10 riempimenti da 5-20 l a elettrovalvola in 40-120 min | Riconosciuta come *ciclo* |
| `lavastoviglie` | 3-6 riempimenti da 1-5 l a < 4,5 l/min | Idem |
| `irrigazione` | > 30 l, > 10 min, alba/sera, stagionale | Case indipendenti |
| `flusso_basso_continuo` | < 1 l/min per > 15 min | Perdita / rubinetto gocciolante |
| `perdita_wc` | micro-rabbocchi periodici | Cassetta che perde (riclassificati, non contano come consumo) |

Altre attività che conviene aggiungere quando avremo etichette: **riempimento piscina/idromassaggio**,
**addolcitore/osmosi** (rigenerazioni notturne a orario fisso: periodico come la perdita WC ma a
calendario), **caldaia/impianto di riscaldamento in reintegro** (piccoli prelievi periodici in inverno),
**lavaggio auto**, **umidificatori/macchine del caffè collegate alla rete**, **fontanelle per animali**.

## 2. Disaggregazione: come funziona

Pipeline (`pipeline.analyze`):

1. **Pulizia** (`preprocess.py`): codici di errore, riparazione contatore, dt reale, pressione statica
   di riferimento e caduta dinamica ΔP.
2. **Segmentazione** (`events.py`): evento = flusso > 0,05 l/min, pause < 8 s fuse.
3. **Scomposizione degli eventi sovrapposti**: il flusso è segmentato in plateau (test di persistenza);
   i plateau brevi (rampe del filtro del sensore) sono fusi; ogni fronte di salita apre un uso, ogni
   discesa chiude l'uso con portata più simile (*edge pairing*, Hart 1992, adattato all'acqua come in
   Nguyen et al. 2013). Un uso chiuso e riaperto entro ~12 s con la stessa portata è lo stesso uso. Il
   volume misurato è ripartito in proporzione alle portate (conservazione esatta del volume).
4. **Classificazione** (`classify.py`), ibrida:
   - **cicli di elettrodomestici**: treni di riempimenti con portata identica (±12%) e durata/volume
     tipici del tipo di macchina;
   - **template mining**: DBSCAN su (log volume, log durata, portata) trova gli usi "gemelli" prodotti
     dai dispositivi a volume controllato (cassette WC, elettrovalvole). È la versione automatica dei
     template per abitazione di Trace Wizard (REU2016);
   - **verosimiglianza fisica**: prior log-normali per volume/durata e normali per la portata, termini
     di forma (variabilità sul plateau, coda del galleggiante) e prior orario → softmax;
   - **adattamento all'abitazione** (EM semplificato, 2 iterazioni): i parametri per classe sono
     ristimati sugli usi più certi della casa e si aggiunge la **firma idraulica** k = ΔP/Q²
     (HydroSense, Froehlich et al. 2009): ogni punto di prelievo ha una resistenza propria;
   - **sessioni doccia**: spezzoni consecutivi (pausa < 2 min, stessa portata) valutati insieme;
   - **vincoli duri**: < 1 l/min per > 15 min ⇒ flusso continuo, mai "uso umano".
5. **Opzionale – supervisionato** (`SupervisedEndUseModel`): con etichette sufficienti, un
   gradient boosting usa feature fisiche + probabilità del livello fisico (stacking).

### Risultati di validazione

**Sintetico** (`synthetic.py`, 14 giorni, sensore simulato con filtro, perdita di campioni, bug del
contatore, usi sovrapposti), errore sul volume per classe:

| doccia | wc | lavatrice | lavastoviglie | rubinetti |
|---|---|---|---|---|
| +1,5 / +2,2% | −0,8 / −1,9% | −1,2 / +5,0% | +0,4% | +6 / +8% |

**Reale, EWCA30196 vs diario DG** (06-11/03, 139 annotazioni in zone con dati). Metrica "presenza":
esiste un uso della classe annotata entro ±5 min? È adatta a diari con orari approssimati e
incompleti (98 rubinetti annotati contro circa 650 reali).

| Classe | n | Presenza | Note |
|---|---|---|---|
| rubinetto | 91 | 84% | |
| wc | 33 | 79% | Scarichi da 2,2-2,6 l, riconosciuti grazie ai template |
| lavatrice | 6 | 67% | |
| doccia | 9 | 22% | **Punto debole**: docce brevi (2-3 min, 9-13 l), indistinguibili da un lavandino prolungato con sole regole. Servono più etichette (modello supervisionato) |

**Reale, EWCA30197 vs diario L** (single, 07-11/03, 60 annotazioni). Il diario è scritto a mano con
orari approssimati: con tolleranza ±10 min (`--tol 600`) la presenza complessiva è del 90%
(rubinetto 95%, lavatrice 2/2, doccia 2/4). Due docce sono rilevate correttamente ma 5-6 minuti dopo
l'orario annotato. Una doccia ("doccia + lavandino" alle 23:15 dell'08/03) viene invece scambiata per
un ciclo di lavatrice (spezzoni da 18 e 10 l a portata costante).

Il dato più affidabile resta il **volume per classe**, che è anche l'indicatore che la letteratura usa per
valutare questi sistemi. Sulle singole etichette il diario è troppo approssimativo per una
valutazione puntuale.

### Simulazione: cosa succederebbe con più dati etichettati

`run.py simulate` (`analysis/simulation.py`) genera 6 abitazioni sintetiche **diverse tra loro**
(`HouseholdProfile.random`: 1-4 occupanti, 1-2 cassette da 3-9 l, nel 70% dei casi a doppio tasto,
portata della doccia 4,5-10 l/min, nel 30% dei casi rubinetti con la stessa portata della doccia, docce
interrotte). Per ognuna simula due tipi di diario:

- **carta**: come quelli raccolti finora. Orario arrotondato al minuto con ±2,5 min di errore;
  rubinetti annotati al 15%, WC all'80%, docce al 90%;
- **app**: pulsante "sto facendo X" con orario esatto; quasi tutti gli usi annotati.

Il modello supervisionato è addestrato sui primi *k* giorni etichettati. Le etichette vengono abbinate
agli usi solo in base all'orario, come nella realtà. La valutazione usa gli ultimi 5 giorni, mai
etichettati (macro-F1 = media degli F1 di doccia, WC, rubinetto, lavatrice e lavastoviglie, mediata
sulle 6 case):

| Metodo | Etichette della casa | Macro-F1 | F1 doccia | F1 WC |
|---|---|---|---|---|
| Fisico (attuale, senza etichette) | 0 | **0,81** | 0,73 | 0,61 |
| Supervisionato, diario **carta** | 2 / 4 / 7 / 9 giorni | 0,44 / 0,55 / 0,67 / **0,83** | 0,79 a 9 giorni | 0,82 a 9 giorni |
| Supervisionato, diario **app** | 2 / 4 / 7 / 9 giorni | 0,43 / 0,74 / **0,91** / 0,90 | 0,88 | 0,91 |
| **Multi-casa** (addestrato su altre 5 case con diario app) | **0** | **0,96** | 0,98 | 0,95 |

Grafico: `output/simulation/label_learning_curve.png`.

Conclusioni:
1. **Pochi giorni di diario peggiorano le cose.** Un modello addestrato su 2-4 giorni della stessa casa
   rende peggio del classificatore fisico. Con il diario cartaceo servono circa 9 giorni solo per
   pareggiarlo; con l'app ne bastano circa 6 per superarlo (0,91 contro 0,81).
2. **Conta più la qualità dell'etichetta della quantità di giorni.** A parità di giorni, l'app (orario
   esatto e diario completo) vale molto più del diario cartaceo.
3. **La strategia migliore è raccogliere etichette da molte case** e addestrare un modello unico da
   applicare anche alle case nuove, che così non devono compilare nulla.
   ⚠️ Lo 0,96 è **ottimistico**: le case sintetiche vengono dallo stesso generatore, quindi si
   somigliano più di quanto si somiglino le case reali. Sul campo ci si può aspettare meno, ma la
   direzione resta valida, ed è la stessa indicata dalla letteratura (Autoflow, Nguyen et al. 2018:
   modelli addestrati su centinaia di case).

Proposta operativa: un pulsante nell'app per etichettare gli usi per 1-2 settimane su 10-20 case pilota,
poi un modello multi-casa, con il classificatore fisico come fallback per le classi con poche etichette.

## 3. Leak detection (domanda 2)

`leaks.py` combina 8 rilevatori indipendenti. Ogni allarme ha tipo, severità
(`info` < 20 l/g ≤ `warning` < 200 l/g ≤ `critical`), intervallo, perdita stimata ed evidenza testuale.
Gli allarmi giornalieri consecutivi vengono fusi in un unico episodio.

| # | Rilevatore | Cosa trova | Fondamento |
|---|---|---|---|
| 1 | **Minimum Night Flow** (min della media mobile 5 min, ore 1-5) + baseline robusta + **CUSUM** | Perdite continue e la loro **data di insorgenza** | Metodo IWA/DMA; Britton et al. 2013; Farah & Shahrour 2017 |
| 2 | **Nessuna pausa** ≥ 15 min nelle 24 h | Perdita continua (logica dei "leak flag" dei contatori smart) | AWWA / produttori di contatori |
| 3 | **Flusso continuo** > 2 h a > 1 l/min | Rubinetto dimenticato, rottura | |
| 4 | **Burst**: > 25 l/min sostenuti | Rottura di un tubo | |
| 5 | **Bassa portata prolungata**: < 1 l/min per > 20 min | Gocciolamento, WC che scarica in tazza, valvola che trafila | |
| 6 | **Cassetta WC che perde**: catene periodiche di micro-rabbocchi di volume costante, con evidenza **notturna** obbligatoria, tolleranza a rabbocchi mancanti e unione delle catene | La perdita domestica più frequente (REU2016) | Sintetico: rileva 315/323 rabbocchi, 31 l/g stimati contro 32 reali, dal giorno corretto |
| 7 | **Sotto soglia**: il contatore (1 mL) avanza mentre il flussimetro segna 0, lontano da eventi | Gocciolii sotto la soglia del flussimetro | Sintetico: 43,2 l/g stimati contro 43,2 reali |
| 8 | **Tenuta in pressione a valvola chiusa** (dP/dt) | Perdita a valle della valvola | Richiede che il sensore di pressione sia a valle della valvola (da confermare) |

**Test attivo consigliato**: il sensore ha una **elettrovalvola**. Un test notturno programmato
(chiusura per 5-10 min alle 3:00 quando il flusso è nullo, poi analisi del decadimento di pressione) è
il metodo più sensibile per le micro-perdite e non dipende dalla soglia del flussimetro. Il rilevatore
#8 è già pronto ad analizzarlo.

**Azione automatica**: con allarmi `critical` (burst, flusso continuo ad alta portata) si può
comandare la chiusura della valvola via MQTT (`MidoriMQTTClient`), previa conferma dell'utente o
secondo una policy definita.

## 4. Analisi aggiuntive (domanda 3)

Già implementate (`insights.py`, in `report.json`):

- **risparmio**: docce (durata, portata, kWh di acqua calda, risparmio con soffione da 7 l/min o doccia
  da 5 min, €/anno), WC (volume per scarico, doppio tasto rilevato sì/no, risparmio con cassetta
  efficiente), rubinetti (aeratore consigliato);
- **pro capite** contro il benchmark italiano (~215 l/ab/g erogati, ISTAT), se si conoscono gli occupanti;
- **impianto**: pressione statica (troppo alta > 5 bar ⇒ riduttore: meno consumi e meno perdite),
  escursione giornaliera, **colpi d'ariete** alla chiusura, resistenza idraulica media (se cresce
  nel tempo: filtri intasati o calcare);
- **temperatura** (disattivata di default, perché la sonda non è affidabile): acqua fredda > 25 °C ⇒
  rischio Legionella; < 3 °C ⇒ rischio gelo;
- **giorni anomali** (z-score robusto rispetto ai 28 giorni precedenti), **casa vuota** (nessun
  prelievo per > 20 h: utile anche per il monitoraggio di anziani soli);
- **qualità del dato**: copertura, buchi, codici di errore, valori del contatore corretti, rapporto
  contatore/flusso.

Possibili sviluppi:
- **Benchmark tra utenze simili** (stesso numero di occupanti e tipo di casa, dai questionari);
- **Feedback comportamentale**: report settimanale, obiettivi sulla doccia (in letteratura −5/−15%
  di consumi);
- **Previsione della domanda** (profili orari, effetti meteo per l'irrigazione);
- **Energia/CO₂** dell'acqua calda (fattori per tipo di generatore dal questionario);
- **Integrazione con i dati elettrici** (Vitter & Webber 2018): la potenza assorbita dalla lavatrice o
  dallo scaldabagno elimina gran parte delle ambiguità;
- **Monitoraggio salute del sensore**: deriva dello zero, pressione bloccata, trasmissione.

## 5. Cosa mi serve per migliorare

1. **Etichette di qualità** (la cosa più utile, vedi la simulazione). Al momento i diari sono solo quelli
   raccolti. Per i prossimi conviene un pulsante nell'app che salva l'orario esatto, usato per 1-2
   settimane su 10-20 case pilota.
2. **Dati di EWCS30143 per il periodo 09-13/03**, se esistono altrove: il dump MongoDB si ferma al 20/02
   e quindi il diario B non è validabile.
3. **Specifiche del sensore Eltek**: portata minima rilevabile, risoluzione e filtro sul flusso;
   significato di `valve-state` 1/2/4 (3 = Open); posizione del trasduttore di pressione rispetto alla
   valvola; frequenza nativa (perché manca ~1 campione su 4?); **correzione del bug del contatore**.
4. **Fuso orario**: oggi `date` è salvata in ora locale naive (`datetime.fromtimestamp` nel client
   MQTT). Consiglio di salvare in UTC (`epoch` e timezone) per evitare problemi al cambio d'ora.
5. **Questionari collegati al device**: nel registro, per ogni nuovo device, il questionario viene letto
   in automatico (occupanti, classi presenti o assenti, per esempio niente vasca).
6. Perdite note: per ora non ce ne sono. La leak detection è validata solo su dati sintetici; sui dati
   reali gli allarmi vanno confermati sul campo.

## 6. Limiti noti

- Doccia breve contro lavandino prolungato e bidet contro lavandino: con un solo punto di misura e
  portate simili restano ambigui. Servono le etichette o i dati elettrici.
- La firma idraulica k è affidabile solo per usi non sovrapposti e con pressione statica stabile.
- Le soglie di severità delle perdite sono indicative e vanno tarate con il riscontro sul campo.
- I vecchi script (`DataAnalysis.py`, `AMP.py`, `WaterEndUse.py`, `config/` per MySQL) sono stati
  spostati in `legacy/` senza modifiche. Il client MQTT è stato riscritto in `water/mqtt/`.

## Riferimenti

- DeOreo W.B., Mayer P.W., Dziegielewski B., Kiefer J. (2016). *Residential End Uses of Water, Version 2* (REU2016). Water Research Foundation.
- Beal C., Stewart R.A. (2011). *South East Queensland Residential End Use Study: Final Report*. Urban Water Security Research Alliance.
- Nguyen K.A., Stewart R.A., Zhang H. (2013). An intelligent pattern recognition model to automate the categorisation of residential water end-use events. *Environmental Modelling & Software* 47, 108-127.
- Cominola A., Giuliani M., Piga D., Castelletti A., Rizzoli A.E. (2015). Benefits and challenges of using smart meters for advancing residential water demand modeling and management: a review. *Environmental Modelling & Software* 72, 198-214.
- Cominola A., Giuliani M., Castelletti A., Rosenberg D.E., Abdallah A.M. (2018). Implications of data sampling resolution on water use simulation, end-use disaggregation, and demand management. *Environmental Modelling & Software* 102, 199-212.
- Pastor-Jabaloyes L., Arregui F.J., Cobacho R. (2018). Water end use disaggregation based on soft computing techniques. *Water* 10(1), 46.
- Mazzoni F., Alvisi S., Franchini M., Ferraris M., Kapelan Z. (2021). Automated household water end-use disaggregation through rule-based methodology. *J. Water Resources Planning and Management* 147(6).
- Froehlich J. et al. (2009). HydroSense: infrastructure-mediated single-point sensing of whole-home water activity. *UbiComp 2009*.
- Hart G.W. (1992). Nonintrusive appliance load monitoring. *Proceedings of the IEEE* 80(12).
- Carboni D., Gluhak A., McCann J.A., Beach T.H. (2016). Contextualising water use in residential settings: a survey of non-intrusive techniques and approaches. *Sensors* 16(5), 738.
- Di Mauro A., Di Nardo A., Santonastaso G.F., Venticinque S. (2019). An IoT system for monitoring and data collection of residential water end-use consumption. *ICCCN 2019* (dataset WEUSEDTO, in `data/WEUSEDTO-Data-main`).
- Britton T.C., Stewart R.A., O'Halloran K.R. (2013). Smart metering: enabler for rapid and effective post meter leakage identification and water loss management. *Journal of Cleaner Production* 54, 166-176.
- Farah E., Shahrour I. (2017). Leakage detection using smart water system: combination of water balance and automated minimum night flow. *Water Resources Management* 31(15).
- Vitter J.S., Webber M. (2018). Water event categorization using sub-metered water and coincident electricity data. *Water* 10(6), 714.

## 7. Riferimento elettrico per gli elettrodomestici

`water/analysis/appliances.py` ricava da un dataset di cicli elettrici (`data/premium_dataset.parquet`:
`house_id, device, start_time, end_time, energy` in Wh; 508 case, ~19.400 cicli, novembre–dicembre 2026)
solo **distribuzioni aggregate** per lavatrice, lavastoviglie e asciugatrice. Il risultato è salvato in
`water/analysis/resources/appliance_reference.json` e si rigenera con `uv run run.py appliances`.

| | Lavatrice | Lavastoviglie | Asciugatrice |
|---|---|---|---|
| kWh per ciclo (mediana; metà centrale) | 0,46 (0,26–0,71) | 0,71 (0,42–0,96) | 0,49 (0,25–0,81) |
| Durata mediana | 74 min | 67 min | 77 min |
| Cicli/settimana per casa (mediana; 95° percentile) | 3,8 (11,8) | 3,3 (10,4) | 2,1 (7,1) |
| Avvii in fascia F1 | 50% | 33% | 46% |

Nelle case con asciugatrice il 27% dei lavaggi è seguito da un ciclo di asciugatura entro 3 ore.

Usi:
1. **Prior nel riconoscimento dei cicli dall'acqua** (`detect_appliance_cycles`): log-verosimiglianza di
   ora di avvio e durata (soglia `appliance_min_loglik`), al massimo i cicli/giorno del 95° percentile,
   esclusione degli elettrodomestici assenti dal questionario. Insieme al criterio fisico
   dell'elettrovalvola (i riempimenti della lavatrice chiudono di colpo: coda di portata ≥ 0,8, mentre la
   cassetta del WC chiude piano) ha riportato i cicli di lavatrice nella norma in 7 case su 8
   (es. utenza L, single: da 10,7 a 4,6 cicli/settimana). EWCS30143 (B) resta a 17,7 cicli/settimana ed è
   segnalata come poco plausibile: con pressione bassa e portate tutte uguali l'acqua da sola non basta.
2. **Energia stimata** dei cicli rilevati dall'acqua (cicli × kWh mediani per ciclo, 0,28 €/kWh).
3. **Coaching energetico**: fasce orarie, programmi eco (differenza tra mediana e 25° percentile),
   asciugatrice.

Effetto sulla validazione con i diari (presenza entro la tolleranza): DG WC 79% → 85%, L doccia 50% → 75%,
L WC 87% → 67% (il valore precedente era gonfiato da una lavatrice sovrastimata), lavatrice invariata.
Per riconoscere i due scarichi di una cassetta a doppio tasto, la distanza dalla cassetta usa anche
"stessa portata e stesso tempo per litro".

## 8. Banco di prova esterno: WEUSEDTO (Napoli)

`water/sources/weusedto.py` e `water/analysis/benchmark.py`, comando `uv run run.py weusedto`
(risultati in `output/weusedto/metrics.json`, dataset `benchmark` del report).

**Dataset.** Di Mauro, Venticinque, Santonastaso, Di Nardo (2022), *WEUSEDTO*, SoftwareX; dati CC-BY 4.0
in `data/WEUSEDTO-Data-main`. Un appartamento, una persona. Lavabo, bidet, lavello, doccia e lavatrice
hanno un flussimetro dedicato (portata in mL/s, un campione al secondo in attività, un battito ogni ~5
minuti a riposo). WC e lavastoviglie sono solo elenchi di eventi; il contatore generale copre poche
settimane e i suoi valori non sono interpretabili, quindi non è usato.

**Metodo.** Ogni utenza è ricostruita a 1 Hz (buchi fino a 3 s mantenuti) e le utenze sono sommate in
un contatore virtuale campionato ogni 1,2 s, senza pressione. WC (cassetta doppio tasto 3/6 l a 9 l/min)
e lavastoviglie (4 riempimenti per il volume dichiarato) hanno forma sintetica agli orari reali. Si
usano i 295 giorni in cui i quattro sensori dei rubinetti trasmettono; ogni blocco di giorni
consecutivi è analizzato come una casa. Metriche sugli usi da almeno 0,2 l.

| Uso (pipeline attuale) | Usi veri | Richiamo | Precisione | F1 | Errore volume |
|---|---|---|---|---|---|
| Doccia | 491 | 30% | 54% | 39% | −31% |
| WC (forma sintetica) | 980 | 91% | 72% | 81% | +26% |
| Bidet | 678 | 9% | 10% | 9% | +98% |
| Rubinetti | 4630 | 85% | 82% | 84% | +12% |
| Lavatrice | 458 | 15% | 81% | 25% | −56% |
| Lavastoviglie (forma sintetica) | 164 | 17% | 27% | 21% | −52% |

Accuratezza 69,6%; 83,4% leggendo bidet e rubinetti insieme.

**Cosa è stato provato e perché non è stato adottato.**
1. *Prior del bidet dalle misure WEUSEDTO* (1,1 l, 27 s, 3 l/min; stimati sul 2019, verificati sul
   2020). F1 del bidet 9% → 24%, ma richiamo dei rubinetti 84% → 73% e accuratezza 67% → 63%: il bidet in
   questa casa è fisicamente identico a un lavabo. Anche aggiornando insieme bidet, rubinetti e doccia
   l'accuratezza raggruppata scende (81% → 79%). Non adottato.
2. *Satelliti della lavatrice* (`appliance_satellite_window_s`): rabbocchi e risciacqui brevi alla stessa
   portata dei riempimenti grandi entro 30 minuti fanno parte del ciclo. Su WEUSEDTO l'F1 della
   lavatrice passa da 25% a 82% e l'errore sul volume da −56% a −11%. Nelle nostre case però, sul diario
   DG, la presenza dei rubinetti scende da 82% a 78% e quella del WC da 82% a 76%. I cicli settimanali
   salgono ovunque (L, single: 4,4 → 5,6; 30192: 4,6 → 6,0) e B sale fino a 15. Una variante prudente
   (solo estensione di cicli già validi, tolleranza ±6%) dimezza il guadagno su WEUSEDTO e porta comunque
   i litri per ciclo oltre i 70. Il parametro resta nel codice, disattivato.

**Cosa se ne ricava.** I litri del bidet nelle nostre case vanno letti insieme ai rubinetti (in WEUSEDTO
una persona usa ~3 l/giorno di bidet; nell'abitazione L, anch'essa single, ne attribuiamo ~37). I litri
della lavatrice stimati dall'acqua sono probabilmente un minimo: i rabbocchi brevi finiscono in altre
classi. La doccia breve e interrotta resta il punto debole, come nei diari.

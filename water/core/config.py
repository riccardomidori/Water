"""Parametri del servizio di analisi.

Tutte le soglie sono raccolte qui per poterle tarare per abitazione/sensore senza
toccare la logica. I valori di default derivano da:
  * analisi dei dati reali Eltek (campionamento ~1.2 s, pressione statica ~4.3 bar);
  * letteratura sugli end-use residenziali (REU2016 - DeOreo et al.; Beal & Stewart 2011;
    Cominola et al. 2015/2018; Di Mauro et al. 2019 WEUSEDTO; Pastor-Jabaloyes et al. 2018).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SanitizeConfig:
    # Il firmware invia 2^31-1 (2147483647) come codice di errore su pressione/temperatura ambiente.
    error_sentinels: tuple[float, ...] = (2147483647.0, 1e6, -1.0)
    min_valid_pressure_mbar: float = 200.0
    max_valid_pressure_mbar: float = 16000.0
    max_valid_flow_lpm: float = 80.0
    min_valid_temp_c: float = -5.0
    max_valid_temp_c: float = 70.0
    # Oltre questo gap (s) tra due campioni consideriamo il dato mancante (non interpoliamo il flusso).
    max_sample_gap_s: float = 6.0
    # Riparazione del contatore con decimali senza zero-padding (bug firmware: 1.099 -> "1.99").
    repair_volume_counter: bool = True
    # Salto negativo del contatore oltre cui assumiamo reset/sostituzione del dispositivo.
    counter_reset_l: float = 5.0


@dataclass
class EventConfig:
    # Soglia di flusso "acceso" per la segmentazione degli usi (la leak detection usa anche
    # i valori sotto soglia e il contatore volumetrico).
    flow_on_lpm: float = 0.05
    # Pause più brevi di questa durata vengono fuse nello stesso evento (es. regolazione doccia).
    merge_gap_s: float = 8.0
    min_event_volume_l: float = 0.03
    # Scomposizione eventi sovrapposti (edge pairing alla Hart 1992, adattato all'acqua)
    min_step_lpm: float = 0.8  # gradino minimo assoluto
    min_step_rel: float = 0.18  # gradino minimo relativo al livello corrente
    min_level_samples: int = 3  # persistenza minima di un nuovo livello (campioni)
    min_plateau_samples: int = 5  # plateau più brevi = transitori (rampa del filtro del sensore)
    reopen_samples: int = 10  # pausa massima per considerare 'lo stesso uso' (~12 s)
    pairing_tolerance_rel: float = 0.35  # tolleranza nel riaccoppiare fronte salita/discesa
    max_components: int = 4
    # componenti sotto questa quota del volume dell'evento o sotto questo volume vengono
    # fuse nell'uso principale (frammenti generati da rampe/code del filtro del sensore)
    min_component_volume_rel: float = 0.06
    min_component_volume_l: float = 0.25


@dataclass
class ClassifierConfig:
    # Finestra per riconoscere i cicli di elettrodomestici (treni di riempimenti a elettrovalvola)
    appliance_max_gap_s: float = 60 * 60  # la fase di lavaggio scalda per decine di minuti senza prelievi
    appliance_min_fills: int = 3
    # log-verosimiglianza minima (ora di avvio + durata) rispetto al riferimento elettrico
    appliance_min_loglik: float = -1.0
    # coda di portata (ultimo 30% / plateau) mediana minima dei riempimenti della lavatrice
    appliance_min_tail_ratio: float = 0.8
    # Riempimenti "satellite" della lavatrice (rabbocchi e risciacqui brevi, 0.5-6 l, alla stessa
    # portata del ciclo +-12%) entro questa finestra dopo l'ultimo riempimento grande: fanno
    # parte del ciclo; con almeno 2 satelliti bastano 2 riempimenti grandi. Disattivato (0):
    # sul dataset WEUSEDTO porta l'F1 della lavatrice da 23 a 86, ma nelle nostre case, dove
    # rabbocchi, WC e rubinetti hanno la stessa portata, aumenta cicli e litri oltre il
    # riferimento elettrico e peggiora il diario DG (docs/ANALISI_ACQUA.md, sezione 8).
    appliance_satellite_window_s: float = 0.0
    appliance_satellite_flow_tol: float = 0.12
    appliance_max_cycle_s: float = 4 * 3600
    # Adattamento all'abitazione: dopo la prima passata si ristimano le distribuzioni per classe
    household_adaptation: bool = True
    adaptation_min_events: int = 5
    adaptation_weight: float = 0.5  # peso dei parametri appresi vs prior di letteratura
    min_confidence: float = 0.35  # sotto questa probabilità l'evento resta "altro/non classificato"
    shower_session_gap_s: float = 120.0  # pausa massima tra spezzoni della stessa doccia


@dataclass
class LeakConfig:
    night_hours: tuple[int, int] = (1, 5)  # [inizio, fine) ore locali per Minimum Night Flow
    # Perdita continua: nessuna finestra di flusso nullo lunga almeno questa durata nelle 24h
    zero_window_s: float = 15 * 60
    continuous_flow_alert_h: float = 2.0  # flusso ininterrotto oltre cui si segnala
    burst_flow_lpm: float = 25.0  # portata anomala (rottura tubo)
    burst_min_duration_s: float = 60.0
    long_event_s: float = 45 * 60  # rubinetto dimenticato / irrigazione lasciata aperta
    long_event_exclude: tuple[str, ...] = ("irrigazione", "vasca")
    # Gocciolamento / perdita a bassa portata
    drip_max_flow_lpm: float = 1.0
    drip_min_duration_s: float = 20 * 60
    # Cassetta WC che perde: rabbocchi periodici brevi senza scarico
    phantom_max_volume_l: float = 2.0
    phantom_min_volume_l: float = 0.05
    phantom_max_duration_s: float = 60.0
    phantom_min_count: int = 4
    phantom_max_interval_s: float = 3 * 3600  # una cassetta che perde rabbocca almeno ogni 3 h
    phantom_max_volume_cv: float = 0.3
    phantom_max_cv: float = 0.25  # regolarità degli intervalli (coeff. di variazione)
    # Volume "sotto-soglia": il contatore avanza ma il flussimetro segna 0
    subthreshold_min_l_per_day: float = 2.0
    subthreshold_guard_s: float = 20.0  # ignora i campioni vicini a un evento (latenza contatore)
    # Test di decadimento della pressione a valvola chiusa (mbar/min)
    pressure_decay_alert_mbar_min: float = 20.0
    pressure_decay_min_duration_s: float = 120.0
    # CUSUM sulla MNF giornaliera (rilevazione insorgenza perdita)
    cusum_k: float = 0.5
    cusum_h: float = 4.0
    baseline_days: int = 14


@dataclass
class InsightConfig:
    occupants: int | None = None
    benchmark_l_per_person_day: float = 215.0  # ISTAT: consumo medio erogato pro-capite Italia
    tariff_eur_per_m3: float = 2.3  # tariffa media servizio idrico integrato (indicativa)
    hot_water_fraction_shower: float = 0.6  # quota acqua calda nella doccia
    hot_water_delta_t_c: float = 25.0
    heater_efficiency: float = 0.9
    energy_price_eur_kwh: float = 0.12  # gas ~ 1.2 €/Smc ~ 0.12 €/kWh
    efficient_shower_lpm: float = 7.0
    efficient_toilet_l: float = 4.5
    high_pressure_mbar: float = 5000.0  # oltre 5 bar si consiglia riduttore di pressione
    low_pressure_mbar: float = 1500.0
    # La sonda di temperatura non misura l'acqua in modo affidabile (indicazione Midori):
    # le analisi termiche (Legionella, gelo) sono disattivate di default.
    use_water_temperature: bool = False
    legionella_cold_temp_c: float = 25.0  # acqua fredda > 25 °C favorisce Legionella
    freeze_temp_c: float = 3.0
    water_hammer_mbar: float = 1500.0  # picco sopra la statica alla chiusura


@dataclass
class AnalyticsConfig:
    """Configurazione completa della pipeline (un blocco per fase)."""

    sanitize: SanitizeConfig = field(default_factory=SanitizeConfig)
    events: EventConfig = field(default_factory=EventConfig)
    classifier: ClassifierConfig = field(default_factory=ClassifierConfig)
    leaks: LeakConfig = field(default_factory=LeakConfig)
    insights: InsightConfig = field(default_factory=InsightConfig)

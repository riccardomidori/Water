# Midori Water Analytics

Analisi dei dati dei sensori d'acqua Eltek (MongoDB `eltek.water-flow`):
disaggregazione degli usi, leak detection, insight su risparmio e impianto, acquisizione MQTT.

```
uv sync
uv run run.py analyze   --device EWCA30196 --start 2026-03-01 --end 2026-03-15
uv run run.py validate  --device EWCA30196 --start 2026-03-06 --end 2026-03-12
uv run run.py synthetic --days 14 --drip 0.03 --flapper 30 --leak-day 7
uv run run.py simulate  --houses 6 --days 14
uv run run.py fleet                          # tutti i device, tutto lo storico, mese per mese (riprendibile)
uv run run.py report                         # dataset JSON del report di flotta in output/report
uv run run.py appliances                     # riferimento elettrico (lavatrice/lavastoviglie/asciugatrice) da data/premium_dataset.parquet
uv run run.py weusedto                       # banco di prova sul dataset aperto WEUSEDTO (data/WEUSEDTO-Data-main)
uv run run.py mqtt      --devices EWCA30196 EWCA30197
uv run pytest -q
```

Grafici: `--show` li apre a schermo (oltre a salvarli), `--show --no-save` li mostra soltanto,
`--no-plots` evita di salvare i PNG. Esempio: `uv run run.py analyze --device EWCA30196 --start 2026-03-06 --end 2026-03-12 --show --no-save`.

Struttura:

```
run.py                 punto di ingresso (mostra i risultati via logging, salva in output/)
water/
  core/                configurazione, logging, modelli Pydantic
  sources/             MongoDB/export, diari e questionari, registro device <-> diari
  analysis/            pulizia, eventi, disaggregazione, perdite, insight, validazione, simulazione
  reporting/           console, file (CSV/parquet/JSON), grafici
  mqtt/                client AWS IoT -> MongoDB
tests/                 pytest
legacy/                script esplorativi precedenti (non mantenuti)
```

Metodologia, validazione e riferimenti: [docs/ANALISI_ACQUA.md](docs/ANALISI_ACQUA.md)

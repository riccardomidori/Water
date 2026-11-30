"""Accesso ai dati: MongoDB (collezione `eltek.water-flow`), cache parquet, diari utente.

Schema documento (scritto da MQTT.py):
    {device_id, date, water-flow.value (l/min), water-volume.value (l, contatore),
     water-temperature.value (°C), water-pressure.value (mbar),
     ambient-temperature.value (°C), valve-state.value (3 = Open)}

`date` è salvata *naive* in ora locale (datetime.fromtimestamp sul client MQTT),
quindi tutto il pacchetto lavora con datetime naive in ora locale.
"""
from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

import polars as pl

STANDARD_COLUMNS = {
    "date": pl.Datetime("us"),
    "flow": pl.Float64,
    "volume": pl.Float64,
    "water_temp": pl.Float64,
    "pressure": pl.Float64,
    "ambient_temp": pl.Float64,
    "valve_state": pl.Int64,
}

_PROJECTION = {
    "_id": 0,
    "date": 1,
    "flow": "$water-flow.value",
    "volume": "$water-volume.value",
    "water_temp": "$water-temperature.value",
    "pressure": "$water-pressure.value",
    "ambient_temp": "$ambient-temperature.value",
    "valve_state": "$valve-state.value",
}


def _standardize(df: pl.DataFrame) -> pl.DataFrame:
    cols = []
    for name, dtype in STANDARD_COLUMNS.items():
        if name in df.columns:
            cols.append(pl.col(name).cast(dtype, strict=False))
        else:
            cols.append(pl.lit(None, dtype=dtype).alias(name))
    return df.select(cols).sort("date")


class MongoWaterSource:
    """Lettore a blocchi giornalieri (evita cursori enormi e usa l'indice device_id+date)."""

    def __init__(self, uri: str = "mongodb://localhost:27017/", database: str = "eltek",
                 collection: str = "water-flow", cache_dir: str | Path | None = None):
        self.uri = uri
        self.database = database
        self.collection = collection
        self.cache_dir = Path(cache_dir) if cache_dir else None

    def list_devices(self) -> list[str]:
        import pymongo
        with pymongo.MongoClient(self.uri) as client:
            return sorted(client[self.database][self.collection].distinct("device_id"))

    def _fetch(self, coll, device_id: str, start: dt.datetime, end: dt.datetime) -> pl.DataFrame:
        cursor = coll.find({"device_id": device_id, "date": {"$gte": start, "$lt": end}},
                           _PROJECTION).sort("date", 1).batch_size(50_000)
        rows = list(cursor)
        if not rows:
            return _standardize(pl.DataFrame(schema=STANDARD_COLUMNS))
        return _standardize(pl.DataFrame(rows, infer_schema_length=None))

    def load(self, device_id: str, start: dt.datetime, end: dt.datetime,
             chunk: dt.timedelta = dt.timedelta(days=1)) -> pl.DataFrame:
        import pymongo
        frames = []
        with pymongo.MongoClient(self.uri) as client:
            coll = client[self.database][self.collection]
            t = start
            while t < end:
                t2 = min(t + chunk, end)
                frames.append(self._load_chunk(coll, device_id, t, t2))
                t = t2
        frames = [f for f in frames if f.height]
        if not frames:
            raise ValueError(f"Nessun dato per {device_id} tra {start} e {end}")
        return pl.concat(frames).unique("date", keep="first").sort("date")

    def _load_chunk(self, coll, device_id, t, t2) -> pl.DataFrame:
        # Cache solo per giorni completi e passati (i dati del giorno corrente cambiano ancora)
        cacheable = (self.cache_dir is not None and t2 - t == dt.timedelta(days=1)
                     and t2 < dt.datetime.now() - dt.timedelta(hours=1))
        if cacheable:
            path = self.cache_dir / device_id / f"{t:%Y%m%d}.parquet"
            if path.exists():
                return pl.read_parquet(path)
            df = self._fetch(coll, device_id, t, t2)
            path.parent.mkdir(parents=True, exist_ok=True)
            df.write_parquet(path)
            return df
        return self._fetch(coll, device_id, t, t2)


def load_parquet(path: str | Path, rename: dict[str, str] | None = None) -> pl.DataFrame:
    """Carica un export parquet/csv con colonne standard (o rinominate via `rename`)."""
    path = Path(path)
    df = pl.read_parquet(path) if path.suffix == ".parquet" else pl.read_csv(path, try_parse_dates=True)
    if rename:
        df = df.rename(rename)
    return _standardize(df)


# --------------------------------------------------------------------------------------
# Diari utente ("Raccolta dati") -> etichette per validazione e training supervisionato
# --------------------------------------------------------------------------------------
DIARY_CODE_MAP = {
    "D": "doccia", "R": "rubinetto", "W": "wc", "L": "lavatrice", "O": "lavastoviglie",
    "G": "irrigazione", "B": "vasca", "BI": "bidet",
}
_DIARY_WORDS = [
    ("lavastoviglie", "lavastoviglie"), ("lavatrice", "lavatrice"), ("doccia", "doccia"),
    ("vasca", "vasca"), ("bidet", "bidet"), ("giardino", "irrigazione"), ("irrig", "irrigazione"),
    ("pulizia", "rubinetto_prolungato"), ("piatti", "rubinetto_prolungato"),
    ("wc", "wc"), ("lavandino", "rubinetto"), ("rubinetto", "rubinetto"),
]


def _parse_label(raw: str) -> list[str]:
    raw = str(raw).strip()
    if raw.upper() in DIARY_CODE_MAP:
        return [DIARY_CODE_MAP[raw.upper()]]
    labels = []
    for part in re.split(r"[+/,]", raw.lower()):
        for key, lab in _DIARY_WORDS:
            if key in part:
                labels.append(lab)
                break
    return labels or ["altro"]


def _parse_duration_s(raw) -> float | None:
    """'10 min', "8'" (minuti), '8"' (secondi), '60''..."""
    if raw is None or (isinstance(raw, float) and raw != raw):
        return None
    s = str(raw).strip().lower().replace("’", "'").replace("”", '"')
    m = re.match(r"([\d.,]+)\s*(min|'|\"|s|sec|h)?", s)
    if not m:
        return None
    val = float(m.group(1).replace(",", "."))
    unit = m.group(2) or "min"
    return val * {"min": 60, "'": 60, '"': 1, "s": 1, "sec": 1, "h": 3600}[unit]


def _parse_clock(raw) -> dt.time | None:
    if isinstance(raw, dt.time):
        return raw
    if isinstance(raw, dt.datetime):
        return raw.time()
    try:
        x = float(str(raw).replace(",", "."))
    except ValueError:
        return None
    h = int(x)
    m = int(round((x - h) * 100))
    if m >= 60 or h >= 24:
        return None
    return dt.time(h, m)


def load_diary(path: str | Path, device_id: str | None = None) -> pl.DataFrame:
    """Legge un foglio "Raccolta dati" (formato DG o B). Una riga per etichetta:
    colonne: device_id, start (datetime), duration_s (opz.), label, raw_label."""
    import pandas as pd

    raw = pd.read_excel(path, header=None)
    header_row = None
    for i, row in raw.iterrows():
        if any(str(v).strip().upper() == "DATA" for v in row.values):
            header_row = i
            break
    if header_row is None:
        raise ValueError(f"Intestazione 'DATA' non trovata in {path}")
    body = raw.iloc[header_row + 1:]
    out, day = [], None
    for _, r in body.iterrows():
        c0, c1, c2, c3 = (list(r.values) + [None] * 4)[:4]
        if isinstance(c0, (dt.datetime, pd.Timestamp)):
            day = pd.Timestamp(c0).date()
        clock = _parse_clock(c1)
        if day is None or clock is None or c3 is None or (isinstance(c3, float) and c3 != c3):
            continue
        for lab in _parse_label(c3):
            out.append({"device_id": device_id, "start": dt.datetime.combine(day, clock),
                        "duration_s": _parse_duration_s(c2), "label": lab, "raw_label": str(c3).strip()})
    return pl.DataFrame(out, schema={"device_id": pl.Utf8, "start": pl.Datetime("us"),
                                     "duration_s": pl.Float64, "label": pl.Utf8, "raw_label": pl.Utf8})

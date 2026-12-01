"""Lettura dei dati del sensore da MongoDB (collezione ``eltek.water-flow``) e da export.

Schema documento (scritto dal client MQTT):
    {device_id, date, water-flow.value (l/min), water-volume.value (l, contatore),
     water-temperature.value (°C), water-pressure.value (mbar),
     ambient-temperature.value (°C), valve-state.value (3 = Open)}

``date`` è salvata *naive* in ora locale (``datetime.fromtimestamp`` sul client MQTT),
quindi tutto il pacchetto lavora con datetime naive in ora locale.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import polars as pl
import pymongo
from pymongo.collection import Collection

from water.core.logs import get_logger

logger = get_logger(__name__)

STANDARD_COLUMNS: dict[str, pl.DataType] = {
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


def standardize(df: pl.DataFrame) -> pl.DataFrame:
    """Porta un DataFrame alle colonne/tipi standard, ordinato per data.

    Args:
        df: Dati grezzi con (un sottoinsieme di) colonne standard.

    Returns:
        DataFrame con tutte le colonne di ``STANDARD_COLUMNS`` (null se mancanti).
    """
    cols = []
    for name, dtype in STANDARD_COLUMNS.items():
        if name in df.columns:
            cols.append(pl.col(name).cast(dtype, strict=False))
        else:
            cols.append(pl.lit(None, dtype=dtype).alias(name))
    return df.select(cols).sort("date")


class MongoWaterSource:
    """Lettore a blocchi giornalieri con cache parquet opzionale.

    Legge un giorno alla volta (usa l'indice ``device_id+date`` ed evita cursori enormi);
    i giorni completi e passati vengono salvati in ``cache_dir/<device>/<YYYYMMDD>.parquet``.
    """

    def __init__(
        self,
        uri: str = "mongodb://localhost:27017/",
        database: str = "eltek",
        collection: str = "water-flow",
        cache_dir: Path | None = None,
    ) -> None:
        self.uri = uri
        self.database = database
        self.collection = collection
        self.cache_dir = cache_dir

    def list_devices(self) -> list[str]:
        """Elenca i device presenti nella collezione.

        Returns:
            Identificativi dei dispositivi in ordine alfabetico.
        """
        with pymongo.MongoClient(self.uri) as client:
            return sorted(client[self.database][self.collection].distinct("device_id"))

    def load(
        self, device_id: str, start: dt.datetime, end: dt.datetime, chunk: dt.timedelta = dt.timedelta(days=1)
    ) -> pl.DataFrame:
        """Carica i campioni di un device in ``[start, end)``.

        Args:
            device_id: Identificativo del sensore (es. ``EWCA30196``).
            start: Inizio (incluso), ora locale naive.
            end: Fine (esclusa), ora locale naive.
            chunk: Dimensione dei blocchi di lettura.

        Returns:
            DataFrame con le colonne standard, senza duplicati di timestamp.

        Raises:
            ValueError: Se non ci sono dati nel periodo.
        """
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
        df = pl.concat(frames).unique("date", keep="first").sort("date")
        logger.debug(f"{device_id}: caricati {df.height} campioni da MongoDB")
        return df

    def _fetch(self, coll: Collection, device_id: str, start: dt.datetime, end: dt.datetime) -> pl.DataFrame:
        cursor = (
            coll.find({"device_id": device_id, "date": {"$gte": start, "$lt": end}}, _PROJECTION)
            .sort("date", 1)
            .batch_size(50_000)
        )
        rows = list(cursor)
        if not rows:
            return standardize(pl.DataFrame(schema=STANDARD_COLUMNS))
        return standardize(pl.DataFrame(rows, infer_schema_length=None))

    def _load_chunk(self, coll: Collection, device_id: str, t: dt.datetime, t2: dt.datetime) -> pl.DataFrame:
        # Cache solo per giorni completi e passati (i dati del giorno corrente cambiano ancora)
        cacheable = (
            self.cache_dir is not None
            and t2 - t == dt.timedelta(days=1)
            and t2 < dt.datetime.now() - dt.timedelta(hours=1)
        )
        if cacheable:
            path = self.cache_dir / device_id / f"{t:%Y%m%d}.parquet"
            if path.exists():
                return pl.read_parquet(path)
            df = self._fetch(coll, device_id, t, t2)
            path.parent.mkdir(parents=True, exist_ok=True)
            df.write_parquet(path)
            return df
        return self._fetch(coll, device_id, t, t2)


def load_export(path: Path, rename: dict[str, str] | None = None) -> pl.DataFrame:
    """Carica un export parquet/csv con colonne standard (o rinominate via ``rename``).

    Args:
        path: File ``.parquet`` o ``.csv``.
        rename: Mappa opzionale nome_originale -> nome_standard.

    Returns:
        DataFrame con le colonne standard.
    """
    df = pl.read_parquet(path) if path.suffix == ".parquet" else pl.read_csv(path, try_parse_dates=True)
    if rename:
        df = df.rename(rename)
    return standardize(df)

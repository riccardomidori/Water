"""Analisi di flotta: tutti i device, tutto lo storico, un mese alla volta.

Ogni (device, mese) viene analizzato con la pipeline standard e salvato in
``<out>/<device>/<YYYY-MM>/`` (stessi file di ``save_analysis``). L'esecuzione è
riprendibile: i mesi già presenti vengono saltati. :func:`load_fleet` riunisce poi i
risultati in tabelle uniche con le colonne ``device_id`` e ``month``.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path

import polars as pl
import pymongo

from water.analysis.pipeline import analyze
from water.core.logs import get_logger
from water.reporting.writer import save_analysis
from water.sources import MongoWaterSource, household_survey

logger = get_logger(__name__)

# campioni minimi in un mese per analizzarlo (~1 giorno di dati)
MIN_SAMPLES_PER_MONTH = 60_000


def available_months(
    mongo_uri: str = "mongodb://localhost:27017/", since: dt.datetime = dt.datetime(2025, 1, 1)
) -> pl.DataFrame:
    """Campioni per device e mese presenti in MongoDB.

    Args:
        mongo_uri: URI MongoDB.
        since: Ignora le date precedenti (timestamp 1970 dei device non sincronizzati).

    Returns:
        ``device_id, month (YYYY-MM), samples``.
    """
    pipeline = [
        {"$match": {"date": {"$gte": since}}},
        {
            "$group": {
                "_id": {"d": "$device_id", "m": {"$dateToString": {"format": "%Y-%m", "date": "$date"}}},
                "n": {"$sum": 1},
            }
        },
    ]
    with pymongo.MongoClient(mongo_uri) as client:
        rows = [
            {"device_id": r["_id"]["d"], "month": r["_id"]["m"], "samples": r["n"]}
            for r in client["eltek"]["water-flow"].aggregate(pipeline, allowDiskUse=True)
        ]
    return pl.DataFrame(rows).sort("device_id", "month")


def _month_bounds(month: str) -> tuple[dt.datetime, dt.datetime]:
    y, m = (int(x) for x in month.split("-"))
    start = dt.datetime(y, m, 1)
    end = dt.datetime(y + (m == 12), m % 12 + 1, 1)
    return start, end


def run_fleet(
    out: Path = Path("output/fleet"),
    devices: list[str] | None = None,
    mongo_uri: str = "mongodb://localhost:27017/",
    cache_dir: Path | None = Path("data/cache"),
    force: bool = False,
) -> pl.DataFrame:
    """Analizza tutti i (device, mese) disponibili e salva i risultati.

    Args:
        out: Cartella radice dei risultati.
        devices: Device da includere (default: tutti).
        mongo_uri: URI MongoDB.
        cache_dir: Cache parquet giornaliera dei campioni.
        force: Rianalizza anche i mesi già presenti.

    Returns:
        Stato di ogni (device, mese): ``ok``, ``skipped``, ``empty`` o ``error``.
    """
    months = available_months(mongo_uri).filter(pl.col("samples") >= MIN_SAMPLES_PER_MONTH)
    if devices:
        months = months.filter(pl.col("device_id").is_in(devices))
    source = MongoWaterSource(mongo_uri, cache_dir=cache_dir)
    status = []
    for i, (device, month, n) in enumerate(months.iter_rows(), start=1):
        target = out / device / month
        tag = f"[{i}/{months.height}] {device} {month}"
        if not force and (target / f"{device}_report.json").exists():
            status.append({"device_id": device, "month": month, "status": "skipped"})
            continue
        start, end = _month_bounds(month)
        try:
            logger.info(f"{tag}: carico {n} campioni")
            raw = source.load(device, start, end)
            res = analyze(raw, device_id=device, survey=household_survey(device))
            save_analysis(res, target, plots=False)
            status.append({"device_id": device, "month": month, "status": "ok"})
        except ValueError as e:
            logger.warning(f"{tag}: {e}")
            status.append({"device_id": device, "month": month, "status": "empty"})
        except Exception:
            logger.exception(f"{tag}: errore nell'analisi")
            status.append({"device_id": device, "month": month, "status": "error"})
    return pl.DataFrame(status)


@dataclass
class FleetData:
    """Risultati di flotta riuniti (una riga per uso / giorno / allarme / mese)."""

    uses: pl.DataFrame
    daily: pl.DataFrame
    alerts: pl.DataFrame
    reports: pl.DataFrame
    nights: pl.DataFrame
    low_flow: pl.DataFrame
    subthreshold: pl.DataFrame


def _concat(frames: list[pl.DataFrame]) -> pl.DataFrame:
    frames = [f for f in frames if f.height]
    return pl.concat(frames, how="diagonal_relaxed") if frames else pl.DataFrame()


def _read(month_dir: Path, device: str, month: str, name: str, kind: str = "csv") -> pl.DataFrame:
    p = month_dir / f"{device}_{name}.{kind}"
    if not p.exists():
        return pl.DataFrame()
    df = pl.read_parquet(p) if kind == "parquet" else pl.read_csv(p, try_parse_dates=True)
    extra = {k: pl.lit(v) for k, v in {"device_id": device, "month": month}.items() if k not in df.columns}
    return df.with_columns(**extra)


def load_fleet(out: Path = Path("output/fleet")) -> FleetData:
    """Riunisce i risultati salvati da :func:`run_fleet`.

    Args:
        out: Cartella radice dei risultati.

    Returns:
        Tabelle unificate con ``device_id`` e ``month``.
    """
    parts: dict[str, list[pl.DataFrame]] = {k: [] for k in FleetData.__dataclass_fields__}
    for rep_path in sorted(out.glob("*/*/*_report.json")):
        month_dir = rep_path.parent
        device, month = month_dir.parent.name, month_dir.name
        tag = {"device_id": device, "month": month}

        uses = _read(month_dir, device, month, "uses", "parquet")
        parts["uses"].append(uses.drop([c for c in uses.columns if c.startswith("p_")]))
        parts["daily"].append(_read(month_dir, device, month, "daily"))
        parts["alerts"].append(_read(month_dir, device, month, "alerts"))
        parts["nights"].append(_read(month_dir, device, month, "leak_nights"))
        parts["low_flow"].append(_read(month_dir, device, month, "leak_low_flow_runs"))
        parts["subthreshold"].append(_read(month_dir, device, month, "leak_subthreshold"))
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        q = rep["data_quality"]
        parts["reports"].append(
            pl.DataFrame(
                [
                    {
                        **tag,
                        "total_volume_l": rep["total_volume_l"],
                        "mean_l_per_day": rep["mean_l_per_day"],
                        **{f"q_{k}": v for k, v in q.items()},
                        "insights": json.dumps(rep["insights"]),
                    }
                ]
            )
        )
    data = {k: _concat(v) for k, v in parts.items()}
    # un CSV mensile con la colonna tutta vuota la fa leggere come testo: riporta i tipi numerici
    numeric = {
        "alerts": ["est_loss_l_day"],
        "low_flow": ["volume_l", "duration_s", "mean_flow_lpm"],
        "subthreshold": ["hidden_volume_l", "observed_s", "hidden_l_per_day"],
        "nights": ["mnf_lpm", "zero_flow_ratio"],
    }
    for name, cols in numeric.items():
        df = data[name]
        present = [c for c in cols if c in df.columns]
        if present:
            data[name] = df.with_columns(pl.col(present).cast(pl.Float64, strict=False))
    return FleetData(**data)

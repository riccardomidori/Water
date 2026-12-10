"""Esporta i dataset del report di flotta (JSON ``{rows, meta}``) dai risultati di ``run_fleet``.

Ogni file contiene le righe e, in ``meta``, il codice che le ha prodotte e gli input, così
ogni numero del report è verificabile e rigenerabile:

    uv run run.py report --fleet output/fleet --out output/report
"""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path

import polars as pl

from water.analysis.coaching import (
    LEAK_ITEMS,
    CoachingConfig,
    recommendations,
    shower_sessions,
    waste_by_device,
    water_score,
)
from water.analysis.fleet import FleetData, load_fleet
from water.core.logs import get_logger
from water.sources.registry import DEVICES, household_survey

logger = get_logger(__name__)

UTENZE = {"EWCA30196": "DG", "EWCA30197": "L", "EWCS30143": "B"}
MIN_DAY_COVERAGE = 80.0  # % di un giorno coperto dai dati per contarlo nei profili mensili


def _clean(v: object) -> object:
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    if isinstance(v, float):
        return round(v, 4)
    if isinstance(v, (dt.date, dt.datetime)):
        return v.isoformat()
    return v


def _write(out: Path, name: str, df: pl.DataFrame, inputs: str, code_files: list[Path]) -> Path:
    rows = [{k: _clean(v) for k, v in r.items()} for r in df.to_dicts()]
    meta = [
        {"label": f.name, "value": f.read_text(encoding="utf-8"), "type": "code", "lang": "python"} for f in code_files
    ]
    meta.append({"label": "Input", "value": inputs})
    meta.append({"label": "Generato", "value": dt.datetime.now(dt.UTC).isoformat(timespec="seconds")})
    path = out / f"{name}.json"
    path.write_text(json.dumps({"rows": rows, "meta": meta}, ensure_ascii=False), encoding="utf-8")
    logger.info(f"{name}: {len(rows)} righe")
    return path


def _days(fleet: FleetData) -> pl.DataFrame:
    """Giorni equivalenti osservati per device (somma della copertura giornaliera)."""
    return fleet.daily.group_by("device_id").agg(
        days=(pl.col("coverage_pct").clip(0, 100).sum() / 100),
        first_day=pl.col("day").min(),
        last_day=pl.col("day").max(),
        volume_l=pl.col("volume_l").sum(),
    )


def export_datasets(fleet_dir: Path, out: Path, diaries: bool = True) -> list[Path]:
    """Costruisce tutti i dataset del report.

    Args:
        fleet_dir: Cartella di ``run_fleet``.
        out: Cartella dei JSON.
        diaries: Se calcolare la validazione sui diari (rilegge i campioni dalla cache).

    Returns:
        I file scritti.
    """
    out.mkdir(parents=True, exist_ok=True)
    cfg = CoachingConfig()
    fleet = load_fleet(fleet_dir)
    code = [Path(__file__), Path(__file__).parent.parent / "analysis" / "coaching.py"]
    src = f"Risultati di run_fleet in {fleet_dir} (MongoDB eltek.water-flow, analisi mese per mese)"
    files: list[Path] = []
    days = _days(fleet)

    # ------------------------------------------------------------------ uso per uso
    enduse = (
        fleet.uses.group_by("device_id", "end_use")
        .agg(
            uses=pl.len(),
            litres=pl.col("volume_l").sum(),
            median_volume_l=pl.col("volume_l").median(),
            median_duration_s=pl.col("duration_s").median(),
            median_flow_lpm=pl.col("plateau_flow_lpm").median(),
        )
        .join(days.select("device_id", "days"), on="device_id")
        .with_columns(l_day=pl.col("litres") / pl.col("days"), uses_day=pl.col("uses") / pl.col("days"))
        .with_columns(share_pct=100 * pl.col("litres") / pl.col("litres").sum().over("device_id"))
        .drop("days")
        .sort("device_id", "l_day", descending=[False, True])
    )
    files.append(_write(out, "enduse", enduse, src, code))

    # ------------------------------------------------------------------ spreco
    waste = waste_by_device(fleet.uses, fleet.low_flow, fleet.subthreshold, days.select("device_id", "days"), cfg)
    files.append(_write(out, "waste", waste, src, code))

    # ------------------------------------------------------------------ abitazioni
    sh = (
        shower_sessions(fleet.uses)
        .group_by("device_id")
        .agg(
            showers=pl.len(),
            shower_min=pl.col("duration_s").median() / 60,
            shower_lpm=pl.col("flow_lpm").median(),
            shower_l=pl.col("volume_l").median(),
            shower_over5_pct=100 * (pl.col("duration_s") > cfg.shower_target_min * 60).mean(),
        )
    )
    wc = (
        fleet.uses.filter(pl.col("end_use") == "wc")
        .group_by("device_id")
        .agg(
            toilet_l=pl.col("volume_l").median(),
            toilet_over6_pct=100 * (pl.col("volume_l") > cfg.toilet_target_l).mean(),
        )
    )
    q = fleet.reports.group_by("device_id").agg(
        samples=pl.col("q_samples").sum(),
        repaired=pl.col("q_counter_samples_repaired").sum(),
        pressure_errors=pl.col("q_pressure_error_codes").sum(),
        months=pl.len(),
    )
    press = []
    for r in fleet.reports.iter_rows(named=True):
        p = json.loads(r["insights"]).get("impianto", {}).get("pressione") or {}
        if p:
            press.append({"device_id": r["device_id"], "p": p["statica_mediana_mbar"]})
    press_df = pl.DataFrame(press).group_by("device_id").agg(pressure_mbar=pl.col("p").median())
    wsum = waste.group_by("device_id").agg(
        leak_l_day=pl.col("l_day").filter(pl.col("is_leak")).sum(),
        avoidable_l_day=pl.col("l_day").filter(~pl.col("is_leak")).sum(),
        saving_eur_year=pl.col("eur_year").sum(),
        saving_m3_year=pl.col("m3_year").sum(),
        saving_kwh_year=pl.col("kwh_year").sum(),
        saving_co2_kg_year=pl.col("co2_kg_year").sum(),
    )
    alerts = fleet.alerts
    n_alerts = (
        alerts.group_by("device_id").agg(
            alerts=pl.len(),
            critical=(pl.col("severity") == "critical").sum(),
            warning=(pl.col("severity") == "warning").sum(),
        )
        if alerts.height
        else pl.DataFrame(
            schema={"device_id": pl.Utf8, "alerts": pl.UInt32, "critical": pl.UInt32, "warning": pl.UInt32}
        )
    )
    dev = (
        days.join(q, on="device_id", how="left")
        .join(press_df, on="device_id", how="left")
        .join(sh, on="device_id", how="left")
        .join(wc, on="device_id", how="left")
        .join(wsum, on="device_id", how="left")
        .join(n_alerts, on="device_id", how="left")
        .with_columns(
            pl.col(
                "leak_l_day",
                "avoidable_l_day",
                "saving_eur_year",
                "saving_m3_year",
                "saving_kwh_year",
                "saving_co2_kg_year",
            ).fill_null(0.0),
            pl.col("alerts", "critical", "warning").fill_null(0),
            l_day=pl.col("volume_l") / pl.col("days"),
            m3_year=pl.col("volume_l") / pl.col("days") * 365 / 1000,
            repaired_pct=100 * pl.col("repaired") / pl.col("samples"),
        )
    )
    occ, utenza, score, recs = [], [], [], []
    for r in dev.iter_rows(named=True):
        d = r["device_id"]
        s = household_survey(d)
        o = s.occupants if s else None
        occ.append(o)
        utenza.append(UTENZE.get(d, "—"))
        lpcd = r["l_day"] / o if o else None
        score.append(water_score(r["l_day"], r["leak_l_day"], r["avoidable_l_day"], lpcd, cfg))
        recs.extend(
            recommendations(
                d,
                waste,
                {
                    "pressure_mbar": r["pressure_mbar"],
                    "shower_min": r["shower_min"],
                    "shower_lpm": r["shower_lpm"],
                    "shower_over5_pct": r["shower_over5_pct"],
                    "toilet_l": r["toilet_l"],
                    "toilet_over6_pct": r["toilet_over6_pct"],
                },
                cfg,
            )
        )
    dev = (
        dev.with_columns(
            occupants=pl.Series(occ, dtype=pl.Int64),
            utenza=pl.Series(utenza),
            score=pl.Series(score),
        )
        .with_columns(
            l_person_day=pl.col("l_day") / pl.col("occupants"),
            leak_pct=100 * pl.col("leak_l_day") / pl.col("l_day"),
            avoidable_pct=100 * (pl.col("leak_l_day") + pl.col("avoidable_l_day")) / pl.col("l_day"),
        )
        .sort("device_id")
    )
    files.append(_write(out, "households", dev, src + "; questionari in data/ (registro water.sources.registry)", code))
    files.append(_write(out, "recommendations", pl.DataFrame([r.model_dump() for r in recs]), src, code))

    # ------------------------------------------------------------------ andamento mensile e profilo orario
    monthly = (
        fleet.daily.filter(pl.col("coverage_pct") >= MIN_DAY_COVERAGE)
        .with_columns(month=pl.col("day").dt.strftime("%Y-%m"))
        .group_by("device_id", "month")
        .agg(l_day=pl.col("volume_l").mean(), days=pl.len())
        .filter(pl.col("days") >= 5)
        .sort("device_id", "month")
    )
    files.append(_write(out, "monthly", monthly, src + f"; giorni con copertura >= {MIN_DAY_COVERAGE}%", code))
    n_dev = fleet.uses["device_id"].n_unique()
    hourly = (
        fleet.uses.join(days.select("device_id", "days"), on="device_id")
        .with_columns(hour=pl.col("start").dt.hour())
        .group_by("hour", "end_use")
        .agg(l_day=(pl.col("volume_l") / pl.col("days")).sum() / n_dev)
        .sort("hour", "end_use")
    )
    files.append(_write(out, "hourly", hourly, src + "; litri/giorno per abitazione media, per ora di inizio", code))

    # ------------------------------------------------------------------ perdite
    if alerts.height:
        al = alerts.select("device_id", "type", "severity", "start", "end", "est_loss_l_day", "evidence").sort(
            "severity", "start"
        )
        files.append(_write(out, "alerts", al, src, code))
    nights = (
        fleet.nights.select("device_id", "night", "mnf_lpm", "zero_flow_ratio").sort("device_id", "night")
        if fleet.nights.height
        else pl.DataFrame()
    )
    files.append(_write(out, "nights", nights, src + "; Minimum Night Flow ore 1-5", code))

    # ------------------------------------------------------------------ qualità del dato
    quality = fleet.reports.select(
        "device_id",
        "month",
        "q_samples",
        "q_coverage_pct",
        "q_longest_gap_min",
        "q_pressure_error_codes",
        "q_counter_samples_repaired",
        "q_counter_vs_flow_ratio",
        "total_volume_l",
    ).sort("device_id", "month")
    files.append(_write(out, "quality", quality, src, code))

    # ------------------------------------------------------------------ validazione diari e simulazione
    if diaries:
        files.append(_write(out, "validation", _validation(fleet), src + "; diari in data/", code))
    sim = Path("output/simulation/label_experiment_summary.csv")
    if sim.exists():
        files.append(
            _write(
                out,
                "simulation",
                pl.read_csv(sim),
                f"{sim} (uv run run.py simulate --houses 6 --days 14)",
                [Path(__file__).parent.parent / "analysis" / "simulation.py"],
            )
        )
    return files


def _validation(fleet: FleetData) -> pl.DataFrame:
    """Presenza (uso della classe annotata entro la tolleranza) per diario e classe."""
    from water.analysis.evaluation import match_labels, scores
    from water.sources import MongoWaterSource, diary_path, load_diary

    rows = []
    for device, tol in (("EWCA30196", 300.0), ("EWCA30197", 600.0)):
        path = diary_path(device)
        if path is None:
            continue
        diary = load_diary(path, device)
        lo, hi = diary["start"].min() - dt.timedelta(hours=1), diary["start"].max() + dt.timedelta(hours=2)
        uses = fleet.uses.filter((pl.col("device_id") == device) & pl.col("start").is_between(lo, hi))
        samples = MongoWaterSource(cache_dir=Path("data/cache")).load(device, lo.replace(hour=0, minute=0), hi)
        rep = scores(match_labels(uses, diary, tol_s=tol, samples=samples))
        if rep is None:
            continue
        for cls, s in rep.per_class.items():
            rows.append(
                {
                    "device_id": device,
                    "utenza": UTENZE[device],
                    "classe": cls,
                    "annotazioni": s.n,
                    "presenza_pct": 100 * (s.presence_recall or 0),
                    "tolleranza_min": tol / 60,
                }
            )
    return pl.DataFrame(rows)


__all__ = ["DEVICES", "LEAK_ITEMS", "export_datasets"]

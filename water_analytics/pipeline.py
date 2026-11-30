"""Orchestrazione: dati grezzi -> pulizia -> eventi -> usi classificati -> perdite -> insight."""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl

from .classify import PhysicalEndUseClassifier, SupervisedEndUseModel
from .config import AnalyticsConfig
from .events import build_uses, segment_events
from .insights import (breakdown, daily_profile, hourly_profile, per_capita, pressure_and_temperature,
                       savings, vacancy_periods)
from .leaks import detect_leaks
from .preprocess import add_pressure_baseline, sanitize


@dataclass
class AnalysisResult:
    device_id: str | None
    quality: dict
    samples: pl.DataFrame
    events: pl.DataFrame
    uses: pl.DataFrame
    breakdown: pl.DataFrame
    daily: pl.DataFrame
    hourly: pl.DataFrame
    alerts: pl.DataFrame
    leak_tables: dict[str, pl.DataFrame]
    insights: dict
    household_profile: pl.DataFrame
    extra: dict = field(default_factory=dict)

    def summary(self) -> dict:
        days = max(self.quality.get("span_h", 24) / 24.0, 1e-6)
        total = float(self.daily["volume_l"].sum()) if self.daily.height else 0.0
        return {
            "device_id": self.device_id,
            "period": [str(self.samples["date"].min()), str(self.samples["date"].max())],
            "data_quality": self.quality,
            "total_volume_l": round(total, 1),
            "mean_l_per_day": round(total / days, 1),
            "end_use_breakdown": [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}
                                  for r in self.breakdown.to_dicts()],
            "alerts": self.alerts.to_dicts(),
            "insights": self.insights,
        }

    def save(self, out_dir: str | Path, plots: bool = True) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        tag = self.device_id or "device"
        self.uses.drop([c for c in self.uses.columns if c.startswith("p_")]).write_csv(out / f"{tag}_uses.csv")
        self.uses.write_parquet(out / f"{tag}_uses.parquet")
        self.daily.write_csv(out / f"{tag}_daily.csv")
        self.breakdown.write_csv(out / f"{tag}_breakdown.csv")
        self.alerts.write_csv(out / f"{tag}_alerts.csv")
        for name, t in self.leak_tables.items():
            if t is not None and t.height:
                t.write_csv(out / f"{tag}_leak_{name}.csv")
        with open(out / f"{tag}_report.json", "w", encoding="utf-8") as f:
            json.dump(self.summary(), f, ensure_ascii=False, indent=2, default=str)
        if plots:
            from .report import make_plots
            make_plots(self, out)
        return out


def analyze(raw: pl.DataFrame, cfg: AnalyticsConfig | None = None, device_id: str | None = None,
            fixtures: dict[str, bool] | None = None,
            supervised_model: SupervisedEndUseModel | None = None) -> AnalysisResult:
    cfg = cfg or AnalyticsConfig()
    df, quality = sanitize(raw, cfg.sanitize)
    df = add_pressure_baseline(df, cfg.events.flow_on_lpm)
    df = segment_events(df, cfg.events)
    events, uses = build_uses(df, cfg.events)

    clf = PhysicalEndUseClassifier(cfg.classifier, fixtures=fixtures)
    uses = clf.predict(uses) if uses.height else uses
    if supervised_model is not None and uses.height:
        uses = supervised_model.predict(uses)

    alerts, leak_tables = detect_leaks(df, uses, cfg.leaks)
    # i rabbocchi della cassetta che perde non sono consumi: riclassificali come perdita
    ph = leak_tables.get("toilet_phantom")
    if ph is not None and ph.height and uses.height:
        leak_ids = ph["use_ids"].explode().drop_nulls().implode()
        uses = uses.with_columns(end_use=pl.when(pl.col("use_id").is_in(leak_ids))
                                 .then(pl.lit("perdita_wc")).otherwise(pl.col("end_use")))
    daily = daily_profile(df, uses)
    bd = breakdown(uses)
    days = max(quality["span_h"] / 24.0, 1e-6)
    insights = {
        "risparmio": savings(uses, cfg.insights),
        "impianto": pressure_and_temperature(df, events, cfg.insights),
        "pro_capite": per_capita(float(daily["volume_l"].sum()) / days, cfg.insights),
        "giorni_anomali": daily.filter(pl.col("anomalous_day")).select("day", "volume_l", "robust_z").to_dicts(),
        "periodi_casa_vuota": vacancy_periods(df).to_dicts(),
    }
    if quality.get("counter_samples_repaired"):
        insights["firmware"] = (f"Corretti {quality['counter_samples_repaired']} valori del contatore volumetrico "
                                "con millilitri senza zero-padding (es. 1.099 trasmesso come 1.99): "
                                "segnalare al fornitore del sensore.")
    return AnalysisResult(device_id, quality, df, events, uses, bd, daily, hourly_profile(uses), alerts,
                          leak_tables, insights, clf.learned_profile())


def analyze_device(device_id: str, start: dt.datetime, end: dt.datetime, mongo_uri: str = "mongodb://localhost:27017/",
                   cfg: AnalyticsConfig | None = None, cache_dir: str | None = None, **kw) -> AnalysisResult:
    from .io import MongoWaterSource
    raw = MongoWaterSource(mongo_uri, cache_dir=cache_dir).load(device_id, start, end)
    return analyze(raw, cfg, device_id=device_id, **kw)

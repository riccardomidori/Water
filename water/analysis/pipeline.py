"""Orchestrazione: dati grezzi -> pulizia -> eventi -> usi classificati -> perdite -> insight."""

from __future__ import annotations

import copy
import datetime as dt
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from water.analysis.classify import PhysicalEndUseClassifier, SupervisedEndUseModel
from water.analysis.events import build_uses, segment_events
from water.analysis.insights import (
    breakdown,
    daily_profile,
    hourly_profile,
    per_capita,
    plant_report,
    savings,
    vacancy_periods,
)
from water.analysis.leaks import detect_leaks
from water.analysis.preprocess import add_pressure_baseline, sanitize
from water.core.config import AnalyticsConfig
from water.core.logs import get_logger
from water.core.models import (
    Alert,
    AnalysisReport,
    AnomalousDay,
    DataQuality,
    EndUseShare,
    HouseholdSurvey,
    Insights,
    VacancyPeriod,
)

logger = get_logger(__name__)


@dataclass
class AnalysisResult:
    """Risultato completo di un'analisi: tabelle (polars) + documento di sintesi."""

    device_id: str | None
    quality: DataQuality
    samples: pl.DataFrame
    events: pl.DataFrame
    uses: pl.DataFrame
    breakdown: pl.DataFrame
    daily: pl.DataFrame
    hourly: pl.DataFrame
    alerts: pl.DataFrame
    leak_tables: dict[str, pl.DataFrame]
    insights: Insights
    household_profile: pl.DataFrame

    def report(self) -> AnalysisReport:
        """Sintesi serializzabile dell'analisi.

        Returns:
            Documento con qualità del dato, ripartizione, allarmi e insight.
        """
        days = max(self.quality.span_h / 24.0, 1e-6)
        total = float(self.daily["volume_l"].sum()) if self.daily.height else 0.0
        shares = [
            EndUseShare(**{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
            for r in self.breakdown.to_dicts()
        ]
        return AnalysisReport(
            device_id=self.device_id,
            period_start=str(self.samples["date"].min()),
            period_end=str(self.samples["date"].max()),
            data_quality=self.quality,
            total_volume_l=round(total, 1),
            mean_l_per_day=round(total / days, 1),
            end_use_breakdown=shares,
            alerts=[Alert(**a) for a in self.alerts.to_dicts()],
            insights=self.insights,
        )


def analyze(
    raw: pl.DataFrame,
    cfg: AnalyticsConfig | None = None,
    device_id: str | None = None,
    survey: HouseholdSurvey | None = None,
    supervised_model: SupervisedEndUseModel | None = None,
) -> AnalysisResult:
    """Esegue l'intera pipeline su campioni grezzi.

    Args:
        raw: Campioni con colonne standard (MongoDB o export).
        cfg: Configurazione; default se ``None``.
        device_id: Identificativo del sensore (solo per il report).
        survey: Questionario dell'abitazione: esclude le classi impossibili (es. niente
            vasca) e fornisce il numero di occupanti se non già in ``cfg``.
        supervised_model: Modello addestrato su etichette; se presente aggiunge
            ``end_use_supervised``.

    Returns:
        Risultato dell'analisi.
    """
    cfg = copy.deepcopy(cfg) if cfg else AnalyticsConfig()
    fixtures = survey.fixtures() if survey else None
    if survey and not cfg.insights.occupants:
        cfg.insights.occupants = survey.occupants

    df, quality = sanitize(raw, cfg.sanitize)
    df = add_pressure_baseline(df, cfg.events.flow_on_lpm)
    df = segment_events(df, cfg.events)
    events, uses = build_uses(df, cfg.events)
    logger.debug(f"{device_id}: {events.height} eventi, {uses.height} usi")

    clf = PhysicalEndUseClassifier(cfg.classifier, fixtures=fixtures)
    uses = clf.predict(uses) if uses.height else uses
    if supervised_model is not None and uses.height:
        uses = supervised_model.predict(uses)

    alerts, leak_tables = detect_leaks(df, uses, cfg.leaks)
    # i rabbocchi della cassetta che perde non sono consumi: riclassificali come perdita
    ph = leak_tables.get("toilet_phantom")
    if ph is not None and ph.height and uses.height:
        leak_ids = ph["use_ids"].explode().drop_nulls().implode()
        uses = uses.with_columns(
            end_use=pl.when(pl.col("use_id").is_in(leak_ids)).then(pl.lit("perdita_wc")).otherwise(pl.col("end_use"))
        )
    daily = daily_profile(df, uses)
    days = max(quality.span_h / 24.0, 1e-6)
    insights = Insights(
        risparmio=savings(uses, cfg.insights),
        impianto=plant_report(df, events, cfg.insights),
        pro_capite=per_capita(float(daily["volume_l"].sum()) / days, cfg.insights),
        giorni_anomali=[
            AnomalousDay(**r)
            for r in daily.filter(pl.col("anomalous_day")).select("day", "volume_l", "robust_z").to_dicts()
        ],
        periodi_casa_vuota=[VacancyPeriod(**r) for r in vacancy_periods(df).to_dicts()],
        firmware=(
            f"Corretti {quality.counter_samples_repaired} valori del contatore volumetrico con millilitri "
            "senza zero-padding (es. 1.099 trasmesso come 1.99): segnalare al fornitore del sensore."
            if quality.counter_samples_repaired
            else None
        ),
    )
    return AnalysisResult(
        device_id=device_id,
        quality=quality,
        samples=df,
        events=events,
        uses=uses,
        breakdown=breakdown(uses),
        daily=daily,
        hourly=hourly_profile(uses),
        alerts=alerts,
        leak_tables=leak_tables,
        insights=insights,
        household_profile=clf.learned_profile(),
    )


def analyze_device(
    device_id: str,
    start: dt.datetime,
    end: dt.datetime,
    mongo_uri: str = "mongodb://localhost:27017/",
    cfg: AnalyticsConfig | None = None,
    cache_dir: Path | None = None,
    supervised_model: SupervisedEndUseModel | None = None,
) -> AnalysisResult:
    """Carica i dati da MongoDB e analizza un device, usando il questionario se noto.

    Args:
        device_id: Identificativo del sensore.
        start: Inizio del periodo (ora locale).
        end: Fine del periodo (esclusa).
        mongo_uri: URI MongoDB.
        cfg: Configurazione della pipeline.
        cache_dir: Cartella della cache parquet giornaliera.
        supervised_model: Modello supervisionato opzionale.

    Returns:
        Risultato dell'analisi.
    """
    from water.sources import MongoWaterSource, household_survey

    raw = MongoWaterSource(mongo_uri, cache_dir=cache_dir).load(device_id, start, end)
    return analyze(raw, cfg, device_id=device_id, survey=household_survey(device_id), supervised_model=supervised_model)

"""Salvataggio dei risultati su file (CSV, parquet, JSON, PNG)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from water.core.logs import get_logger
from water.core.models import ValidationReport

if TYPE_CHECKING:
    import polars as pl

    from water.analysis.pipeline import AnalysisResult

logger = get_logger(__name__)


def save_analysis(res: AnalysisResult, out_dir: Path, plots: bool = True) -> Path:
    """Scrive tutte le tabelle, il report JSON e (opzionalmente) i grafici PNG.

    Per mostrare i grafici a schermo usare ``water.reporting.plots.render_plots``.

    Args:
        res: Risultato dell'analisi.
        out_dir: Cartella di destinazione (creata se manca).
        plots: Se salvare anche i PNG.

    Returns:
        La cartella di output.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = res.device_id or "device"
    if res.uses.height:
        res.uses.drop([c for c in res.uses.columns if c.startswith("p_")]).write_csv(out_dir / f"{tag}_uses.csv")
        res.uses.write_parquet(out_dir / f"{tag}_uses.parquet")
    res.daily.write_csv(out_dir / f"{tag}_daily.csv")
    res.breakdown.write_csv(out_dir / f"{tag}_breakdown.csv")
    res.alerts.write_csv(out_dir / f"{tag}_alerts.csv")
    for name, t in res.leak_tables.items():
        if t is not None and t.height:
            t.drop([c for c in t.columns if c == "use_ids"]).write_csv(out_dir / f"{tag}_leak_{name}.csv")
    (out_dir / f"{tag}_report.json").write_text(res.report().model_dump_json(indent=2), encoding="utf-8")
    if plots:
        from water.reporting.plots import render_plots

        render_plots(res, out_dir)

    logger.info(f"Risultati salvati in {out_dir}")
    return out_dir


def save_validation(matched: pl.DataFrame, rep: ValidationReport | None, out_dir: Path, tag: str) -> None:
    """Scrive l'abbinamento diario-usi e il report di validazione.

    Args:
        matched: Output di ``match_labels``.
        rep: Report di validazione.
        out_dir: Cartella di destinazione.
        tag: Prefisso dei file (device).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    if matched.height:
        matched.write_csv(out_dir / f"{tag}_diary_match.csv")
    if rep is not None:
        (out_dir / f"{tag}_validation.json").write_text(rep.model_dump_json(indent=2), encoding="utf-8")

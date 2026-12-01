"""Visualizzazione dei risultati in console tramite il modulo ``logging``."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import polars as pl
import polars.selectors as cs

from water.core.logs import get_logger
from water.core.models import ValidationReport

if TYPE_CHECKING:
    from water.analysis.pipeline import AnalysisResult

logger = get_logger(__name__)


def _table(df: pl.DataFrame) -> str:
    with pl.Config(tbl_rows=40, tbl_cols=14, tbl_width_chars=200, fmt_str_lengths=110, tbl_hide_dataframe_shape=True):
        return str(df.with_columns(cs.float().round(2)))


def log_analysis(res: AnalysisResult, log: logging.Logger = logger) -> None:
    """Mostra la sintesi di un'analisi: qualità, ripartizione per uso, allarmi, insight.

    Args:
        res: Risultato dell'analisi.
        log: Logger su cui scrivere.
    """
    rep = res.report()
    q = rep.data_quality
    log.info(f"\n=== {rep.device_id}  {rep.period_start} -> {rep.period_end}")
    log.info(
        f"Dati: {q.samples} campioni, copertura {q.coverage_pct}%, campionamento {q.median_sampling_s}s, "
        f"buco max {q.longest_gap_min} min, codici errore pressione {q.pressure_error_codes}, "
        f"contatore corretto su {q.counter_samples_repaired} campioni"
    )
    log.info(f"Volume totale {rep.total_volume_l} l  ({rep.mean_l_per_day} l/giorno)\n")
    if res.breakdown.height:
        log.info(
            _table(
                res.breakdown.select(
                    "end_use",
                    "uses",
                    "volume_l",
                    "share_pct",
                    "l_per_day",
                    "mean_volume_l",
                    "median_duration_s",
                    "median_flow_lpm",
                    "mean_confidence",
                )
            )
        )
    log.info("\nAllarmi:")
    if res.alerts.height:
        log.info(_table(res.alerts.select("severity", "type", "start", "end", "est_loss_l_day", "evidence")))
    else:
        log.info("  nessuno")
    ins = rep.insights
    log.info("\nInsight:")
    if ins.pro_capite:
        pc = ins.pro_capite
        log.info(f"  pro capite: {pc.litri_persona_giorno} l/persona/giorno ({pc.rapporto_vs_benchmark}x media Italia)")
    if ins.risparmio.doccia:
        d = ins.risparmio.doccia
        log.info(
            f"  doccia: {d.docce_per_giorno}/giorno, {d.durata_mediana_min} min a {d.portata_mediana_lpm} l/min, "
            f"{d.energia_acs_kwh_giorno} kWh/giorno di acqua calda, risparmio potenziale {d.risparmio_annuo_eur} €/anno"
        )
    if ins.risparmio.wc:
        w = ins.risparmio.wc
        log.info(
            f"  wc: {w.scarichi_per_giorno} scarichi/giorno, {w.volume_mediano_l} l/scarico, "
            f"doppio tasto: {'sì' if w.doppio_tasto_rilevato else 'no'}"
        )
    if ins.impianto.pressione:
        p = ins.impianto.pressione
        log.info(
            f"  pressione statica {p.statica_mediana_mbar:.0f} mbar (escursione {p.escursione_giornaliera_mbar:.0f})"
            + (f" - {p.note}" if p.note else "")
        )
    if ins.impianto.colpi_ariete:
        log.info(f"  colpi d'ariete: {ins.impianto.colpi_ariete.eventi}")
    if ins.giorni_anomali:
        log.info(f"  giorni anomali: {', '.join(str(g.day) for g in ins.giorni_anomali)}")
    if ins.periodi_casa_vuota:
        log.info(f"  periodi casa vuota (>20 h): {len(ins.periodi_casa_vuota)}")
    if ins.firmware:
        log.info(f"  firmware: {ins.firmware}")


def log_validation(rep: ValidationReport | None, log: logging.Logger = logger) -> None:
    """Mostra il confronto con il diario.

    Args:
        rep: Report di validazione (``None`` se nessuna etichetta).
        log: Logger su cui scrivere.
    """
    if rep is None:
        log.info("Validazione: nessuna etichetta nel periodo")
        return
    log.info(
        f"\nValidazione vs diario: {rep.labels} etichette, abbinate {rep.matched_pct}%, "
        f"accuratezza {rep.accuracy_on_matched}, presenza {rep.presence_recall}"
    )
    rows = [{"classe": c, **s.model_dump()} for c, s in rep.per_class.items()]
    log.info(_table(pl.DataFrame(rows)))
    log.info(_table(pl.DataFrame([c.model_dump() for c in rep.confusion])))


def log_table(title: str, df: pl.DataFrame, log: logging.Logger = logger) -> None:
    """Mostra una tabella con titolo.

    Args:
        title: Intestazione.
        df: Tabella da mostrare.
        log: Logger su cui scrivere.
    """
    log.info(f"\n{title}\n{_table(df)}")

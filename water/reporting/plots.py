"""Grafici di riepilogo (PNG) per il report."""

from __future__ import annotations

from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from water.core.logs import get_logger

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from water.analysis.pipeline import AnalysisResult

logger = get_logger(__name__)

COLORS = {
    "doccia": "#2a78b8",
    "vasca": "#1b4f7a",
    "wc": "#8c5a2b",
    "bidet": "#c4925a",
    "rubinetto": "#4daf7c",
    "rubinetto_prolungato": "#2e7d55",
    "irrigazione": "#7cb342",
    "lavatrice": "#8e44ad",
    "lavastoviglie": "#c06cd8",
    "flusso_basso_continuo": "#d62728",
    "perdita_wc": "#ff7f0e",
    "altro": "#9e9e9e",
}


def _pyplot(show: bool) -> ModuleType:
    """Importa pyplot con un backend adatto: interattivo solo se bisogna mostrare."""
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if show and matplotlib.get_backend().lower() in ("agg", "pdf", "svg", "ps", "cairo"):
        logger.warning(
            f"Backend matplotlib '{matplotlib.get_backend()}' non interattivo: i grafici non verranno mostrati"
        )
    return plt


def _finish(figs: dict[str, Figure], out_dir: Path | None, show: bool) -> list[Path]:
    """Salva (se ``out_dir``) e/o mostra le figure, poi le chiude."""
    import matplotlib.pyplot as plt

    files: list[Path] = []
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, fig in figs.items():
            files.append(out_dir / name)
            fig.savefig(files[-1], dpi=110)
    if show and figs:
        logger.info(f"Mostro {len(figs)} grafici (chiudere le finestre per continuare)")
        plt.show()
    for fig in figs.values():
        plt.close(fig)
    return files


def build_figures(res: AnalysisResult, show: bool = False) -> dict[str, Figure]:
    """Crea le figure di un'analisi senza salvarle né mostrarle.

    Args:
        res: Risultato dell'analisi.
        show: Se le figure verranno mostrate (sceglie un backend interattivo).

    Returns:
        Mappa nome_file -> figura: consumo giornaliero per uso, timeline del giorno più
        attivo, firma degli usi (volume vs durata), Minimum Night Flow.
    """
    plt = _pyplot(show)
    tag = res.device_id or "device"
    uses = res.uses
    figs: dict[str, Figure] = {}
    if uses.height:
        # 1. consumo giornaliero per uso
        d = uses.group_by(day=pl.col("start").dt.date(), end_use=pl.col("end_use")).agg(l=pl.col("volume_l").sum())
        piv = d.pivot(on="end_use", index="day", values="l").sort("day").fill_null(0)
        fig, ax = plt.subplots(figsize=(12, 5))
        bottom = np.zeros(piv.height)
        for c in [c for c in COLORS if c in piv.columns]:
            ax.bar(piv["day"].to_list(), piv[c].to_numpy(), bottom=bottom, label=c, color=COLORS[c])
            bottom += piv[c].to_numpy()
        ax.set_ylabel("litri/giorno")
        ax.set_title(f"{tag} - consumo giornaliero per uso")
        ax.legend(ncol=4, fontsize=8)
        fig.autofmt_xdate()
        fig.tight_layout()
        figs[f"{tag}_daily_by_use.png"] = fig

        # 2. timeline del giorno con più usi
        busiest = uses.group_by(day=pl.col("start").dt.date()).len().sort("len", descending=True)["day"][0]
        s = res.samples.filter(pl.col("date").dt.date() == busiest)
        u = uses.filter(pl.col("start").dt.date() == busiest)
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(14, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
        a1.plot(s["date"].to_list(), s["flow"].to_numpy(), lw=0.6, color="k")
        for r in u.iter_rows(named=True):
            a1.axvspan(r["start"], r["end"], color=COLORS.get(r["end_use"], "#999"), alpha=0.35, lw=0)
        a1.set_ylabel("l/min")
        a1.set_title(f"{tag} - {busiest}: flusso e usi riconosciuti")
        handles = [
            plt.Rectangle((0, 0), 1, 1, color=COLORS[c], alpha=0.5) for c in COLORS if c in u["end_use"].to_list()
        ]
        a1.legend(handles, [c for c in COLORS if c in u["end_use"].to_list()], ncol=5, fontsize=8)
        a2.plot(s["date"].to_list(), s["pressure"].to_numpy(), lw=0.6, color="#555")
        a2.set_ylabel("mbar")
        fig.tight_layout()
        figs[f"{tag}_timeline_{busiest}.png"] = fig

        # 3. firma degli usi: volume vs durata
        fig, ax = plt.subplots(figsize=(8, 6))
        for c, color in COLORS.items():
            x = uses.filter(pl.col("end_use") == c)
            if x.height:
                ax.scatter(x["duration_s"].to_numpy(), x["volume_l"].to_numpy(), s=10, alpha=0.6, label=c, color=color)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("durata (s)")
        ax.set_ylabel("volume (l)")
        ax.legend(fontsize=8)
        ax.set_title(f"{tag} - firma degli usi")
        fig.tight_layout()
        figs[f"{tag}_signatures.png"] = fig

    nights = res.leak_tables.get("nights")
    if nights is not None and nights.height:
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(nights["night"].to_list(), nights["mnf_lpm"].to_numpy(), marker="o", label="MNF")
        ax.plot(nights["night"].to_list(), nights["mnf_baseline_lpm"].to_numpy(), ls="--", label="baseline")
        ax.set_ylabel("l/min")
        ax.set_title(f"{tag} - Minimum Night Flow")
        ax.legend()
        fig.autofmt_xdate()
        fig.tight_layout()
        figs[f"{tag}_mnf.png"] = fig
    return figs


def render_plots(res: AnalysisResult, out_dir: Path | None = None, show: bool = False) -> list[Path]:
    """Genera i grafici di un'analisi e li salva e/o li mostra.

    Args:
        res: Risultato dell'analisi.
        out_dir: Cartella in cui salvare i PNG; ``None`` per non salvarli.
        show: Se aprire le finestre dei grafici (blocca finché non vengono chiuse).

    Returns:
        I file salvati (vuota se ``out_dir`` è ``None``).
    """
    return _finish(build_figures(res, show), out_dir, show)


def plot_learning_curve(summary: pl.DataFrame, path: Path | None = None, show: bool = False) -> Path | None:
    """Grafico macro-F1 vs giorni etichettati per stile di diario e metodo.

    Args:
        summary: Output di ``water.analysis.simulation.summarize_experiment``.
        path: File PNG di destinazione; ``None`` per non salvarlo.
        show: Se mostrare il grafico.

    Returns:
        Il file creato, ``None`` se non salvato.
    """
    plt = _pyplot(show)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    metrics = [("macro_f1", "macro-F1 (tutte le classi)"), ("f1_doccia", "F1 doccia")]
    for ax, (col, title) in zip(axes, metrics):
        if col not in summary.columns:
            continue
        phys = summary.filter(pl.col("metodo") == "fisico")[col].mean()
        multi = summary.filter(pl.col("metodo") == "multi_casa")[col].mean()
        for style, color in (("carta", "#c0392b"), ("app", "#2a78b8")):
            s = summary.filter((pl.col("stile") == style) & (pl.col("metodo") == "supervisionato")).sort(
                "giorni_etichettati"
            )
            ax.plot(
                s["giorni_etichettati"].to_list(),
                s[col].to_list(),
                marker="o",
                color=color,
                label=f"supervisionato, diario {style}",
            )
        if phys is not None:
            ax.axhline(phys, color="#555", ls="--", label="fisico (senza etichette)")
        if multi is not None:
            ax.axhline(multi, color="#27ae60", ls=":", label="modello multi-casa (0 etichette proprie)")
        ax.set_xlabel("giorni etichettati della casa")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("F1 sui giorni di test")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    files = _finish({path.name if path else "learning_curve.png": fig}, path.parent if path else None, show)
    return files[0] if files else None

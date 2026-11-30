"""Grafici di riepilogo (PNG) per il report."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

COLORS = {
    "doccia": "#2a78b8", "vasca": "#1b4f7a", "wc": "#8c5a2b", "bidet": "#c4925a", "rubinetto": "#4daf7c",
    "rubinetto_prolungato": "#2e7d55", "irrigazione": "#7cb342", "lavatrice": "#8e44ad",
    "lavastoviglie": "#c06cd8", "flusso_basso_continuo": "#d62728", "perdita_wc": "#ff7f0e", "altro": "#9e9e9e",
}


def make_plots(res, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tag = res.device_id or "device"
    uses = res.uses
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
        fig.savefig(out / f"{tag}_daily_by_use.png", dpi=110)
        plt.close(fig)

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
        handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[c], alpha=0.5) for c in COLORS if c in u["end_use"].to_list()]
        a1.legend(handles, [c for c in COLORS if c in u["end_use"].to_list()], ncol=5, fontsize=8)
        a2.plot(s["date"].to_list(), s["pressure"].to_numpy(), lw=0.6, color="#555")
        a2.set_ylabel("mbar")
        fig.tight_layout()
        fig.savefig(out / f"{tag}_timeline_{busiest}.png", dpi=110)
        plt.close(fig)

        # 3. firma degli usi: volume vs durata
        fig, ax = plt.subplots(figsize=(8, 6))
        for c in COLORS:
            x = uses.filter(pl.col("end_use") == c)
            if x.height:
                ax.scatter(x["duration_s"].to_numpy(), x["volume_l"].to_numpy(), s=10, alpha=0.6, label=c, color=COLORS[c])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("durata (s)")
        ax.set_ylabel("volume (l)")
        ax.legend(fontsize=8)
        ax.set_title(f"{tag} - firma degli usi")
        fig.tight_layout()
        fig.savefig(out / f"{tag}_signatures.png", dpi=110)
        plt.close(fig)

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
        fig.savefig(out / f"{tag}_mnf.png", dpi=110)
        plt.close(fig)

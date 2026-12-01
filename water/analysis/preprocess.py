"""Pulizia del segnale e grandezze derivate.

Passi:
 1. rimozione codici di errore (2^31-1) e valori fisicamente impossibili;
 2. riparazione del contatore volumetrico (bug firmware sui decimali senza zero-padding);
 3. dt reale tra campioni, marcatura dei buchi di trasmissione;
 4. volume per campione da integrazione del flusso + volume "sotto soglia" dal contatore;
 5. pressione statica di riferimento (a flusso nullo) e caduta di pressione dinamica.
"""

from __future__ import annotations

from math import isnan

import numpy as np
import polars as pl

from water.core.config import SanitizeConfig
from water.core.models import DataQuality


def repair_volume_counter(volume: np.ndarray) -> tuple[np.ndarray, int]:
    """Corregge letture tipo 37503.99 che in realtà sono 37503.099.

    Il firmware stampa i millilitri senza zeri iniziali: 99 mL -> ".99", 9 mL -> ".9".
    Ogni lettura ha fino a 3 interpretazioni (x.d00, x.0d0, x.00d). Si sceglie con
    programmazione dinamica (Viterbi) la sequenza che rende il contatore monotono non
    decrescente e più regolare (minima somma degli incrementi al quadrato): funziona con lunghe sequenze di
    letture tutte ambigue (es. gocciolamento lento con mL < 100 per ore).

    Args:
        volume: Letture del contatore (litri) come trasmesse dal sensore.

    Returns:
        Volume corretto e numero di campioni modificati.
    """
    v = np.asarray(volume, dtype=float).copy()
    ok = np.flatnonzero(np.isfinite(v))
    if ok.size < 5:
        return v, 0
    x = v[ok]
    ip = np.floor(x)
    milli = np.rint((x - ip) * 1000.0)
    c1 = np.where(milli % 10 == 0, ip + (milli / 10.0) / 1000.0, np.nan)
    c2 = np.where(milli % 100 == 0, ip + (milli / 100.0) / 1000.0, np.nan)
    C = np.vstack([x, c1, c2]).T.tolist()  # liste python: loop veloce
    n = len(C)
    NEG = 1000.0
    cost = [1e18 if isnan(c) else 0.0 for c in C[0]]
    back = [[0, 0, 0] for _ in range(n)]
    for i in range(1, n):
        prev = C[i - 1]
        new = [1e18, 1e18, 1e18]
        bi = back[i]
        for k, ck in enumerate(C[i]):
            if isnan(ck):
                continue
            best, arg = 1e18, 0
            for j in range(3):
                pj = prev[j]
                if isnan(pj) or cost[j] >= 1e18:
                    continue
                d = ck - pj
                c_ = cost[j] + (d * d if d >= 0 else NEG * (-d) + 1.0)
                if c_ < best:
                    best, arg = c_, j
            new[k] = best
            bi[k] = arg
        cost = new
    k = int(np.argmin(cost))
    choice = np.empty(n, dtype=np.int64)
    for i in range(n - 1, -1, -1):
        choice[i] = k
        k = back[i][k]
    Ca = np.asarray(C)
    out = v.copy()
    out[ok] = Ca[np.arange(n), choice]
    return out, int((choice != 0).sum())


def sanitize(df: pl.DataFrame, cfg: SanitizeConfig) -> tuple[pl.DataFrame, DataQuality]:
    """Pulisce il segnale grezzo e calcola le grandezze derivate.

    Args:
        df: Campioni con colonne standard (vedi ``water.sources.mongo.STANDARD_COLUMNS``).
        cfg: Soglie di validità e opzioni di riparazione.

    Returns:
        DataFrame pulito (``dt_s``, ``is_gap``, ``step_volume_l``, ``counter_dv_l``...) e
        metriche di qualità del dato.
    """
    df = df.sort("date").unique("date", keep="first", maintain_order=True)
    n = df.height
    sentinels = list(cfg.error_sentinels)

    def clean(col: str, lo: float, hi: float) -> pl.Expr:
        c = pl.col(col).cast(pl.Float64)
        return pl.when(c.is_in(sentinels) | (c < lo) | (c > hi)).then(None).otherwise(c).alias(col)

    raw_glitches = df.select(
        pressure_glitches=(
            pl.col("pressure").is_in(sentinels) | (pl.col("pressure") > cfg.max_valid_pressure_mbar)
        ).sum(),
        flow_glitches=(pl.col("flow") > cfg.max_valid_flow_lpm).sum(),
    ).row(0, named=True)

    df = df.with_columns(
        clean("pressure", cfg.min_valid_pressure_mbar, cfg.max_valid_pressure_mbar),
        clean("water_temp", cfg.min_valid_temp_c, cfg.max_valid_temp_c),
        clean("ambient_temp", cfg.min_valid_temp_c, cfg.max_valid_temp_c),
        pl.when(pl.col("flow") > cfg.max_valid_flow_lpm)
        .then(None)
        .otherwise(pl.col("flow").clip(lower_bound=0.0))
        .alias("flow"),
    )

    repaired = 0
    vol = df["volume"].to_numpy().astype(float)
    if cfg.repair_volume_counter and np.isfinite(vol).sum() > 10:
        vol, repaired = repair_volume_counter(vol)
    dv = np.diff(vol, prepend=np.nan)
    resets = int(np.nansum(dv < -cfg.counter_reset_l))
    dv = np.where(np.isfinite(dv) & (dv > 0), dv, 0.0)  # jitter residuo o reset: niente volume negativo
    df = df.with_columns(volume=pl.Series(vol), counter_dv_l=pl.Series(dv))

    df = (
        df.with_columns(
            dt_s=(pl.col("date").diff().dt.total_microseconds() / 1e6).fill_null(0.0),
        )
        .with_columns(
            is_gap=pl.col("dt_s") > cfg.max_sample_gap_s,
            # flusso a NaN (glitch) -> trattato come 0 per il volume ma marcato
            flow=pl.col("flow").fill_null(0.0),
        )
        .with_columns(
            step_volume_l=pl.col("flow") * pl.col("dt_s").clip(0.0, cfg.max_sample_gap_s) / 60.0,
            pressure=pl.col("pressure").interpolate().forward_fill().backward_fill(),
        )
    )

    med_dt = float(df["dt_s"].filter(df["dt_s"] > 0).median() or 1.0)
    span_s = (df["date"][-1] - df["date"][0]).total_seconds() if n > 1 else 0.0
    gap_s = float(df.filter(pl.col("is_gap"))["dt_s"].sum())
    counter_total = float(np.nansum(dv))
    flow_total = float(df["step_volume_l"].sum())
    quality = DataQuality(
        samples=n,
        median_sampling_s=round(med_dt, 3),
        span_h=round(span_s / 3600, 2),
        coverage_pct=round(100.0 * (1.0 - gap_s / span_s), 2) if span_s else 0.0,
        gaps_over_max=int(df["is_gap"].sum()),
        longest_gap_min=round(float(df["dt_s"].max() or 0) / 60.0, 1),
        pressure_error_codes=int(raw_glitches["pressure_glitches"]),
        flow_error_codes=int(raw_glitches["flow_glitches"]),
        counter_samples_repaired=repaired,
        counter_resets=resets,
        volume_counter_l=round(counter_total, 2),
        volume_flow_integral_l=round(flow_total, 2),
        counter_vs_flow_ratio=round(counter_total / flow_total, 3) if flow_total > 0 else None,
    )
    return df, quality


def add_pressure_baseline(df: pl.DataFrame, flow_on_lpm: float) -> pl.DataFrame:
    """Aggiunge pressione statica di riferimento e caduta dinamica.

    La pressione statica è la mediana mobile della pressione a flusso nullo, propagata in
    avanti. La caduta dinamica (statica - istantanea) caratterizza la resistenza idraulica
    del punto di prelievo (cfr. HydroSense, Froehlich et al. 2009).

    Args:
        df: Output di :func:`sanitize`.
        flow_on_lpm: Soglia sotto cui il flusso è considerato nullo.

    Returns:
        DataFrame con ``static_pressure`` e ``pressure_drop``.
    """
    idle = pl.col("flow") <= flow_on_lpm
    return (
        df.with_columns(
            _p_idle=pl.when(idle).then(pl.col("pressure")).otherwise(None),
        )
        .with_columns(
            _p_idle_med=pl.col("_p_idle").rolling_median(window_size=15, min_samples=3),
        )
        .with_columns(
            static_pressure=pl.when(idle).then(pl.col("_p_idle_med")).otherwise(None).forward_fill().backward_fill(),
        )
        .with_columns(
            pressure_drop=(pl.col("static_pressure") - pl.col("pressure")).clip(lower_bound=0.0),
        )
        .drop("_p_idle", "_p_idle_med")
    )

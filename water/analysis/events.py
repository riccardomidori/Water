"""Segmentazione degli eventi di prelievo e scomposizione degli eventi sovrapposti.

1. *Segmentazione*: un evento è un intervallo con flusso > soglia; pause brevi
   (< merge_gap_s) vengono fuse (doccia regolata, rubinetto chiuso e riaperto).
2. *Scomposizione*: il flusso di un evento è approssimato come segnale costante a tratti
   (rilevazione di gradini). Ogni fronte di salita apre una "componente" (un uso), ogni
   fronte di discesa chiude la componente con portata più simile (edge pairing, Hart 1992;
   usato in modo analogo per l'acqua da Nguyen et al. 2013 e Pastor-Jabaloyes et al. 2018).
   Il volume misurato è poi ripartito tra le componenti attive in proporzione alla loro
   portata nominale, così la somma dei volumi coincide sempre con il misurato.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import polars as pl

from water.core.config import EventConfig


# ----------------------------------------------------------------------------- segmentazione
def segment_events(df: pl.DataFrame, cfg: EventConfig) -> pl.DataFrame:
    """Segmenta i campioni in eventi di prelievo.

    Un evento è un intervallo con flusso > ``flow_on_lpm``; pause brevi (< ``merge_gap_s``)
    vengono fuse. Un buco di trasmissione interrompe l'evento.

    Args:
        df: Campioni puliti.
        cfg: Parametri di segmentazione.

    Returns:
        ``df`` con la colonna ``event_id`` (null fuori dagli eventi).
    """
    t = df["date"].to_numpy().astype("datetime64[us]").astype(np.int64) / 1e6
    q = df["flow"].to_numpy()
    gap = df["is_gap"].to_numpy()
    on = q > cfg.flow_on_lpm
    ev = np.full(q.size, -1, dtype=np.int64)
    if not on.any():
        return df.with_columns(event_id=pl.Series(ev).replace(-1, None))

    idx = np.flatnonzero(on)
    # nuovo evento se la pausa dall'ultimo campione "on" supera merge_gap o c'è un buco dati
    pause = np.diff(t[idx])
    gap_between = np.zeros(idx.size - 1, dtype=bool)
    if idx.size > 1:
        cg = np.cumsum(gap)
        gap_between = (cg[idx[1:]] - cg[idx[:-1]]) > 0
    new = np.r_[True, (pause > cfg.merge_gap_s) | (gap_between & (pause > cfg.merge_gap_s / 2))]
    starts = idx[new]
    ends = idx[np.r_[new[1:], True]]
    for k, (a, b) in enumerate(zip(starts, ends)):
        ev[a : b + 1] = k
    return df.with_columns(event_id=pl.Series(ev).replace(-1, None).cast(pl.Int64))


# ----------------------------------------------------------------------------- scomposizione
def _median3(x: np.ndarray) -> np.ndarray:
    if x.size < 3:
        return x.copy()
    p = np.r_[x[0], x, x[-1]]
    return np.median(np.vstack([p[:-2], p[1:-1], p[2:]]), axis=0)


def piecewise_levels(q: np.ndarray, cfg: EventConfig) -> list[tuple[int, int, float]]:
    """Approssima il flusso di un evento con plateau costanti.

    Args:
        q: Portata dell'evento (l/min) campione per campione.
        cfg: Soglie dei gradini e persistenza.

    Returns:
        Lista ``(i0, i1_incluso, livello)``, con i transitori del filtro del sensore già fusi.
    """
    qs = _median3(q)
    n = qs.size
    segs = []
    s0 = 0
    level = qs[0]
    i = 1
    while i < n:
        thr = max(cfg.min_step_lpm, cfg.min_step_rel * max(level, 0.5))
        if abs(qs[i] - level) > thr:
            j_end = min(n, i + cfg.min_level_samples)
            window = qs[i:j_end]
            # il nuovo livello deve persistere ed essere coerente (stesso verso)
            if (
                window.size == cfg.min_level_samples
                and np.all(np.abs(window - level) > thr)
                and np.all(np.sign(window - level) == np.sign(qs[i] - level))
            ):
                segs.append((s0, i - 1, float(np.median(qs[s0:i]))))
                s0 = i
                level = float(np.median(window))
                i = j_end
                continue
        # aggiornamento lento del livello (deriva, es. regolazione della doccia)
        level = float(np.median(qs[s0 : i + 1])) if i - s0 < 30 else 0.9 * level + 0.1 * qs[i]
        i += 1
    segs.append((s0, n - 1, float(np.median(qs[s0:n]))))
    return _merge_transients(segs, qs, cfg)


def _merge_transients(segs, qs, cfg: EventConfig):
    """Il flussimetro filtra il segnale: l'apertura di un solo rubinetto appare come una
    scala di piccoli gradini. I plateau troppo brevi vengono fusi:
      - rampa (gradini con lo stesso verso) -> fuso nel plateau successivo;
      - spike (verso opposto) -> fuso nel precedente.
    Infine si fondono plateau adiacenti con livelli indistinguibili."""
    segs = [list(x) for x in segs]
    changed = True
    while changed and len(segs) > 1:
        changed = False
        for k, (a, b, lv) in enumerate(segs):
            if b - a + 1 >= cfg.min_plateau_samples:
                continue
            if k == 0:
                segs[1][0] = a
                segs[1][2] = float(np.median(qs[a : segs[1][1] + 1])) if segs[1][1] - a < 3 else segs[1][2]
                del segs[0]
            elif k == len(segs) - 1:
                segs[k - 1][1] = b
                del segs[k]
            else:
                up_before = lv - segs[k - 1][2]
                up_after = segs[k + 1][2] - lv
                if up_before * up_after > 0:  # rampa: appartiene al plateau successivo
                    segs[k + 1][0] = a
                else:  # spike o rimbalzo: al precedente
                    segs[k - 1][1] = b
                del segs[k]
            changed = True
            break
    out = [segs[0]]
    for a, b, lv in segs[1:]:
        pa, _pb, plv = out[-1]
        thr = max(cfg.min_step_lpm, cfg.min_step_rel * max(plv, 0.5))
        if abs(lv - plv) <= thr:
            out[-1] = [pa, b, float(np.median(qs[pa : b + 1]))]
        else:
            out.append([a, b, lv])
    return [tuple(x) for x in out]


@dataclass
class _Comp:
    hist: list  # breakpoint [(indice, portata nominale)], portata 0 = chiuso
    rate: float
    closed_at: int | None = None
    rate_before_close: float = 0.0


def decompose(q: np.ndarray, cfg: EventConfig, dt_s: float = 1.2) -> list[tuple[int, int, np.ndarray]]:
    """Scompone un evento in usi sovrapposti (edge pairing).

    Args:
        q: Portata dell'evento (l/min).
        cfg: Parametri di scomposizione.
        dt_s: Passo medio di campionamento, per convertire in litri.

    Returns:
        Componenti ``(i_start, i_end, flusso_allocato[i_start:i_end+1])``; la somma dei
        flussi allocati coincide con ``q``.
    """
    n = q.size
    segs = piecewise_levels(q, cfg) if n >= 2 * cfg.min_level_samples else [(0, n - 1, float(np.median(q)))]
    if len(segs) == 1:
        return [(0, n - 1, q.copy())]

    comps: list[_Comp] = []
    active: list[_Comp] = []

    def set_rate(c: _Comp, i: int, r: float) -> None:
        c.rate = max(r, 0.0)
        c.hist.append((i, c.rate))

    def open_comp(i: int, r: float) -> None:
        r = max(r, 1e-3)
        # riapertura dopo una breve pausa (insaponatura, rubinetto chiuso/riaperto)
        best, best_err = None, 1e9
        for c in comps:
            if c in active or c.closed_at is None or i - c.closed_at > cfg.reopen_samples:
                continue
            err = abs(c.rate_before_close - r) / max(c.rate_before_close, r)
            if err < best_err:
                best, best_err = c, err
        if best is not None and best_err <= cfg.pairing_tolerance_rel:
            best.closed_at = None
            set_rate(best, i, r)
            active.append(best)
            return
        if len(active) >= cfg.max_components:
            set_rate(active[-1], i, active[-1].rate + r)  # assorbi nell'ultimo
            return
        c = _Comp(hist=[(i, r)], rate=r)
        comps.append(c)
        active.append(c)

    def close_comp(c: _Comp, i: int) -> None:
        c.rate_before_close = c.rate
        c.closed_at = i
        set_rate(c, i, 0.0)
        active.remove(c)

    open_comp(segs[0][0], segs[0][2])
    for (_a0, _a1, la), (b0, _b1, lb) in pairwise(segs):
        delta = lb - la
        i = b0
        if delta > 0:
            if lb > 0 and not active:
                open_comp(i, lb)
            else:
                open_comp(i, delta)
            continue
        drop = -delta
        while drop > 1e-6 and active:
            errs = [abs(c.rate - drop) / max(c.rate, drop) for c in active]
            j = int(np.argmin(errs))
            c = active[j]
            if errs[j] <= cfg.pairing_tolerance_rel or c.rate <= drop or lb <= cfg.flow_on_lpm:
                drop -= c.rate
                close_comp(c, i)
                if drop < cfg.min_step_lpm * 0.5:
                    break
            else:
                # modulazione di un uso esistente (miscelatore regolato, galleggiante WC)
                set_rate(c, i, c.rate - drop)
                drop = 0
        if not active and lb > cfg.flow_on_lpm:
            open_comp(i, lb)

    # matrice delle portate nominali e allocazione proporzionale del flusso misurato
    R = np.zeros((len(comps), n))
    for k, c in enumerate(comps):
        for h, (i0, r) in enumerate(c.hist):
            i1 = c.hist[h + 1][0] if h + 1 < len(c.hist) else n
            R[k, i0:i1] = r
    tot = R.sum(axis=0)
    # campioni senza componenti attive (es. coda): assegnali all'ultima componente chiusa
    orphan = (tot == 0) & (q > 0)
    if orphan.any():
        for i in np.flatnonzero(orphan):
            ks = [k for k, c in enumerate(comps) if c.hist[0][0] <= i]
            R[ks[-1] if ks else 0, i] = 1.0
        tot = R.sum(axis=0)
    tot[tot == 0] = 1.0
    alloc = R / tot * q
    # frammenti troppo piccoli (rampe/code del filtro del sensore) -> uso principale coevo
    vols = alloc.sum(axis=1) * dt_s / 60.0
    total = max(vols.sum(), 1e-9)
    small = [
        k
        for k in range(len(comps))
        if vols[k] < cfg.min_component_volume_rel * total or vols[k] < cfg.min_component_volume_l
    ]
    big = [k for k in range(len(comps)) if k not in small]
    if big:
        for k in small:
            act = alloc[k] > 0
            j = max(big, key=lambda b: (alloc[b][act] > 0).sum() * 1e6 + vols[b])
            alloc[j] += alloc[k]
            alloc[k] = 0
    out = []
    for k in range(len(comps)):
        nz = np.flatnonzero(alloc[k] > 0)
        if nz.size == 0:
            continue
        a, b = int(nz[0]), int(nz[-1])
        out.append((a, b, alloc[k, a : b + 1]))
    return out


# ----------------------------------------------------------------------------- feature
def _event_features(
    t: np.ndarray,
    q: np.ndarray,
    dts: np.ndarray,
    p: np.ndarray,
    p_static: np.ndarray,
    temp: np.ndarray,
    counter_l: float,
) -> dict:
    vol = float(np.sum(q * dts) / 60.0)
    active = q > 0
    active_s = float(dts[active].sum()) if active.any() else 0.0
    dur = float(t[-1] - t[0] + (np.median(dts) if dts.size else 1.0))
    peak = float(q.max())
    plateau = float(np.median(q[q >= 0.5 * peak])) if peak > 0 else 0.0
    mean_rate = vol / max(active_s / 60.0, 1e-6)
    cv = float(np.std(q[active]) / max(np.mean(q[active]), 1e-6)) if active.sum() > 1 else 0.0
    # tempi di salita/discesa (dal primo campione al 80% del plateau)
    above = np.flatnonzero(q >= 0.8 * plateau) if plateau > 0 else np.array([0])
    rise_s = float(t[above[0]] - t[0]) if above.size else 0.0
    fall_s = float(t[-1] - t[above[-1]]) if above.size else 0.0
    # coda a bassa portata (riempimento cassetta WC dopo lo scarico / galleggiante)
    tail = q[int(0.7 * q.size) :] if q.size >= 5 else q
    tail_ratio = float(np.mean(tail) / max(plateau, 1e-6))
    drop = np.clip(p_static - p, 0, None)
    plateau_mask = q >= 0.7 * plateau
    # stabilità sul solo plateau (esclude rampe/code del filtro): ~0 per elettrovalvole e cassette
    plateau_cv = float(np.std(q[plateau_mask]) / max(plateau, 1e-6)) if plateau_mask.sum() > 1 else 0.0
    dp = float(np.nanmedian(drop[plateau_mask])) if plateau_mask.any() else np.nan
    k_hyd = dp / max(plateau, 0.3) ** 2 if np.isfinite(dp) else np.nan
    t_valid = temp[np.isfinite(temp)]
    return {
        "volume_l": vol,
        "counter_volume_l": counter_l,
        "duration_s": dur,
        "active_s": active_s,
        "peak_flow_lpm": peak,
        "plateau_flow_lpm": plateau,
        "mean_flow_lpm": mean_rate,
        "flow_cv": cv,
        "plateau_cv": plateau_cv,
        "rise_s": rise_s,
        "fall_s": fall_s,
        "tail_ratio": tail_ratio,
        "duty_cycle": active_s / max(dur, 1e-6),
        "static_pressure_mbar": float(p_static[0]) if p_static.size else np.nan,
        "pressure_drop_mbar": dp,
        "hydraulic_k": k_hyd,
        "temp_start_c": float(t_valid[0]) if t_valid.size else np.nan,
        "temp_drop_c": float(t_valid[0] - t_valid.min()) if t_valid.size else np.nan,
        "n_samples": int(q.size),
    }


def build_uses(df: pl.DataFrame, cfg: EventConfig) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Calcola le feature degli eventi e degli usi scomposti.

    Args:
        df: Campioni con ``event_id`` e pressione di riferimento.
        cfg: Parametri di scomposizione.

    Returns:
        Eventi grezzi (con le feature di pressione) e usi scomposti, l'unità da classificare.
    """
    d = df.filter(pl.col("event_id").is_not_null())
    if d.is_empty():
        return pl.DataFrame(), pl.DataFrame()
    date_series = df["date"]
    date_all = date_series.to_numpy()
    p_all = df["pressure"].to_numpy()
    ps_all = df["static_pressure"].to_numpy()
    # picco di pressione nei 10 s dopo la fine (colpo d'ariete alla chiusura)
    t_all = date_all.astype("datetime64[us]").astype(np.int64) / 1e6

    events, uses = [], []
    row_idx = (
        df.with_row_index("_i")
        .filter(pl.col("event_id").is_not_null())
        .group_by("event_id", maintain_order=True)
        .agg(i0=pl.col("_i").min(), i1=pl.col("_i").max())
    )
    dts_all = df["dt_s"].clip(0, 6).to_numpy()
    q_all = df["flow"].to_numpy()
    temp_all = df["water_temp"].to_numpy().astype(float)
    cdv_all = df["counter_dv_l"].to_numpy()
    for eid, i0, i1 in row_idx.iter_rows():
        i0, i1 = int(i0), int(i1)
        sl = slice(i0, i1 + 1)
        t, q, dts = t_all[sl], q_all[sl], dts_all[sl].copy()
        dts[0] = np.median(dts) if dts.size > 1 else 1.0
        # il contatore ha latenza: includi qualche campione dopo la fine
        c_end = min(i1 + 4, len(cdv_all) - 1)
        counter_l = float(np.nansum(cdv_all[i0 + 1 : c_end + 1]))
        f = _event_features(t, q, dts, p_all[sl], ps_all[sl], temp_all[sl], counter_l)
        j_after = np.searchsorted(t_all, t[-1] + 10.0)
        p_after = p_all[i1 + 1 : j_after]
        f["water_hammer_mbar"] = float(np.nanmax(p_after) - ps_all[i0]) if p_after.size else 0.0
        f.update(event_id=eid, start=date_series[i0], end=date_series[i1])
        comps = decompose(q, cfg, float(np.median(dts)) if dts.size else 1.2)
        f["n_components"] = len(comps)
        events.append(f)
        for k, (a, b, qa) in enumerate(comps):
            if len(comps) == 1:
                g = dict(f)
            else:
                g = _event_features(
                    t[a : b + 1],
                    qa,
                    dts[a : b + 1],
                    p_all[sl][a : b + 1],
                    ps_all[sl][a : b + 1],
                    temp_all[sl][a : b + 1],
                    np.nan,
                )
                # le feature di pressione di un uso sovrapposto non sono affidabili
                g["pressure_drop_mbar"] = np.nan
                g["hydraulic_k"] = np.nan
                g["water_hammer_mbar"] = np.nan if b < q.size - 1 else f["water_hammer_mbar"]
            g.update(
                event_id=eid,
                component=k,
                start=date_series[i0 + a],
                end=date_series[i0 + b],
                overlapped=len(comps) > 1,
                n_components=len(comps),
            )
            if g["volume_l"] >= cfg.min_event_volume_l:
                uses.append(g)

    ev = pl.DataFrame(events).with_columns(pl.col("start", "end").cast(pl.Datetime("us")))
    us = pl.DataFrame(uses).with_columns(pl.col("start", "end").cast(pl.Datetime("us")))
    us = (
        us.sort("start")
        .with_row_index("use_id")
        .with_columns(
            hour=pl.col("start").dt.hour() + pl.col("start").dt.minute() / 60.0,
            weekday=pl.col("start").dt.weekday(),
        )
    )
    return ev, us

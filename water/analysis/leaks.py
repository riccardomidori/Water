"""Leak detection a valle del contatore (perdite domestiche).

Rilevatori indipendenti, ciascuno produce allarmi con severità e perdita stimata (l/giorno):

 1. **Minimum Night Flow (MNF)** per notte + baseline robusta + **CUSUM** per l'insorgenza
    (metodo classico IWA/DMA applicato al singolo contatore; cfr. Britton et al. 2013,
    Farah & Shahrour 2017, Cominola et al. 2015).
 2. **Assenza di pause**: nelle 24h non esiste una finestra di flusso nullo >= 15 min
    (logica dei contatori "leak flag" AWWA/Itron/Kamstrup: flusso mai a zero).
 3. **Flusso continuo prolungato** oltre N ore (rubinetto dimenticato, rottura).
 4. **Burst**: portata molto alta e sostenuta.
 5. **Gocciolamento / bassa portata prolungata** (< 1 l/min per > 20 min).
 6. **Cassetta WC che perde** (phantom flush): micro-rabbocchi periodici con intervalli
    regolari, senza uno scarico che li giustifichi.
 7. **Volume sotto-soglia**: il contatore (risoluzione 1 mL) avanza mentre il flussimetro
    segna 0 -> perdita sotto la soglia di rilevazione del flusso.
 8. **Test di tenuta in pressione**: a valvola di intercettazione chiusa la pressione a valle
    deve restare costante; un decadimento indica una perdita nell'impianto.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from water.core.config import LeakConfig

SEVERITY_ORDER = {"info": 0, "warning": 1, "critical": 2}


def _alert(kind, severity, start, end, loss_l_day, evidence, **extra):
    return {
        "type": kind,
        "severity": severity,
        "start": start,
        "end": end,
        "est_loss_l_day": None if loss_l_day is None else round(float(loss_l_day), 1),
        "evidence": evidence,
        **extra,
    }


def _loss_severity(l_per_day: float) -> str:
    if l_per_day >= 200:
        return "critical"
    if l_per_day >= 20:
        return "warning"
    return "info"


# ----------------------------------------------------------------------------- 1. MNF + CUSUM
def night_flow_analysis(df: pl.DataFrame, cfg: LeakConfig, guard_s: float = 20.0) -> pl.DataFrame:
    """Minimum Night Flow per notte, baseline robusta e CUSUM sull'aumento.

    Args:
        df: Campioni puliti.
        cfg: Ore notturne e parametri CUSUM.
        guard_s: Non usato (mantenuto per compatibilità).

    Returns:
        Una riga per notte con MNF (minimo della media mobile a 5 minuti), baseline,
        z-score, CUSUM e flag ``cusum_alarm``.
    """
    h0, h1 = cfg.night_hours
    d = df.with_columns(hour=pl.col("date").dt.hour()).filter((pl.col("hour") >= h0) & (pl.col("hour") < h1))
    if d.is_empty():
        return pl.DataFrame()
    d = d.with_columns(
        night=pl.col("date").dt.date(),
        # media mobile su 5 minuti: la MNF classica è il minimo della media, non del singolo campione
        flow_5min=pl.col("flow").rolling_mean_by("date", window_size="5m"),
    )
    nights = (
        d.group_by("night")
        .agg(
            mnf_lpm=pl.col("flow_5min").min(),
            night_p10_lpm=pl.col("flow").quantile(0.10),
            night_volume_l=pl.col("step_volume_l").sum(),
            night_counter_l=pl.col("counter_dv_l").sum(),
            zero_flow_ratio=(pl.col("flow") <= 0).mean(),
            samples=pl.len(),
            static_pressure_mbar=pl.col("pressure").filter(pl.col("flow") <= 0).median(),
        )
        .sort("night")
    )
    if nights.height == 0:
        return nights
    mnf = nights["mnf_lpm"].fill_null(0.0).to_numpy()
    # baseline robusta: mediana delle notti precedenti (escludendo la corrente)
    base = np.array([np.median(mnf[max(0, i - cfg.baseline_days) : i]) if i >= 3 else np.nan for i in range(mnf.size)])
    mad = np.array(
        [
            np.median(np.abs(mnf[max(0, i - cfg.baseline_days) : i] - base[i])) * 1.4826 if i >= 3 else np.nan
            for i in range(mnf.size)
        ]
    )
    sd = np.where(np.isfinite(mad), np.maximum(mad, 0.01), np.nan)
    z = (mnf - base) / sd
    # CUSUM unilaterale (aumento della MNF)
    S = np.zeros_like(mnf)
    for i in range(mnf.size):
        zi = z[i] if np.isfinite(z[i]) else 0.0
        S[i] = max(0.0, (S[i - 1] if i else 0.0) + zi - cfg.cusum_k)
    return nights.with_columns(
        mnf_baseline_lpm=pl.Series(base),
        mnf_z=pl.Series(z),
        cusum=pl.Series(S),
        cusum_alarm=pl.Series(S > cfg.cusum_h),
        mnf_leak_l_day=pl.Series(mnf * 60 * 24),
    )


# ----------------------------------------------------------------------------- 2-4. pause / continuo / burst
def zero_flow_windows(df: pl.DataFrame) -> pl.DataFrame:
    """Per ogni giorno la finestra più lunga con flusso esattamente 0 (dati presenti).

    Args:
        df: Campioni puliti.

    Returns:
        ``day, longest_zero_window_s, data_s``.
    """
    t = df["date"].to_numpy().astype("datetime64[ms]").astype(np.int64) / 1000.0
    q = df["flow"].to_numpy()
    gap = df["is_gap"].to_numpy()
    zero = (q <= 0) & ~gap
    # run di zeri
    edges = np.diff(np.r_[0, zero.astype(int), 0])
    s_idx = np.flatnonzero(edges == 1)
    e_idx = np.flatnonzero(edges == -1) - 1
    dur = t[e_idx] - t[s_idx]
    runs = pl.DataFrame({"start": df["date"].gather(s_idx), "duration_s": dur})
    days = df.select(day=pl.col("date").dt.date()).unique().sort("day")
    agg = (
        runs.with_columns(day=pl.col("start").dt.date())
        .group_by("day")
        .agg(longest_zero_window_s=pl.col("duration_s").max())
    )
    cover = df.with_columns(day=pl.col("date").dt.date()).group_by("day").agg(data_s=pl.col("dt_s").clip(0, 6).sum())
    return (
        days.join(agg, on="day", how="left")
        .join(cover, on="day", how="left")
        .with_columns(pl.col("longest_zero_window_s").fill_null(0.0))
        .sort("day")
    )


def continuous_runs(df: pl.DataFrame, min_flow: float = 0.0, max_pause_s: float = 30.0) -> pl.DataFrame:
    """Intervalli di flusso ininterrotto.

    Args:
        df: Campioni puliti.
        min_flow: Soglia di flusso (l/min).
        max_pause_s: Pause più brevi vengono ignorate.

    Returns:
        ``start, end, duration_s, mean_flow_lpm, min_flow_lpm, volume_l``.
    """
    t = df["date"].to_numpy().astype("datetime64[ms]").astype(np.int64) / 1000.0
    q = df["flow"].to_numpy()
    on = np.flatnonzero(q > min_flow)
    if on.size == 0:
        return pl.DataFrame(
            schema={
                "start": pl.Datetime("us"),
                "end": pl.Datetime("us"),
                "duration_s": pl.Float64,
                "mean_flow_lpm": pl.Float64,
                "min_flow_lpm": pl.Float64,
                "volume_l": pl.Float64,
            }
        )
    brk = np.r_[True, np.diff(t[on]) > max_pause_s]
    gid = np.cumsum(brk)
    sv = df["step_volume_l"].to_numpy()
    out = (
        pl.DataFrame({"g": gid, "i": on, "t": t[on], "q": q[on], "v": sv[on]})
        .group_by("g")
        .agg(
            i0=pl.col("i").min(),
            i1=pl.col("i").max(),
            t0=pl.col("t").min(),
            t1=pl.col("t").max(),
            mean_flow_lpm=pl.col("q").mean(),
            min_flow_lpm=pl.col("q").quantile(0.05),
            volume_l=pl.col("v").sum(),
        )
        .with_columns(duration_s=pl.col("t1") - pl.col("t0"))
        .sort("i0")
    )
    dates = df["date"]
    return out.with_columns(start=dates.gather(out["i0"]), end=dates.gather(out["i1"])).select(
        "start", "end", "duration_s", "mean_flow_lpm", "min_flow_lpm", "volume_l"
    )


# ----------------------------------------------------------------------------- 6. WC phantom flush
def toilet_phantom_refills(uses: pl.DataFrame, cfg: LeakConfig) -> pl.DataFrame:
    """Catene periodiche di micro-rabbocchi simili tra loro (cassetta WC che perde).

    La guarnizione della cassetta lascia scendere acqua in tazza; il livello cala finché il
    galleggiante riapre e rabbocca: rabbocchi di volume e portata ~costanti a intervalli
    ~costanti, anche di notte. Altri usi intercalati non interrompono la catena; fino a 2
    rabbocchi consecutivi possono mancare.

    Args:
        uses: Usi scomposti.
        cfg: Soglie del rilevatore.

    Returns:
        Un episodio per riga con rabbocchi, periodo, volume, perdita stimata e ``use_ids``.
    """
    if uses.is_empty():
        return pl.DataFrame()
    c = uses.filter(
        pl.col("volume_l").is_between(cfg.phantom_min_volume_l, cfg.phantom_max_volume_l)
        & (pl.col("duration_s") <= cfg.phantom_max_duration_s)
    ).sort("start")
    if c.height < cfg.phantom_min_count:
        return pl.DataFrame()
    t = c["start"].to_numpy().astype("datetime64[s]").astype(np.int64)
    vol = c["volume_l"].to_numpy()
    flow = c["plateau_flow_lpm"].to_numpy()
    n = t.size
    used = np.zeros(n, dtype=bool)

    def similar(k: int, vref: float, fref: float) -> bool:
        # stesso galleggiante: volume e portata dei rabbocchi quasi costanti
        return abs(vol[k] - vref) / vref <= 0.35 and abs(flow[k] - fref) / max(fref, 0.1) <= 0.25

    out = []
    for i in range(n):
        if used[i]:
            continue
        best = None
        # candidati per il secondo elemento: definisce il periodo
        for j in range(i + 1, n):
            d = t[j] - t[i]
            if d > cfg.phantom_max_interval_s:
                break
            if d < 300 or used[j] or not similar(j, vol[i], flow[i]):
                continue
            chain = [i, j]
            period = float(d)
            vref = (vol[i] + vol[j]) / 2
            fref = (flow[i] + flow[j]) / 2
            misses = 0
            while True:
                target = t[chain[-1]] + period * (1 + misses)
                tol = 0.3 * period
                k0 = np.searchsorted(t, target - tol)
                k1 = np.searchsorted(t, target + tol, side="right")
                ks = [k for k in range(k0, k1) if not used[k] and similar(k, vref, fref)]
                if not ks:
                    misses += 1  # un rabbocco può mancare (sovrapposto ad altro uso)
                    if misses > 2:
                        break
                    continue
                misses = 0
                k = min(ks, key=lambda k: abs(t[k] - target))
                chain.append(k)
                iv_ = np.diff(t[chain])
                period = float(np.median(iv_[iv_ < 1.5 * np.median(iv_)]))
                vref = float(np.median(vol[chain]))
                fref = float(np.median(flow[chain]))
            if len(chain) >= cfg.phantom_min_count and (best is None or len(chain) > len(best)):
                best = chain
        if best is None:
            continue
        # rifila testa e coda: elementi il cui intervallo non è coerente con il periodo finale
        # (un uso qualsiasi agganciato all'inizio anticiperebbe la data di insorgenza)
        best = sorted(best)
        per = float(np.median(np.diff(t[best])))
        while len(best) > 2 and abs((t[best[1]] - t[best[0]]) - per) > 0.35 * per:
            best = best[1:]
        while (
            len(best) > 2
            and abs((t[best[-1]] - t[best[-2]]) - per) > 0.35 * per
            and (t[best[-1]] - t[best[-2]]) < 1.5 * per
        ):
            best = best[:-1]
        if len(best) < cfg.phantom_min_count:
            continue
        iv = np.diff(t[best])
        iv = iv[iv < 1.5 * np.median(iv)]  # escludi i salti dei rabbocchi mancanti
        if iv.size < 2 or iv.std() / iv.mean() > cfg.phantom_max_cv or np.median(iv) > cfg.phantom_max_interval_s:
            continue
        hours = c["start"].gather(best).dt.hour().to_numpy()
        h0, h1 = cfg.night_hours
        night = int(((hours >= h0) & (hours < h1)).sum())
        # una sequenza regolare solo di giorno può essere abitudine (rubinetto usato spesso):
        # la perdita della cassetta non si ferma di notte -> evidenza notturna obbligatoria;
        # inoltre i rabbocchi hanno volume quasi identico (stessa quantità persa per periodo)
        vcv = float(np.std(vol[best]) / np.mean(vol[best]))
        if night < 2 or vcv > cfg.phantom_max_volume_cv:
            continue
        used[best] = True
        out.append(
            {
                "i": best,
                "t0": t[best[0]],
                "t1": t[best[-1]],
                "night_refills": night,
                "period": float(np.median(iv)),
                "vol": float(np.median(vol[best])),
            }
        )
    if not out:
        return pl.DataFrame()
    # unisci catene sovrapposte (stessa perdita spezzata in più catene)
    out.sort(key=lambda r: r["t0"])
    merged = [out[0]]
    for r in out[1:]:
        m = merged[-1]
        same_leak = (
            abs(r["vol"] - m["vol"]) / m["vol"] <= 0.35
            and min(r["period"], m["period"]) / max(r["period"], m["period"]) > 0.4
        )
        if r["t0"] <= m["t1"] and same_leak:
            m["i"] = sorted(set(m["i"]) | set(r["i"]))
            m["t1"] = max(m["t1"], r["t1"])
            m["night_refills"] += r["night_refills"]
        else:
            merged.append(r)
    rows = []
    for m in merged:
        idx = m["i"]
        tt = t[idx]
        vv = vol[idx]
        span = max(float(tt[-1] - tt[0]), 1.0)
        iv = np.diff(tt)
        rows.append(
            {
                "start": c["start"][idx[0]],
                "end": c["start"][idx[-1]],
                "refills": len(idx),
                "night_refills": m["night_refills"],
                "median_interval_min": float(np.median(iv) / 60.0),
                "mean_volume_l": float(vv.mean()),
                # perdita = volume totale dei rabbocchi / durata dell'episodio
                "est_loss_l_day": float(vv[:-1].sum() * 86400.0 / span),
                "use_ids": c["use_id"].gather(idx).to_list(),
            }
        )
    return pl.DataFrame(rows)


# ----------------------------------------------------------------------------- 7. volume sotto-soglia
def subthreshold_volume(df: pl.DataFrame, cfg: LeakConfig) -> pl.DataFrame:
    """Volume registrato dal contatore lontano da qualsiasi flusso visibile.

    Args:
        df: Campioni puliti (``counter_dv_l`` dal contatore riparato).
        cfg: Distanza di guardia dagli eventi.

    Returns:
        Per giorno: volume nascosto, incrementi, secondi osservati e l/giorno stimati.
    """
    t = df["date"].to_numpy().astype("datetime64[ms]").astype(np.int64) / 1000.0
    q = df["flow"].to_numpy()
    on_t = t[q > 0]
    if on_t.size:
        pos = np.searchsorted(on_t, t)
        prev_d = np.where(pos > 0, t - on_t[np.clip(pos - 1, 0, on_t.size - 1)], np.inf)
        next_d = np.where(pos < on_t.size, on_t[np.clip(pos, 0, on_t.size - 1)] - t, np.inf)
        far = np.minimum(prev_d, next_d) > cfg.subthreshold_guard_s
    else:
        far = np.ones(t.size, dtype=bool)
    d = df.with_columns(far=pl.Series(far)).filter(pl.col("far") & (pl.col("flow") <= 0) & ~pl.col("is_gap"))
    return (
        d.group_by(day=pl.col("date").dt.date())
        .agg(
            hidden_volume_l=pl.col("counter_dv_l").sum(),
            hidden_increments=(pl.col("counter_dv_l") > 0).sum(),
            observed_s=pl.col("dt_s").clip(0, 6).sum(),
        )
        .with_columns(hidden_l_per_day=pl.col("hidden_volume_l") * 86400.0 / pl.col("observed_s").clip(lower_bound=1.0))
        .sort("day")
    )


# ----------------------------------------------------------------------------- 8. tenuta in pressione
def pressure_decay_tests(df: pl.DataFrame, cfg: LeakConfig, open_state: int = 3) -> pl.DataFrame:
    """Test di tenuta: pendenza della pressione nei periodi a valvola chiusa.

    Args:
        df: Campioni puliti con ``valve_state``.
        cfg: Durata minima del test.
        open_state: Valore di ``valve_state`` che indica valvola aperta.

    Returns:
        Un test per riga con pressione iniziale/finale e decadimento in mbar/min.
    """
    if "valve_state" not in df.columns or df["valve_state"].is_null().all():
        return pl.DataFrame()
    closed = (df["valve_state"].fill_null(open_state) != open_state).to_numpy()
    if not closed.any():
        return pl.DataFrame()
    edges = np.diff(np.r_[0, closed.astype(int), 0])
    s_idx = np.flatnonzero(edges == 1)
    e_idx = np.flatnonzero(edges == -1) - 1
    t = df["date"].to_numpy().astype("datetime64[ms]").astype(np.int64) / 1000.0
    p = df["pressure"].to_numpy()
    st = df["valve_state"].to_numpy()
    out = []
    for a, b in zip(s_idx, e_idx):
        dur = t[b] - t[a]
        if dur < cfg.pressure_decay_min_duration_s or b - a < 10:
            continue
        # scarta i primi 30 s (transitorio di chiusura)
        m = t[a : b + 1] >= t[a] + 30
        tt, pp = t[a : b + 1][m], p[a : b + 1][m]
        if tt.size < 10:
            continue
        slope = np.polyfit((tt - tt[0]) / 60.0, pp, 1)[0]
        out.append(
            {
                "start": df["date"][int(a)],
                "end": df["date"][int(b)],
                "duration_s": dur,
                "valve_state": int(st[a]),
                "p_start_mbar": float(pp[0]),
                "p_end_mbar": float(pp[-1]),
                "decay_mbar_min": float(-slope),
            }
        )
    return pl.DataFrame(out)


# ----------------------------------------------------------------------------- orchestratore
DAILY_TYPES = ("mnf_positive", "no_zero_flow_window", "subthreshold_leak")


def _merge_daily_episodes(alerts: list[dict]) -> list[dict]:
    """Allarmi giornalieri dello stesso tipo in giorni consecutivi -> un solo episodio."""
    import datetime as _dt

    keep = [a for a in alerts if a["type"] not in DAILY_TYPES]
    for kind in DAILY_TYPES:
        rows = sorted((a for a in alerts if a["type"] == kind), key=lambda a: str(a["start"]))
        ep: list[dict] = []
        for a in rows:
            d = a["start"] if isinstance(a["start"], _dt.date) else _dt.date.fromisoformat(str(a["start"])[:10])
            if ep and (d - ep[-1]["_last"]).days <= 1:
                e = ep[-1]
                e["_last"], e["end"], e["_n"] = d, a["end"], e["_n"] + 1
                e["_loss"].append(a["est_loss_l_day"])
                if SEVERITY_ORDER[a["severity"]] > SEVERITY_ORDER[e["severity"]]:
                    e["severity"] = a["severity"]
            else:
                ep.append({**a, "_last": d, "_n": 1, "_loss": [a["est_loss_l_day"]]})
        for e in ep:
            losses = [x for x in e.pop("_loss") if x is not None]
            n = e.pop("_n")
            e.pop("_last")
            if losses:
                e["est_loss_l_day"] = round(float(np.median(losses)), 1)
            if n > 1:
                e["evidence"] = (
                    f"{n} giorni consecutivi. Primo giorno: {e['evidence']}"
                    if kind != "subthreshold_leak"
                    else f"{n} giorni consecutivi, mediana {e['est_loss_l_day']} l/giorno. {e['evidence']}"
                )
            keep.append(e)
    return keep


def detect_leaks(df: pl.DataFrame, uses: pl.DataFrame, cfg: LeakConfig) -> tuple[pl.DataFrame, dict[str, pl.DataFrame]]:
    """Esegue tutti i rilevatori di perdite e unisce gli allarmi.

    Args:
        df: Campioni puliti.
        uses: Usi classificati.
        cfg: Soglie dei rilevatori.

    Returns:
        Allarmi ordinati per severità (``type, severity, start, end, est_loss_l_day, evidence``)
        e le tabelle di dettaglio di ogni rilevatore.
    """
    alerts = []
    tables: dict[str, pl.DataFrame] = {}

    # 1. MNF
    nights = night_flow_analysis(df, cfg)
    tables["nights"] = nights
    if nights.height:
        for r in nights.iter_rows(named=True):
            if r["mnf_lpm"] is not None and r["mnf_lpm"] > 0.0 and r["zero_flow_ratio"] < 0.5:
                loss = r["mnf_lpm"] * 1440
                alerts.append(
                    _alert(
                        "mnf_positive",
                        _loss_severity(loss),
                        r["night"],
                        r["night"],
                        loss,
                        f"Minimum night flow {r['mnf_lpm']:.3f} l/min, flusso nullo solo nel "
                        f"{100 * r['zero_flow_ratio']:.0f}% della notte",
                    )
                )
        alarm = nights.filter(pl.col("cusum_alarm"))
        if alarm.height:
            first = alarm.row(0, named=True)
            alerts.append(
                _alert(
                    "mnf_change_point",
                    "warning",
                    first["night"],
                    alarm["night"][-1],
                    (first["mnf_lpm"] - (first["mnf_baseline_lpm"] or 0)) * 1440,
                    "CUSUM: aumento persistente della portata minima notturna rispetto alla baseline",
                )
            )

    # 2. nessuna pausa nelle 24h
    zw = zero_flow_windows(df)
    tables["zero_windows"] = zw
    for r in zw.iter_rows(named=True):
        if r["data_s"] > 0.6 * 86400 and r["longest_zero_window_s"] < cfg.zero_window_s:
            alerts.append(
                _alert(
                    "no_zero_flow_window",
                    "critical",
                    r["day"],
                    r["day"],
                    None,
                    f"Il flusso non si è mai fermato per {cfg.zero_window_s / 60:.0f} min "
                    f"(pausa max {r['longest_zero_window_s'] / 60:.1f} min)",
                )
            )

    # 3-4. flusso continuo e burst
    runs = continuous_runs(df)
    tables["continuous_runs"] = runs.filter(pl.col("duration_s") > 1800)
    # le portate basse sono gestite dal rilevatore di gocciolamento (evita allarmi doppi)
    for r in runs.filter(
        (pl.col("duration_s") > cfg.continuous_flow_alert_h * 3600) & (pl.col("mean_flow_lpm") > cfg.drip_max_flow_lpm)
    ).iter_rows(named=True):
        hours = r["duration_s"] / 3600
        loss = r["volume_l"] if hours < 24 else r["mean_flow_lpm"] * 1440
        alerts.append(
            _alert(
                "continuous_flow",
                "critical" if hours >= 6 else "warning",
                r["start"],
                r["end"],
                loss,
                f"Flusso ininterrotto per {hours:.1f} h a {r['mean_flow_lpm']:.2f} l/min, {r['volume_l']:.0f} l "
                "(rubinetto dimenticato, irrigazione, rottura?)",
            )
        )
    burst = continuous_runs(df, min_flow=cfg.burst_flow_lpm, max_pause_s=5).filter(
        pl.col("duration_s") >= cfg.burst_min_duration_s
    )
    for r in burst.iter_rows(named=True):
        alerts.append(
            _alert(
                "burst",
                "critical",
                r["start"],
                r["end"],
                None,
                f"Portata {r['mean_flow_lpm']:.1f} l/min per {r['duration_s']:.0f} s",
            )
        )
    if uses.height and "end_use" in uses.columns:
        long_ev = uses.filter(
            (pl.col("duration_s") > cfg.long_event_s)
            & ~pl.col("end_use").is_in(list(cfg.long_event_exclude))
            & (pl.col("plateau_flow_lpm") > cfg.drip_max_flow_lpm)
        )
        for r in long_ev.iter_rows(named=True):
            alerts.append(
                _alert(
                    "long_use",
                    "warning",
                    r["start"],
                    r["end"],
                    None,
                    f"Uso '{r['end_use']}' di {r['duration_s'] / 60:.0f} min ({r['volume_l']:.0f} l): "
                    "rubinetto dimenticato o perdita importante?",
                )
            )

    # 5. gocciolamento / bassa portata prolungata
    drips = runs.filter(
        (pl.col("duration_s") >= cfg.drip_min_duration_s) & (pl.col("mean_flow_lpm") <= cfg.drip_max_flow_lpm)
    )
    tables["low_flow_runs"] = drips
    for r in drips.iter_rows(named=True):
        # perdita = acqua realmente persa nell'episodio (non l'estrapolazione a 24 h di pochi minuti);
        # gravità dalla durata: un flusso basso che dura ore non è un uso umano
        hours = r["duration_s"] / 3600
        loss = r["volume_l"] if hours < 24 else r["mean_flow_lpm"] * 1440
        severity = "critical" if hours >= 6 else "warning" if hours >= 2 else "info"
        alerts.append(
            _alert(
                "low_flow_leak",
                severity,
                r["start"],
                r["end"],
                loss,
                f"Bassa portata costante {r['mean_flow_lpm']:.2f} l/min per {hours:.1f} h, "
                f"{r['volume_l']:.0f} l persi (gocciolamento, WC che scarica in tazza, valvola)",
            )
        )

    # 6. WC phantom flush
    ph = toilet_phantom_refills(uses, cfg)
    tables["toilet_phantom"] = ph
    for r in ph.iter_rows(named=True):
        alerts.append(
            _alert(
                "toilet_flapper_leak",
                _loss_severity(r["est_loss_l_day"]),
                r["start"],
                r["end"],
                r["est_loss_l_day"],
                f"{r['refills']} rabbocchi regolari ogni {r['median_interval_min']:.0f} min "
                f"da {r['mean_volume_l']:.2f} l: guarnizione cassetta WC",
            )
        )

    # 7. sotto-soglia
    sub = subthreshold_volume(df, cfg)
    tables["subthreshold"] = sub
    for r in sub.iter_rows(named=True):
        if r["observed_s"] > 4 * 3600 and r["hidden_l_per_day"] >= cfg.subthreshold_min_l_per_day:
            alerts.append(
                _alert(
                    "subthreshold_leak",
                    _loss_severity(r["hidden_l_per_day"]),
                    r["day"],
                    r["day"],
                    r["hidden_l_per_day"],
                    f"Il contatore avanza di {r['hidden_volume_l']:.2f} l con flussimetro a 0 "
                    f"({r['hidden_increments']} incrementi): perdita sotto soglia",
                )
            )

    # 8. tenuta in pressione
    pd_ = pressure_decay_tests(df, cfg)
    tables["pressure_decay"] = pd_
    for r in pd_.iter_rows(named=True):
        # serve un calo netto: la pendenza da sola è sensibile ai transitori di chiusura
        if r["decay_mbar_min"] >= cfg.pressure_decay_alert_mbar_min and r["p_end_mbar"] < r["p_start_mbar"] - 50:
            alerts.append(
                _alert(
                    "pressure_decay",
                    "warning",
                    r["start"],
                    r["end"],
                    None,
                    f"Valvola chiusa: pressione in calo di {r['decay_mbar_min']:.0f} mbar/min "
                    f"({r['p_start_mbar']:.0f} -> {r['p_end_mbar']:.0f} mbar)",
                )
            )

    alerts = _merge_daily_episodes(alerts)
    schema = {
        "type": pl.Utf8,
        "severity": pl.Utf8,
        "start": pl.Utf8,
        "end": pl.Utf8,
        "est_loss_l_day": pl.Float64,
        "evidence": pl.Utf8,
    }
    if alerts:
        al = pl.DataFrame([{**a, "start": str(a["start"]), "end": str(a["end"])} for a in alerts], schema=schema)
        al = (
            al.with_columns(_s=pl.col("severity").replace_strict(SEVERITY_ORDER, default=0))
            .sort(["_s", "start"], descending=[True, False])
            .drop("_s")
        )
    else:
        al = pl.DataFrame(schema=schema)
    return al, tables

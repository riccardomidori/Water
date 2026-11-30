"""Generatore di tracce sintetiche con ground truth, per test e taratura.

Riproduce le caratteristiche osservate sui sensori Eltek reali: campionamento ~1.2 s con
campioni persi, flusso filtrato (EMA) e quantizzato a 0.01 l/min, pressione statica
~4.3 bar con caduta dinamica k*Q^2 per punto di prelievo, temperatura intera, contatore
con il bug di formattazione dei millilitri. Gli usi possono sovrapporsi.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl

FIXTURE_K = {"doccia": 14.0, "wc": 9.0, "rubinetto": 30.0, "rubinetto_prolungato": 25.0,
             "lavatrice": 18.0, "lavastoviglie": 40.0, "bidet": 22.0, "leak": 0.0}


def _shape(kind: str, rng: np.random.Generator) -> np.ndarray:
    """Profilo di portata a 1 Hz (l/min) di un singolo uso."""
    if kind == "doccia":
        n = int(rng.lognormal(np.log(420), 0.35))
        q = np.full(n, rng.normal(7.5, 1.0))
        q[:6] = np.linspace(1, q[0], 6)
        q += np.cumsum(rng.normal(0, 0.03, n)).clip(-1, 1)
        if rng.random() < 0.4:  # pausa insaponatura
            a = int(n * rng.uniform(0.3, 0.6))
            q[a:a + int(rng.uniform(5, 6))] = 0
        return q.clip(0)
    if kind == "wc":
        n = int(rng.normal(70, 10))
        peak = rng.normal(7.5, 0.4)
        q = np.full(n, peak)
        q[:3] = np.linspace(2, peak, 3)
        tail = int(n * 0.25)
        q[-tail:] = np.linspace(peak, 0.4 * peak, tail)
        return q
    if kind == "rubinetto":
        n = int(rng.lognormal(np.log(12), 0.7)) + 2
        return np.full(n, rng.uniform(2.0, 6.0))
    if kind == "bidet":
        n = int(rng.normal(70, 15))
        return np.full(n, rng.uniform(3.0, 5.0))
    if kind == "rubinetto_prolungato":
        n = int(rng.lognormal(np.log(240), 0.4))
        q = np.zeros(n)
        i = 0
        while i < n:
            on = int(rng.uniform(10, 40))
            q[i:i + on] = rng.uniform(2.5, 6.0)
            i += on + int(rng.uniform(1, 6))
        return q
    raise ValueError(kind)


def _appliance(kind: str, rng: np.random.Generator) -> list[tuple[int, np.ndarray]]:
    """Lista (offset_s, profilo) dei riempimenti di un ciclo."""
    if kind == "lavatrice":
        fills, rate, vol, spacing = rng.integers(7, 11), rng.normal(6.0, 0.3), (8, 13), (180, 720)
    else:
        fills, rate, vol, spacing = rng.integers(4, 6), rng.normal(3.0, 0.2), (2.0, 3.5), (300, 1200)
    out, t = [], 0
    for _ in range(fills):
        v = rng.uniform(*vol)
        n = int(v / rate * 60)
        q = np.full(n, rate)
        q[:2] = rate * 0.5
        out.append((t, q))
        t += n + int(rng.uniform(*spacing))
    return out


def generate(days: int = 14, start: dt.datetime = dt.datetime(2026, 3, 2), occupants: int = 2,
             seed: int = 0, drip_lpm: float = 0.0, flapper_every_min: float | None = None,
             leak_start_day: int | None = None, continuous_leak_lpm: float = 0.0,
             sampling_s: float = 1.22, drop_prob: float = 0.03) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Ritorna (dataframe con colonne standard del sensore, ground truth degli usi)."""
    rng = np.random.default_rng(seed)
    N = days * 86400
    q = np.zeros(N)
    kres = np.zeros(N)  # resistenza idraulica "attiva" per la pressione
    truth = []

    def add(kind, t0, prof):
        t0 = int(t0)
        if t0 < 0 or t0 + len(prof) >= N:
            return
        q[t0:t0 + len(prof)] += prof
        kres[t0:t0 + len(prof)] = np.maximum(kres[t0:t0 + len(prof)], FIXTURE_K.get(kind, 20))
        truth.append({"label": kind, "start": start + dt.timedelta(seconds=t0),
                      "end": start + dt.timedelta(seconds=t0 + len(prof)), "volume_l": float(prof.sum() / 60)})

    for d in range(days):
        base = d * 86400
        for _ in range(occupants):
            wake = rng.normal(7 * 3600, 1800)
            add("wc", base + wake, _shape("wc", rng))
            add("rubinetto", base + wake + rng.uniform(60, 200), _shape("rubinetto", rng))
            if rng.random() < 0.6:
                add("doccia", base + wake + rng.uniform(300, 900), _shape("doccia", rng))
            elif rng.random() < 0.7:
                add("doccia", base + rng.normal(21 * 3600, 2400), _shape("doccia", rng))
            if rng.random() < 0.5:
                add("bidet", base + rng.normal(22.5 * 3600, 1800), _shape("bidet", rng))
            for _ in range(rng.poisson(3)):
                add("wc", base + rng.uniform(9, 23) * 3600, _shape("wc", rng))
            for _ in range(rng.poisson(7)):
                add("rubinetto", base + rng.uniform(7, 23.5) * 3600, _shape("rubinetto", rng))
        add("rubinetto_prolungato", base + rng.normal(20.5 * 3600, 1200), _shape("rubinetto_prolungato", rng))
        if rng.random() < 0.4:
            t0 = base + rng.uniform(9, 19) * 3600
            for off, prof in _appliance("lavatrice", rng):
                add("lavatrice", t0 + off, prof)
        if rng.random() < 0.3:
            t0 = base + rng.uniform(13, 22) * 3600
            for off, prof in _appliance("lavastoviglie", rng):
                add("lavastoviglie", t0 + off, prof)

    leak_from = (leak_start_day or 0) * 86400
    if drip_lpm > 0:
        q[leak_from:] += drip_lpm
        truth.append({"label": "leak_drip", "start": start + dt.timedelta(seconds=leak_from),
                      "end": start + dt.timedelta(seconds=N), "volume_l": drip_lpm * (N - leak_from) / 60})
    if continuous_leak_lpm > 0:
        q[leak_from:] += continuous_leak_lpm
        truth.append({"label": "leak_continuous", "start": start + dt.timedelta(seconds=leak_from),
                      "end": start + dt.timedelta(seconds=N), "volume_l": continuous_leak_lpm * (N - leak_from) / 60})
    if flapper_every_min:
        t = leak_from
        while t < N - 100:
            prof = np.full(int(rng.normal(25, 2)), 1.6)
            q[t:t + len(prof)] += prof
            truth.append({"label": "leak_flapper", "start": start + dt.timedelta(seconds=t),
                          "end": start + dt.timedelta(seconds=t + len(prof)), "volume_l": float(prof.sum() / 60)})
            t += int(rng.normal(flapper_every_min * 60, flapper_every_min * 3))

    # ---- sensore: EMA, quantizzazione, campionamento irregolare
    ema = np.empty(N)
    acc = 0.0
    for i in range(N):
        acc = 0.55 * q[i] + 0.45 * acc if q[i] > 0 or acc > 0.02 else 0.0
        ema[i] = acc
    reported = np.round(ema, 2)
    reported[reported < 0.05] = 0.0  # soglia minima del flussimetro: il gocciolio fine è invisibile
    vol_true = np.cumsum(q) / 60.0 + 30000.0
    times = np.cumsum(rng.normal(sampling_s, 0.06, int(N / sampling_s) + 10))
    times = times[times < N - 1]
    keep = rng.random(times.size) > drop_prob
    times = times[keep]
    idx = times.astype(int)
    diurnal = 4300 + 120 * np.sin(2 * np.pi * (idx % 86400) / 86400)
    pressure = diurnal - kres[idx] * ema[idx] ** 2 + rng.normal(0, 12, idx.size)
    pressure[rng.random(idx.size) < 0.0005] = 2147483647  # codice errore firmware
    temp = np.round(15 - np.clip(ema[idx], 0, 8) * 0.25 + rng.normal(0, 0.3, idx.size))
    vol = np.round(vol_true[idx], 3)
    ip = np.floor(vol)
    ml = np.rint((vol - ip) * 1000).astype(int)
    buggy = np.array([float(f"{int(a)}.{m}") for a, m in zip(ip, ml)])  # bug: niente zero-padding
    df = pl.DataFrame({
        "date": [start + dt.timedelta(seconds=float(s)) for s in times],
        "flow": reported[idx], "volume": buggy, "water_temp": temp, "pressure": pressure,
        "ambient_temp": np.full(idx.size, 18.0), "valve_state": np.full(idx.size, 3),
    }).with_columns(pl.col("date").cast(pl.Datetime("us")))
    gt = pl.DataFrame(truth).with_columns(pl.col("start", "end").cast(pl.Datetime("us"))).sort("start")
    return df, gt

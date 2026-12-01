"""Generatore di tracce sintetiche con ground truth, per test, taratura e simulazioni.

Riproduce le caratteristiche osservate sui sensori Eltek reali: campionamento ~1.2 s con
campioni persi, flusso filtrato (EMA) e quantizzato a 0.01 l/min con soglia 0.05 l/min,
pressione statica ~4.3 bar con caduta dinamica k*Q^2 per punto di prelievo, contatore con
il bug di formattazione dei millilitri, codici di errore 2^31-1. Gli usi possono sovrapporsi.

Ogni abitazione è descritta da un :class:`HouseholdProfile` (cassette, portate, abitudini):
``HouseholdProfile.random`` genera case diverse tra loro, incluse quelle "difficili" viste
nei dati reali (cassette da 2-3 l a doppio tasto, rubinetti con portata limitata uguale
alla doccia, docce brevi e interrotte).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import numpy as np
import polars as pl
from scipy.signal import lfilter


@dataclass
class Toilet:
    """Cassetta WC: volume pieno/ridotto (doppio tasto) e portata di riempimento."""

    full_l: float = 8.0
    half_l: float | None = None
    flow_lpm: float = 7.5
    k: float = 9.0


@dataclass
class HouseholdProfile:
    """Parametri di un'abitazione sintetica."""

    occupants: int = 2
    toilets: list[Toilet] = field(default_factory=lambda: [Toilet()])
    shower_flow_lpm: float = 7.5
    shower_duration_s: float = 420.0
    shower_interrupt_prob: float = 0.4
    tap_flow: tuple[float, float] = (2.0, 6.0)
    has_bidet: bool = True
    has_dishwasher: bool = True
    washer_flow_lpm: float = 6.0
    k: dict[str, float] = field(
        default_factory=lambda: {
            "doccia": 14.0,
            "rubinetto": 30.0,
            "rubinetto_prolungato": 25.0,
            "lavatrice": 18.0,
            "lavastoviglie": 40.0,
            "bidet": 22.0,
        }
    )

    @classmethod
    def random(cls, rng: np.random.Generator) -> HouseholdProfile:
        """Abitazione casuale ma plausibile.

        Args:
            rng: Generatore casuale.

        Returns:
            Profilo con 1-4 occupanti, 1-2 cassette (70% a doppio tasto), portate e abitudini variabili.
        """
        flow_limited = rng.random() < 0.3  # tutti i rubinetti ~ stessa portata (come EWCA30196)
        toilets = []
        for _ in range(int(rng.integers(1, 3))):
            full = float(rng.uniform(3.0, 9.0))
            toilets.append(
                Toilet(
                    full_l=full,
                    half_l=full * float(rng.uniform(0.45, 0.6)) if rng.random() < 0.7 else None,
                    flow_lpm=float(rng.uniform(5.0, 9.0)),
                    k=float(rng.uniform(5, 20)),
                )
            )
        shower_flow = float(rng.uniform(4.5, 10.0))
        return cls(
            occupants=int(rng.integers(1, 5)),
            toilets=toilets,
            shower_flow_lpm=shower_flow,
            shower_duration_s=float(rng.uniform(150, 540)),
            shower_interrupt_prob=float(rng.uniform(0.0, 0.7)),
            tap_flow=(shower_flow * 0.85, shower_flow * 1.1) if flow_limited else (2.0, 6.0),
            has_bidet=bool(rng.random() < 0.8),
            has_dishwasher=bool(rng.random() < 0.6),
            washer_flow_lpm=float(rng.uniform(4.5, 9.0)),
            k={name: float(rng.uniform(8, 60)) for name in cls().k},
        )


def _shape(kind: str, rng: np.random.Generator, hp: HouseholdProfile) -> tuple[np.ndarray, float]:
    """Profilo di portata a 1 Hz (l/min) di un singolo uso e la sua resistenza idraulica."""
    if kind == "doccia":
        n = max(60, int(rng.lognormal(np.log(hp.shower_duration_s), 0.35)))
        q = np.full(n, rng.normal(hp.shower_flow_lpm, 0.4))
        q[:6] = np.linspace(1, q[0], 6)
        q += np.cumsum(rng.normal(0, 0.03, n)).clip(-1, 1)
        if rng.random() < hp.shower_interrupt_prob:  # acqua chiusa mentre ci si insapona
            a = int(n * rng.uniform(0.3, 0.6))
            pause = int(rng.uniform(5, 90))
            q = np.r_[q[:a], np.zeros(pause), q[a:]]
        return q.clip(0), hp.k["doccia"]
    if kind == "wc":
        t = hp.toilets[int(rng.integers(len(hp.toilets)))]
        vol = t.half_l if (t.half_l and rng.random() < 0.5) else t.full_l
        peak = rng.normal(t.flow_lpm, 0.2)
        n = max(10, int(vol / peak * 60 / 0.85))
        q = np.full(n, peak)
        q[:3] = np.linspace(2, peak, 3)
        tail = max(2, int(n * 0.25))
        q[-tail:] = np.linspace(peak, 0.4 * peak, tail)
        return q, t.k
    if kind == "rubinetto":
        n = int(rng.lognormal(np.log(12), 0.7)) + 2
        return np.full(n, rng.uniform(*hp.tap_flow)), hp.k["rubinetto"]
    if kind == "bidet":
        n = int(rng.normal(70, 15))
        return np.full(max(n, 15), rng.uniform(3.0, 5.0)), hp.k["bidet"]
    if kind == "rubinetto_prolungato":
        n = int(rng.lognormal(np.log(240), 0.4))
        q = np.zeros(n)
        i = 0
        while i < n:
            on = int(rng.uniform(10, 40))
            q[i : i + on] = rng.uniform(*hp.tap_flow)
            i += on + int(rng.uniform(1, 6))
        return q, hp.k["rubinetto_prolungato"]
    raise ValueError(kind)


def _appliance(kind: str, rng: np.random.Generator, hp: HouseholdProfile) -> list[tuple[int, np.ndarray]]:
    """Lista (offset_s, profilo) dei riempimenti di un ciclo."""
    if kind == "lavatrice":
        fills, rate, vol, spacing = rng.integers(7, 11), rng.normal(hp.washer_flow_lpm, 0.2), (8, 13), (180, 720)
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


def generate(
    days: int = 14,
    start: dt.datetime = dt.datetime(2026, 3, 2),
    occupants: int | None = None,
    seed: int = 0,
    drip_lpm: float = 0.0,
    flapper_every_min: float | None = None,
    leak_start_day: int | None = None,
    continuous_leak_lpm: float = 0.0,
    sampling_s: float = 1.22,
    drop_prob: float = 0.03,
    profile: HouseholdProfile | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Genera una traccia del sensore con la ground truth degli usi.

    Args:
        days: Giorni simulati.
        start: Istante iniziale.
        occupants: Occupanti (prevale sul profilo se indicato).
        seed: Seme casuale.
        drip_lpm: Gocciolamento continuo (sotto la soglia del flussimetro se < 0.05).
        flapper_every_min: Periodo dei rabbocchi della cassetta che perde (``None`` = nessuna).
        leak_start_day: Giorno di inizio delle perdite.
        continuous_leak_lpm: Perdita continua visibile al flussimetro.
        sampling_s: Passo medio di campionamento.
        drop_prob: Probabilità di perdere un campione.
        profile: Abitazione; default = profilo standard (cassetta 8 l, doccia 7.5 l/min).

    Returns:
        DataFrame con le colonne standard del sensore e ground truth (``label, start, end, volume_l``).
    """
    rng = np.random.default_rng(seed)
    hp = profile or HouseholdProfile()
    n_occ = occupants or hp.occupants
    N = days * 86400
    q = np.zeros(N)
    kres = np.zeros(N)  # resistenza idraulica "attiva" per la pressione
    truth = []

    def add(kind: str, t0: float, prof: np.ndarray, k: float) -> None:
        t0 = int(t0)
        if t0 < 0 or t0 + len(prof) >= N:
            return
        q[t0 : t0 + len(prof)] += prof
        kres[t0 : t0 + len(prof)] = np.maximum(kres[t0 : t0 + len(prof)], k)
        truth.append(
            {
                "label": kind,
                "start": start + dt.timedelta(seconds=t0),
                "end": start + dt.timedelta(seconds=t0 + len(prof)),
                "volume_l": float(prof.sum() / 60),
            }
        )

    def use(kind: str, t0: float) -> None:
        prof, k = _shape(kind, rng, hp)
        add(kind, t0, prof, k)

    for d in range(days):
        base = d * 86400
        for _ in range(n_occ):
            wake = rng.normal(7 * 3600, 1800)
            use("wc", base + wake)
            use("rubinetto", base + wake + rng.uniform(60, 200))
            if rng.random() < 0.6:
                use("doccia", base + wake + rng.uniform(300, 900))
            elif rng.random() < 0.7:
                use("doccia", base + rng.normal(21 * 3600, 2400))
            if hp.has_bidet and rng.random() < 0.5:
                use("bidet", base + rng.normal(22.5 * 3600, 1800))
            for _ in range(rng.poisson(3)):
                use("wc", base + rng.uniform(9, 23) * 3600)
            for _ in range(rng.poisson(7)):
                use("rubinetto", base + rng.uniform(7, 23.5) * 3600)
        use("rubinetto_prolungato", base + rng.normal(20.5 * 3600, 1200))
        if rng.random() < 0.2 + 0.1 * n_occ:
            t0 = base + rng.uniform(9, 19) * 3600
            for off, prof in _appliance("lavatrice", rng, hp):
                add("lavatrice", t0 + off, prof, hp.k["lavatrice"])
        if hp.has_dishwasher and rng.random() < 0.3:
            t0 = base + rng.uniform(13, 22) * 3600
            for off, prof in _appliance("lavastoviglie", rng, hp):
                add("lavastoviglie", t0 + off, prof, hp.k["lavastoviglie"])

    leak_from = (leak_start_day or 0) * 86400
    t_leak = start + dt.timedelta(seconds=leak_from)
    t_end = start + dt.timedelta(seconds=N)
    if drip_lpm > 0:
        q[leak_from:] += drip_lpm
        truth.append({"label": "leak_drip", "start": t_leak, "end": t_end, "volume_l": drip_lpm * (N - leak_from) / 60})
    if continuous_leak_lpm > 0:
        q[leak_from:] += continuous_leak_lpm
        truth.append(
            {
                "label": "leak_continuous",
                "start": t_leak,
                "end": t_end,
                "volume_l": continuous_leak_lpm * (N - leak_from) / 60,
            }
        )
    if flapper_every_min:
        t = leak_from
        while t < N - 100:
            prof = np.full(int(rng.normal(25, 2)), 1.6)
            q[t : t + len(prof)] += prof
            truth.append(
                {
                    "label": "leak_flapper",
                    "start": start + dt.timedelta(seconds=t),
                    "end": start + dt.timedelta(seconds=t + len(prof)),
                    "volume_l": float(prof.sum() / 60),
                }
            )
            t += int(rng.normal(flapper_every_min * 60, flapper_every_min * 3))

    # ---- sensore: filtro EMA, quantizzazione con soglia, campionamento irregolare
    ema = lfilter([0.55], [1.0, -0.45], q)
    reported = np.round(ema, 2)
    reported[reported < 0.05] = 0.0  # soglia minima del flussimetro: il gocciolio fine è invisibile
    vol_true = np.cumsum(q) / 60.0 + 30000.0
    times = np.cumsum(rng.normal(sampling_s, 0.06, int(N / sampling_s) + 10))
    times = times[times < N - 1]
    times = times[rng.random(times.size) > drop_prob]
    idx = times.astype(int)
    diurnal = 4300 + 120 * np.sin(2 * np.pi * (idx % 86400) / 86400)
    pressure = diurnal - kres[idx] * ema[idx] ** 2 + rng.normal(0, 12, idx.size)
    pressure[rng.random(idx.size) < 0.0005] = 2147483647  # codice errore firmware
    temp = np.round(15 - np.clip(ema[idx], 0, 8) * 0.25 + rng.normal(0, 0.3, idx.size))
    vol = np.round(vol_true[idx], 3)
    ip = np.floor(vol)
    ml = np.rint((vol - ip) * 1000)
    # bug firmware: millilitri stampati senza zero-padding (99 mL -> ".99", 9 mL -> ".9")
    buggy = ip + np.where(ml < 10, ml / 10, np.where(ml < 100, ml / 100, ml / 1000))
    t0 = np.datetime64(start, "us")
    df = pl.DataFrame(
        {
            "date": t0 + (times * 1e6).astype("timedelta64[us]"),
            "flow": reported[idx],
            "volume": buggy,
            "water_temp": temp,
            "pressure": pressure,
            "ambient_temp": np.full(idx.size, 18.0),
            "valve_state": np.full(idx.size, 3),
        }
    ).with_columns(pl.col("date").cast(pl.Datetime("us")))
    gt = pl.DataFrame(truth).with_columns(pl.col("start", "end").cast(pl.Datetime("us"))).sort("start")
    return df, gt

"""Classificazione degli usi (end-use disaggregation).

Approccio ibrido in tre livelli, ispirato a Trace Wizard/REU2016 (template per fixture
tarati per abitazione), Autoflow (Nguyen et al. 2013-2015: regole fisiche + modelli
probabilistici + contesto temporale) e alla review di Cominola et al. (2015, 2018):

 1. **Contesto**: gli elettrodomestici (lavatrice/lavastoviglie) si riconoscono come
    *treni* di riempimenti a elettrovalvola con portata quasi identica tra loro.
 2. **Verosimiglianza fisica**: per ogni classe una distribuzione a priori (log-normale per
    volume/durata, normale per la portata di plateau) + termini di forma (variabilità,
    coda del galleggiante WC) + prior orario. Softmax -> probabilità per classe.
 3. **Adattamento all'abitazione** (EM semplificato): con gli usi classificati con alta
    confidenza si ristimano le distribuzioni per classe (lo sciacquone di una casa ha
    sempre lo stesso volume, la doccia sempre la stessa portata) e si aggiunge la
    resistenza idraulica k = dP/Q^2 come firma del punto di prelievo (HydroSense,
    Froehlich et al. 2009). Si riclassifica.
 4. **Opzionale supervisionato**: se ci sono etichette (diari), un gradient boosting
    impara la correzione sopra alle probabilità fisiche (stacking).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import polars as pl

from water.analysis.appliances import ApplianceReference, cycle_log_likelihood, load_reference
from water.core.config import ClassifierConfig

CLASSES = [
    "doccia",
    "vasca",
    "wc",
    "bidet",
    "rubinetto",
    "rubinetto_prolungato",
    "irrigazione",
    "lavatrice",
    "lavastoviglie",
    "flusso_basso_continuo",
    "altro",
]


@dataclass
class ClassPrior:
    vol_med_l: float
    vol_sigma: float  # deviazione std di log(volume)
    dur_med_s: float
    dur_sigma: float
    flow_mean: float
    flow_sd: float
    log_prior: float = 0.0
    vol_range: tuple[float, float] = (0.0, math.inf)  # vincoli fisici duri
    dur_range: tuple[float, float] = (0.0, math.inf)
    hour_weights: dict[tuple[int, int], float] = field(default_factory=dict)
    k_med: float | None = None  # resistenza idraulica appresa (mbar/(l/min)^2)
    k_sigma: float | None = None


def default_priors() -> dict[str, ClassPrior]:
    """Prior da letteratura (REU2016 DeOreo et al.; Beal & Stewart 2011 SEQREUS;
    Di Mauro et al. 2019 WEUSEDTO, Italia). Valori volutamente larghi: l'adattamento
    all'abitazione li restringe."""
    morning_evening = {(5, 10): 1.6, (18, 24): 1.4, (0, 5): 0.4, (10, 18): 0.7}
    daytime = {(8, 23): 1.3, (23, 24): 0.5, (0, 7): 0.3}
    return {
        "doccia": ClassPrior(40, 0.55, 420, 0.5, 7.5, 2.8, math.log(0.10), (8, 250), (90, 3600), morning_evening),
        "vasca": ClassPrior(110, 0.35, 600, 0.45, 11, 4, math.log(0.01), (50, 400), (180, 3600), {(18, 24): 1.5}),
        "wc": ClassPrior(6.5, 0.38, 70, 0.5, 6.5, 3.0, math.log(0.22), (1.5, 16), (12, 300)),
        "bidet": ClassPrior(
            3.5, 0.6, 80, 0.55, 4.5, 2.0, math.log(0.06), (0.8, 15), (20, 400), {(6, 10): 1.2, (20, 24): 1.3}
        ),
        "rubinetto": ClassPrior(0.6, 0.9, 15, 0.8, 3.5, 2.2, math.log(0.40), (0, 6), (0, 120), daytime),
        "rubinetto_prolungato": ClassPrior(8, 0.7, 200, 0.6, 4.0, 2.5, math.log(0.12), (1, 120), (60, 2700), daytime),
        "irrigazione": ClassPrior(
            150,
            0.8,
            1500,
            0.6,
            12,
            6,
            math.log(0.01),
            (30, 3000),
            (600, 14400),
            {(5, 9): 1.8, (19, 23): 1.8, (10, 18): 0.5},
        ),
        "flusso_basso_continuo": ClassPrior(10, 1.2, 3600, 1.0, 0.3, 0.3, math.log(0.01), (0, 2000), (900, math.inf)),
        "altro": ClassPrior(5, 2.0, 120, 2.0, 5, 8, math.log(0.02)),
    }


def _norm_logpdf(x, mu, sd):
    return -0.5 * ((x - mu) / sd) ** 2 - np.log(sd)


def _hour_factor(hours: np.ndarray, weights: dict) -> np.ndarray:
    f = np.ones_like(hours, dtype=float)
    for (a, b), w in weights.items():
        f = np.where((hours >= a) & (hours < b), w, f)
    return np.log(f)


# ----------------------------------------------------------------------------- elettrodomestici
def _washer_satellites(
    uses: pl.DataFrame, anchors: list[int], excluded: np.ndarray, cfg: ClassifierConfig
) -> list[int]:
    """Rabbocchi e risciacqui brevi di un ciclo di lavatrice.

    Le lavatrici moderne fanno un riempimento grande per fase e poi rabbocchi da 1-2 l e
    risciacqui a impulsi da 2-5 l, tutti dalla stessa elettrovalvola (stessa portata). Fonte:
    lavatrice misurata del dataset WEUSEDTO (Napoli).

    Args:
        uses: Usi scomposti.
        anchors: Indici dei riempimenti grandi del ciclo.
        excluded: Usi già assegnati o candidati riempimenti grandi.
        cfg: Parametri del classificatore.

    Returns:
        Indici dei satelliti, ordinati.
    """
    t = uses["start"].to_numpy().astype("datetime64[s]").astype(np.int64)
    vol = uses["volume_l"].to_numpy()
    dur = uses["duration_s"].to_numpy()
    flow = uses["plateau_flow_lpm"].to_numpy()
    cv = uses["plateau_cv"].to_numpy()
    q = float(np.median(flow[anchors]))
    lo, hi = t[anchors[0]], t[anchors[-1]] + cfg.appliance_satellite_window_s
    m = (
        (t >= lo)
        & (t <= hi)
        & ~excluded
        & (vol >= 0.5)
        & (vol <= 6.0)
        & (dur >= 4)
        & (dur <= 60)
        & (cv < 0.15)
        & (np.abs(flow - q) / q <= cfg.appliance_satellite_flow_tol)
    )
    return np.flatnonzero(m).tolist()


def detect_appliance_cycles(
    uses: pl.DataFrame,
    cfg: ClassifierConfig,
    fixtures: dict[str, bool] | None = None,
    reference: ApplianceReference | None = None,
) -> pl.DataFrame:
    """Marca i riempimenti appartenenti a cicli di lavatrice/lavastoviglie.

    Un ciclo è una sequenza di >= ``appliance_min_fills`` riempimenti a elettrovalvola con
    portata quasi identica (±12%), distanti meno di ``appliance_max_gap_s``, in meno di
    ``appliance_max_cycle_s``. Lavatrice: riempimenti voluminosi (3.5-25 l, >= 40 s, almeno
    uno >= 6 l). Lavastoviglie: riempimenti piccoli (1-6 l) a < 4.5 l/min, simili tra loro.

    Se è disponibile il riferimento elettrico (``water.analysis.appliances``), ogni ciclo
    candidato deve avere un'ora di avvio e una durata plausibili per quel dispositivo
    (log-verosimiglianza >= ``appliance_min_loglik``) e in un giorno si tengono al massimo i
    cicli del 95° percentile osservato sul dataset elettrico, preferendo i più plausibili.
    Gli elettrodomestici assenti secondo il questionario (``fixtures``) non vengono cercati.

    Args:
        uses: Usi scomposti (output di ``build_uses``).
        cfg: Parametri del classificatore.
        fixtures: Presenza degli elettrodomestici (``{"lavastoviglie": False}`` = non cercarla).
        reference: Riferimento elettrico; default quello salvato nel pacchetto.

    Returns:
        ``uses`` con ``appliance_cycle``, ``appliance_kind`` e ``appliance_loglik``.
    """
    reference = reference if reference is not None else load_reference()
    n = uses.height
    cyc = np.full(n, -1)
    kind = np.array([None] * n, dtype=object)
    score = np.full(n, np.nan)
    if n == 0:
        return uses.with_columns(
            appliance_cycle=pl.lit(None, pl.Int64),
            appliance_kind=pl.lit(None, pl.Utf8),
            appliance_loglik=pl.lit(None, pl.Float64),
        )
    t = uses["start"].to_numpy().astype("datetime64[s]").astype(np.int64)
    vol = uses["volume_l"].to_numpy()
    dur = uses["duration_s"].to_numpy()
    flow = uses["plateau_flow_lpm"].to_numpy()
    cv = uses["plateau_cv"].to_numpy()
    tail = uses["tail_ratio"].to_numpy()
    used = np.zeros(n, dtype=bool)
    cycle_id = 0
    # Candidati specifici per tipo. Lavatrice: riempimenti lunghi e voluminosi (3.5-25 l,
    # >= 40 s) con volumi diversi tra prelavaggio/lavaggio/risciacqui. Lavastoviglie: piccoli
    # (1-6 l), a portata limitata dal riduttore interno (< 4.5 l/min) e simili tra loro.
    # In case con portata limitata (tutti i rubinetti ~ stessa portata) la sola costanza della
    # portata non basta: servono anche durata/volume tipici del riempimento.
    specs = [
        ("lavatrice", (vol >= 3.5) & (vol <= 25) & (dur >= 40) & (dur <= 400) & (cv < 0.15) & (flow > 2.0), 9.9, 6.0),
        (
            "lavastoviglie",
            (vol >= 1.0) & (vol <= 6) & (dur >= 25) & (dur <= 240) & (cv < 0.12) & (flow > 1.0) & (flow < 4.5),
            0.35,
            0.0,
        ),
    ]
    accepted: list[tuple[str, list[int], float]] = []
    for kind_name, cand, max_vol_cv, min_max_vol in specs:
        if fixtures and fixtures.get(kind_name) is False:
            continue
        dev_ref = reference.devices.get(kind_name) if reference else None
        ci = np.flatnonzero(cand & ~used)
        for s0 in ci:
            if used[s0]:
                continue
            members = [s0]
            ref = flow[s0]
            for j in ci[ci > s0]:
                if used[j]:
                    continue
                if t[j] - t[members[-1]] > cfg.appliance_max_gap_s or t[j] - t[s0] > cfg.appliance_max_cycle_s:
                    break
                if abs(flow[j] - ref) / ref <= 0.2:
                    members.append(j)
                    ref = float(np.median(flow[members]))
            satellites: list[int] = []
            if kind_name == "lavatrice" and cfg.appliance_satellite_window_s > 0 and len(members) >= 2:
                satellites = _washer_satellites(uses, members, used | cand, cfg)
            if len(members) < cfg.appliance_min_fills and not (len(members) >= 2 and len(satellites) >= 2):
                continue
            span = max(t[members[-1]], max((t[i] for i in satellites), default=0)) - t[members[0]]
            mf, dv = flow[members], vol[members]
            if span < 15 * 60 or np.std(mf) / np.mean(mf) > 0.12:
                continue
            if np.std(dv) / np.mean(dv) > max_vol_cv or dv.max() < min_max_vol:
                continue
            # l'elettrovalvola chiude di colpo; il galleggiante della cassetta WC chiude piano
            # (coda di portata decrescente): treni di scarichi WC non sono cicli di lavatrice
            if kind_name == "lavatrice" and np.median(tail[members]) < cfg.appliance_min_tail_ratio:
                continue
            ll = 0.0
            if dev_ref is not None:
                ll = cycle_log_likelihood(dev_ref, int(t[members[0]] % 86400 // 3600), span / 60)
                if ll < cfg.appliance_min_loglik:
                    continue
            members = sorted(members + satellites)
            for m in members:
                used[m] = True
            accepted.append((kind_name, members, ll))
    # al massimo i cicli/giorno del 95° percentile elettrico, tenendo i più plausibili
    if reference is not None:
        by_day: dict[tuple[str, int], list[int]] = {}
        for i, (k, members, _) in enumerate(accepted):
            by_day.setdefault((k, int(t[members[0]] // 86400)), []).append(i)
        drop: set[int] = set()
        for (k, _), idx in by_day.items():
            cap = int(reference.devices[k].cycles_per_day["p95"]) if k in reference.devices else len(idx)
            if len(idx) > cap:
                drop.update(sorted(idx, key=lambda i: accepted[i][2])[: len(idx) - cap])
        accepted = [a for i, a in enumerate(accepted) if i not in drop]
    for cycle_id, (kind_name, members, ll) in enumerate(accepted):
        for m in members:
            cyc[m] = cycle_id
            kind[m] = kind_name
            score[m] = ll
    return uses.with_columns(
        appliance_cycle=pl.Series(cyc).replace(-1, None).cast(pl.Int64),
        appliance_kind=pl.Series(kind.tolist(), dtype=pl.Utf8),
        appliance_loglik=pl.Series(score),
    )


# ----------------------------------------------------------------------------- template di fixture
def mine_fixture_templates(uses: pl.DataFrame, min_samples: int | None = None) -> pl.DataFrame:
    """Scopre i "template" ricorrenti dell'abitazione.

    I dispositivi a volume controllato (cassetta WC, elettrovalvole) producono prelievi quasi
    identici (stesso volume, durata e portata), mentre gli usi manuali variano ogni volta.
    Un clustering stretto (DBSCAN su log-volume, log-durata, portata) trova queste "copie":
    è l'equivalente automatico dei template per abitazione usati in Trace Wizard/REU.

    Args:
        uses: Usi con ``appliance_kind`` (output di :func:`detect_appliance_cycles`).
        min_samples: Copie minime per un template (default: metà dei giorni, almeno 4).

    Returns:
        ``uses`` con ``template_id``, ``template_kind`` in {cassetta, elettrodomestico, null}
        e ``cistern_distance`` (distanza dalla cassetta più simile).
    """
    from sklearn.cluster import DBSCAN

    n = uses.height
    tid = np.full(n, -1)
    tkind = np.array([None] * n, dtype=object)

    cist_dist = np.full(n, np.inf)

    def done() -> pl.DataFrame:
        return uses.with_columns(
            template_id=pl.Series(tid).replace(-1, None).cast(pl.Int64),
            template_kind=pl.Series(tkind.tolist(), dtype=pl.Utf8),
            cistern_distance=pl.Series(cist_dist),
        )

    if n < 10:
        return done()
    vol = uses["volume_l"].to_numpy()
    dur = uses["duration_s"].to_numpy()
    flow = uses["plateau_flow_lpm"].to_numpy()
    cv = uses["plateau_cv"].to_numpy()
    ov = uses["overlapped"].to_numpy()
    app = uses["appliance_kind"].to_numpy() if "appliance_kind" in uses.columns else np.array([None] * n)
    t = uses["start"].to_numpy().astype("datetime64[s]").astype(np.int64)
    days = max((t.max() - t.min()) / 86400.0, 1.0)
    cand = np.flatnonzero((vol >= 1.2) & (vol <= 20) & (dur >= 8) & (cv < 0.2) & ~ov)
    if cand.size < 10:
        return done()
    X = np.c_[np.log(vol[cand]) / 0.10, np.log(dur[cand]) / 0.12, flow[cand] / 0.4]
    ms = min_samples or max(4, round(0.5 * days))
    lab = DBSCAN(eps=1.0, min_samples=ms).fit_predict(X)
    app_t = t[np.array([a is not None for a in app])]
    for c in set(lab.tolist()) - {-1}:
        mem = cand[lab == c]
        v, d, ts = vol[mem], dur[mem], t[mem]
        if np.std(v) / np.mean(v) > 0.18:
            continue
        near_app = float(np.mean([np.any(np.abs(app_t - x) < 90 * 60) for x in ts])) if app_t.size else 0.0
        hours = len(set(((ts % 86400) // 3600).tolist()))
        if near_app >= 0.85:
            k = "elettrodomestico"  # copie che compaiono (quasi) solo durante i cicli
        elif near_app >= 0.5:
            continue  # ambiguo: né cassetta né elettrodomestico
        elif 1.5 <= np.median(v) <= 13 and 10 <= np.median(d) <= 200 and hours >= 3:
            k = "cassetta"  # ricorrente a ogni ora del giorno: sciacquone
        else:
            continue
        tid[mem] = c
        tkind[mem] = k
        if k == "cassetta":
            # distanza (nello spazio scalato) di ogni uso dal centroide della cassetta: serve a
            # riconoscere scarichi parziali/sovrapposti della stessa cassetta
            cen = np.median(X[lab == c], axis=0)
            Xa = np.c_[np.log(np.clip(vol, 1e-3, None)) / 0.10, np.log(np.clip(dur, 1, None)) / 0.12, flow / 0.4]
            cist_dist = np.minimum(cist_dist, np.sqrt(((Xa - cen) ** 2).sum(axis=1)))
            # doppio tasto: lo stesso galleggiante riempie con la stessa portata e lo stesso tempo
            # per litro, anche se lo scarico pieno ha un volume diverso da quello ridotto
            vc, dc, fc = float(np.median(v)), float(np.median(d)), float(np.median(flow[mem]))
            same_valve = np.sqrt(
                ((flow - fc) / 0.4) ** 2
                + ((np.log(np.clip(dur, 1, None) / np.clip(vol, 1e-3, None)) - np.log(dc / vc)) / 0.15) ** 2
            )
            dual = (vol >= 0.6 * vc) & (vol <= 2.5 * vc)
            cist_dist = np.where(dual, np.minimum(cist_dist, same_valve), cist_dist)
    return done()


# ----------------------------------------------------------------------------- scoring fisico
class PhysicalEndUseClassifier:
    def __init__(
        self,
        cfg: ClassifierConfig | None = None,
        priors: dict[str, ClassPrior] | None = None,
        fixtures: dict[str, bool] | None = None,
    ) -> None:
        self.cfg = cfg or ClassifierConfig()
        self.priors = priors or default_priors()
        self.fixtures = fixtures
        # fixtures presenti in casa (dal questionario "Descrizione utenza"): False = escludi classe
        if fixtures:
            for name, present in fixtures.items():
                if not present and name in self.priors:
                    self.priors.pop(name)
        self.learned: dict[str, ClassPrior] = {}

    # log-verosimiglianze [n_uses, n_classes]
    def _scores(self, uses: pl.DataFrame, priors: dict[str, ClassPrior]) -> tuple[list[str], np.ndarray]:
        vol = np.clip(uses["volume_l"].to_numpy(), 1e-3, None)
        dur = np.clip(uses["duration_s"].to_numpy(), 1.0, None)
        flow = uses["plateau_flow_lpm"].to_numpy()
        cv = uses["flow_cv"].to_numpy()
        tail = uses["tail_ratio"].to_numpy()
        hour = uses["hour"].to_numpy()
        k = uses["hydraulic_k"].to_numpy().astype(float)
        names = list(priors)
        S = np.zeros((vol.size, len(names)))
        for c, name in enumerate(names):
            pr = priors[name]
            s = (
                pr.log_prior
                + _norm_logpdf(np.log(vol), math.log(pr.vol_med_l), pr.vol_sigma)
                + _norm_logpdf(np.log(dur), math.log(pr.dur_med_s), pr.dur_sigma)
                + _norm_logpdf(flow, pr.flow_mean, pr.flow_sd)
                + _hour_factor(hour, pr.hour_weights)
            )
            # vincoli fisici: fuori range -> penalità forte (non -inf per robustezza)
            out = (vol < pr.vol_range[0]) | (vol > pr.vol_range[1]) | (dur < pr.dur_range[0]) | (dur > pr.dur_range[1])
            s = np.where(out, s - 12.0, s)
            # termini di forma
            if name == "wc":
                s += np.where(cv < 0.45, 0.5, -1.0) + np.where(tail < 0.95, 0.4, 0.0)
            elif name == "doccia":
                s += np.where(cv < 0.35, 0.4, -0.4)
            elif name == "rubinetto_prolungato":
                s += np.where(cv > 0.3, 0.6, -0.3)
            elif name == "flusso_basso_continuo":
                s += np.where(flow < 1.0, 2.0, -6.0)
            # template "cassetta": prelievi gemelli a volume controllato -> WC
            if "template_kind" in uses.columns:
                cist = uses["template_kind"].to_numpy() == "cassetta"
                has_templates = bool(cist.any())
                if name == "wc":
                    s += np.where(cist, 4.0, 0.0)
                    if has_templates:
                        # l'abitazione ha cassette note: uno scarico deve somigliare a una di esse
                        dist = uses["cistern_distance"].to_numpy()
                        s += np.where(cist, 0.0, np.where(dist <= 3.0, 1.0, -1.5))
                elif name in ("rubinetto", "rubinetto_prolungato", "bidet", "doccia"):
                    s += np.where(cist, -2.0, 0.0)
            # firma idraulica appresa
            if pr.k_med is not None and pr.k_sigma:
                lk = np.log(np.clip(k, 1e-3, None))
                term = _norm_logpdf(lk, math.log(pr.k_med), pr.k_sigma) + math.log(pr.k_sigma) + 0.9189
                s += np.where(np.isfinite(k) & (k > 0), np.clip(term, -6, 1.5), 0.0)
            S[:, c] = s
        return names, S

    @staticmethod
    def _propagate_appliance_templates(uses: pl.DataFrame) -> pl.DataFrame:
        m = uses.filter(pl.col("template_kind") == "elettrodomestico")
        if m.is_empty():
            return uses
        kinds = (
            m.filter(pl.col("appliance_kind").is_not_null())
            .group_by("template_id")
            .agg(_k=pl.col("appliance_kind").mode().first())
        )
        return (
            uses.join(kinds, on="template_id", how="left")
            .with_columns(appliance_kind=pl.coalesce("appliance_kind", "_k"))
            .drop("_k")
        )

    @staticmethod
    def _softmax(S: np.ndarray) -> np.ndarray:
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        return P / P.sum(axis=1, keepdims=True)

    def _adapt(self, uses: pl.DataFrame, labels: np.ndarray, conf: np.ndarray) -> dict[str, ClassPrior]:
        cfg = self.cfg
        w = cfg.adaptation_weight
        new = {}
        for name, pr in self.priors.items():
            m = (labels == name) & (conf > 0.6)
            if m.sum() < cfg.adaptation_min_events or name in ("altro", "flusso_basso_continuo"):
                new[name] = pr
                continue
            sub = uses.filter(pl.Series(m))
            lv = np.log(np.clip(sub["volume_l"].to_numpy(), 1e-3, None))
            ld = np.log(np.clip(sub["duration_s"].to_numpy(), 1, None))
            fl = sub["plateau_flow_lpm"].to_numpy()

            def robust_sd(x: np.ndarray, floor: float) -> float:
                mad = np.median(np.abs(x - np.median(x))) * 1.4826
                return max(mad, floor)

            vol_med = math.exp((1 - w) * math.log(pr.vol_med_l) + w * float(np.median(lv)))
            dur_med = math.exp((1 - w) * math.log(pr.dur_med_s) + w * float(np.median(ld)))
            flow_mean = (1 - w) * pr.flow_mean + w * float(np.median(fl))
            kk = sub["hydraulic_k"].to_numpy().astype(float)
            kk = kk[np.isfinite(kk) & (kk > 0)]
            k_med = k_sig = None
            if kk.size >= cfg.adaptation_min_events:
                k_med = float(np.median(kk))
                k_sig = robust_sd(np.log(kk), 0.25)
            # log-prior aggiornato con la frequenza osservata (smoothing verso il prior)
            freq = (m.sum() + 1) / (len(labels) + len(self.priors))
            new[name] = replace(
                pr,
                vol_med_l=vol_med,
                vol_sigma=max(0.15, (1 - w) * pr.vol_sigma + w * robust_sd(lv, 0.12)),
                dur_med_s=dur_med,
                dur_sigma=max(0.15, (1 - w) * pr.dur_sigma + w * robust_sd(ld, 0.12)),
                flow_mean=flow_mean,
                flow_sd=max(0.5, (1 - w) * pr.flow_sd + w * robust_sd(fl, 0.4)),
                log_prior=0.5 * pr.log_prior + 0.5 * math.log(freq),
                k_med=k_med,
                k_sigma=k_sig,
            )
        return new

    def predict(self, uses: pl.DataFrame) -> pl.DataFrame:
        """Classifica gli usi (elettrodomestici, template, verosimiglianza, adattamento, docce).

        Args:
            uses: Usi scomposti (output di ``build_uses``).

        Returns:
            ``uses`` con ``end_use``, ``confidence``, ``shower_session`` e le probabilità ``p_<classe>``.
        """
        if uses.is_empty():
            return uses
        self._session_ids = None
        uses = detect_appliance_cycles(uses, self.cfg, fixtures=self.fixtures)
        uses = mine_fixture_templates(uses)
        # un "ciclo" fatto in maggioranza di copie di una cassetta WC (template che compare a
        # tutte le ore, non solo durante i cicli) è una serie di sciacquoni: si scioglie
        fake = (
            uses.filter(pl.col("appliance_cycle").is_not_null())
            .group_by("appliance_cycle")
            .agg(cist=(pl.col("template_kind") == "cassetta").fill_null(False).mean())
            .filter(pl.col("cist") >= 0.5)["appliance_cycle"]
        )
        if fake.len():
            uses = uses.with_columns(
                appliance_kind=pl.when(pl.col("appliance_cycle").is_in(fake.implode()))
                .then(None)
                .otherwise(pl.col("appliance_kind")),
                appliance_cycle=pl.when(pl.col("appliance_cycle").is_in(fake.implode()))
                .then(None)
                .otherwise(pl.col("appliance_cycle")),
            )
        # i riempimenti "gemelli" di un ciclo appartengono all'elettrodomestico del ciclo
        uses = self._propagate_appliance_templates(uses)
        names, S = self._scores(uses, self.priors)
        P = self._softmax(S)
        if self.cfg.household_adaptation:
            lab = np.array(names)[P.argmax(1)]
            app = uses["appliance_kind"].to_numpy()
            lab = np.where(app != None, "app", lab)
            for _ in range(2):
                self.learned = self._adapt(uses, lab, P.max(1))
                names, S = self._scores(uses, self.learned)
                P = self._softmax(S)
                lab = np.where(app != None, "app", np.array(names)[P.argmax(1)])
        P = self._shower_sessions(uses, names, P)
        return self._finalize(uses, names, P)

    def _shower_sessions(self, uses: pl.DataFrame, names: list[str], P: np.ndarray) -> np.ndarray:
        """Docce interrotte (acqua chiusa mentre ci si insapona) vengono spezzate in più usi
        che singolarmente sembrano rubinetti. Si raggruppano usi consecutivi con pausa
        < shower_session_gap_s e portata simile (+-25%) e si valuta la *sessione* come doccia
        con le stesse distribuzioni (apprese) della classe."""
        if "doccia" not in names:
            return P
        pr = (self.learned or self.priors)["doccia"]
        alt = [n for n in ("rubinetto_prolungato", "rubinetto", "bidet") if n in names]
        t0 = uses["start"].to_numpy().astype("datetime64[ms]").astype(np.int64) / 1000.0
        t1 = uses["end"].to_numpy().astype("datetime64[ms]").astype(np.int64) / 1000.0
        flow = uses["plateau_flow_lpm"].to_numpy()
        vol = uses["volume_l"].to_numpy()
        protected = (uses["appliance_kind"].is_not_null() | (uses["template_kind"] == "cassetta")).to_numpy()
        order = np.argsort(t0)
        sessions, cur = [], [order[0]]
        for i in order[1:]:
            j = cur[-1]
            if (
                t0[i] - t1[j] <= self.cfg.shower_session_gap_s
                and not protected[i]
                and not protected[j]
                and abs(flow[i] - flow[j]) / max(flow[i], flow[j], 1e-3) <= 0.25
            ):
                cur.append(i)
            else:
                sessions.append(cur)
                cur = [i]
        sessions.append(cur)
        ci = names.index("doccia")
        self._session_ids = np.full(uses.height, -1)
        for sid, sess in enumerate(sessions):
            if len(sess) < 2:
                continue
            v = float(vol[sess].sum())
            d = float(t1[sess].max() - t0[sess].min())
            q = float(np.median(flow[sess]))
            if v < pr.vol_range[0] or d < pr.dur_range[0]:
                continue
            s_sh = (
                pr.log_prior
                + _norm_logpdf(math.log(v), math.log(pr.vol_med_l), pr.vol_sigma)
                + _norm_logpdf(math.log(d), math.log(pr.dur_med_s), pr.dur_sigma)
                + _norm_logpdf(q, pr.flow_mean, pr.flow_sd)
            )
            s_alt = -np.inf
            for a in alt:
                pa = (self.learned or self.priors)[a]
                out = v > pa.vol_range[1] or d > pa.dur_range[1]
                s_alt = max(
                    s_alt,
                    pa.log_prior
                    + _norm_logpdf(math.log(v), math.log(pa.vol_med_l), pa.vol_sigma)
                    + _norm_logpdf(math.log(d), math.log(pa.dur_med_s), pa.dur_sigma)
                    + _norm_logpdf(q, pa.flow_mean, pa.flow_sd)
                    - (12.0 if out else 0.0),
                )
            p_sh = 1.0 / (1.0 + math.exp(min(50.0, s_alt - s_sh)))
            if p_sh > 0.5:
                for i in sess:
                    P[i, :] *= 1 - p_sh
                    P[i, ci] = p_sh
                    self._session_ids[i] = sid
        return P

    def _finalize(self, uses: pl.DataFrame, names: list[str], P: np.ndarray) -> pl.DataFrame:
        all_names = list(dict.fromkeys(names + ["lavatrice", "lavastoviglie"]))
        Pfull = np.zeros((P.shape[0], len(all_names)))
        for i, nme in enumerate(names):
            Pfull[:, all_names.index(nme)] = P[:, i]
        app = uses["appliance_kind"].to_list()
        for i, a in enumerate(app):
            if a is not None:
                Pfull[i, :] = 0.03 / max(len(all_names) - 1, 1)
                Pfull[i, all_names.index(a)] = 0.97
        # vincolo fisico duro: portata media < 1 l/min per > 15 min non è un uso umano
        low = ((uses["mean_flow_lpm"] < 1.0) & (uses["duration_s"] > 900)).to_numpy()
        if low.any() and "flusso_basso_continuo" in all_names:
            Pfull[low, :] = 0.0
            Pfull[low, all_names.index("flusso_basso_continuo")] = 1.0
        best = Pfull.argmax(1)
        conf = Pfull.max(1)
        label = np.array(all_names, dtype=object)[best]
        label = np.where(conf < self.cfg.min_confidence, "altro", label)
        prob_cols = {f"p_{nme}": Pfull[:, i] for i, nme in enumerate(all_names)}
        sess = getattr(self, "_session_ids", None)
        if sess is None or len(sess) != uses.height:
            sess = np.full(uses.height, -1)
        return uses.with_columns(
            end_use=pl.Series(label.astype(str)),
            confidence=pl.Series(conf),
            shower_session=pl.Series(sess).replace(-1, None).cast(pl.Int64),
            **{k: pl.Series(v) for k, v in prob_cols.items()},
        )

    def learned_profile(self) -> pl.DataFrame:
        """Parametri per classe appresi sull'abitazione (o i prior se non adattati).

        Returns:
            Una riga per classe con volume e durata mediani, portata e resistenza idraulica.
        """
        rows = []
        for name, pr in (self.learned or self.priors).items():
            rows.append(
                {
                    "end_use": name,
                    "vol_med_l": round(pr.vol_med_l, 2),
                    "dur_med_s": round(pr.dur_med_s, 1),
                    "flow_mean_lpm": round(pr.flow_mean, 2),
                    "hydraulic_k": pr.k_med,
                }
            )
        return pl.DataFrame(rows)


# ----------------------------------------------------------------------------- supervisionato
FEATURES = [
    "volume_l",
    "duration_s",
    "active_s",
    "peak_flow_lpm",
    "plateau_flow_lpm",
    "mean_flow_lpm",
    "flow_cv",
    "plateau_cv",
    "rise_s",
    "fall_s",
    "tail_ratio",
    "duty_cycle",
    "pressure_drop_mbar",
    "hydraulic_k",
    "hour",
    "overlapped",
    "n_components",
]


class SupervisedEndUseModel:
    """Gradient boosting sopra alle feature fisiche + probabilità del classificatore fisico.
    Da usare quando si hanno abbastanza etichette (diari o app di etichettatura)."""

    def __init__(self, min_class_samples: int = 5):
        self.min_class_samples = min_class_samples
        self.model = None
        self.classes_: list[str] = []
        self.prob_cols: list[str] = []

    def _X(self, uses: pl.DataFrame) -> np.ndarray:
        # ordine fisso delle colonne; quelle assenti (es. classe esclusa dal questionario) = 0
        cols = FEATURES + self.prob_cols
        X = np.column_stack(
            [
                uses[c].cast(pl.Float64).fill_null(np.nan).to_numpy() if c in uses.columns else np.zeros(uses.height)
                for c in cols
            ]
        )
        X[:, 0:2] = np.log1p(np.clip(X[:, 0:2], 0, None))
        return X

    def fit(self, uses: pl.DataFrame, label_col: str = "true_label") -> SupervisedEndUseModel:
        """Addestra il modello sulle etichette disponibili.

        Args:
            uses: Usi classificati dal livello fisico, con la colonna di etichetta.
            label_col: Colonna con la classe vera (es. dal diario).

        Returns:
            Il modello addestrato.

        Raises:
            ValueError: Se ci sono meno di 20 usi etichettati o meno di 2 classi utilizzabili.
        """
        from sklearn.ensemble import HistGradientBoostingClassifier

        d = uses.filter(pl.col(label_col).is_not_null())
        counts = d[label_col].value_counts()
        keep = counts.filter(pl.col("count") >= self.min_class_samples)[label_col].to_list()
        d = d.filter(pl.col(label_col).is_in(keep))
        if d.height < 20 or len(keep) < 2:
            raise ValueError("Etichette insufficienti per il modello supervisionato")
        self.prob_cols = sorted(c for c in uses.columns if c.startswith("p_"))
        X = self._X(d)
        y = d[label_col].to_numpy()
        self.model = HistGradientBoostingClassifier(
            max_depth=4,
            learning_rate=0.08,
            max_iter=250,
            l2_regularization=1.0,
            class_weight="balanced",
            random_state=0,
        )
        self.model.fit(X, y)
        self.classes_ = list(self.model.classes_)
        return self

    def predict(self, uses: pl.DataFrame) -> pl.DataFrame:
        """Applica il modello supervisionato.

        Args:
            uses: Usi già classificati dal livello fisico (servono le colonne ``p_*``).

        Returns:
            ``uses`` con ``end_use_supervised`` e ``confidence_supervised``.

        Raises:
            RuntimeError: Se il modello non è addestrato.
        """
        if self.model is None:
            raise RuntimeError("Modello non addestrato")
        P = self.model.predict_proba(self._X(uses))
        best = P.argmax(1)
        return uses.with_columns(
            end_use_supervised=pl.Series(np.array(self.classes_)[best]),
            confidence_supervised=pl.Series(P.max(1)),
        )

    def save(self, path: str | Path) -> None:
        """Salva il modello con joblib.

        Args:
            path: File di destinazione.
        """
        import joblib

        joblib.dump({"model": self.model, "classes": self.classes_, "prob_cols": self.prob_cols}, path)

    @classmethod
    def load(cls, path: str | Path) -> SupervisedEndUseModel:
        """Carica un modello salvato con :meth:`save`.

        Args:
            path: File del modello.

        Returns:
            Il modello.
        """
        import joblib

        d = joblib.load(path)
        m = cls()
        m.model, m.classes_, m.prob_cols = d["model"], d["classes"], d["prob_cols"]
        return m

"""Validazione rispetto ai diari utente o alla ground truth sintetica.

L'abbinamento diario <-> uso avviene **solo sul tempo** (assegnamento ungherese con costo
= distanza temporale), poi si confrontano le etichette: in questo modo la metrica non è
ottimista (non scegliamo l'uso che "dà ragione" al diario).
"""
from __future__ import annotations

import numpy as np
import polars as pl

EVAL_GROUP = {
    "rubinetto_prolungato": "rubinetto",
    "bidet": "rubinetto",
    "vasca": "doccia",
}
APPLIANCES = ("lavatrice", "lavastoviglie")


def _group(x: str | None) -> str | None:
    return None if x is None else EVAL_GROUP.get(x, x)


def match_labels(uses: pl.DataFrame, labels: pl.DataFrame, tol_s: float = 300.0,
                 pred_col: str = "end_use", min_volume_l: float = 0.2,
                 samples: pl.DataFrame | None = None) -> pl.DataFrame:
    """Ritorna una riga per etichetta con l'uso abbinato e l'etichetta predetta.

    Se `samples` è fornito, le etichette che cadono in un buco di trasmissione (nessun
    campione entro +-10 min) vengono escluse: non sono errori del classificatore."""
    from scipy.optimize import linear_sum_assignment

    if samples is not None and labels.height:
        ts = samples["date"].to_numpy().astype("datetime64[s]").astype(np.int64)
        tl_all = labels["start"].to_numpy().astype("datetime64[s]").astype(np.int64)
        pos = np.searchsorted(ts, tl_all)
        near = np.minimum(np.abs(ts[np.clip(pos, 0, ts.size - 1)] - tl_all),
                          np.abs(ts[np.clip(pos - 1, 0, ts.size - 1)] - tl_all))
        labels = labels.filter(pl.Series(near <= 600))
    lab = labels.filter(~pl.col("label").is_in(list(APPLIANCES))).sort("start")
    cand = uses.filter(pl.col("volume_l") >= min_volume_l)
    out_rows = []
    if lab.height and cand.height:
        tl = lab["start"].to_numpy().astype("datetime64[s]").astype(np.int64)
        tu = cand["start"].to_numpy().astype("datetime64[s]").astype(np.int64)
        C = np.abs(tl[:, None] - tu[None, :]).astype(float)
        big = 1e9
        C[C > tol_s] = big
        r, c = linear_sum_assignment(C)
        assigned = {int(i): int(j) for i, j in zip(r, c) if C[i, j] < big}
        preds = cand[pred_col].to_list()
        for i, row in enumerate(lab.iter_rows(named=True)):
            j = assigned.get(i)
            out_rows.append({**row, "use_id": None if j is None else int(cand["use_id"][j]),
                             "pred": None if j is None else preds[j],
                             "dt_s": None if j is None else float(tu[j] - tl[i])})
    # elettrodomestici: è stato rilevato un ciclo vicino all'avvio dichiarato?
    app = labels.filter(pl.col("label").is_in(list(APPLIANCES)))
    for row in app.iter_rows(named=True):
        w = uses.filter(pl.col("start").is_between(row["start"] - pl.duration(minutes=15),
                                                   row["start"] + pl.duration(minutes=90)))
        kinds = [k for k in w[pred_col].to_list() if k in APPLIANCES]
        pred = max(set(kinds), key=kinds.count) if kinds else (w[pred_col].mode().first() if w.height else None)
        out_rows.append({**row, "use_id": None, "pred": pred, "dt_s": None})
    res = pl.DataFrame(out_rows)
    if res.is_empty():
        return res
    res = res.with_columns(
        label_group=pl.col("label").map_elements(_group, return_dtype=pl.Utf8),
        pred_group=pl.col("pred").map_elements(_group, return_dtype=pl.Utf8),
    ).with_columns(correct=pl.col("label_group") == pl.col("pred_group"))
    # "presenza": esiste un uso della classe dichiarata entro la tolleranza? Metrica adatta a
    # diari incompleti e con orari approssimati (non penalizza l'abbinamento temporale)
    ug = uses.with_columns(g=pl.col(pred_col).map_elements(_group, return_dtype=pl.Utf8))
    tu = ug["start"].to_numpy().astype("datetime64[s]").astype(np.int64)
    gu = np.array(ug["g"].to_list(), dtype=object)
    pres = []
    for r in res.iter_rows(named=True):
        t0 = np.datetime64(r["start"], "s").astype(np.int64)
        win = (900, 5400) if r["label_group"] in APPLIANCES else (tol_s, tol_s)
        m = (tu >= t0 - win[0]) & (tu <= t0 + win[1])
        pres.append(bool(np.any(gu[m] == r["label_group"])))
    return res.with_columns(present=pl.Series(pres))


def scores(matched: pl.DataFrame) -> dict:
    if matched.is_empty():
        return {}
    m = matched.filter(pl.col("pred").is_not_null())
    per_class = {}
    for c in sorted(set(matched["label_group"].to_list())):
        tp = m.filter((pl.col("label_group") == c) & pl.col("correct")).height
        fn = matched.filter(pl.col("label_group") == c).height - tp
        fp = m.filter((pl.col("pred_group") == c) & ~pl.col("correct")).height
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        pres = matched.filter(pl.col("label_group") == c)["present"].mean() if "present" in matched.columns else None
        per_class[c] = {"n": tp + fn, "precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3),
                        "presence_recall": None if pres is None else round(float(pres), 3)}
    conf = (matched.with_columns(pl.col("pred_group").fill_null("<non trovato>"))
            .group_by("label_group", "pred_group").len().sort("label_group", "len", descending=[False, True]))
    return {
        "labels": matched.height,
        "matched_pct": round(100 * m.height / matched.height, 1),
        "accuracy_on_matched": round(float(m["correct"].mean()), 3) if m.height else None,
        "presence_recall": round(float(matched["present"].mean()), 3) if "present" in matched.columns else None,
        "per_class": per_class,
        "confusion": conf.to_dicts(),
    }


def volume_scores(uses: pl.DataFrame, truth: pl.DataFrame) -> pl.DataFrame:
    """Per dati sintetici: errore sul volume per classe (metrica principale della letteratura,
    perché i servizi comunicano litri/giorno per uso, non conteggi)."""
    pv = uses.group_by(c=pl.col("end_use").map_elements(_group, return_dtype=pl.Utf8)).agg(pred_l=pl.col("volume_l").sum())
    tv = truth.group_by(c=pl.col("label").map_elements(_group, return_dtype=pl.Utf8)).agg(true_l=pl.col("volume_l").sum())
    return tv.join(pv, on="c", how="full", coalesce=True).fill_null(0.0).with_columns(
        err_pct=100 * (pl.col("pred_l") - pl.col("true_l")) / pl.col("true_l").clip(lower_bound=1.0)).sort("c")

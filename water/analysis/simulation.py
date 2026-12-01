"""Simulazione: quanto migliorerebbe la disaggregazione con più etichette?

Per N abitazioni sintetiche diverse (:class:`HouseholdProfile.random`) si genera la traccia
del sensore e un diario simulato in due stili:

* ``carta``: come i diari reali raccolti (orari arrotondati al minuto con errore di qualche
  minuto, rubinetti quasi mai annotati, WC e docce quasi sempre);
* ``app``: pulsante nell'app che salva l'orario esatto, quasi tutti gli usi annotati.

Si confrontano, sugli ultimi giorni (mai etichettati):

* ``fisico``: classificatore senza etichette (regole + template + adattamento);
* ``supervisionato``: gradient boosting addestrato sulle etichette dei primi *k* giorni
  della stessa casa (le etichette sono abbinate agli usi solo per tempo, come nella realtà);
* ``multi_casa``: modello addestrato sulle etichette (stile app) delle *altre* case e
  applicato a una casa nuova senza etichette proprie.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import numpy as np
import polars as pl
from sklearn.metrics import f1_score

from water.analysis.classify import SupervisedEndUseModel
from water.analysis.evaluation import EVAL_GROUP, label_uses_with_truth, match_labels
from water.analysis.pipeline import analyze
from water.analysis.synthetic import HouseholdProfile, generate
from water.core.logs import get_logger

logger = get_logger(__name__)

EVAL_CLASSES = ["doccia", "wc", "rubinetto", "lavatrice", "lavastoviglie"]
APPLIANCES = ("lavatrice", "lavastoviglie")


@dataclass
class DiaryStyle:
    """Come un utente compila il diario."""

    name: str
    completeness: dict[str, float]
    time_noise_s: float
    round_to_minute: bool


PAPER = DiaryStyle(
    "carta",
    {
        "rubinetto": 0.15,
        "rubinetto_prolungato": 0.3,
        "bidet": 0.4,
        "wc": 0.8,
        "doccia": 0.9,
        "lavatrice": 0.9,
        "lavastoviglie": 0.9,
    },
    time_noise_s=150.0,
    round_to_minute=True,
)
APP = DiaryStyle(
    "app",
    {
        "rubinetto": 0.8,
        "rubinetto_prolungato": 0.9,
        "bidet": 0.9,
        "wc": 0.95,
        "doccia": 0.95,
        "lavatrice": 0.95,
        "lavastoviglie": 0.95,
    },
    time_noise_s=8.0,
    round_to_minute=False,
)


def _group(x: str | None) -> str | None:
    return None if x is None else EVAL_GROUP.get(x, x)


def simulate_diary(truth: pl.DataFrame, style: DiaryStyle, rng: np.random.Generator) -> pl.DataFrame:
    """Diario simulato a partire dalla ground truth.

    Args:
        truth: Ground truth degli usi (``label, start``).
        style: Completezza per classe e imprecisione dell'orario.
        rng: Generatore casuale.

    Returns:
        Etichette nel formato di ``water.sources.load_diary``. Per gli elettrodomestici
        un'unica annotazione all'avvio del ciclo.
    """
    rows = []
    last_app: dict[str, dt.datetime] = {}
    for r in truth.filter(~pl.col("label").str.starts_with("leak")).iter_rows(named=True):
        lab, t = r["label"], r["start"]
        if lab in APPLIANCES:
            prev = last_app.get(lab)
            last_app[lab] = t
            if prev is not None and (t - prev).total_seconds() < 40 * 60:
                continue  # stesso ciclo
        if rng.random() > style.completeness.get(lab, 0.5):
            continue
        t = t + dt.timedelta(seconds=float(rng.normal(0, style.time_noise_s)))
        if style.round_to_minute:
            t = t.replace(second=0, microsecond=0)
        rows.append({"device_id": None, "start": t, "duration_s": None, "label": lab, "raw_label": lab})
    return pl.DataFrame(
        rows,
        schema={
            "device_id": pl.Utf8,
            "start": pl.Datetime("us"),
            "duration_s": pl.Float64,
            "label": pl.Utf8,
            "raw_label": pl.Utf8,
        },
    )


def _labelled_uses(uses: pl.DataFrame, diary: pl.DataFrame) -> pl.DataFrame:
    """Usi con l'etichetta del diario (abbinamento solo temporale, come nella realtà)."""
    m = match_labels(uses, diary, tol_s=300)
    if m.is_empty():
        return uses.head(0).with_columns(diary_label=pl.lit(None, pl.Utf8))
    pairs = m.filter(pl.col("use_id").is_not_null()).select("use_id", diary_label=pl.col("label"))
    out = uses.join(pairs.unique("use_id"), on="use_id", how="inner")
    # elettrodomestici: tutti i riempimenti del ciclo rilevato vicino all'annotazione
    app = diary.filter(pl.col("label").is_in(list(APPLIANCES)))
    for r in app.iter_rows(named=True):
        w = uses.filter(
            pl.col("start").is_between(r["start"] - dt.timedelta(minutes=10), r["start"] + dt.timedelta(minutes=120))
            & pl.col("appliance_kind").is_not_null()
        ).with_columns(diary_label=pl.lit(r["label"]))
        out = pl.concat([out, w.select(out.columns)], how="diagonal_relaxed")
    return out.unique("use_id")


def _scores(true: list[str], pred: list[str]) -> dict[str, float]:
    t = [_group(x) for x in true]
    p = [_group(x) for x in pred]
    present = [c for c in EVAL_CLASSES if c in t]
    f1 = f1_score(t, p, labels=present, average=None, zero_division=0)
    out = {f"f1_{c}": float(v) for c, v in zip(present, f1)}
    out["macro_f1"] = float(np.mean(f1)) if len(f1) else float("nan")
    return out


@dataclass
class _House:
    idx: int
    profile: HouseholdProfile
    uses: pl.DataFrame
    t0: dt.datetime
    truth: pl.DataFrame
    labelled: dict[tuple[str, int], pl.DataFrame] = field(default_factory=dict)


def run_label_experiment(
    n_houses: int = 5,
    days: int = 14,
    test_days: int = 5,
    label_days: tuple[int, ...] = (0, 2, 4, 7, 9),
    seed: int = 42,
) -> pl.DataFrame:
    """Curva di apprendimento: F1 sugli ultimi ``test_days`` al variare dei giorni etichettati.

    Args:
        n_houses: Numero di abitazioni simulate.
        days: Giorni simulati per casa.
        test_days: Giorni finali usati solo per la valutazione.
        label_days: Giorni etichettati (dall'inizio) da provare; 0 = solo classificatore fisico.
        seed: Seme casuale.

    Returns:
        Una riga per (casa, stile diario, giorni etichettati, metodo) con F1 per classe e macro-F1.
    """
    rng = np.random.default_rng(seed)
    houses: list[_House] = []
    for h in range(n_houses):
        hp = HouseholdProfile.random(rng)
        raw, truth = generate(days=days, seed=seed + h, profile=hp)
        res = analyze(raw, device_id=f"SIM{h}")
        uses = label_uses_with_truth(res.uses, truth).filter(
            (pl.col("volume_l") >= 0.2) & pl.col("true_label").is_not_null()
        )
        houses.append(_House(h, hp, uses, raw["date"].min(), truth))
        logger.info(
            f"casa {h}: {hp.occupants} occupanti, {len(hp.toilets)} cassette "
            f"({', '.join(f'{t.full_l:.1f}/{t.half_l or 0:.1f} l' for t in hp.toilets)}), "
            f"doccia {hp.shower_flow_lpm:.1f} l/min, {uses.height} usi"
        )

    rows = []
    train_cut_max = days - test_days
    for house in houses:
        test_from = house.t0 + dt.timedelta(days=train_cut_max)
        test = house.uses.filter(pl.col("start") >= test_from)
        true = test["true_label"].to_list()
        base = {"casa": house.idx, **_scores(true, test["end_use"].to_list())}
        for style in (PAPER, APP):
            diary_all = simulate_diary(house.truth, style, np.random.default_rng(seed + 100 + house.idx))
            for k in label_days:
                if k == 0:
                    rows.append(
                        {**base, "stile": style.name, "giorni_etichettati": 0, "metodo": "fisico", "etichette": 0}
                    )
                    continue
                cut = house.t0 + dt.timedelta(days=min(k, train_cut_max))
                train = house.uses.filter(pl.col("start") < cut)
                diary = diary_all.filter(pl.col("start") < cut)
                lab = _labelled_uses(train, diary)
                house.labelled[(style.name, k)] = lab
                try:
                    model = SupervisedEndUseModel(min_class_samples=3).fit(lab, label_col="diary_label")
                    pred = model.predict(test)["end_use_supervised"].to_list()
                    sc = _scores(true, pred)
                except ValueError:
                    sc = {c: v for c, v in base.items() if c != "casa"}  # etichette insufficienti: resta il fisico
                rows.append(
                    {
                        "casa": house.idx,
                        **sc,
                        "stile": style.name,
                        "giorni_etichettati": k,
                        "metodo": "supervisionato",
                        "etichette": lab.height,
                    }
                )

    # modello multi-casa (leave-one-house-out) con etichette "app" su tutti i giorni di training
    kmax = max(label_days)
    for house in houses:
        others = [h.labelled.get(("app", kmax)) for h in houses if h.idx != house.idx]
        others = [o for o in others if o is not None and o.height]
        if not others:
            continue
        pool = pl.concat(others, how="diagonal_relaxed")
        test = house.uses.filter(pl.col("start") >= house.t0 + dt.timedelta(days=train_cut_max))
        try:
            model = SupervisedEndUseModel(min_class_samples=3).fit(pool, label_col="diary_label")
            sc = _scores(test["true_label"].to_list(), model.predict(test)["end_use_supervised"].to_list())
        except ValueError:
            continue
        rows.append(
            {
                "casa": house.idx,
                **sc,
                "stile": "app",
                "giorni_etichettati": 0,
                "metodo": "multi_casa",
                "etichette": pool.height,
            }
        )
    return pl.DataFrame(rows)


def summarize_experiment(results: pl.DataFrame) -> pl.DataFrame:
    """Media sulle case per stile, giorni etichettati e metodo.

    Args:
        results: Output di :func:`run_label_experiment`.

    Returns:
        Tabella riassuntiva con macro-F1 e F1 per classe medi.
    """
    f1_cols = [c for c in results.columns if c.startswith("f1_") or c == "macro_f1"]
    return (
        results.group_by("stile", "metodo", "giorni_etichettati")
        .agg(pl.col("etichette").mean().round(0), *[pl.col(c).mean().round(3) for c in f1_cols])
        .sort("stile", "metodo", "giorni_etichettati")
    )

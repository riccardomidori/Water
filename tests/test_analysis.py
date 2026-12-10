"""Test del servizio di analisi su componenti e scenari sintetici con ground truth.

Esecuzione:  uv run pytest -q
"""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from water.analysis import analyze
from water.analysis.evaluation import volume_scores
from water.analysis.events import decompose
from water.analysis.preprocess import repair_volume_counter
from water.analysis.synthetic import generate
from water.core.config import EventConfig

DATA = Path(__file__).resolve().parents[1] / "data"


def _buggy(true: np.ndarray) -> np.ndarray:
    ip = np.floor(true)
    ml = np.rint((true - ip) * 1000).astype(int)
    return np.array([float(f"{int(a)}.{m}") for a, m in zip(ip, ml)])


def test_counter_repair_recovers_firmware_bug():
    rng = np.random.default_rng(1)
    rates = np.full(30_000, 0.03 * 1.22 / 60)  # gocciolamento: lunghe sequenze ambigue
    for s in rng.integers(0, 29_000, 60):
        rates[s : s + rng.integers(10, 300)] += rng.uniform(2, 10) * 1.22 / 60
    true = np.round(30_000 + np.cumsum(rates), 3)
    rep, n = repair_volume_counter(_buggy(true))
    assert n > 0
    assert np.mean(np.abs(rep - true) < 1e-6) > 0.99
    assert abs((rep[-1] - rep[0]) - (true[-1] - true[0])) < 0.01


def test_decompose_separates_overlapping_uses():
    # doccia 7.5 l/min per 300 campioni + rubinetto 4 l/min sovrapposto in mezzo
    q = np.full(300, 7.5)
    q[100:140] += 4.0
    comps = decompose(q, EventConfig(), dt_s=1.0)
    assert len(comps) == 2
    vols = sorted(c[2].sum() / 60 for c in comps)
    assert vols[0] == pytest.approx(40 * 4.0 / 60, rel=0.1)
    assert sum(vols) == pytest.approx(q.sum() / 60, rel=1e-6)  # conservazione del volume


def test_decompose_does_not_split_sensor_ramp():
    # rampa del filtro del sensore: un solo uso
    q = np.r_[np.linspace(0.5, 7.5, 6), np.full(60, 7.5), np.linspace(7.5, 3, 15)]
    assert len(decompose(q, EventConfig(), dt_s=1.0)) == 1


@pytest.fixture(scope="module")
def clean_run():
    raw, truth = generate(days=7, seed=3)
    return analyze(raw, device_id="T"), truth


def test_end_use_volumes_without_leaks(clean_run):
    res, truth = clean_run
    vs = volume_scores(res.uses, truth).filter(pl.col("true_l") > 50)
    errs = dict(zip(vs["c"], vs["err_pct"]))
    for cls in ("doccia", "wc", "lavatrice"):
        assert abs(errs[cls]) < 15, (cls, errs)


def test_no_false_leak_alarms(clean_run):
    res, _ = clean_run
    assert res.alerts.filter(pl.col("severity") != "info").height == 0, res.alerts


def test_leaks_detected():
    raw, _ = generate(days=8, seed=5, drip_lpm=0.03, flapper_every_min=30, leak_start_day=4)
    res = analyze(raw, device_id="L")
    types = set(res.alerts["type"].to_list())
    assert "subthreshold_leak" in types
    assert "toilet_flapper_leak" in types
    fl = res.alerts.filter(pl.col("type") == "toilet_flapper_leak")
    assert fl["start"].min() >= "2026-03-06"  # non prima dell'inizio della perdita
    sub = res.alerts.filter(pl.col("type") == "subthreshold_leak")["est_loss_l_day"][0]
    assert sub == pytest.approx(0.03 * 1440, rel=0.15)


def test_continuous_leak_detected():
    raw, _ = generate(days=4, seed=7, continuous_leak_lpm=0.4, leak_start_day=1)
    res = analyze(raw, device_id="C")
    types = set(res.alerts["type"].to_list())
    assert types & {"no_zero_flow_window", "mnf_positive", "low_flow_leak", "mnf_change_point"}


@pytest.mark.skipif(not (DATA / "DG Raccolta dati.xlsx").exists(), reason="diario non presente")
def test_diary_parsing():
    from water.sources import load_diary

    d = load_diary(DATA / "DG Raccolta dati.xlsx", "EWCA30196")
    assert d.height > 100 and {"wc", "doccia", "rubinetto", "lavatrice"} <= set(d["label"].to_list())
    b = load_diary(DATA / "Raccolta dati_B.xlsx")
    assert b.height > 50 and "wc" in b["label"].to_list()

"""Test del water coaching: spreco per voce, punteggio, raccomandazioni."""

from __future__ import annotations

import datetime as dt

import polars as pl
import pytest

from water.analysis.coaching import CoachingConfig, recommendations, waste_by_device, water_score

T0 = dt.datetime(2026, 3, 1, 8)


def _use(i: int, end_use: str, vol: float, dur: float, flow: float, session: int | None = None) -> dict:
    start = T0 + dt.timedelta(hours=i)
    return {
        "device_id": "A",
        "month": "2026-03",
        "use_id": i,
        "end_use": end_use,
        "volume_l": vol,
        "duration_s": dur,
        "plateau_flow_lpm": flow,
        "start": start,
        "end": start + dt.timedelta(seconds=dur),
        "shower_session": session,
    }


def _uses() -> pl.DataFrame:
    return pl.DataFrame(
        [
            _use(0, "doccia", 100.0, 600, 10.0),  # 10 min a 10 l/min: obiettivo 5 min x 8 l/min = 40 l
            _use(1, "wc", 9.0, 60, 9.0),  # 3 l oltre i 6
            _use(2, "wc", 4.0, 40, 6.0),  # nessun eccesso
            _use(3, "rubinetto", 6.0, 36, 10.0),  # aeratore: 6 * (1 - 5/10) = 3 l
            _use(4, "rubinetto", 1.0, 15, 4.0),  # sotto soglia aeratore
            _use(5, "perdita_wc", 0.7, 25, 1.6),
        ]
    )


def test_waste_by_device_items() -> None:
    days = pl.DataFrame({"device_id": ["A"], "days": [1.0]})
    low = pl.DataFrame({"device_id": ["A"], "volume_l": [12.0]})
    sub = pl.DataFrame({"device_id": ["A"], "hidden_volume_l": [2.0], "observed_s": [86400.0]})
    w = {r["item"]: r for r in waste_by_device(_uses(), low, sub, days).to_dicts()}
    assert w["doccia_extra"]["litres"] == pytest.approx(60.0)
    assert w["wc_extra"]["litres"] == pytest.approx(3.0)
    assert w["rubinetti_aeratore"]["litres"] == pytest.approx(3.0)
    assert w["perdita_wc"]["litres"] == pytest.approx(0.7)
    assert w["flusso_continuo"]["is_leak"] and w["flusso_continuo"]["litres"] == 12.0
    assert w["perdita_nascosta"]["litres"] == 2.0
    assert w["doccia_extra"]["kwh_year"] > 0 and w["wc_extra"]["kwh_year"] == 0


def test_water_score_bounds() -> None:
    assert water_score(200, 0, 0, 100) == 100
    assert water_score(200, 60, 80, 400) == 0
    assert 40 < water_score(200, 0, 20, None) < 100


def test_recommendations_threshold_and_order() -> None:
    days = pl.DataFrame({"device_id": ["A"], "days": [365.0]})  # volumi spalmati su un anno: risparmi piccoli
    w = waste_by_device(_uses(), pl.DataFrame(), pl.DataFrame(), days)
    recs = recommendations(
        "A", w, {"shower_lpm": 10.0, "shower_min": 10.0, "shower_over5_pct": 100.0}, CoachingConfig()
    )
    items = [r.item for r in recs]
    # sotto 1 m3/anno solo le perdite restano (qui la cassetta che perde: 0.7 l/anno -> sotto 0.5 l/giorno, esclusa)
    assert "wc_extra" not in items and "rubinetti_aeratore" not in items
    big = waste_by_device(_uses(), pl.DataFrame(), pl.DataFrame(), pl.DataFrame({"device_id": ["A"], "days": [1.0]}))
    recs = recommendations("A", big, {"shower_lpm": 10.0, "shower_min": 10.0, "pressure_mbar": 5600.0})
    leak = next(r for r in recs if r.item == "perdita_wc")
    assert leak.priority == "media"  # perdita piccola (< 2 l/giorno): da sistemare ma non urgente
    shower = next(r for r in recs if r.item == "doccia_extra")
    assert shower.title == "Soffione a basso flusso"  # portata 10 l/min > 8: il consiglio è il soffione
    assert any(r.item == "pressione" for r in recs)

"""Test di sorgenti (diari, questionari, registro), client MQTT (payload) e simulazione diari."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pytest

from water.analysis.simulation import APP, PAPER, simulate_diary
from water.analysis.synthetic import generate
from water.core.models import SensorReading
from water.mqtt.settings import MqttSettings
from water.sources import load_diary, load_survey
from water.sources.diary import parse_duration_s, parse_label
from water.sources.registry import diary_path, household_survey

DATA = Path(__file__).resolve().parents[1] / "data"
needs_data = pytest.mark.skipif(not (DATA / "DG Descrizione utenza.xlsx").exists(), reason="dati non presenti")


def test_parse_label_and_duration() -> None:
    assert parse_label("WC+lavandino") == ["wc", "rubinetto"]
    assert parse_label("sciacquone + lav.") == ["wc", "rubinetto"]
    assert parse_label("D") == ["doccia"]
    assert parse_label("lavastoviglie eco 60") == ["lavastoviglie"]
    assert parse_duration_s("10 min") == 600
    assert parse_duration_s('8"') == 8
    assert parse_duration_s("1 h") == 3600
    assert parse_duration_s("30 sec") == 30


@needs_data
def test_survey_parsing() -> None:
    dg = load_survey(DATA / "DG Descrizione utenza.xlsx")
    assert dg.adults == 3 and dg.bathrooms == 2 and dg.showers == 2
    assert dg.fixtures()["lavatrice"] is True
    b = load_survey(DATA / "Descrizione utenza_B.xlsx")
    assert b.fixtures()["lavastoviglie"] is False


@needs_data
def test_csv_diary_and_registry() -> None:
    path = diary_path("EWCA30197", DATA)
    assert path is not None and path.suffix == ".csv"
    d = load_diary(path, "EWCA30197")
    assert d.height > 60
    assert {"wc", "rubinetto", "doccia", "lavatrice", "lavastoviglie"} <= set(d["label"].to_list())
    assert household_survey("EWCA30197", DATA).occupants == 1


def test_sensor_reading_document() -> None:
    payload = {
        "UniqueName": "EWCA30196",
        "Timestamp": {"epoch": 1772870400000},
        "WaterFlow": {"value": 4.5, "unit": "ltm"},
        "WaterTemperature": {"value": 14, "unit": "C"},
        "Volume": {"value": 39751.105, "unit": "lt"},
        "WaterPressure": {"value": 3850, "unit": "mbar"},
        "AmbientTemperature": {"value": 18, "unit": "C"},
        "ValveState": {"value": 3, "description": "Open"},
        "Extra": 1,
    }
    doc = SensorReading.model_validate(payload).to_document()
    assert doc["device_id"] == "EWCA30196"
    assert doc["water-flow"]["value"] == 4.5
    assert isinstance(doc["date"], dt.datetime)


def test_mqtt_settings_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WATER_MQTT_DEVICES", "A1,B2")
    monkeypatch.setenv("WATER_MQTT_PORT", "1883")
    s = MqttSettings.from_env(frequency=5)
    assert s.devices == ["A1", "B2"] and s.port == 1883 and s.frequency == 5


def test_simulated_diaries() -> None:
    _, truth = generate(days=3, seed=1)
    paper = simulate_diary(truth, PAPER, np.random.default_rng(0))
    app = simulate_diary(truth, APP, np.random.default_rng(0))
    assert app.height > paper.height  # il diario su app è più completo
    assert (paper["start"].dt.second() == 0).all()  # orari arrotondati al minuto

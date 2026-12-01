"""Impostazioni del client MQTT (AWS IoT Eltek), sovrascrivibili da variabili d'ambiente."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, Field

_CERT_DIR = Path("data/ELTEK")
_CERT_ID = "56f7177dbf29c6261aab663e3ed59754cd3b769a0a90f1a0989353ebece5fa5c"

DEFAULT_DEVICES = [
    "EWCS30065",
    "EWCS3A077",
    "EWCA30143",
    "EWCA30192",
    "EWCA30196",
    "EWCA30197",
    "EWCS30156",
    "EWCS30154",
    "EWCS30143",
    "EWCS30144",
]


class MqttSettings(BaseModel):
    """Connessione al broker e parametri di streaming dei sensori."""

    host: str = "ansavq2kpw85y-ats.iot.eu-west-1.amazonaws.com"
    port: int = 8883
    client_id: str = "midori-mqtt"
    cert_path: Path = _CERT_DIR / f"{_CERT_ID}-certificate.pem.crt"
    key_path: Path = _CERT_DIR / f"{_CERT_ID}-private.pem.key"
    ca_path: Path = _CERT_DIR / "AmazonRootCA1.pem"
    devices: list[str] = Field(default_factory=lambda: list(DEFAULT_DEVICES))
    frequency: int = 1  # secondi tra due campioni
    duration: int = -1  # durata dello streaming (-1 = continuo)
    mongo_uri: str = "mongodb://localhost:27017/"
    database: str = "eltek"
    collection: str = "water-flow"
    devices_collection: str = "devices"

    @classmethod
    def from_env(cls, **overrides: object) -> MqttSettings:
        """Costruisce le impostazioni leggendo le variabili ``WATER_MQTT_<CAMPO>``.

        Esempio: ``WATER_MQTT_HOST``, ``WATER_MQTT_DEVICES=EWCA30196,EWCA30197``.

        Args:
            **overrides: Valori espliciti che prevalgono sull'ambiente.

        Returns:
            Impostazioni validate.
        """
        values: dict[str, object] = {}
        for name in cls.model_fields:
            env = os.environ.get(f"WATER_MQTT_{name.upper()}")
            print(name, env)
            if env is not None:
                values[name] = env.split(",") if name == "devices" else env
        values.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**values)

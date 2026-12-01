"""Client MQTT: riceve lo stream dei sensori Eltek (AWS IoT) e lo salva in MongoDB."""

from __future__ import annotations

import json
import ssl
import time
from typing import Any

import paho.mqtt.client as mqtt
import pymongo
from pydantic import ValidationError

from water.core.logs import get_logger
from water.core.models import SensorReading
from water.mqtt.settings import MqttSettings

logger = get_logger(__name__)


class MidoriMQTTClient:
    """Sottoscrive ``<device>/out/datastream`` e inserisce ogni campione in ``water-flow``.

    All'avvio (e a ogni riconnessione) invia ``<device>/setdatastream`` con frequenza e
    durata configurate, così lo streaming riparte anche dopo una disconnessione.
    """

    def __init__(self, settings: MqttSettings) -> None:
        self.settings = settings
        self._mongo = pymongo.MongoClient(settings.mongo_uri)
        db = self._mongo[settings.database]
        self.water_flow = db[settings.collection]
        self.devices_collection = db[settings.devices_collection]
        self._register_devices()

        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=settings.client_id)
        self.client.tls_set(
            ca_certs=str(settings.ca_path),
            certfile=str(settings.cert_path),
            keyfile=str(settings.key_path),
            cert_reqs=ssl.CERT_REQUIRED,
            tls_version=ssl.PROTOCOL_TLS_CLIENT,
        )
        self.client.reconnect_delay_set(min_delay=1, max_delay=120)
        self.client.on_connect = self.on_connect
        self.client.on_message = self.on_message
        self.client.on_disconnect = self.on_disconnect
        self.received = 0

    def _register_devices(self) -> None:
        for device_id in self.settings.devices:
            doc = {
                "device_id": device_id,
                "config": {"frequency": self.settings.frequency, "duration": self.settings.duration},
            }
            if self.devices_collection.count_documents(doc) == 0:
                logger.info(f"Registro il device {doc}")
                self.devices_collection.insert_one(doc)

    # ------------------------------------------------------------------ callback paho (API v2)
    def on_connect(self, client: mqtt.Client, userdata: Any, flags: Any, reason_code: Any, properties: Any) -> None:
        """Sottoscrive i topic e (ri)avvia lo streaming dei device.

        Args:
            client: Client paho.
            userdata: Dati utente (non usati).
            flags: Flag di connessione.
            reason_code: Esito della connessione.
            properties: Proprietà MQTT v5 (non usate).
        """
        if reason_code.is_failure:
            logger.error(f"Connessione fallita: {reason_code}")
            return
        topics = [(f"{d}/out/datastream", 0) for d in self.settings.devices]
        client.subscribe(topics)
        logger.info(f"Connesso a {self.settings.host}, sottoscritti {len(topics)} topic")
        self.send_set_datastream()

    def on_disconnect(self, client: mqtt.Client, userdata: Any, flags: Any, reason_code: Any, properties: Any) -> None:
        """Registra la disconnessione (la riconnessione è automatica in ``loop_forever``).

        Args:
            client: Client paho.
            userdata: Dati utente (non usati).
            flags: Flag di disconnessione.
            reason_code: Motivo della disconnessione.
            properties: Proprietà MQTT v5 (non usate).
        """
        logger.warning(f"Disconnesso ({reason_code}), riconnessione automatica")

    def on_message(self, client: mqtt.Client, userdata: Any, msg: mqtt.MQTTMessage) -> None:
        """Valida il payload e lo inserisce in MongoDB.

        Args:
            client: Client paho.
            userdata: Dati utente (non usati).
            msg: Messaggio ricevuto.
        """
        try:
            reading = SensorReading.model_validate(json.loads(msg.payload.decode("utf-8")))
        except (ValidationError, json.JSONDecodeError, UnicodeDecodeError) as e:
            logger.warning(f"Payload non valido da {msg.topic}: {e}")
            return
        try:
            self.water_flow.insert_one(reading.to_document())
            self.received += 1
            if self.received % 10_000 == 0:
                logger.info(f"{self.received} campioni salvati")
        except Exception:
            logger.exception(f"Errore nel salvataggio del messaggio da {msg.topic}")

    # ------------------------------------------------------------------ comandi
    def send_set_datastream(self) -> None:
        """Chiede a ogni device di trasmettere con la frequenza/durata configurate."""
        payload = json.dumps({"frequency": self.settings.frequency, "duration": self.settings.duration})
        for device_id in self.settings.devices:
            topic = f"{device_id}/setdatastream"
            logger.debug(f"Invio a {topic}: {payload}")
            self.client.publish(topic, payload)
            time.sleep(0.1)

    def run_forever(self) -> None:
        """Si connette e resta in ascolto finché non viene interrotto (Ctrl+C)."""
        logger.info(f"Connessione a {self.settings.host}:{self.settings.port}")
        self.client.connect(self.settings.host, self.settings.port)
        try:
            self.client.loop_forever(retry_first_connection=True)
        except KeyboardInterrupt:
            logger.info("Interrotto dall'utente")
        finally:
            self.client.disconnect()
            self._mongo.close()
            logger.info(f"Chiuso. Campioni salvati in questa sessione: {self.received}")

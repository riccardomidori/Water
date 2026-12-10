"""Modelli Pydantic per i dati che attraversano i confini dei sub-package
(report, qualità del dato, allarmi, validazione, questionari, payload MQTT).

Le tabelle grandi (campioni, usi, profili giornalieri) restano ``polars.DataFrame``;
tutto ciò che è un "documento" (report JSON, messaggio, configurazione) è un modello.
"""

from __future__ import annotations

import datetime as dt
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Severity = Literal["info", "warning", "critical"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ----------------------------------------------------------------------------- qualità del dato
class DataQuality(_Model):
    """Metriche di qualità del segnale grezzo dopo la pulizia."""

    samples: int
    median_sampling_s: float
    span_h: float
    coverage_pct: float
    gaps_over_max: int
    longest_gap_min: float
    pressure_error_codes: int
    flow_error_codes: int
    counter_samples_repaired: int
    counter_resets: int
    volume_counter_l: float
    volume_flow_integral_l: float
    counter_vs_flow_ratio: float | None = None


# ----------------------------------------------------------------------------- allarmi
class Alert(_Model):
    """Allarme di perdita/anomalia."""

    type: str
    severity: Severity
    start: str
    end: str
    est_loss_l_day: float | None = None
    evidence: str


class EndUseShare(_Model):
    """Ripartizione del consumo per tipo di uso."""

    end_use: str
    uses: int
    volume_l: float
    mean_volume_l: float
    median_duration_s: float
    median_flow_lpm: float
    mean_confidence: float
    share_pct: float
    l_per_day: float
    uses_per_day: float


# ----------------------------------------------------------------------------- insight
class ShowerSavings(_Model):
    docce_per_giorno: float
    durata_mediana_min: float
    portata_mediana_lpm: float
    litri_giorno: float
    energia_acs_kwh_giorno: float
    risparmio_soffione_efficiente_pct: float
    risparmio_doccia_5min_pct: float
    risparmio_annuo_eur: float


class ToiletSavings(_Model):
    scarichi_per_giorno: float
    volume_mediano_l: float
    doppio_tasto_rilevato: bool
    risparmio_cassetta_efficiente_l_giorno: float


class TapSavings(_Model):
    portata_mediana_lpm: float
    litri_giorno: float
    aeratore_consigliato: bool
    risparmio_aeratore_l_giorno: float


class Savings(_Model):
    doccia: ShowerSavings | None = None
    wc: ToiletSavings | None = None
    rubinetti: TapSavings | None = None


class PressureReport(_Model):
    statica_mediana_mbar: float
    statica_p05_mbar: float
    statica_p95_mbar: float
    escursione_giornaliera_mbar: float
    troppo_alta: bool
    troppo_bassa: bool
    note: str | None = None


class WaterHammerReport(_Model):
    eventi: int
    picco_max_mbar: float


class HydraulicReport(_Model):
    k_mediano_mbar_per_lpm2: float
    caduta_mediana_mbar: float


class TemperatureReport(_Model):
    acqua_mediana_c: float
    acqua_max_c: float
    acqua_min_c: float
    rischio_legionella: bool
    rischio_gelo: bool
    ambiente_mediana_c: float | None = None
    nota: str | None = None


class PlantReport(_Model):
    pressione: PressureReport | None = None
    colpi_ariete: WaterHammerReport | None = None
    resistenza_idraulica: HydraulicReport | None = None
    temperatura: TemperatureReport | None = None


class PerCapita(_Model):
    occupanti: int
    litri_persona_giorno: float
    benchmark_italia: float
    rapporto_vs_benchmark: float


class AnomalousDay(_Model):
    day: dt.date
    volume_l: float
    robust_z: float


class VacancyPeriod(_Model):
    start: dt.datetime
    end: dt.datetime
    hours: float


class Insights(_Model):
    risparmio: Savings = Field(default_factory=Savings)
    impianto: PlantReport = Field(default_factory=PlantReport)
    pro_capite: PerCapita | None = None
    giorni_anomali: list[AnomalousDay] = Field(default_factory=list)
    periodi_casa_vuota: list[VacancyPeriod] = Field(default_factory=list)
    firmware: str | None = None


class Recommendation(_Model):
    """Azione di water coaching per un'abitazione."""

    device_id: str
    item: str
    priority: Literal["alta", "media", "bassa"]
    title: str
    action: str
    saving_m3_year: float | None = None
    saving_eur_year: float | None = None
    saving_kwh_year: float | None = None


# ----------------------------------------------------------------------------- report
class AnalysisReport(_Model):
    """Documento finale di un'analisi (serializzato in ``<device>_report.json``)."""

    device_id: str | None
    period_start: str
    period_end: str
    data_quality: DataQuality
    total_volume_l: float
    mean_l_per_day: float
    end_use_breakdown: list[EndUseShare]
    alerts: list[Alert]
    insights: Insights


# ----------------------------------------------------------------------------- validazione
class ClassScore(_Model):
    n: int
    precision: float
    recall: float
    f1: float
    presence_recall: float | None = None


class ConfusionCell(_Model):
    label_group: str
    pred_group: str
    count: int


class ValidationReport(_Model):
    """Confronto tra usi classificati ed etichette (diario o ground truth)."""

    labels: int
    matched_pct: float
    accuracy_on_matched: float | None
    presence_recall: float | None
    per_class: dict[str, ClassScore]
    confusion: list[ConfusionCell]


# ----------------------------------------------------------------------------- abitazione
class HouseholdSurvey(_Model):
    """Questionario "Descrizione utenza" (numeri; ``3`` significa "3 o più")."""

    house_type: str | None = None
    surface: str | None = None
    adults: int = 0
    children: int = 0
    elderly: int = 0
    bathrooms: int | None = None
    toilet_flush: str | None = None
    showers: int | None = None
    sinks: int | None = None
    bidets: int | None = None
    bathtubs: int | None = None
    whirlpools: int | None = None
    washing_machines: int | None = None
    dishwashers: int | None = None
    hot_water: list[str] = Field(default_factory=list)

    @property
    def occupants(self) -> int | None:
        """Numero di occupanti (``None`` se il questionario è vuoto)."""
        n = self.adults + self.children + self.elderly
        return n or None

    def fixtures(self) -> dict[str, bool]:
        """Classi di uso presenti/assenti, per il classificatore.

        Returns:
            Mappa classe -> presente. Le classi non indicate nel questionario sono omesse
            (quindi restano possibili).
        """
        out: dict[str, bool] = {}
        if self.showers is not None:
            out["doccia"] = self.showers > 0
        if self.bathtubs is not None or self.whirlpools is not None:
            out["vasca"] = (self.bathtubs or 0) + (self.whirlpools or 0) > 0
        if self.bidets is not None:
            out["bidet"] = self.bidets > 0
        if self.washing_machines is not None:
            out["lavatrice"] = self.washing_machines > 0
        if self.dishwashers is not None:
            out["lavastoviglie"] = self.dishwashers > 0
        return out


class DeviceProfile(_Model):
    """Metadati noti di un dispositivo (abbinamento diario/questionario)."""

    device_id: str
    diary: str | None = None
    survey: str | None = None
    occupants: int | None = None
    notes: str | None = None


# ----------------------------------------------------------------------------- MQTT
class SensorReading(_Model):
    """Messaggio ``<device>/out/datastream`` del sensore Eltek."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    unique_name: str = Field(alias="UniqueName")
    timestamp: dict = Field(alias="Timestamp")
    water_flow: dict = Field(alias="WaterFlow")
    water_temperature: dict = Field(alias="WaterTemperature")
    volume: dict = Field(alias="Volume")
    water_pressure: dict = Field(alias="WaterPressure")
    ambient_temperature: dict = Field(alias="AmbientTemperature")
    valve_state: dict = Field(alias="ValveState")

    @property
    def date(self) -> dt.datetime:
        """Timestamp del campione (ora locale naive, come lo storico in MongoDB)."""
        return dt.datetime.fromtimestamp(self.timestamp["epoch"] / 1000)

    def to_document(self) -> dict:
        """Documento MongoDB nel formato storico della collezione ``water-flow``.

        Returns:
            Dizionario pronto per ``insert_one`` (confine con il driver MongoDB).
        """
        return {
            "device_id": self.unique_name,
            "date": self.date,
            "water-flow": self.water_flow,
            "water-temperature": self.water_temperature,
            "water-volume": self.volume,
            "water-pressure": self.water_pressure,
            "ambient-temperature": self.ambient_temperature,
            "volume": self.volume,
            "valve-state": self.valve_state,
        }

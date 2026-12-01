"""Metadati noti dei dispositivi: abbinamento a diari e questionari forniti dagli utenti."""

from __future__ import annotations

from pathlib import Path

from water.core.models import DeviceProfile, HouseholdSurvey
from water.sources.diary import load_survey

DATA_DIR = Path("data")

DEVICES: dict[str, DeviceProfile] = {
    "EWCA30196": DeviceProfile(
        device_id="EWCA30196",
        diary="DG Raccolta dati.xlsx",
        survey="DG Descrizione utenza.xlsx",
        notes="Utenza DG, diario 06-11/03/2026 (file del 12/3/26).",
    ),
    "EWCS30143": DeviceProfile(
        device_id="EWCS30143",
        diary="Raccolta dati_B.xlsx",
        survey="Descrizione utenza_B.xlsx",
        notes="Utenza B, diario 09-13/03/2026. Nel dump MongoDB i dati del device terminano il 20/02/2026.",
    ),
    "EWCA30197": DeviceProfile(
        device_id="EWCA30197",
        diary="L Raccolta dati.csv",
        occupants=1,
        notes="Utenza L (single, nessun questionario). Diario cartaceo trascritto da 'L Raccolta dati.pdf'.",
    ),
}


def device_profile(device_id: str) -> DeviceProfile | None:
    """Profilo noto di un dispositivo.

    Args:
        device_id: Identificativo del sensore.

    Returns:
        Il profilo o ``None`` se il device non ha metadati.
    """
    return DEVICES.get(device_id)


def diary_path(device_id: str, data_dir: Path = DATA_DIR) -> Path | None:
    """Percorso del diario del device, se esiste.

    Args:
        device_id: Identificativo del sensore.
        data_dir: Cartella dei dati.

    Returns:
        Il file del diario o ``None``.
    """
    prof = DEVICES.get(device_id)
    if prof is None or prof.diary is None:
        return None
    path = data_dir / prof.diary
    return path if path.exists() else None


def household_survey(device_id: str, data_dir: Path = DATA_DIR) -> HouseholdSurvey | None:
    """Questionario del device (con gli occupanti noti se il questionario manca).

    Args:
        device_id: Identificativo del sensore.
        data_dir: Cartella dei dati.

    Returns:
        Il questionario o ``None`` se non c'è alcuna informazione.
    """
    prof = DEVICES.get(device_id)
    if prof is None:
        return None
    if prof.survey and (data_dir / prof.survey).exists():
        return load_survey(data_dir / prof.survey)
    if prof.occupants:
        return HouseholdSurvey(adults=prof.occupants)
    return None

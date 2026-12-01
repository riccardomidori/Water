"""Sorgenti dati: MongoDB/export del sensore, diari e questionari, registro dei device."""

from __future__ import annotations

from water.sources.diary import load_diary, load_survey
from water.sources.mongo import MongoWaterSource, load_export
from water.sources.registry import device_profile, diary_path, household_survey

__all__ = [
    "MongoWaterSource",
    "device_profile",
    "diary_path",
    "household_survey",
    "load_diary",
    "load_export",
    "load_survey",
]

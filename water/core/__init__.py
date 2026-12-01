"""Componenti condivisi: configurazione della pipeline, logging, modelli Pydantic."""

from __future__ import annotations

from water.core.config import AnalyticsConfig
from water.core.logs import get_logger, setup_logging

__all__ = ["AnalyticsConfig", "get_logger", "setup_logging"]

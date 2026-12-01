"""Presentazione dei risultati: console (logging), file e grafici."""

from __future__ import annotations

from water.reporting.console import log_analysis, log_table, log_validation
from water.reporting.writer import save_analysis, save_validation

__all__ = ["log_analysis", "log_table", "log_validation", "save_analysis", "save_validation"]

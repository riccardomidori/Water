"""Configurazione centralizzata del logging (console + file a rotazione giornaliera)."""

from __future__ import annotations

import logging
import sys
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path

ROOT_LOGGER = "water"
_FORMAT = "%(asctime)s %(name)s %(levelname)s %(message)s"


def setup_logging(
    level: int | str = logging.INFO,
    log_dir: Path | None = Path("log"),
    log_file: str = "water.log",
    console_format: str = "%(message)s",
) -> logging.Logger:
    """Configura il logger radice del pacchetto `water`.

    Args:
        level: Livello minimo (es. ``logging.INFO`` o ``"debug"``).
        log_dir: Cartella dei file di log; ``None`` disabilita il file.
        log_file: Nome del file di log (ruotato a mezzanotte, 30 copie).
        console_format: Formato dei messaggi in console. Il default stampa solo il
            messaggio, così le tabelle dei risultati restano leggibili.

    Returns:
        Il logger radice ``water``.
    """
    if isinstance(level, str):
        level = logging.getLevelNamesMapping().get(level.upper(), logging.INFO)
    logger = logging.getLogger(ROOT_LOGGER)
    logger.handlers.clear()
    logger.setLevel(level)
    logger.propagate = False

    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(logging.Formatter(console_format))
    logger.addHandler(console)

    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = TimedRotatingFileHandler(
            log_dir / log_file, when="midnight", backupCount=30, delay=True, encoding="utf-8"
        )
        file_handler.setFormatter(logging.Formatter(_FORMAT))
        logger.addHandler(file_handler)
    return logger


def get_logger(name: str) -> logging.Logger:
    """Restituisce un logger figlio di ``water``.

    Args:
        name: Nome del modulo (tipicamente ``__name__``).

    Returns:
        Logger con prefisso ``water``.
    """
    if name.startswith(f"{ROOT_LOGGER}.") or name == ROOT_LOGGER:
        return logging.getLogger(name)
    return logging.getLogger(f"{ROOT_LOGGER}.{name}")

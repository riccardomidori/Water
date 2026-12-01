"""Midori Water: analisi dei dati dei sensori d'acqua residenziali Eltek.

Sub-package:
    core       configurazione, logging, modelli Pydantic
    sources    MongoDB/export, diari e questionari, registro dei device
    analysis   pulizia, eventi, disaggregazione, leak detection, insight, simulazione
    reporting  visualizzazione in console, salvataggio file e grafici
    mqtt       acquisizione dal broker AWS IoT e scrittura su MongoDB

Esempio:
    >>> from water.analysis import analyze_device
    >>> res = analyze_device("EWCA30196", datetime(2026, 3, 1), datetime(2026, 3, 15))
"""

from __future__ import annotations

__version__ = "0.2.0"

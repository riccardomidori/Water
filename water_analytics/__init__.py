"""Servizio di analisi dei dati di un contatore/sensore d'acqua residenziale ad alta frequenza.

Uso tipico:
    from water_analytics import analyze_device
    res = analyze_device("EWCA30196", datetime(2026, 3, 1), datetime(2026, 3, 15))
    res.save("output/EWCA30196")
"""
from .config import AnalyticsConfig
from .pipeline import AnalysisResult, analyze, analyze_device

__all__ = ["AnalyticsConfig", "AnalysisResult", "analyze", "analyze_device"]

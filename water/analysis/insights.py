"""Analisi aggiuntive: consumi, profili, potenziale di risparmio, qualità impianto."""

from __future__ import annotations

import numpy as np
import polars as pl

from water.core.config import InsightConfig
from water.core.models import (
    HydraulicReport,
    PerCapita,
    PlantReport,
    PressureReport,
    Savings,
    ShowerSavings,
    TapSavings,
    TemperatureReport,
    ToiletSavings,
    WaterHammerReport,
)

KWH_PER_L_K = 1.163e-3  # energia per scaldare 1 litro di 1 K


def _days(uses: pl.DataFrame) -> float:
    return max((uses["start"].max() - uses["start"].min()).total_seconds() / 86400.0, 1.0)


def breakdown(uses: pl.DataFrame) -> pl.DataFrame:
    """Ripartizione del consumo per tipo di uso.

    Args:
        uses: Usi classificati (colonna ``end_use``).

    Returns:
        Una riga per uso con conteggi, litri, quota % e litri/giorno.
    """
    if uses.is_empty():
        return pl.DataFrame()
    tot = max(float(uses["volume_l"].sum()), 1e-6)
    days = _days(uses)
    return (
        uses.group_by("end_use")
        .agg(
            uses=pl.len(),
            volume_l=pl.col("volume_l").sum(),
            mean_volume_l=pl.col("volume_l").mean(),
            median_duration_s=pl.col("duration_s").median(),
            median_flow_lpm=pl.col("plateau_flow_lpm").median(),
            mean_confidence=pl.col("confidence").mean(),
        )
        .with_columns(
            share_pct=100 * pl.col("volume_l") / tot,
            l_per_day=pl.col("volume_l") / days,
            uses_per_day=pl.col("uses") / days,
        )
        .sort("volume_l", descending=True)
    )


def daily_profile(df: pl.DataFrame, uses: pl.DataFrame) -> pl.DataFrame:
    """Consumo giornaliero (totale e per uso) con z-score robusto dei giorni anomali.

    Args:
        df: Campioni puliti.
        uses: Usi classificati.

    Returns:
        Una riga per giorno; ``anomalous_day`` se |z| > 3.5 rispetto ai 28 giorni precedenti.
    """
    daily = (
        df.group_by(day=pl.col("date").dt.date())
        .agg(
            volume_l=pl.col("step_volume_l").sum(),
            counter_l=pl.col("counter_dv_l").sum(),
            max_flow_lpm=pl.col("flow").max(),
            coverage_pct=100 * pl.col("dt_s").clip(0, 6).sum() / 86400,
        )
        .sort("day")
    )
    if uses.height:
        piv = uses.group_by(day=pl.col("start").dt.date()).agg(
            [
                pl.col("volume_l").filter(pl.col("end_use") == c).sum().alias(f"l_{c}")
                for c in uses["end_use"].unique().sort().to_list()
            ]
        )
        daily = daily.join(piv, on="day", how="left")
    v = daily["volume_l"].to_numpy()
    z = np.full(v.size, np.nan)
    for i in range(v.size):
        hist = v[max(0, i - 28) : i]
        if hist.size >= 7:
            med = np.median(hist)
            mad = np.median(np.abs(hist - med)) * 1.4826
            z[i] = (v[i] - med) / max(mad, 0.1 * med + 1)
    return daily.with_columns(robust_z=pl.Series(z), anomalous_day=pl.Series(np.abs(np.nan_to_num(z)) > 3.5))


def hourly_profile(uses: pl.DataFrame) -> pl.DataFrame:
    """Profilo orario medio (litri e usi al giorno per ora, uso prevalente).

    Args:
        uses: Usi classificati.

    Returns:
        Una riga per ora del giorno.
    """
    if uses.is_empty():
        return pl.DataFrame()
    days = _days(uses)
    return (
        uses.group_by(hour=pl.col("start").dt.hour())
        .agg(
            l_per_day=pl.col("volume_l").sum() / days,
            uses_per_day=pl.len() / days,
            top_use=pl.col("end_use").mode().first(),
        )
        .sort("hour")
    )


def savings(uses: pl.DataFrame, cfg: InsightConfig) -> Savings:
    """Potenziale di risparmio (acqua, energia, €) per azioni concrete.

    Args:
        uses: Usi classificati.
        cfg: Tariffe e parametri di riferimento.

    Returns:
        Risparmi per doccia, WC e rubinetti (``None`` dove non ci sono usi).
    """
    out = Savings()
    if uses.is_empty():
        return out
    days = _days(uses)
    sh = uses.filter(pl.col("end_use") == "doccia")
    if sh.height:
        # una doccia interrotta (più spezzoni) conta come una sola doccia
        if "shower_session" in sh.columns:
            sh = (
                sh.with_columns(_sid=pl.coalesce(pl.col("shower_session") * -1 - 1, pl.col("use_id").cast(pl.Int64)))
                .group_by("_sid")
                .agg(
                    volume_l=pl.col("volume_l").sum(),
                    duration_s=(pl.col("end").max() - pl.col("start").min()).dt.total_seconds(),
                    plateau_flow_lpm=pl.col("plateau_flow_lpm").median(),
                )
            )
        flow = float(sh["plateau_flow_lpm"].median())
        dur_min = float(sh["duration_s"].median()) / 60
        vol_day = float(sh["volume_l"].sum()) / days
        kwh_per_l = cfg.hot_water_fraction_shower * cfg.hot_water_delta_t_c * KWH_PER_L_K / cfg.heater_efficiency
        save_flow = max(0.0, 1 - cfg.efficient_shower_lpm / flow) if flow > 0 else 0.0
        save_time = max(0.0, 1 - 5.0 / dur_min) if dur_min > 0 else 0.0  # doccia da 5 minuti
        eur_per_l = cfg.tariff_eur_per_m3 / 1000 + kwh_per_l * cfg.energy_price_eur_kwh
        out.doccia = ShowerSavings(
            docce_per_giorno=round(sh.height / days, 2),
            durata_mediana_min=round(dur_min, 1),
            portata_mediana_lpm=round(flow, 2),
            litri_giorno=round(vol_day, 1),
            energia_acs_kwh_giorno=round(vol_day * kwh_per_l, 2),
            risparmio_soffione_efficiente_pct=round(100 * save_flow, 1),
            risparmio_doccia_5min_pct=round(100 * save_time, 1),
            risparmio_annuo_eur=round(365 * vol_day * max(save_flow, save_time) * eur_per_l, 0),
        )
    wc = uses.filter(pl.col("end_use") == "wc")
    if wc.height:
        vols = wc["volume_l"].to_numpy()
        bimodal = False  # cassetta a doppio tasto -> distribuzione bimodale dei volumi
        if vols.size >= 10:
            lo, hi = np.percentile(vols, [20, 80])
            bimodal = bool(hi / max(lo, 0.1) > 1.6)
        vol_med = float(np.median(vols))
        out.wc = ToiletSavings(
            scarichi_per_giorno=round(wc.height / days, 2),
            volume_mediano_l=round(vol_med, 2),
            doppio_tasto_rilevato=bimodal,
            risparmio_cassetta_efficiente_l_giorno=round(
                max(0.0, vol_med - cfg.efficient_toilet_l) * wc.height / days, 1
            ),
        )
    taps = uses.filter(pl.col("end_use").is_in(["rubinetto", "rubinetto_prolungato"]))
    if taps.height:
        flow = float(taps["plateau_flow_lpm"].median())
        vol_day = float(taps["volume_l"].sum()) / days
        out.rubinetti = TapSavings(
            portata_mediana_lpm=round(flow, 2),
            litri_giorno=round(vol_day, 1),
            aeratore_consigliato=flow > 6.0,
            risparmio_aeratore_l_giorno=round(vol_day * max(0.0, 1 - 5.0 / flow), 1) if flow > 0 else 0.0,
        )
    return out


def per_capita(total_l_per_day: float, cfg: InsightConfig) -> PerCapita | None:
    """Consumo pro capite rispetto al benchmark italiano.

    Args:
        total_l_per_day: Consumo medio dell'abitazione.
        cfg: Contiene il numero di occupanti (se noto) e il benchmark.

    Returns:
        Confronto pro capite, ``None`` se gli occupanti non sono noti.
    """
    if not cfg.occupants:
        return None
    lpcd = total_l_per_day / cfg.occupants
    return PerCapita(
        occupanti=cfg.occupants,
        litri_persona_giorno=round(lpcd, 1),
        benchmark_italia=cfg.benchmark_l_per_person_day,
        rapporto_vs_benchmark=round(lpcd / cfg.benchmark_l_per_person_day, 2),
    )


def plant_report(df: pl.DataFrame, events: pl.DataFrame, cfg: InsightConfig) -> PlantReport:
    """Stato dell'impianto: pressione, colpi d'ariete, resistenza idraulica, temperatura.

    Args:
        df: Campioni puliti.
        events: Eventi (prima della scomposizione) con le feature di pressione.
        cfg: Soglie di riferimento. Le analisi termiche girano solo con
            ``use_water_temperature=True``.

    Returns:
        Report dell'impianto.
    """
    res = PlantReport()
    idle = df.filter(pl.col("flow") <= 0)
    if idle.height and idle["pressure"].drop_nulls().len():
        p = idle["pressure"].drop_nulls()
        hourly = idle.group_by(h=pl.col("date").dt.hour()).agg(p=pl.col("pressure").median()).sort("h")
        med = float(p.median())
        res.pressione = PressureReport(
            statica_mediana_mbar=med,
            statica_p05_mbar=float(p.quantile(0.05)),
            statica_p95_mbar=float(p.quantile(0.95)),
            escursione_giornaliera_mbar=float(hourly["p"].max() - hourly["p"].min()),
            troppo_alta=med > cfg.high_pressure_mbar,
            troppo_bassa=med < cfg.low_pressure_mbar,
            note=(
                "Pressione elevata: un riduttore di pressione riduce consumi, perdite e usura"
                if med > cfg.high_pressure_mbar
                else None
            ),
        )
    if events.height and "water_hammer_mbar" in events.columns:
        wh = events.filter(pl.col("water_hammer_mbar") > cfg.water_hammer_mbar)
        res.colpi_ariete = WaterHammerReport(
            eventi=wh.height, picco_max_mbar=float(events["water_hammer_mbar"].max() or 0)
        )
    if events.height and "pressure_drop_mbar" in events.columns:
        e = events.filter(pl.col("plateau_flow_lpm") > 3)
        if e.height > 10:
            # resistenza idraulica media dell'impianto: se cresce nel tempo -> filtri/calcare
            res.resistenza_idraulica = HydraulicReport(
                k_mediano_mbar_per_lpm2=float(e["hydraulic_k"].median()),
                caduta_mediana_mbar=float(e["pressure_drop_mbar"].median()),
            )
    t = df["water_temp"].drop_nulls()
    if cfg.use_water_temperature and t.len():
        a = df["ambient_temp"].drop_nulls()
        res.temperatura = TemperatureReport(
            acqua_mediana_c=float(t.median()),
            acqua_max_c=float(t.max()),
            acqua_min_c=float(t.min()),
            rischio_legionella=float(t.quantile(0.9)) > cfg.legionella_cold_temp_c,
            rischio_gelo=float(t.min()) <= cfg.freeze_temp_c,
            ambiente_mediana_c=float(a.median()) if a.len() else None,
            nota="La sonda misura la temperatura del tubo/ambiente, non dell'acqua: valori indicativi.",
        )
    return res


def vacancy_periods(df: pl.DataFrame, min_hours: float = 20.0) -> pl.DataFrame:
    """Periodi senza alcun uso (casa vuota).

    Utili per validare l'assenza di perdite e per servizi di sicurezza (anziani soli:
    assenza di prelievi al mattino).

    Args:
        df: Campioni puliti.
        min_hours: Durata minima del periodo senza prelievi.

    Returns:
        DataFrame ``start, end, hours``.
    """
    on = df.filter(pl.col("flow") > 0.3).select("date")
    if on.height < 2:
        return pl.DataFrame(schema={"start": pl.Datetime("us"), "end": pl.Datetime("us"), "hours": pl.Float64})
    g = on.with_columns(nxt=pl.col("date").shift(-1)).with_columns(
        hours=(pl.col("nxt") - pl.col("date")).dt.total_seconds() / 3600
    )
    return g.filter(pl.col("hours") >= min_hours).rename({"date": "start", "nxt": "end"})

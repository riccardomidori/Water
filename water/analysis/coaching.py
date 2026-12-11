"""Water coaching: spreco stimato, punteggio e raccomandazioni per abitazione.

Lo spreco è la parte del consumo evitabile senza rinunce, stimata uso per uso:

* **perdite**: rabbocchi della cassetta che perde, flusso basso continuo (< 1 l/min per
  > 20 min), volume "nascosto" registrato dal contatore a flussimetro fermo;
* **doccia oltre l'obiettivo**: volume oltre ``min(portata, 8 l/min) x 5 min``;
* **cassetta WC oltre 6 l** per scarico (standard del doppio tasto 6/3 l);
* **rubinetti senza aeratore**: oltre 6 l/min un aeratore porta la portata a ~5 l/min.

Ogni voce è espressa in l/giorno, m³/anno, €/anno e, per la doccia, kWh e kg CO₂ di
acqua calda evitata. Le soglie sono in :class:`CoachingConfig`.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from water.core.models import Recommendation


@dataclass
class CoachingConfig:
    """Obiettivi e fattori di conversione per il coaching."""

    shower_target_min: float = 5.0
    shower_target_lpm: float = 8.0
    toilet_target_l: float = 6.0
    aerator_threshold_lpm: float = 6.0
    aerator_flow_lpm: float = 5.0
    tariff_eur_per_m3: float = 2.3
    hot_fraction_shower: float = 0.6
    hot_delta_t_c: float = 25.0
    heater_efficiency: float = 0.9
    energy_eur_per_kwh: float = 0.12
    electricity_eur_per_kwh: float = 0.28  # elettricità domestica (assunzione, mercato libero 2026)
    co2_kg_per_kwh: float = 0.2  # caldaia a gas (~0.2 kg CO2/kWh termico)
    benchmark_l_person_day: float = 215.0
    min_saving_m3_year: float = 1.0  # sotto questa soglia un'azione non-perdita non viene proposta

    @property
    def kwh_per_hot_litre(self) -> float:
        """kWh per litro di doccia (quota calda riscaldata di ``hot_delta_t_c``)."""
        return self.hot_fraction_shower * self.hot_delta_t_c * 1.163e-3 / self.heater_efficiency


WASTE_ITEMS = {
    "perdita_wc": "Cassetta WC che perde",
    "flusso_continuo": "Flusso basso continuo (gocciolamento / perdita)",
    "perdita_nascosta": "Perdita sotto la soglia del flussimetro",
    "doccia_extra": "Doccia oltre 5 minuti / 8 l/min",
    "wc_extra": "Scarichi oltre 6 litri",
    "rubinetti_aeratore": "Rubinetti senza aeratore (> 6 l/min)",
}
LEAK_ITEMS = ("perdita_wc", "flusso_continuo", "perdita_nascosta")


def shower_sessions(uses: pl.DataFrame) -> pl.DataFrame:
    """Raggruppa gli spezzoni di una stessa doccia (``shower_session``) in una doccia.

    Args:
        uses: Usi di flotta con ``device_id``, ``month``, ``end_use``.

    Returns:
        Una riga per doccia: ``device_id, start, volume_l, duration_s, flow_lpm``.
    """
    sh = uses.filter(pl.col("end_use") == "doccia")
    if sh.is_empty():
        return pl.DataFrame(
            schema={
                "device_id": pl.Utf8,
                "start": pl.Datetime("us"),
                "volume_l": pl.Float64,
                "duration_s": pl.Float64,
                "flow_lpm": pl.Float64,
            }
        )
    return (
        sh.with_columns(
            _sid=pl.when(pl.col("shower_session").is_not_null())
            .then(pl.format("s{}", pl.col("shower_session")))
            .otherwise(pl.format("u{}", pl.col("use_id")))
        )
        .group_by("device_id", "month", "_sid")
        .agg(
            start=pl.col("start").min(),
            volume_l=pl.col("volume_l").sum(),
            duration_s=(pl.col("end").max() - pl.col("start").min()).dt.total_seconds().cast(pl.Float64),
            flow_lpm=pl.col("plateau_flow_lpm").median(),
        )
        .drop("_sid", "month")
        .sort("device_id", "start")
    )


def waste_by_device(
    uses: pl.DataFrame,
    low_flow: pl.DataFrame,
    subthreshold: pl.DataFrame,
    days: pl.DataFrame,
    cfg: CoachingConfig | None = None,
) -> pl.DataFrame:
    """Litri/giorno sprecati per voce e per abitazione.

    Args:
        uses: Usi di flotta.
        low_flow: Episodi di flusso basso continuo (``device_id, volume_l``).
        subthreshold: Volume nascosto per giorno (``device_id, hidden_volume_l, observed_s``).
        days: Giorni osservati per device (``device_id, days``).
        cfg: Obiettivi del coaching.

    Returns:
        Una riga per (device, voce) con ``l_day``, ``m3_year``, ``eur_year``, ``kwh_year``,
        ``co2_kg_year`` e ``is_leak``.
    """
    cfg = cfg or CoachingConfig()
    parts: list[pl.DataFrame] = []

    def add(item: str, df: pl.DataFrame) -> None:
        if df.height:
            parts.append(df.select("device_id", pl.lit(item).alias("item"), pl.col("litres").cast(pl.Float64)))

    add(
        "perdita_wc",
        uses.filter(pl.col("end_use") == "perdita_wc").group_by("device_id").agg(litres=pl.col("volume_l").sum()),
    )
    if low_flow.height:
        add("flusso_continuo", low_flow.group_by("device_id").agg(litres=pl.col("volume_l").sum()))
    if subthreshold.height:
        add(
            "perdita_nascosta",
            subthreshold.filter(pl.col("observed_s") > 4 * 3600)
            .group_by("device_id")
            .agg(litres=pl.col("hidden_volume_l").fill_nan(0).sum()),
        )
    sh = shower_sessions(uses).with_columns(
        target=pl.min_horizontal(pl.col("flow_lpm"), pl.lit(cfg.shower_target_lpm))
        * pl.min_horizontal(pl.col("duration_s") / 60, pl.lit(cfg.shower_target_min))
    )
    add(
        "doccia_extra",
        sh.group_by("device_id").agg(litres=(pl.col("volume_l") - pl.col("target")).clip(lower_bound=0).sum()),
    )
    add(
        "wc_extra",
        uses.filter(pl.col("end_use") == "wc")
        .group_by("device_id")
        .agg(litres=(pl.col("volume_l") - cfg.toilet_target_l).clip(lower_bound=0).sum()),
    )
    add(
        "rubinetti_aeratore",
        uses.filter(
            pl.col("end_use").is_in(["rubinetto", "rubinetto_prolungato"])
            & (pl.col("plateau_flow_lpm") > cfg.aerator_threshold_lpm)
        )
        .group_by("device_id")
        .agg(litres=(pl.col("volume_l") * (1 - cfg.aerator_flow_lpm / pl.col("plateau_flow_lpm"))).sum()),
    )
    if not parts:
        return pl.DataFrame()
    eur_per_l = cfg.tariff_eur_per_m3 / 1000
    return (
        pl.concat(parts)
        .join(days, on="device_id", how="left")
        .with_columns(l_day=pl.col("litres") / pl.col("days"))
        .with_columns(
            m3_year=pl.col("l_day") * 365 / 1000,
            kwh_year=pl.when(pl.col("item") == "doccia_extra")
            .then(pl.col("l_day") * 365 * cfg.kwh_per_hot_litre)
            .otherwise(0.0),
            is_leak=pl.col("item").is_in(list(LEAK_ITEMS)),
            label=pl.col("item").replace_strict(WASTE_ITEMS, default=None),
        )
        .with_columns(
            eur_year=pl.col("l_day") * 365 * eur_per_l + pl.col("kwh_year") * cfg.energy_eur_per_kwh,
            co2_kg_year=pl.col("kwh_year") * cfg.co2_kg_per_kwh,
        )
        .select(
            "device_id", "item", "label", "is_leak", "litres", "l_day", "m3_year", "eur_year", "kwh_year", "co2_kg_year"
        )
        .sort("device_id", "l_day", descending=[False, True])
    )


def water_score(
    l_day: float, leak_l_day: float, avoidable_l_day: float, lpcd: float | None, cfg: CoachingConfig | None = None
) -> int:
    """Punteggio 0-100 di efficienza idrica dell'abitazione.

    40 punti per l'assenza di perdite (0 a 50+ l/giorno), 35 per la quota evitabile del
    consumo (0 a 30%+), 25 per il consumo pro capite rispetto alla media italiana (pieni
    sotto il 70% del benchmark, 0 oltre il 150%; neutri, 12.5, se gli occupanti non sono noti).

    Args:
        l_day: Consumo medio dell'abitazione.
        leak_l_day: Litri/giorno persi in perdite.
        avoidable_l_day: Litri/giorno evitabili (comportamento e dispositivi).
        lpcd: Litri per persona al giorno, se noti.
        cfg: Benchmark.

    Returns:
        Punteggio intero 0-100.
    """
    cfg = cfg or CoachingConfig()
    leak = 40 * max(0.0, 1 - leak_l_day / 50)
    share = avoidable_l_day / l_day if l_day > 0 else 0
    eff = 35 * max(0.0, 1 - share / 0.30)
    if lpcd is None:
        pc = 12.5
    else:
        r = lpcd / cfg.benchmark_l_person_day
        pc = 25 * min(1.0, max(0.0, (1.5 - r) / 0.8))
    return round(leak + eff + pc)


def recommendations(
    device_id: str, waste: pl.DataFrame, extra: dict[str, float], cfg: CoachingConfig | None = None
) -> list[Recommendation]:
    """Raccomandazioni ordinate per risparmio, generate dalle voci di spreco e dall'impianto.

    Args:
        device_id: Abitazione.
        waste: Output di :func:`waste_by_device` (tutte le abitazioni).
        extra: Indicatori: ``pressure_mbar``, ``shower_min``, ``shower_lpm``, ``shower_over5_pct``,
            ``toilet_l``, ``toilet_over6_pct``.
        cfg: Obiettivi del coaching.

    Returns:
        Raccomandazioni con risparmio stimato (l/anno, €/anno).
    """
    cfg = cfg or CoachingConfig()
    w = {r["item"]: r for r in waste.filter(pl.col("device_id") == device_id).to_dicts()}
    out: list[Recommendation] = []

    def rec(item: str, priority: str, title: str, action: str) -> None:
        r = w.get(item)
        if r is None or r["l_day"] < 0.5:
            return
        # azioni di comportamento/dispositivi: solo se valgono almeno 1 m3/anno
        if item not in LEAK_ITEMS and r["m3_year"] < cfg.min_saving_m3_year:
            return
        # una perdita piccola resta da sistemare, ma non è urgente
        if item in LEAK_ITEMS and r["l_day"] < 2:
            priority = "media"
        out.append(
            Recommendation(
                device_id=device_id,
                item=item,
                priority=priority,
                title=title,
                action=action,
                saving_m3_year=round(r["m3_year"], 1),
                saving_eur_year=round(r["eur_year"]),
                saving_kwh_year=round(r["kwh_year"]),
            )
        )

    rec(
        "perdita_wc",
        "alta",
        "Riparare la cassetta del WC",
        "Rabbocchi periodici anche di notte: sostituire guarnizione/galleggiante (10-20 €). "
        "Test: qualche goccia di colorante nella cassetta, se dopo 15 min arriva in tazza perde.",
    )
    rec(
        "flusso_continuo",
        "alta",
        "Individuare il flusso continuo",
        "Flusso basso per ore: rubinetto gocciolante, WC che scarica in tazza o valvola dell'impianto. "
        "Chiudere i rubinetti d'arresto uno alla volta guardando il flusso in app.",
    )
    rec(
        "perdita_nascosta",
        "media",
        "Verificare una micro-perdita",
        "Il contatore avanza con tutti i rubinetti chiusi: fare un test notturno chiudendo la "
        "valvola del sensore e misurando il calo di pressione.",
    )
    sm, sl, s5 = extra.get("shower_min"), extra.get("shower_lpm"), extra.get("shower_over5_pct")
    if sl and sl > cfg.shower_target_lpm:
        shower_title = "Soffione a basso flusso"
        shower_action = (
            f"La doccia scorre a {sl:.1f} l/min: un soffione da 7-8 l/min (15-30 €) riduce acqua ed energia "
            "senza cambiare abitudini."
        )
    else:
        shower_title = "Docce entro 5 minuti"
        shower_action = (
            f"Doccia tipica {sm:.1f} min; il {s5:.0f}% delle docce supera i 5 minuti. Timer o playlist da 5 minuti."
            if sm is not None and s5 is not None
            else "Obiettivo docce da 5 minuti."
        )
    rec("doccia_extra", "media", shower_title, shower_action)
    tl, t6 = extra.get("toilet_l"), extra.get("toilet_over6_pct")
    rec(
        "wc_extra",
        "media",
        "Scarichi più piccoli",
        f"Scarico tipico {tl:.1f} l, ma il {t6:.0f}% degli scarichi supera 6 l: usare il tasto ridotto, "
        "abbassare il galleggiante o installare un doppio tasto 6/3 l."
        if tl is not None and t6 is not None
        else "Usare il tasto ridotto.",
    )
    rec(
        "rubinetti_aeratore",
        "bassa",
        "Aeratori sui rubinetti",
        "Parte dei prelievi ai rubinetti supera 6 l/min: un aeratore da 2-5 € li porta a ~5 l/min senza perdere comfort.",
    )
    p = extra.get("pressure_mbar")
    if p and p > 5000:
        out.append(
            Recommendation(
                device_id=device_id,
                item="pressione",
                priority="media",
                title="Installare un riduttore di pressione",
                action=f"Pressione statica {p / 1000:.1f} bar (> 5 bar): aumenta portate, "
                "perdite e usura. Un riduttore a 3-3.5 bar riduce i consumi del 5-10%.",
                saving_m3_year=None,
                saving_eur_year=None,
                saving_kwh_year=None,
            )
        )
    order = {"alta": 0, "media": 1, "bassa": 2}
    return sorted(out, key=lambda r: (order[r.priority], -(r.saving_eur_year or 0)))

"""Punto di ingresso: lancia analisi, validazioni, simulazioni e il client MQTT.

Esempi:
    uv run run.py analyze  --device EWCA30196 --start 2026-03-01 --end 2026-03-15
    uv run run.py validate --device EWCA30196 --start 2026-03-06 --end 2026-03-12
    uv run run.py synthetic --days 14 --drip 0.03 --flapper 30 --leak-day 7
    uv run run.py simulate --houses 5 --days 14
    uv run run.py mqtt --devices EWCA30196 EWCA30197
    uv run run.py devices

I risultati vengono mostrati in console (logging) e salvati in ``output/<device>/``.
Con ``--show`` i grafici vengono anche aperti a schermo; con ``--show --no-save`` solo mostrati.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl

from water.core.config import AnalyticsConfig
from water.core.logs import get_logger, setup_logging

if TYPE_CHECKING:
    from water.analysis.pipeline import AnalysisResult

logger = get_logger("run")
OUTPUT = Path("output")


def _date(s: str) -> dt.datetime:
    return dt.datetime.fromisoformat(s)


def _load_raw(args: argparse.Namespace) -> pl.DataFrame:
    if args.parquet:
        from water.sources import load_export

        return load_export(Path(args.parquet))
    from water.sources import MongoWaterSource

    return MongoWaterSource(args.mongo, cache_dir=Path(args.cache) if args.cache else None).load(
        args.device, _date(args.start), _date(args.end)
    )


def _plots(res: AnalysisResult, out: Path, args: argparse.Namespace) -> None:
    """Salva e/o mostra i grafici secondo ``--no-save``, ``--no-plots`` e ``--show``."""
    from water.reporting.plots import render_plots

    save_png = not args.no_save and not args.no_plots
    if save_png or args.show:
        render_plots(res, out if save_png else None, show=args.show)


def cmd_analyze(args: argparse.Namespace) -> int:
    """Analisi di un device (MongoDB o export) con eventuale validazione sul diario.

    Args:
        args: Argomenti della riga di comando.

    Returns:
        Codice di uscita.
    """
    from water.analysis import analyze
    from water.reporting import log_analysis, save_analysis
    from water.sources import household_survey

    cfg = AnalyticsConfig()
    if args.occupants:
        cfg.insights.occupants = args.occupants
    survey = household_survey(args.device) if args.device else None
    if survey:
        logger.info(f"Questionario {args.device}: occupanti={survey.occupants}, fixture={survey.fixtures()}")
    try:
        raw = _load_raw(args)
    except ValueError as e:
        logger.error(str(e))
        return 1
    res = analyze(raw, cfg, device_id=args.device or "export", survey=survey)
    log_analysis(res)
    out = Path(args.out) if args.out else OUTPUT / (args.device or "export")
    if not args.no_save:
        save_analysis(res, out, plots=False)

    if args.cmd == "validate":
        from water.analysis.evaluation import match_labels, scores
        from water.reporting import log_validation, save_validation
        from water.sources import diary_path, load_diary

        path = Path(args.diary) if args.diary else diary_path(args.device)
        if path is None:
            logger.error(f"Nessun diario noto per {args.device}: usare --diary")
            return 1
        diary = load_diary(path, args.device)
        lo, hi = res.samples["date"].min(), res.samples["date"].max()
        in_period = diary.filter(pl.col("start").is_between(lo, hi))
        if in_period.is_empty():
            logger.warning(
                f"Il diario {path.name} ({diary['start'].min()} -> {diary['start'].max()}) "
                f"non si sovrappone ai dati ({lo} -> {hi})"
            )
            return 1
        matched = match_labels(res.uses, in_period, tol_s=args.tol, samples=res.samples)
        rep = scores(matched)
        log_validation(rep)
        if not args.no_save:
            save_validation(matched, rep, out, args.device)
    _plots(res, out, args)
    return 0


def cmd_synthetic(args: argparse.Namespace) -> int:
    """Pipeline su una casa sintetica con perdite opzionali e confronto con la ground truth.

    Args:
        args: Argomenti della riga di comando.

    Returns:
        Codice di uscita.
    """
    import numpy as np

    from water.analysis import analyze
    from water.analysis.evaluation import volume_scores
    from water.analysis.synthetic import HouseholdProfile, generate
    from water.reporting import log_analysis, log_table, save_analysis

    profile = HouseholdProfile.random(np.random.default_rng(args.seed)) if args.random_house else None
    raw, truth = generate(
        days=args.days,
        drip_lpm=args.drip,
        flapper_every_min=args.flapper,
        leak_start_day=args.leak_day,
        seed=args.seed,
        profile=profile,
    )
    res = analyze(raw, device_id="SYNTHETIC")
    log_analysis(res)
    log_table(
        "Errore sul volume per classe vs ground truth",
        volume_scores(res.uses, truth.filter(~pl.col("label").str.starts_with("leak"))),
    )
    args.no_save = not args.out
    if args.out:
        save_analysis(res, Path(args.out), plots=False)
    _plots(res, Path(args.out) if args.out else OUTPUT / "SYNTHETIC", args)
    return 0


def cmd_simulate(args: argparse.Namespace) -> int:
    """Simula l'effetto di più etichette (diari) sulla qualità della disaggregazione.

    Args:
        args: Argomenti della riga di comando.

    Returns:
        Codice di uscita.
    """
    from water.analysis.simulation import run_label_experiment, summarize_experiment
    from water.reporting import log_table
    from water.reporting.plots import plot_learning_curve

    res = run_label_experiment(n_houses=args.houses, days=args.days, test_days=args.test_days, seed=args.seed)
    summary = summarize_experiment(res)
    log_table("Simulazione etichette (media sulle case, F1 sui giorni di test)", summary)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res.write_csv(out / "label_experiment_raw.csv")
    summary.write_csv(out / "label_experiment_summary.csv")
    plot_learning_curve(summary, out / "label_learning_curve.png", show=args.show)
    logger.info(f"Risultati salvati in {out}")
    return 0


def cmd_fleet(args: argparse.Namespace) -> int:
    """Analisi di tutti i device su tutto lo storico, un mese alla volta (riprendibile).

    Args:
        args: Argomenti della riga di comando.

    Returns:
        Codice di uscita.
    """
    from water.analysis.fleet import run_fleet
    from water.reporting import log_table

    status = run_fleet(
        Path(args.out),
        devices=args.devices,
        mongo_uri=args.mongo,
        cache_dir=Path(args.cache) if args.cache else None,
        force=args.force,
    )
    log_table("Stato analisi di flotta", status.group_by("status").len())
    return 0 if status.filter(pl.col("status") == "error").is_empty() else 1


def cmd_report(args: argparse.Namespace) -> int:
    """Esporta i dataset del report di flotta (JSON) dai risultati di ``fleet``.

    Args:
        args: Argomenti della riga di comando.

    Returns:
        Codice di uscita.
    """
    from water.reporting.fleet_export import export_datasets

    files = export_datasets(Path(args.fleet), Path(args.out), diaries=not args.no_diaries)
    logger.info(f"{len(files)} dataset in {args.out}")
    return 0


def cmd_appliances(args: argparse.Namespace) -> int:
    """Ricalcola il riferimento elettrico di lavatrice, lavastoviglie e asciugatrice.

    Args:
        args: Argomenti della riga di comando.

    Returns:
        Codice di uscita.
    """
    from water.analysis.appliances import build_reference, save_reference

    ref = build_reference(Path(args.electric))
    path = save_reference(ref)
    for name, d in ref.devices.items():
        logger.info(
            f"{name}: {d.cycles} cicli in {d.houses} case, {d.wh['p50'] / 1000:.2f} kWh/ciclo, "
            f"{d.cycles_per_week['p50']:.1f} cicli/settimana, {100 * d.band_share.get('F1', 0):.0f}% in F1"
        )
    logger.info(f"Riferimento salvato in {path}")
    return 0


def cmd_weusedto(args: argparse.Namespace) -> int:
    """Banco di prova esterno sul dataset aperto WEUSEDTO (Napoli, usi misurati per utenza).

    Args:
        args: Argomenti della riga di comando.

    Returns:
        Codice di uscita.
    """
    from water.analysis.benchmark import benchmark
    from water.reporting import log_table

    res = benchmark(Path(args.out), Path(args.data))
    for variant in res["variant"].unique(maintain_order=True):
        log_table(
            f"WEUSEDTO - {variant}",
            res.filter(pl.col("variant") == variant)
            .drop("variant", "days", "generated")
            .with_columns(pl.selectors.float().round(1)),
        )
    return 0


def cmd_mqtt(args: argparse.Namespace) -> int:
    """Avvia l'acquisizione MQTT -> MongoDB (Ctrl+C per fermare).

    Args:
        args: Argomenti della riga di comando.

    Returns:
        Codice di uscita.
    """
    from water.mqtt import MidoriMQTTClient, MqttSettings

    settings = MqttSettings.from_env(devices=args.devices, frequency=args.frequency, duration=args.duration)
    MidoriMQTTClient(settings).run_forever()
    return 0


def cmd_devices(args: argparse.Namespace) -> int:
    """Elenca i device in MongoDB con i metadati noti.

    Args:
        args: Argomenti della riga di comando.

    Returns:
        Codice di uscita.
    """
    from water.sources import MongoWaterSource, device_profile

    for d in MongoWaterSource(args.mongo).list_devices():
        prof = device_profile(d)
        logger.info(f"{d}  {prof.notes if prof else ''}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Costruisce il parser della riga di comando.

    Returns:
        Parser con i sotto-comandi.
    """
    ap = argparse.ArgumentParser(prog="run.py", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--log-level", default="info")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def show_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--no-plots", action="store_true", help="non salva i PNG")
        p.add_argument("--show", action="store_true", help="mostra i grafici a schermo (con --no-save: solo mostrati)")

    def data_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--device")
        p.add_argument("--start", help="ISO, es. 2026-03-01")
        p.add_argument("--end", help="ISO, esclusa")
        p.add_argument("--parquet", help="export parquet/csv al posto di MongoDB")
        p.add_argument("--mongo", default="mongodb://localhost:27017/")
        p.add_argument("--cache", default="data/cache", help="cache parquet giornaliera ('' per disattivare)")
        p.add_argument("--occupants", type=int)
        p.add_argument("--out", help="cartella output (default output/<device>)")
        p.add_argument("--no-save", action="store_true", help="non scrive file (tabelle, JSON, PNG)")
        show_args(p)

    data_args(sub.add_parser("analyze", help="analisi di un device"))
    pv = sub.add_parser("validate", help="analisi + confronto con il diario")
    data_args(pv)
    pv.add_argument("--diary", help="file del diario (default: registro dei device)")
    pv.add_argument("--tol", type=float, default=300.0, help="tolleranza abbinamento (s)")

    ps = sub.add_parser("synthetic", help="pipeline su dati sintetici con ground truth")
    ps.add_argument("--days", type=int, default=14)
    ps.add_argument("--drip", type=float, default=0.0)
    ps.add_argument("--flapper", type=float, default=None, help="periodo rabbocchi WC (min)")
    ps.add_argument("--leak-day", type=int, default=None)
    ps.add_argument("--seed", type=int, default=0)
    ps.add_argument("--random-house", action="store_true", help="abitazione con parametri casuali")
    ps.add_argument("--out", help="cartella output (senza: nessun file salvato)")
    show_args(ps)

    pm = sub.add_parser("simulate", help="simula l'effetto di più diari/etichette")
    pm.add_argument("--houses", type=int, default=5)
    pm.add_argument("--days", type=int, default=14)
    pm.add_argument("--test-days", type=int, default=5)
    pm.add_argument("--seed", type=int, default=42)
    pm.add_argument("--out", default=str(OUTPUT / "simulation"))
    pm.add_argument("--show", action="store_true", help="mostra la curva di apprendimento")

    pf = sub.add_parser("fleet", help="analisi di tutti i device, mese per mese")
    pf.add_argument("--devices", nargs="*")
    pf.add_argument("--out", default=str(OUTPUT / "fleet"))
    pf.add_argument("--mongo", default="mongodb://localhost:27017/")
    pf.add_argument("--cache", default="data/cache")
    pf.add_argument("--force", action="store_true", help="rianalizza anche i mesi già fatti")

    pr = sub.add_parser("report", help="dataset del report di flotta (dopo 'fleet')")
    pr.add_argument("--fleet", default=str(OUTPUT / "fleet"))
    pr.add_argument("--out", default=str(OUTPUT / "report"))
    pr.add_argument("--no-diaries", action="store_true")

    pa = sub.add_parser("appliances", help="riferimento elettrico per lavatrice/lavastoviglie/asciugatrice")
    pa.add_argument("--electric", default="data/premium_dataset.parquet")

    pw = sub.add_parser("weusedto", help="banco di prova sul dataset aperto WEUSEDTO (Napoli)")
    pw.add_argument("--data", default="data/WEUSEDTO-Data-main/Dataset")
    pw.add_argument("--out", default="output/weusedto")

    pq = sub.add_parser("mqtt", help="acquisizione MQTT -> MongoDB")
    pq.add_argument("--devices", nargs="*")
    pq.add_argument("--frequency", type=int)
    pq.add_argument("--duration", type=int)

    pd_ = sub.add_parser("devices", help="elenca i device")
    pd_.add_argument("--mongo", default="mongodb://localhost:27017/")
    return ap


def main(argv: list[str] | None = None) -> int:
    """Esegue il comando richiesto.

    Args:
        argv: Argomenti (default ``sys.argv``).

    Returns:
        Codice di uscita.
    """
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)
    commands = {
        "analyze": cmd_analyze,
        "validate": cmd_analyze,
        "synthetic": cmd_synthetic,
        "simulate": cmd_simulate,
        "fleet": cmd_fleet,
        "report": cmd_report,
        "appliances": cmd_appliances,
        "weusedto": cmd_weusedto,
        "mqtt": cmd_mqtt,
        "devices": cmd_devices,
    }
    try:
        return commands[args.cmd](args)
    except KeyboardInterrupt:
        return 130
    except Exception:
        logger.exception(f"Errore non gestito nel comando '{args.cmd}'")
        return 1


if __name__ == "__main__":
    sys.exit(main())

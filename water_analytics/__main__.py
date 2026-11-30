"""CLI.

  python -m water_analytics analyze --device EWCA30196 --start 2026-03-01 --end 2026-03-15 --out output
  python -m water_analytics analyze --parquet export.parquet --out output
  python -m water_analytics validate --device EWCA30196 --diary "data/DG Raccolta dati.xlsx" --start 2026-03-06 --end 2026-03-12
  python -m water_analytics synthetic --days 14 --drip 0.03 --flapper 30
  python -m water_analytics devices
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys

import polars as pl

from .config import AnalyticsConfig
from .pipeline import analyze


def _d(s: str) -> dt.datetime:
    return dt.datetime.fromisoformat(s)


def _load(args):
    if args.parquet:
        from .io import load_parquet
        return load_parquet(args.parquet)
    from .io import MongoWaterSource
    return MongoWaterSource(args.mongo, cache_dir=args.cache).load(args.device, _d(args.start), _d(args.end))


def _print_summary(res):
    pl.Config.set_tbl_rows(30)
    pl.Config.set_tbl_cols(12)
    pl.Config.set_fmt_str_lengths(110)
    s = res.summary()
    print(f"\n=== {s['device_id']}  {s['period'][0]} -> {s['period'][1]}")
    print("Qualità dati:", json.dumps(s["data_quality"], ensure_ascii=False))
    print(f"Volume totale {s['total_volume_l']} l  ({s['mean_l_per_day']} l/giorno)\n")
    print(res.breakdown.select("end_use", "uses", "volume_l", "share_pct", "l_per_day", "mean_volume_l",
                               "median_duration_s", "median_flow_lpm", "mean_confidence")
          .with_columns(pl.selectors.float().round(2)))
    print("\nAllarmi:")
    print(res.alerts.select("severity", "type", "start", "est_loss_l_day", "evidence") if res.alerts.height else "  nessuno")
    print("\nInsight:", json.dumps(res.insights, ensure_ascii=False, indent=1, default=str)[:4000])


def main(argv=None):
    ap = argparse.ArgumentParser(prog="water_analytics")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--device")
        p.add_argument("--start")
        p.add_argument("--end")
        p.add_argument("--parquet")
        p.add_argument("--mongo", default="mongodb://localhost:27017/")
        p.add_argument("--cache", default=None, help="cartella cache parquet giornaliera")
        p.add_argument("--occupants", type=int)
        p.add_argument("--out")
        p.add_argument("--no-plots", action="store_true")

    common(sub.add_parser("analyze"))
    pv = sub.add_parser("validate")
    common(pv)
    pv.add_argument("--diary", required=True)
    pv.add_argument("--tol", type=float, default=300.0)
    ps = sub.add_parser("synthetic")
    ps.add_argument("--days", type=int, default=14)
    ps.add_argument("--drip", type=float, default=0.0)
    ps.add_argument("--flapper", type=float, default=None)
    ps.add_argument("--leak-day", type=int, default=None)
    ps.add_argument("--seed", type=int, default=0)
    ps.add_argument("--out")
    pd_ = sub.add_parser("devices")
    pd_.add_argument("--mongo", default="mongodb://localhost:27017/")
    args = ap.parse_args(argv)

    if args.cmd == "devices":
        from .io import MongoWaterSource
        print("\n".join(MongoWaterSource(args.mongo).list_devices()))
        return 0

    if args.cmd == "synthetic":
        from .evaluation import volume_scores
        from .synthetic import generate
        raw, truth = generate(days=args.days, drip_lpm=args.drip, flapper_every_min=args.flapper,
                              leak_start_day=args.leak_day, seed=args.seed)
        res = analyze(raw, device_id="SYNTHETIC")
        _print_summary(res)
        print("\nErrore volumi per classe vs ground truth:")
        print(volume_scores(res.uses, truth.filter(~pl.col("label").str.starts_with("leak"))))
        if args.out:
            res.save(args.out, plots=True)
        return 0

    cfg = AnalyticsConfig()
    if args.occupants:
        cfg.insights.occupants = args.occupants
    res = analyze(_load(args), cfg, device_id=args.device or "parquet")
    _print_summary(res)
    if args.cmd == "validate":
        from .evaluation import match_labels, scores
        from .io import load_diary
        diary = load_diary(args.diary, args.device)
        lo, hi = res.samples["date"].min(), res.samples["date"].max()
        diary = diary.filter(pl.col("start").is_between(lo, hi))
        m = match_labels(res.uses, diary, tol_s=args.tol, samples=res.samples)
        print("\nValidazione vs diario:")
        print(json.dumps(scores(m), ensure_ascii=False, indent=1, default=str))
    if args.out:
        res.save(args.out, plots=not args.no_plots)
        if args.cmd == "validate":
            m.write_csv(f"{args.out}/{args.device}_diary_match.csv")
        print(f"\nRisultati salvati in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Command-line entry point: ``nvsf <command>`` (or ``python -m nvsf <command>``)."""

from __future__ import annotations

import argparse
import logging
import sys

import pandas as pd

from . import pipeline
from .config import load_config

log = logging.getLogger("nvsf")


def cmd_download(cfg, args):
    pipeline.download_all(cfg)


def cmd_snapshot(cfg, args):
    pipeline.take_snapshot(cfg)


def cmd_build_surface(cfg, args):
    pipeline.build_surface_history(cfg)


def cmd_history(cfg, args):
    pipeline.build_optionsdx_history(cfg, folder=args.path, workers=args.workers)


def cmd_track(cfg, args):
    from .track import record

    record(cfg, quick=args.quick)


def cmd_backtest(cfg, args):
    from .data.store import LocalStore
    from .evaluation.report import write_report
    from .surface.builder import build_surface
    from .surface.rates import RateCurve

    if getattr(args, "report_only", False):
        res = pipeline.rebuild_report_inputs(cfg)
    else:
        res = pipeline.run_term_structure_backtest(cfg, quick=args.quick)
    res["futures"] = pipeline.run_futures_study(cfg, res)
    surf_info = pipeline.run_surface_backtest(cfg, quick=args.quick)
    summary_path = cfg.cache_dir / "surfaces" / "surface_fit_summary.csv"
    summary = pd.read_csv(summary_path) if summary_path.exists() else None
    if summary is not None and "source" in summary:  # latest-snapshot paragraph uses snapshots only
        snap_summary = summary[summary.source != "optionsdx"]
    else:
        snap_summary = summary
    latest = None
    store = pipeline.make_store(cfg)
    snaps = [p for u in (cfg["surface"]["underlying"], cfg["surface"].get("fallback_underlying")) if u
             for p in store.list_snapshots(u)]
    if snaps:
        chain = LocalStore.load_snapshot(sorted(snaps, key=lambda p: p.name)[-1])
        curve = RateCurve.from_fred(pipeline.load_rates(cfg, store), cfg["surface"]["fred_rates"],
                                    chain["quote_date"].iloc[0])
        latest = build_surface(chain, curve, cfg["surface"])
    path = write_report(res, cfg.reports_dir, surf_info, summary, latest, snap_summary)
    log.info("report written to %s", path)
    print(res["table"].round(4).to_string())


def cmd_report(cfg, args):
    args.report_only, args.quick = True, False
    cmd_backtest(cfg, args)


def cmd_dashboard(cfg, args):
    import subprocess

    from .config import REPO_ROOT

    app = REPO_ROOT / "streamlit_app.py"
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(app)])


def cmd_all(cfg, args):
    cmd_download(cfg, args)
    try:
        cmd_snapshot(cfg, args)
    except Exception as e:  # snapshot is best-effort; the backtest does not depend on it
        log.warning("option snapshot skipped: %s", e)
    cmd_backtest(cfg, args)


def main(argv=None):
    p = argparse.ArgumentParser(prog="nvsf", description=__doc__)
    p.add_argument("--config", default=None, help="path to a TOML config (default: configs/default.toml)")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download", help="download/refresh CBOE, FRED and Yahoo series into the local cache")
    sub.add_parser("snapshot", help="store today's option chain and rebuild the surface history")
    sub.add_parser("build-surface", help="rebuild fitted surfaces from all stored snapshots")
    hp = sub.add_parser("history", help="build historical SPX surfaces from OptionsDX files (one-time)")
    hp.add_argument("--path", default=None, help="folder with the OptionsDX .7z archives "
                    "(default: [history] optionsdx_dir)")
    hp.add_argument("--workers", type=int, default=None)
    tp = sub.add_parser("track", help="record today's live forecasts in reports/track_record/")
    tp.add_argument("--quick", action="store_true", help="single-seed network (for testing)")
    sub.add_parser("report", help="rebuild reports/RESULTS.md from saved forecasts (no retraining)")
    sub.add_parser("dashboard", help="open the interactive Streamlit dashboard")
    for name in ("backtest", "all"):
        sp = sub.add_parser(name, help="run walk-forward backtests and write reports/RESULTS.md"
                            if name == "backtest" else "download + snapshot + backtest")
        sp.add_argument("--quick", action="store_true", help="fast smoke run (fewer epochs/refits)")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("yfinance").setLevel(logging.WARNING)
    cfg = load_config(args.config)
    {"download": cmd_download, "snapshot": cmd_snapshot, "build-surface": cmd_build_surface, "history": cmd_history, "track": cmd_track,
     "backtest": cmd_backtest, "all": cmd_all, "dashboard": cmd_dashboard, "report": cmd_report}[args.cmd](cfg, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Load saved backtest outputs and the latest fitted surface for the dashboard, notebook and exports."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from . import pipeline
from .config import Config
from .data.store import LocalStore
from .features import Dataset, build_dataset
from .surface.builder import SurfaceResult, build_surface
from .surface.rates import RateCurve


@dataclass
class Results:
    dataset: Dataset
    levels: pd.DataFrame
    preds: dict[str, pd.DataFrame]
    table: pd.DataFrame | None


def load_results(cfg: Config) -> Results:
    """Rebuild the dataset from cached series and attach the saved walk-forward forecasts."""
    levels, exog, price = pipeline.load_term_structure(cfg)
    ds = build_dataset(levels, cfg["term_structure"]["horizons"], exog=exog, price=price)
    preds = {}
    for path in sorted(pipeline.forecasts_dir(cfg).glob("preds_*.csv.gz")):
        p = pd.read_csv(path, index_col=0, header=[0, 1], parse_dates=True)
        p.columns = pd.MultiIndex.from_tuples([(int(h), s) for h, s in p.columns], names=["h", "series"])
        preds[path.name[len("preds_"):-len(".csv.gz")]] = p
    order = ["RandomWalk", "HAR", "PCA", "Ridge", "Neural"]
    preds = {m: preds[m] for m in order if m in preds} | {m: p for m, p in preds.items() if m not in order}
    mpath = cfg.reports_dir / "term_structure_metrics.csv"
    table = pd.read_csv(mpath) if mpath.exists() else None
    return Results(ds, levels, preds, table)


def snapshot_paths(cfg: Config):
    store = pipeline.make_store(cfg)
    sc = cfg["surface"]
    paths = [p for u in (sc["underlying"], sc.get("fallback_underlying")) if u
             for p in store.list_snapshots(u)]
    return sorted(paths, key=lambda p: (p.name, p.parent.name))


def load_surface(cfg: Config, path=None) -> SurfaceResult | None:
    """Fit the surface for one stored snapshot (default: the most recent)."""
    paths = snapshot_paths(cfg)
    if not paths:
        return None
    path = path or paths[-1]
    chain = LocalStore.load_snapshot(path)
    curve = RateCurve.from_fred(pipeline.load_rates(cfg), cfg["surface"]["fred_rates"],
                                chain["quote_date"].iloc[0])
    return build_surface(chain, curve, cfg["surface"])

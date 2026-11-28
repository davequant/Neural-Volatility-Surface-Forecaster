"""End-to-end steps used by the CLI: download, snapshot, build surfaces, backtest."""

from __future__ import annotations

import json
import logging
from functools import partial

import numpy as np
import pandas as pd

from .config import Config
from .data.registry import get_chain_source, get_series_source
from .data.store import LocalStore
from .evaluation.metrics import evaluate, yearly_r2
from .evaluation.walkforward import walk_forward
from .features import build_dataset
from .models import HAR, LinearRidge, RandomWalk
from .surface.builder import build_surface, grid_to_wide
from .surface.rates import RateCurve

log = logging.getLogger(__name__)


def forecasts_dir(cfg: Config):
    """Saved walk-forward forecasts. Committed to the repo, so the results app and
    report can be rebuilt without retraining (they are model output, not vendor data)."""
    return cfg.reports_dir / "forecasts"


def make_store(cfg: Config) -> LocalStore:
    d = cfg["data"]
    return LocalStore(cfg.cache_dir, d.get("refresh_hours", 12), d.get("offline", False))


# ---------------------------------------------------------------- data
def load_term_structure(cfg: Config, store: LocalStore | None = None):
    store = store or make_store(cfg)
    ts = cfg["term_structure"]
    cboe = get_series_source("cboe")
    levels = pd.concat([store.get_series(cboe, s) for s in ts["tenors"]], axis=1)
    exog = pd.concat([store.get_series(cboe, s) for s in ts["exogenous_indices"]], axis=1) \
        if ts.get("exogenous_indices") else None
    price = store.get_series(get_series_source("yahoo"), ts["underlying_price"])
    levels = levels.loc[ts["start"]:]
    return levels, exog, price


def load_rates(cfg: Config, store: LocalStore | None = None) -> pd.DataFrame:
    store = store or make_store(cfg)
    fred = get_series_source("fred")
    return pd.concat([store.get_series(fred, s) for s in cfg["surface"]["fred_rates"]], axis=1)


def download_all(cfg: Config) -> dict:
    store = make_store(cfg)
    levels, exog, price = load_term_structure(cfg, store)
    rates = load_rates(cfg, store)
    info = {
        "term_structure": f"{levels.dropna().index[0].date()} to {levels.index[-1].date()} ({len(levels.dropna())} days)",
        "spx": f"{price.index[0].date()} to {price.index[-1].date()}",
        "rates": f"{rates.dropna(how='all').index[0].date()} to {rates.index[-1].date()}",
    }
    log.info("data ready: %s", info)
    return info


# ---------------------------------------------------------------- surface
def take_snapshot(cfg: Config) -> pd.DataFrame | None:
    """Download today's chain, store it, build its surface and append it to the history."""
    store = make_store(cfg)
    sc = cfg["surface"]
    src = get_chain_source("yahoo")
    chain = None
    for und in (sc["underlying"], sc.get("fallback_underlying")):
        if not und:
            continue
        try:
            chain = src.fetch_chain(und)
            break
        except Exception as e:  # pragma: no cover - network dependent
            log.warning("chain download for %s failed: %s", und, e)
    if chain is None:
        raise RuntimeError("could not download any option chain")
    path = store.save_snapshot(chain)
    log.info("saved snapshot %s (%d quotes)", path, len(chain))
    return build_surface_history(cfg)


def build_surface_history(cfg: Config) -> pd.DataFrame:
    """(Re)build the fitted-surface history from every stored snapshot."""
    store = make_store(cfg)
    sc = cfg["surface"]
    rates = load_rates(cfg, store)
    out_dir = cfg.cache_dir / "surfaces"
    out_dir.mkdir(parents=True, exist_ok=True)
    grids, summaries = [], []
    for und in (sc["underlying"], sc.get("fallback_underlying")):
        for path in store.list_snapshots(und) if und else []:
            chain = store.load_snapshot(path)
            curve = RateCurve.from_fred(rates, sc["fred_rates"], chain["quote_date"].iloc[0])
            res = build_surface(chain, curve, sc)
            g = res.grid.assign(underlying=und)
            grids.append(g)
            summaries.append(res.summary())
    if not grids:
        log.info("no option snapshots stored yet")
        return pd.DataFrame()
    grid = pd.concat(grids, ignore_index=True)
    grid.to_csv(out_dir / "surface_grid_history.csv", index=False)
    pd.DataFrame(summaries).to_csv(out_dir / "surface_fit_summary.csv", index=False)
    return grid


# ---------------------------------------------------------------- models
def model_factories(cfg: Config, spec, quick: bool = False) -> dict:
    # Needs PyTorch: install with `pip install -e ".[ml]"`.
    from .models.neural import NeuralForecaster

    nn_cfg = dict(cfg["neural"])
    if quick:
        nn_cfg.update(n_ensemble=1, max_epochs=60, patience=8)
    alphas = cfg["ridge"]["alphas"]
    return {
        "RandomWalk": partial(RandomWalk, spec),
        "HAR": partial(HAR, spec),
        "Ridge": partial(LinearRidge, spec, alphas=alphas, val_frac=nn_cfg["val_frac"]),
        "Neural": partial(NeuralForecaster, spec, **nn_cfg),
    }


def truncate_dataset(ds, end: str):
    """Keep rows before ``end`` and hide targets that would be realised on or after it."""
    from .features import Dataset

    keep = ds.X.index < pd.Timestamp(end)
    n = int(keep.sum())
    Y = ds.Y.iloc[:n].copy()
    pos = np.arange(n)[:, None]
    Y = Y.mask((pos + ds.spec.target_h[None, :]) >= n)
    return Dataset(ds.X.iloc[:n], Y, ds.L.iloc[:n], ds.spec)


def run_term_structure_backtest(cfg: Config, quick: bool = False, until: str | None = None,
                                factories: dict | None = None) -> dict:
    """Walk-forward backtest of the VIX term structure.

    ``until`` truncates the sample (used during model development so the
    holdout period stays unseen).
    """
    levels, exog, price = load_term_structure(cfg)
    ts, wf = cfg["term_structure"], cfg["walkforward"]
    ds = build_dataset(levels, ts["horizons"], exog=exog, price=price)
    if until:
        ds = truncate_dataset(ds, until)
    log.info("dataset: %d rows x %d features, %s to %s", len(ds.X), ds.X.shape[1],
             ds.X.index[0].date(), ds.X.index[-1].date())
    refit = wf["refit_every"] * (3 if quick else 1)
    preds = walk_forward(ds, factories or model_factories(cfg, ds.spec, quick), wf["initial_train_days"], refit,
                         wf.get("expanding", True), wf.get("rolling_window_days"))
    table = evaluate(preds, ds.Y, ds.L)
    hs = pd.Timestamp(wf.get("holdout_start", "2100-01-01"))
    split = {
        "development": evaluate({m: p[p.index < hs] for m, p in preds.items()}, ds.Y, ds.L),
        "holdout": evaluate({m: p[p.index >= hs] for m, p in preds.items()}, ds.Y, ds.L)
        if (preds["RandomWalk"].index >= hs).sum() > 100 else None,
    }
    yearly = {f"h{h}_{s}": yearly_r2(preds, ds.Y, (h, s)) for h in ts["horizons"] for s in ["VIX"]}
    out = forecasts_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    if not until:
        for m, p in preds.items():
            p.to_csv(out / f"preds_{m}.csv.gz")
    return {"dataset": ds, "preds": preds, "table": table, "split": split, "holdout_start": hs,
            "yearly": yearly, "levels": levels,
            "quick": quick, "refit_every": refit}


def rebuild_report_inputs(cfg: Config) -> dict:
    """Recompute every metric from the saved walk-forward forecasts (no retraining)."""
    from .results import load_results

    r = load_results(cfg)
    if not r.preds:
        raise FileNotFoundError("no saved forecasts; run `nvsf backtest` first")
    wf, ts = cfg["walkforward"], cfg["term_structure"]
    hs = pd.Timestamp(wf.get("holdout_start", "2100-01-01"))
    preds, ds = r.preds, r.dataset
    split = {
        "development": evaluate({m: p[p.index < hs] for m, p in preds.items()}, ds.Y, ds.L),
        "holdout": evaluate({m: p[p.index >= hs] for m, p in preds.items()}, ds.Y, ds.L),
    }
    return {"dataset": ds, "preds": preds, "table": evaluate(preds, ds.Y, ds.L), "split": split,
            "holdout_start": hs, "levels": r.levels, "quick": False, "refit_every": wf["refit_every"],
            "yearly": {f"h{h}_VIX": yearly_r2(preds, ds.Y, (h, "VIX")) for h in ts["horizons"]}}


def run_surface_backtest(cfg: Config, quick: bool = False) -> dict | None:
    """Same walk-forward on the fitted-surface grid, once enough daily snapshots exist."""
    path = cfg.cache_dir / "surfaces" / "surface_grid_history.csv"
    sc = cfg["surface"]
    if not path.exists():
        return {"status": "no surface history yet", "n_days": 0}
    grid = pd.read_csv(path, parse_dates=["date"])
    wide = grid_to_wide(grid) * 100.0
    keep = [c for c in wide.columns if c.startswith("ATM_") or c.startswith("25")]
    wide = wide[keep].dropna(axis=1, thresh=int(0.9 * len(wide))).dropna()
    n = len(wide)
    if n < sc["min_history_days"]:
        return {"status": f"collecting history: {n} of {sc['min_history_days']} days needed", "n_days": n}
    ds = build_dataset(wide, cfg["term_structure"]["horizons"])
    init = max(int(0.5 * len(ds.X)), 120)
    preds = walk_forward(ds, model_factories(cfg, ds.spec, quick), init, cfg["walkforward"]["refit_every"])
    return {"status": "ok", "n_days": n, "table": evaluate(preds, ds.Y, ds.L)}


def save_json(obj, path):
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return str(o)
    path.write_text(json.dumps(obj, indent=2, default=conv))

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
from .models import HAR, FactorAR, LinearRidge, RandomWalk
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
    # Outside market hours (weekends especially) Yahoo serves chains with no live bids. Such a
    # chain yields only a few usable smiles; storing it would replace a good surface with a bad one.
    quote_date = chain["quote_date"].iloc[0]
    curve = RateCurve.from_fred(load_rates(cfg, store), sc["fred_rates"], quote_date)
    n_ok = len(build_surface(chain, curve, sc).slices)
    if n_ok < sc.get("min_slices", 5):
        raise RuntimeError(f"option chain for {pd.Timestamp(quote_date).date()} has only {n_ok} usable "
                           "expiries (market closed?); snapshot not stored")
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
            grids.append(res.grid.assign(underlying=und, source="snapshot"))
            summaries.append({**res.summary(), "source": "snapshot"})
    hist = cfg.cache_dir / "surfaces" / "history"
    for path in sorted(hist.glob("optionsdx_*.csv.gz")) if hist.exists() else []:
        df = pd.read_csv(path, parse_dates=["date"] if not path.name.endswith("_fits.csv.gz") else None)
        (summaries.extend(df.to_dict("records")) if path.name.endswith("_fits.csv.gz")
         else grids.append(df))
    if not grids:
        log.info("no option snapshots or OptionsDX history stored yet")
        return pd.DataFrame()
    grid = pd.concat(grids, ignore_index=True)
    # A date present in both OptionsDX history and a daily snapshot keeps the snapshot.
    grid["source"] = grid["source"].fillna("snapshot") if "source" in grid else "snapshot"
    grid = (grid.assign(_rank=(grid["source"] == "snapshot").astype(int))
                .sort_values(["date", "_rank"])
                .drop_duplicates(["date", "tenor_days", "delta"], keep="last")
                .drop(columns="_rank").sort_values(["date", "tenor_days", "delta"]))
    grid.to_csv(out_dir / "surface_grid_history.csv", index=False)
    pd.DataFrame(summaries).to_csv(out_dir / "surface_fit_summary.csv", index=False)
    return grid


# ---------------------------------------------------------------- historical surfaces
def _history_month(folder: str, key: str, rates: pd.DataFrame, sc: dict):
    """Build every trading day's surface in one OptionsDX month (runs in a worker process).

    Each day's SVI fits warm-start from the previous day's, so fits stay on the same
    branch and the month builds several times faster than independent fits.
    """
    from .data.optionsdx import OptionsDXArchive

    arch = OptionsDXArchive(folder)
    grids, summaries, warm = [], [], None
    for chain in arch.iter_days([key]):
        try:
            curve = RateCurve.from_fred(rates, sc["fred_rates"], chain["quote_date"].iloc[0])
            res = build_surface(chain, curve, sc, warm)
        except Exception as e:  # one bad day must not stop a 14-year build
            log.warning("surface %s failed: %s", chain["quote_date"].iloc[0].date(), e)
            continue
        warm = {sl.expiry: sl.fit.params for sl in res.slices}
        grids.append(res.grid.assign(underlying=sc["underlying"], source="optionsdx"))
        summaries.append({**res.summary(), "source": "optionsdx"})
    grid = pd.concat(grids, ignore_index=True) if grids else pd.DataFrame()
    return key, grid, pd.DataFrame(summaries)


def build_optionsdx_history(cfg: Config, folder: str | None = None, workers: int | None = None,
                            months: list[str] | None = None) -> pd.DataFrame:
    """Fit a surface for every trading day in the OptionsDX files and cache it per month.

    Months already cached under ``data/surfaces/history/`` are skipped, so the build can
    be stopped and resumed. Afterwards the combined history (OptionsDX plus any daily
    snapshots) is rewritten by :func:`build_surface_history`.
    """
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from .data.optionsdx import OptionsDXArchive

    hc = cfg.raw.get("history", {})
    folder = folder or hc.get("optionsdx_dir")
    if not folder:
        raise ValueError("set [history] optionsdx_dir in the config or pass --path")
    arch = OptionsDXArchive(folder)
    gaps = arch.missing_months()
    log.info("OptionsDX: %d months, %s to %s%s", len(arch.months), arch.months[0], arch.months[-1],
             f"; no file for {', '.join(gaps)}" if gaps else "")
    out = cfg.cache_dir / "surfaces" / "history"
    out.mkdir(parents=True, exist_ok=True)
    todo = [m for m in (months or arch.months) if not (out / f"optionsdx_{m}.csv.gz").exists()]
    rates = load_rates(cfg)
    sc = cfg["surface"]
    workers = workers or int(hc.get("workers", 4))
    log.info("building %d months with %d workers (%d already cached)", len(todo), workers,
             len(arch.months) - len(todo))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_history_month, str(arch.folder), m, rates, sc) for m in todo]
        for i, f in enumerate(as_completed(futs), 1):
            key, grid, summ = f.result()
            grid.to_csv(out / f"optionsdx_{key}.csv.gz", index=False)
            summ.to_csv(out / f"optionsdx_{key}_fits.csv.gz", index=False)
            log.info("[%d/%d] %s: %d days", i, len(todo), key, summ.shape[0])
    return build_surface_history(cfg)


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
        "PCA": partial(FactorAR, spec, n_factors=cfg.raw.get("pca", {}).get("n_factors", 3)),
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


def mask_calendar_gaps(ds, calendar: pd.DatetimeIndex, lookback: int = 22):
    """Make a dataset with missing trading days safe for row-based targets and features.

    ``build_dataset`` builds targets and rolling features by row. When the history has holes
    (a missing month of files, or the years between the OptionsDX archive and the daily
    snapshots), a row's "h days ahead" or "22-day mean" would silently span the hole. Here
    every target whose realisation date is not exactly h trading days later is masked, and
    rows whose feature lookback crosses a hole are dropped. Dropping rows only makes the
    walk-forward's row-based observability check stricter, never looser.
    """
    from .features import Dataset

    pos = pd.Series(calendar.get_indexer(ds.X.index), index=ds.X.index)
    Y = ds.Y.copy()
    for col in Y.columns:
        h = col[0]
        Y.loc[(pos.shift(-h) - pos) != h, col] = np.nan
    keep = ((pos - pos.shift(lookback)) == lookback).to_numpy()
    return Dataset(ds.X[keep], Y[keep], ds.L[keep], ds.spec)


def surface_dataset(cfg: Config):
    """Forecast panel from the fitted-surface history: ATM and 25-delta vols per tenor."""
    path = cfg.cache_dir / "surfaces" / "surface_grid_history.csv"
    if not path.exists():
        return None, 0
    grid = pd.read_csv(path, parse_dates=["date"])
    wide = grid_to_wide(grid) * 100.0
    keep = [c for c in wide.columns if c.startswith("ATM_") or c.startswith("25")]
    wide = wide[keep].dropna(axis=1, thresh=int(0.9 * len(wide))).dropna()
    if wide.empty:
        return None, 0
    levels, _, _ = load_term_structure(cfg)
    calendar = levels.index.union(wide.index)
    ds = build_dataset(wide, cfg["term_structure"]["horizons"])
    return mask_calendar_gaps(ds, calendar), len(wide)


def surface_forecasts_dir(cfg: Config):
    return forecasts_dir(cfg) / "surface"


def run_surface_backtest(cfg: Config, quick: bool = False) -> dict | None:
    """Walk-forward on the fitted-surface grid (ATM and 25-delta vols at each tenor).

    Same models, refit schedule, purging and development/holdout split as the
    term-structure study. Forecasts are saved under ``reports/forecasts/surface/``.
    """
    sc, wf = cfg["surface"], cfg["walkforward"]
    ds, n = surface_dataset(cfg)
    if ds is None:
        return {"status": "no surface history yet", "n_days": 0}
    if n < sc["min_history_days"]:
        return {"status": f"collecting history: {n} of {sc['min_history_days']} days needed", "n_days": n}
    init = min(wf["initial_train_days"], max(int(0.5 * len(ds.X)), 120))
    refit = wf["refit_every"] * (3 if quick else 1)
    log.info("surface dataset: %d rows x %d series, %s to %s", len(ds.X), len(ds.spec.series),
             ds.X.index[0].date(), ds.X.index[-1].date())
    preds = walk_forward(ds, model_factories(cfg, ds.spec, quick), init, refit,
                         wf.get("expanding", True), wf.get("rolling_window_days"))
    hs = pd.Timestamp(wf.get("holdout_start", "2100-01-01"))
    split = {
        "development": evaluate({m: p[p.index < hs] for m, p in preds.items()}, ds.Y, ds.L),
        "holdout": evaluate({m: p[p.index >= hs] for m, p in preds.items()}, ds.Y, ds.L)
        if (preds["RandomWalk"].index >= hs).sum() > 100 else None,
    }
    out = surface_forecasts_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    for m, p in preds.items():
        p.to_csv(out / f"preds_{m}.csv.gz")
    return {"status": "ok", "n_days": n, "dataset": ds, "preds": preds,
            "table": evaluate(preds, ds.Y, ds.L), "split": split, "holdout_start": hs}


def run_futures_study(cfg: Config, res: dict) -> dict | None:
    """Pre-registered VIX-futures rule on the term-structure forecasts (see evaluation.trading)."""
    from .data.cboe_futures import constant_maturity, load_vx_contracts
    from .evaluation.trading import contract_prices, futures_study

    try:
        contracts = load_vx_contracts(cfg.cache_dir, start="2013-01")
    except Exception as e:  # network trouble: the rest of the report still builds
        log.warning("VIX futures download failed (%s); skipping the trading study", e)
        return None
    if contracts.empty:
        return None
    cm = constant_maturity(contracts)
    out = futures_study(res["preds"], res["dataset"].L, cm, contract_prices(contracts),
                        holdout_start=res.get("holdout_start"))
    eq = pd.DataFrame({k: v["net"].cumsum() for k, v in out["pnl"].items()})
    eq.to_csv(forecasts_dir(cfg) / "futures_equity.csv.gz")
    return out


def save_json(obj, path):
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return str(o)
    path.write_text(json.dumps(obj, indent=2, default=conv))

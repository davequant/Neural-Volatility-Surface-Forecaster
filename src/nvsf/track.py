"""Live forecast track record: forecasts made each evening, scored once the future arrives.

A backtest, however careful, is still a reconstruction. A forecast that was written down
and committed before its outcome existed cannot have been fitted to that outcome. Every
weekday the scheduled workflow runs ``nvsf track``. It refits every model on all data up to
today's close, using only targets already realised, forecasts the VIX-family term
structure 1, 5 and 22 trading days ahead, and appends the forecasts to
``reports/track_record/forecasts.csv``. The app later scores each forecast against the CBOE
close h trading days after it was made.

The file holds model output only: the date, the model, the horizon, the tenor, the level
on the forecast date and the forecast level. No vendor data is redistributed.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import pipeline
from .config import Config
from .evaluation.walkforward import observable_targets
from .features import build_dataset

log = logging.getLogger(__name__)

COLUMNS = ["made_on", "model", "h", "series", "level", "forecast"]


def track_path(cfg: Config) -> Path:
    return cfg.reports_dir / "track_record" / "forecasts.csv"


def make_forecasts(cfg: Config, quick: bool = False) -> pd.DataFrame:
    """Fit every model on all observable data and forecast from the latest close."""
    levels, exog, price = pipeline.load_term_structure(cfg)
    ds = build_dataset(levels, cfg["term_structure"]["horizons"], exog=exog, price=price)
    # build_dataset keeps rows whose features exist; the last row is today's close.
    X = ds.X.to_numpy(float)
    n = len(X)
    Y = observable_targets(ds.Y.to_numpy(float), ds.spec.target_h, n - 1, 0)
    made_on = ds.X.index[-1]
    rows = []
    for name, make in pipeline.model_factories(cfg, ds.spec, quick).items():
        m = make().fit(X, Y)
        pred = m.predict(X[-1:])[0]
        for (h, s), p in zip(ds.spec.target_cols, pred):
            lvl = float(np.exp(ds.L[s].iloc[-1]) * 100)
            rows.append({"made_on": made_on.date().isoformat(), "model": name, "h": int(h),
                         "series": s, "level": round(lvl, 4), "forecast": round(lvl * float(np.exp(p)), 4)})
    return pd.DataFrame(rows, columns=COLUMNS)


def record(cfg: Config, quick: bool = False) -> pd.DataFrame:
    """Append today's forecasts (one set per close date; a rerun replaces that day's rows)."""
    new = make_forecasts(cfg, quick)
    path = track_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(path, dtype={"made_on": str}) if path.exists() else pd.DataFrame(columns=COLUMNS)
    old = old[old["made_on"] != new["made_on"].iloc[0]]
    out = pd.concat([old, new], ignore_index=True).sort_values(["made_on", "model", "h", "series"])
    out.to_csv(path, index=False)
    log.info("recorded %d forecasts made on %s (%d in the track record)", len(new),
             new["made_on"].iloc[0], len(out))
    return out


def score(track: pd.DataFrame, levels: pd.DataFrame) -> pd.DataFrame:
    """Attach the realised level h trading days after each forecast date, where it exists.

    Trading days are counted on the CBOE calendar of the tenor itself.
    """
    if track.empty:
        return track.assign(target_date=pd.NaT, actual=np.nan)
    out = track.copy()
    out["made_on"] = pd.to_datetime(out["made_on"])
    tgt_date, actual = [], []
    for _, r in out.iterrows():
        s = levels[r.series].dropna()
        i = s.index.searchsorted(r.made_on)
        j = i + int(r.h)
        if i < len(s) and s.index[i] == r.made_on and j < len(s):
            tgt_date.append(s.index[j])
            actual.append(float(s.iloc[j]))
        else:
            tgt_date.append(pd.NaT)
            actual.append(np.nan)
    out["target_date"] = tgt_date
    out["actual"] = actual
    return out


def summary(scored: pd.DataFrame) -> pd.DataFrame:
    """Per model and horizon: forecasts scored, RMSE of log level vs random walk, direction hit rate."""
    s = scored.dropna(subset=["actual"])
    if s.empty:
        return pd.DataFrame()
    s = s.assign(e=np.log(s.forecast / s.actual), e_rw=np.log(s.level / s.actual),
                 hit=np.sign(s.forecast - s.level) == np.sign(s.actual - s.level))
    g = s.groupby(["h", "model"])
    out = pd.DataFrame({"scored": g.size(),
                        "rmse_log": g.e.apply(lambda x: float(np.sqrt(np.mean(x**2)))),
                        "r2_vs_rw": g.apply(lambda d: 1 - (d.e**2).sum() / (d.e_rw**2).sum()),
                        "hit_rate": g.hit.mean()})
    out.loc[out.index.get_level_values("model") == "RandomWalk", ["r2_vs_rw", "hit_rate"]] = np.nan
    return out.reset_index()

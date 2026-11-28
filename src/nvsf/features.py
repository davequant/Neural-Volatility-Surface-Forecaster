"""Feature and target construction for implied-vol panel forecasting.

Everything at row ``t`` uses only information available at the close of
day ``t``. Targets are future changes and are the only forward-looking
quantity; the walk-forward engine masks any target not yet observed at
the time a model is fitted.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class DatasetSpec:
    feature_names: list[str]
    series: list[str]                       # forecast series, e.g. ["VIX9D", "VIX", ...]
    horizons: list[int]
    target_cols: list[tuple[int, str]]      # (h, series) in Y column order
    har_idx: dict[str, list[int]]           # series -> feature indices of [level, mean5, mean22]

    @property
    def target_h(self) -> np.ndarray:
        return np.array([h for h, _ in self.target_cols])


@dataclass
class Dataset:
    X: pd.DataFrame
    Y: pd.DataFrame          # columns MultiIndex (h, series): log-vol change from t to t+h
    L: pd.DataFrame          # log implied vol levels at t (decimal vol, e.g. log(0.18))
    spec: DatasetSpec


def realized_vol(price: pd.Series, window: int) -> pd.Series:
    r = np.log(price).diff()
    return np.sqrt(252.0 * (r**2).rolling(window).mean())


def build_dataset(levels: pd.DataFrame, horizons: list[int],
                  exog: pd.DataFrame | None = None, price: pd.Series | None = None) -> Dataset:
    """Build features/targets from a panel of implied vols.

    levels: implied vols in *percentage points* (VIX convention), one column per series.
    exog:   optional extra daily series (e.g. CBOE SKEW), used as features only.
    price:  optional underlying price history for realized-vol and return features.
    """
    series = list(levels.columns)
    frame = levels.dropna(how="any")
    if exog is not None:
        frame = frame.join(exog, how="inner")
    if price is not None:
        frame = frame.join(price.rename("_price"), how="inner")
    frame = frame.dropna(how="any").sort_index()

    L = np.log(frame[series] / 100.0)
    feats: dict[str, pd.Series] = {}
    har_idx: dict[str, list[int]] = {}
    for c in series:
        start = len(feats)
        feats[f"{c}_lvl"] = L[c]
        feats[f"{c}_m5"] = L[c].rolling(5).mean()
        feats[f"{c}_m22"] = L[c].rolling(22).mean()
        har_idx[c] = [start, start + 1, start + 2]
    base = "VIX" if "VIX" in series else series[0]
    for c in series:
        if c != base:
            feats[f"slope_{c}"] = L[c] - L[base]
    for c in series:
        feats[f"{c}_chg1"] = L[c].diff()
        feats[f"{c}_chg5"] = L[c].diff(5)
    if exog is not None:
        for c in exog.columns:
            feats[f"{c}_z"] = (frame[c] - frame[c].rolling(252, min_periods=60).mean()) / frame[c].rolling(252, min_periods=60).std()
    if price is not None:
        p = frame["_price"]
        rv5, rv22 = realized_vol(p, 5), realized_vol(p, 22)
        feats["log_rv5"] = np.log(rv5)
        feats["log_rv22"] = np.log(rv22)
        feats["vrp"] = L[base] - np.log(rv22)        # implied minus realized (log)
        feats["ret1"] = np.log(p).diff()
        feats["ret5"] = np.log(p).diff(5)
    X = pd.DataFrame(feats)

    ycols, ydata = [], {}
    for h in horizons:
        for c in series:
            ycols.append((h, c))
            ydata[(h, c)] = L[c].shift(-h) - L[c]
    Y = pd.DataFrame(ydata)
    Y.columns = pd.MultiIndex.from_tuples(ycols, names=["h", "series"])

    valid = X.notna().all(axis=1)
    X, Y, L = X[valid], Y[valid], L[valid]
    spec = DatasetSpec(list(X.columns), series, list(horizons), ycols, har_idx)
    return Dataset(X, Y, L, spec)

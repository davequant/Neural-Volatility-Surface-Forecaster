"""Risk-free discount curve from FRED constant-maturity Treasury yields."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd


def bey_to_cc(y_pct: np.ndarray) -> np.ndarray:
    """Convert a semi-annual bond-equivalent yield in percent to a continuous rate."""
    return 2.0 * np.log1p(np.asarray(y_pct, dtype=float) / 200.0)


class RateCurve:
    """Linear-in-maturity continuous zero curve with flat extrapolation."""

    def __init__(self, days: np.ndarray, rates_cc: np.ndarray):
        order = np.argsort(days)
        self.days = np.asarray(days, dtype=float)[order]
        self.rates = np.asarray(rates_cc, dtype=float)[order]

    def rate(self, T_years) -> np.ndarray:
        return np.interp(np.asarray(T_years) * 365.0, self.days, self.rates)

    def df(self, T_years) -> np.ndarray:
        T = np.asarray(T_years, dtype=float)
        return np.exp(-self.rate(T) * T)

    @classmethod
    def from_fred(cls, yields: pd.DataFrame, tenors: Mapping[str, int], asof: pd.Timestamp) -> RateCurve:
        """Build the curve known on ``asof``: each series' last value on or before that date.

        FRED's H.15 yields are published with about a one-day lag, so using
        the last available print is what a trader would actually have had.
        """
        hist = yields.loc[:asof].ffill()
        if hist.empty:
            raise ValueError(f"no rate data on or before {asof.date()}")
        last = hist.iloc[-1]
        days, rates = [], []
        for sym, d in tenors.items():
            if sym in last and np.isfinite(last[sym]):
                days.append(d)
                rates.append(bey_to_cc(last[sym]))
        if not days:
            raise ValueError("no usable rate tenors")
        return cls(np.array(days), np.array(rates))

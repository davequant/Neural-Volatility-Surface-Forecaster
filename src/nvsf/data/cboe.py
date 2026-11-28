"""CBOE index history (VIX family, SKEW). Free daily CSVs, no key required."""

from __future__ import annotations

import io

import pandas as pd

from .base import SeriesSource, clean_series, http_get_text

CBOE_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/{symbol}_History.csv"


class CboeIndexSource(SeriesSource):
    name = "cboe"

    def __init__(self, timeout: float = 60.0):
        self.timeout = timeout

    def fetch(self, symbol: str) -> pd.Series:
        text = http_get_text(CBOE_URL.format(symbol=symbol), timeout=self.timeout)
        return parse_cboe_csv(text, symbol)


def parse_cboe_csv(text: str, symbol: str) -> pd.Series:
    df = pd.read_csv(io.StringIO(text))
    df.columns = [c.strip().upper() for c in df.columns]
    value_col = "CLOSE" if "CLOSE" in df.columns else df.columns[-1]
    dates = pd.to_datetime(df["DATE"], format="%m/%d/%Y")
    s = pd.Series(df[value_col].to_numpy(), index=dates)
    s = clean_series(s, symbol)
    return s[s > 0]

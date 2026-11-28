"""FRED (St. Louis Fed) daily series, e.g. constant-maturity Treasury yields."""

from __future__ import annotations

import io

import pandas as pd

from .base import SeriesSource, clean_series, http_get_text

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={symbol}"


class FredSource(SeriesSource):
    """Returns values exactly as published (Treasury yields are in percent)."""

    name = "fred"

    def __init__(self, timeout: float = 60.0):
        self.timeout = timeout

    def fetch(self, symbol: str) -> pd.Series:
        text = http_get_text(FRED_URL.format(symbol=symbol), timeout=self.timeout)
        return parse_fred_csv(text, symbol)


def parse_fred_csv(text: str, symbol: str) -> pd.Series:
    df = pd.read_csv(io.StringIO(text), na_values=["."])
    date_col = df.columns[0]
    s = pd.Series(df[symbol].to_numpy(), index=pd.to_datetime(df[date_col]))
    return clean_series(s, symbol)

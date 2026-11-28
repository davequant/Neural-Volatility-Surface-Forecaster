"""Vendor-neutral data interfaces and the standard option-chain schema."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import pandas as pd

#: Columns every option-chain snapshot must have, whatever the vendor.
CHAIN_COLUMNS = [
    "quote_date",     # date the snapshot describes (exchange date, not download time)
    "underlying",     # e.g. "^SPX"
    "spot",           # underlying price at snapshot
    "expiry",         # option expiration date
    "strike",
    "option_type",    # "C" or "P"
    "bid",
    "ask",
    "last",
    "volume",
    "open_interest",
    "vendor_iv",      # vendor's implied vol, kept only for comparison; we recompute our own
    "last_trade",     # timestamp of the last trade (UTC)
    "root",           # option root/class, e.g. "SPX" (AM-settled) vs "SPXW" (PM-settled weekly)
]


class SeriesSource(ABC):
    """A source of daily time series (index levels, prices, rates)."""

    name: str = "base"

    @abstractmethod
    def fetch(self, symbol: str) -> pd.Series:
        """Return the full available daily history of ``symbol``.

        The result is a float Series indexed by a tz-naive ``DatetimeIndex``
        of trading dates, sorted ascending, named ``symbol``. Values are the
        end-of-day observation for that date.
        """


class OptionChainSource(ABC):
    """A source of option-chain snapshots."""

    name: str = "base"

    @abstractmethod
    def fetch_chain(self, underlying: str, expiries: Sequence[str] | None = None) -> pd.DataFrame:
        """Return the current chain for ``underlying`` in the :data:`CHAIN_COLUMNS` schema."""


def validate_chain(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "root" not in df.columns:  # older snapshots / vendors without option classes
        df["root"] = ""
    df["root"] = df["root"].fillna("").astype(str)
    missing = [c for c in CHAIN_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"option chain is missing columns: {missing}")
    out = df[CHAIN_COLUMNS].copy()
    out["quote_date"] = pd.to_datetime(out["quote_date"]).dt.normalize()
    out["expiry"] = pd.to_datetime(out["expiry"]).dt.normalize()
    if not set(out["option_type"].unique()) <= {"C", "P"}:
        raise ValueError("option_type must be 'C' or 'P'")
    return out


def clean_series(s: pd.Series, name: str) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce").dropna()
    idx = pd.DatetimeIndex(s.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    s.index = idx.normalize()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    s.name = name
    return s.astype(float)


def http_get_text(url: str, timeout: float = 60.0, retries: int = 6) -> str:
    """GET with exponential backoff; free endpoints (FRED especially) are occasionally slow."""
    import time

    import requests

    last: Exception | None = None
    for attempt in range(retries):
        try:
            # Default requests User-Agent: FRED's CDN silently drops unknown custom agents.
            r = requests.get(url, timeout=timeout)
            r.raise_for_status()
            return r.text
        except requests.RequestException as e:
            last = e
            time.sleep(2**attempt)
    raise RuntimeError(f"GET {url} failed after {retries} attempts: {last}")

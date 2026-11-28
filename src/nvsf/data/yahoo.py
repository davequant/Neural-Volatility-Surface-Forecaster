"""Yahoo Finance via yfinance: SPX price history and option-chain snapshots.

Yahoo gives only the *current* chain, so history has to be accumulated by
snapshotting every trading day (see ``nvsf snapshot`` and the scheduled
GitHub workflow).
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from .base import CHAIN_COLUMNS, OptionChainSource, SeriesSource, clean_series


def _yf():
    import yfinance as yf  # imported lazily so offline use never needs it

    return yf


class YahooPriceSource(SeriesSource):
    """Daily closes (not dividend-adjusted; for an index there is no difference)."""

    name = "yahoo"

    def fetch(self, symbol: str) -> pd.Series:
        hist = _yf().Ticker(symbol).history(period="max", auto_adjust=False)
        if hist.empty:
            raise RuntimeError(f"yfinance returned no history for {symbol}")
        return clean_series(hist["Close"], symbol)


class YahooChainSource(OptionChainSource):
    name = "yahoo"

    def fetch_chain(self, underlying: str, expiries: Sequence[str] | None = None) -> pd.DataFrame:
        yf = _yf()
        tk = yf.Ticker(underlying)
        hist = tk.history(period="5d", auto_adjust=False)
        if hist.empty:
            raise RuntimeError(f"no price for {underlying}")
        spot = float(hist["Close"].iloc[-1])
        # The snapshot describes the last completed session (quotes persist after the close).
        quote_date = pd.Timestamp(hist.index[-1]).tz_localize(None).normalize()
        frames = []
        for exp in expiries or tk.options:
            ch = tk.option_chain(exp)
            for side, df in (("C", ch.calls), ("P", ch.puts)):
                if df.empty:
                    continue
                frames.append(pd.DataFrame({
                    "quote_date": quote_date,
                    "underlying": underlying,
                    "spot": spot,
                    "expiry": pd.Timestamp(exp),
                    "strike": df["strike"].astype(float),
                    "option_type": side,
                    "bid": df["bid"].astype(float),
                    "ask": df["ask"].astype(float),
                    "last": df["lastPrice"].astype(float),
                    "volume": pd.to_numeric(df["volume"], errors="coerce").fillna(0),
                    "open_interest": pd.to_numeric(df["openInterest"], errors="coerce").fillna(0),
                    "vendor_iv": df["impliedVolatility"].astype(float),
                    "last_trade": pd.to_datetime(df["lastTradeDate"], utc=True),
                    # OCC symbol = root + YYMMDD + C/P + strike*1000 (8 digits)
                    "root": df["contractSymbol"].str[:-15],
                }))
        if not frames:
            raise RuntimeError(f"empty option chain for {underlying}")
        return pd.concat(frames, ignore_index=True)[CHAIN_COLUMNS]

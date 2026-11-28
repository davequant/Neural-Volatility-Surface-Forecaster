"""CBOE VIX futures (VX) daily settlement history, one free CSV per monthly contract.

CBOE publishes every VX contract's daily history at
``https://cdn.cboe.com/data/us/futures/market_statistics/historical_data/VX/VX_<expiry>.csv``.
Only standard monthly contracts are used. A contract's expiry (final settlement date) is the
Wednesday 30 days before the third Friday of the following month; when that Friday is an
exchange holiday CBOE moves the expiry one business day earlier, so the downloader also tries
the Tuesday before.
"""

from __future__ import annotations

import io
import logging

import numpy as np
import pandas as pd

from .base import http_get_text

log = logging.getLogger(__name__)

VX_URL = "https://cdn.cboe.com/data/us/futures/market_statistics/historical_data/VX/VX_{date}.csv"


def third_friday(year: int, month: int) -> pd.Timestamp:
    first = pd.Timestamp(year=year, month=month, day=1)
    return first + pd.Timedelta(days=(4 - first.weekday()) % 7 + 14)


def vx_expiry(year: int, month: int) -> pd.Timestamp:
    """Standard expiry of the VX contract for (year, month)."""
    nxt = pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthBegin(1)
    return third_friday(nxt.year, nxt.month) - pd.Timedelta(days=30)


def parse_vx_csv(text: str) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(text))
    df.columns = [c.strip() for c in df.columns]
    df["Trade Date"] = pd.to_datetime(df["Trade Date"])
    for c in ("Settle", "Close"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # Older files leave Settle at 0 on some days; fall back to the closing price there.
    px = df["Settle"].where(df["Settle"] > 0, df["Close"])
    out = pd.DataFrame({"date": df["Trade Date"], "price": px,
                        "volume": pd.to_numeric(df.get("Total Volume"), errors="coerce"),
                        "open_interest": pd.to_numeric(df.get("Open Interest"), errors="coerce")})
    return out[out["price"] > 0].sort_values("date")


def fetch_contract(year: int, month: int) -> tuple[pd.Timestamp, pd.DataFrame] | None:
    exp = vx_expiry(year, month)
    for d in (exp, exp - pd.Timedelta(days=1)):
        try:
            text = http_get_text(VX_URL.format(date=d.date()), timeout=30, retries=2)
        except RuntimeError:
            continue
        if text.startswith("Trade Date"):
            return d, parse_vx_csv(text)
    log.warning("no VX file found for %d-%02d", year, month)
    return None


def load_vx_contracts(store_root, start: str = "2010-01", end: str | None = None,
                      refresh_days: int = 1) -> pd.DataFrame:
    """Long table (date, expiry, price, volume, open_interest) of all monthly contracts.

    Cached per contract under ``<store_root>/series/cboe_vx/``. Expired contracts never
    change, so they are downloaded once; live ones are refreshed after ``refresh_days``.
    """
    import time
    from pathlib import Path

    root = Path(store_root) / "series" / "cboe_vx"
    root.mkdir(parents=True, exist_ok=True)
    end = end or (pd.Timestamp.today() + pd.DateOffset(months=9)).strftime("%Y-%m")
    frames = []
    for p in pd.period_range(start, end, freq="M"):
        path = root / f"VX_{p.year}-{p.month:02d}.csv.gz"
        exp_guess = vx_expiry(p.year, p.month)
        stale = path.exists() and exp_guess >= pd.Timestamp.today() - pd.Timedelta(days=3) and \
            time.time() - path.stat().st_mtime > refresh_days * 86400
        if not path.exists() or stale:
            got = fetch_contract(p.year, p.month)
            if got is None:
                continue
            exp, df = got
            df.assign(expiry=exp).to_csv(path, index=False)
        frames.append(pd.read_csv(path, parse_dates=["date", "expiry"]))
    if not frames:
        return pd.DataFrame(columns=["date", "expiry", "price", "volume", "open_interest"])
    return pd.concat(frames, ignore_index=True)


def constant_maturity(contracts: pd.DataFrame, days: int = 30) -> pd.DataFrame:
    """Per date: the ``days``-calendar-day constant-maturity futures price and the weights.

    Linear interpolation in time to expiry between the two contracts bracketing ``days``
    (the standard VIX-futures index construction). Returns columns ``cm`` (price),
    ``e1``/``e2`` (bracketing expiries), ``w1``/``w2`` (weights) and ``p1``/``p2`` (prices).
    """
    rows = []
    for date, g in contracts.groupby("date"):
        g = g[g["expiry"] > date].sort_values("expiry")
        if len(g) < 2:
            continue
        dte = (g["expiry"] - date).dt.days.to_numpy()
        j = int(np.searchsorted(dte, days))
        j = min(max(j, 1), len(g) - 1)
        d1, d2 = dte[j - 1], dte[j]
        w2 = float(np.clip((days - d1) / (d2 - d1), 0.0, 1.0))
        p1, p2 = g["price"].iloc[j - 1], g["price"].iloc[j]
        rows.append({"date": date, "e1": g["expiry"].iloc[j - 1], "e2": g["expiry"].iloc[j],
                     "w1": 1 - w2, "w2": w2, "p1": p1, "p2": p2, "cm": (1 - w2) * p1 + w2 * p2})
    return pd.DataFrame(rows).set_index("date")

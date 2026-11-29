"""OptionsDX end-of-day SPX chains: a historical option-chain source read from local files.

OptionsDX (https://www.optionsdx.com, free account) distributes end-of-day SPX chains as
``.7z`` archives, one per year or quarter, each holding one comma-separated ``.txt`` file per
month (``spx_eod_YYYYMM.txt``). Every row is one (quote date, expiry, strike) with the call
and put side by side, quoted at 16:00 New York time.

You download the archives once by hand and point ``[history] optionsdx_dir`` at the folder.
The data is never committed to the repository; OptionsDX's own terms govern its use.

This module converts the wide OptionsDX rows into the project's standard long chain schema
(:data:`~nvsf.data.base.CHAIN_COLUMNS`), one ``DataFrame`` per trading day, so that the same
surface builder handles OptionsDX history and the daily Yahoo snapshots.
"""

from __future__ import annotations

import io
import re
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from .base import CHAIN_COLUMNS, validate_chain

MONTH_FILE = re.compile(r"spx_eod_(\d{6})\.txt$", re.IGNORECASE)

# OptionsDX header names (brackets stripped) -> what we keep.
_COMMON = {"QUOTE_DATE": "quote_date", "UNDERLYING_LAST": "spot", "EXPIRE_DATE": "expiry",
           "STRIKE": "strike"}
_SIDE = {"BID": "bid", "ASK": "ask", "LAST": "last", "VOLUME": "volume", "IV": "vendor_iv"}


def parse_month(text: str | bytes) -> pd.DataFrame:
    """Parse one monthly OptionsDX file into the standard long chain schema (all days)."""
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    raw = pd.read_csv(io.StringIO(text), skipinitialspace=True, low_memory=False)
    raw.columns = [c.strip().strip("[]").strip() for c in raw.columns]
    missing = [c for c in [*_COMMON, *(f"{s}_{f}" for s in "CP" for f in ("BID", "ASK"))]
               if c not in raw.columns]
    if missing:
        raise ValueError(f"not an OptionsDX SPX file, missing columns: {missing}")
    base = raw[list(_COMMON)].rename(columns=_COMMON)
    sides = []
    for side in ("C", "P"):
        part = base.copy()
        for src, dst in _SIDE.items():
            col = f"{side}_{src}"
            part[dst] = pd.to_numeric(raw[col], errors="coerce") if col in raw.columns else np.nan
        part["option_type"] = side
        sides.append(part)
    df = pd.concat(sides, ignore_index=True)
    df["underlying"] = "^SPX"
    df["open_interest"] = np.nan          # not in the free files
    df["last_trade"] = pd.NaT
    # OptionsDX merges option classes into one row per expiry date and does not say which
    # (AM-settled SPX or PM-settled SPXW) it kept. See README "Limitations".
    df["root"] = "SPX"
    for c in ("spot", "strike"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["quote_date", "expiry", "strike", "spot"])
    return validate_chain(df[CHAIN_COLUMNS])


def _month_key(name: str) -> str | None:
    m = MONTH_FILE.search(Path(name).name)
    return m.group(1) if m else None


class OptionsDXArchive:
    """All OptionsDX monthly files found under a folder of ``.7z`` archives and/or ``.txt`` files.

    When the same month appears twice (for example in a yearly and a quarterly archive),
    the first file in sorted order is used.
    """

    name = "optionsdx"

    def __init__(self, folder: str | Path):
        self.folder = Path(folder).expanduser()
        if not self.folder.is_dir():
            raise FileNotFoundError(
                f"OptionsDX folder not found: {self.folder}. Download the SPX end-of-day archives "
                "from optionsdx.com and set [history] optionsdx_dir in the config.")
        self._index = self._scan()

    def _scan(self) -> dict[str, tuple[Path, str | None]]:
        """month key (YYYYMM) -> (file, member name inside a .7z or None for a plain .txt)."""
        index: dict[str, tuple[Path, str | None]] = {}
        for p in sorted(self.folder.rglob("*.txt")):
            key = _month_key(p.name)
            if key and key not in index:
                index[key] = (p, None)
        archives = sorted(self.folder.rglob("*.7z"))
        if archives:
            try:
                import py7zr
            except ImportError as e:  # pragma: no cover - dependency message
                raise ImportError("reading .7z archives needs py7zr: pip install -e '.[history]'") from e
            for a in archives:
                with py7zr.SevenZipFile(a) as z:
                    for member in z.getnames():
                        key = _month_key(member)
                        if key and key not in index:
                            index[key] = (a, member)
        return dict(sorted(index.items()))

    @property
    def months(self) -> list[str]:
        return list(self._index)

    def missing_months(self) -> list[str]:
        """Calendar months between the first and last file that have no file."""
        if not self._index:
            return []
        span = pd.period_range(pd.Period(self.months[0], "M"), pd.Period(self.months[-1], "M"), freq="M")
        have = set(self.months)
        return [p.strftime("%Y%m") for p in span if p.strftime("%Y%m") not in have]

    def read_month(self, key: str) -> pd.DataFrame:
        path, member = self._index[key]
        if member is None:
            return parse_month(path.read_bytes())
        import tempfile

        import py7zr

        with tempfile.TemporaryDirectory() as tmp, py7zr.SevenZipFile(path) as z:
            z.extract(path=tmp, targets=[member])
            return parse_month((Path(tmp) / member).read_bytes())

    def iter_days(self, months: list[str] | None = None) -> Iterator[pd.DataFrame]:
        """Yield one chain per trading day, in date order."""
        for key in months or self.months:
            month = self.read_month(key)
            for _, day in month.groupby("quote_date", sort=True):
                yield day.reset_index(drop=True)

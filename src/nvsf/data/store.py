"""Local cache: downloaded series and daily option snapshots as gzip CSV.

CSV keeps the project dependency-light and the files inspectable. Vendor
data is cached under ``data/`` and is git-ignored (licensing).
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd

from .base import SeriesSource, validate_chain

log = logging.getLogger(__name__)


class LocalStore:
    def __init__(self, root: Path, refresh_hours: float = 12.0, offline: bool = False):
        self.root = Path(root)
        self.refresh_hours = refresh_hours
        self.offline = offline

    # ---- series -------------------------------------------------------
    def series_path(self, source: str, symbol: str) -> Path:
        safe = symbol.replace("^", "_")
        return self.root / "series" / source / f"{safe}.csv.gz"

    def get_series(self, source: SeriesSource, symbol: str) -> pd.Series:
        path = self.series_path(source.name, symbol)
        fresh = path.exists() and (time.time() - path.stat().st_mtime) < self.refresh_hours * 3600
        if path.exists() and (fresh or self.offline):
            return self._read_series(path, symbol)
        if self.offline:
            raise FileNotFoundError(f"offline mode and no cache for {source.name}:{symbol} at {path}")
        try:
            s = source.fetch(symbol)
        except Exception as e:  # network trouble: fall back to a stale cache if there is one
            if path.exists():
                log.warning("download of %s:%s failed (%s); using cached copy", source.name, symbol, e)
                return self._read_series(path, symbol)
            raise
        path.parent.mkdir(parents=True, exist_ok=True)
        s.rename_axis("date").to_frame().to_csv(path)
        log.info("cached %s:%s (%d rows, %s to %s)", source.name, symbol, len(s),
                 s.index[0].date(), s.index[-1].date())
        return s

    @staticmethod
    def _read_series(path: Path, symbol: str) -> pd.Series:
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        s = df.iloc[:, 0].astype(float)
        s.name = symbol
        return s

    # ---- option snapshots ----------------------------------------------
    def snapshot_dir(self, underlying: str) -> Path:
        return self.root / "snapshots" / underlying.replace("^", "_")

    def save_snapshot(self, chain: pd.DataFrame) -> Path:
        chain = validate_chain(chain)
        und = chain["underlying"].iloc[0]
        day = chain["quote_date"].iloc[0].date()
        path = self.snapshot_dir(und) / f"{day}.csv.gz"
        path.parent.mkdir(parents=True, exist_ok=True)
        chain.to_csv(path, index=False)
        return path

    def list_snapshots(self, underlying: str) -> list[Path]:
        d = self.snapshot_dir(underlying)
        return sorted(d.glob("*.csv.gz")) if d.exists() else []

    @staticmethod
    def load_snapshot(path: Path) -> pd.DataFrame:
        df = pd.read_csv(path, parse_dates=["quote_date", "expiry"])
        df["last_trade"] = pd.to_datetime(df["last_trade"], utc=True, errors="coerce")
        return validate_chain(df)

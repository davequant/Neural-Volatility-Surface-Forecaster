"""Walk-forward (expanding or rolling window) out-of-sample evaluation.

At each refit date t0 a model is fitted on rows s <= t0 whose targets are
fully observed by t0 (s + h <= t0); every other target is masked. The
fitted model then forecasts rows t0 .. t0+refit_every-1 using only the
features of each row. No forecast ever uses data from after its own date.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

import numpy as np
import pandas as pd

from ..features import Dataset
from ..models.base import Forecaster

log = logging.getLogger(__name__)


def observable_targets(Y: np.ndarray, h: np.ndarray, origin_pos: int, first_row: int) -> np.ndarray:
    """Mask targets of training rows that would not yet be known at the origin."""
    Y = Y.copy()
    rows = first_row + np.arange(Y.shape[0])[:, None]
    Y[(rows + h[None, :]) > origin_pos] = np.nan
    return Y


def walk_forward(ds: Dataset, factories: dict[str, Callable[[], Forecaster]],
                 initial_train_days: int, refit_every: int, expanding: bool = True,
                 rolling_window_days: int | None = None) -> dict[str, pd.DataFrame]:
    X = ds.X.to_numpy(dtype=float)
    Y = ds.Y.to_numpy(dtype=float)
    h = ds.spec.target_h
    n = len(X)
    if n <= initial_train_days:
        raise ValueError(f"need more than {initial_train_days} rows, have {n}")
    preds = {name: np.full(Y.shape, np.nan) for name in factories}
    origins = list(range(initial_train_days, n, refit_every))
    t_start = time.time()
    for i, t0 in enumerate(origins):
        lo = 0 if expanding else max(0, t0 + 1 - rolling_window_days)
        Xtr = X[lo:t0 + 1]
        Ytr = observable_targets(Y[lo:t0 + 1], h, t0, lo)
        hi = min(t0 + refit_every, n)
        for name, make in factories.items():
            m = make().fit(Xtr, Ytr)
            preds[name][t0:hi] = m.predict(X[t0:hi])
        if i % 10 == 0 or i == len(origins) - 1:
            log.info("walk-forward %d/%d (origin %s, %.0fs elapsed)", i + 1, len(origins),
                     ds.X.index[t0].date(), time.time() - t_start)
    idx = ds.X.index[initial_train_days:]
    return {name: pd.DataFrame(p[initial_train_days:], index=idx, columns=ds.Y.columns)
            for name, p in preds.items()}

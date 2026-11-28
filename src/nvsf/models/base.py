"""Common forecaster interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..features import DatasetSpec


class Forecaster(ABC):
    """Maps features at t to predicted log-vol changes for every (horizon, series).

    ``Y`` passed to :meth:`fit` may contain NaN: those targets were not yet
    observable when the model was fitted and must be ignored, never filled.
    """

    name: str = "base"

    def __init__(self, spec: DatasetSpec):
        self.spec = spec

    @abstractmethod
    def fit(self, X: np.ndarray, Y: np.ndarray) -> Forecaster: ...

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray: ...


def time_split(n: int, val_frac: float) -> int:
    """Index where the (time-ordered) validation block starts."""
    return max(int(round(n * (1 - val_frac))), 1)


def mask_overlap(Y: np.ndarray, h: np.ndarray, boundary: int) -> np.ndarray:
    """Hide training targets whose horizon reaches into the validation block (purging)."""
    Y = Y.copy()
    rows = np.arange(Y.shape[0])[:, None]
    Y[(rows + h[None, :]) >= boundary] = np.nan
    return Y

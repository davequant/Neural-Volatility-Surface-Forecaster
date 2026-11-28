"""Forecasting models. All share the :class:`~nvsf.models.base.Forecaster` interface."""

from .baselines import HAR, LinearRidge, RandomWalk
from .neural import NeuralForecaster

__all__ = ["RandomWalk", "HAR", "LinearRidge", "NeuralForecaster"]

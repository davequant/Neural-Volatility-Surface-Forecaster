"""Forecasting models. All share the :class:`~nvsf.models.base.Forecaster` interface.

``NeuralForecaster`` is imported lazily so that PyTorch is only needed when a
network is actually trained (the results app runs without it).
"""

from .baselines import HAR, FactorAR, LinearRidge, RandomWalk

__all__ = ["RandomWalk", "HAR", "FactorAR", "LinearRidge", "NeuralForecaster"]


def __getattr__(name):
    if name == "NeuralForecaster":
        from .neural import NeuralForecaster

        return NeuralForecaster
    raise AttributeError(name)

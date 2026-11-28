"""Data access layer.

Every vendor sits behind one of the small interfaces in :mod:`nvsf.data.base`,
so a paid source (ThetaData, Polygon, ORATS, ...) can replace a free one by
adding a class and registering it in :mod:`nvsf.data.registry`.
"""

from .base import OptionChainSource, SeriesSource
from .registry import get_chain_source, get_series_source

__all__ = ["SeriesSource", "OptionChainSource", "get_series_source", "get_chain_source"]

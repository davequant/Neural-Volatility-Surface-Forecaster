"""Map logical data needs to vendor implementations.

To plug in a paid vendor: implement ``SeriesSource`` / ``OptionChainSource``
in a new module and add it to the dictionaries below. Nothing else changes.
"""

from __future__ import annotations

from .base import OptionChainSource, SeriesSource
from .cboe import CboeIndexSource
from .fred import FredSource
from .yahoo import YahooChainSource, YahooPriceSource

SERIES_SOURCES: dict[str, type[SeriesSource]] = {
    "cboe": CboeIndexSource,
    "fred": FredSource,
    "yahoo": YahooPriceSource,
}

CHAIN_SOURCES: dict[str, type[OptionChainSource]] = {
    "yahoo": YahooChainSource,
}


def get_series_source(name: str) -> SeriesSource:
    try:
        return SERIES_SOURCES[name]()
    except KeyError as e:
        raise KeyError(f"unknown series source {name!r}; known: {sorted(SERIES_SOURCES)}") from e


def get_chain_source(name: str) -> OptionChainSource:
    try:
        return CHAIN_SOURCES[name]()
    except KeyError as e:
        raise KeyError(f"unknown chain source {name!r}; known: {sorted(CHAIN_SOURCES)}") from e

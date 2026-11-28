import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def synthetic_panel():
    """Mean-reverting log-vol term structure driven by one common factor, in vol points."""
    rng = np.random.default_rng(0)
    n = 900
    idx = pd.bdate_range("2015-01-01", periods=n)
    f = np.zeros(n)
    for t in range(1, n):
        f[t] = 0.97 * f[t - 1] + 0.08 * rng.standard_normal()
    base = np.log(0.18) + f
    levels = pd.DataFrame({
        "VIX9D": np.exp(base + 0.02 + 0.01 * rng.standard_normal(n)) * 100,
        "VIX": np.exp(base) * 100,
        "VIX3M": np.exp(0.6 * base + 0.4 * np.log(0.20)) * 100,
    }, index=idx)
    price = pd.Series(4000 * np.exp(np.cumsum(0.01 * rng.standard_normal(n))), index=idx)
    exog = pd.DataFrame({"SKEW": 130 + 5 * rng.standard_normal(n)}, index=idx)
    return levels, exog, price

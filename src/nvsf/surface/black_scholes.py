"""Black-76 pricing on the forward and a robust vectorised implied-vol solver."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def black76_price(F, K, T, sigma, df, is_call):
    """Discounted Black-76 price. All arguments broadcast; ``is_call`` is boolean."""
    F, K, T, sigma, df = map(np.asarray, (F, K, T, sigma, df))
    is_call = np.asarray(is_call, dtype=bool)
    sd = np.maximum(sigma * np.sqrt(T), 1e-12)
    d1 = (np.log(F / K) + 0.5 * sd**2) / sd
    d2 = d1 - sd
    call = df * (F * norm.cdf(d1) - K * norm.cdf(d2))
    put = df * (K * norm.cdf(-d2) - F * norm.cdf(-d1))
    return np.where(is_call, call, put)


def black76_vega(F, K, T, sigma, df):
    F, K, T, sigma, df = map(np.asarray, (F, K, T, sigma, df))
    sd = np.maximum(sigma * np.sqrt(T), 1e-12)
    d1 = (np.log(F / K) + 0.5 * sd**2) / sd
    return df * F * norm.pdf(d1) * np.sqrt(T)


def implied_vol(price, F, K, T, df, is_call, lo=1e-4, hi=5.0, iters=80):
    """Implied volatility by vectorised bisection.

    Bisection is slower than Newton but cannot diverge, which matters for
    deep-OTM quotes with tiny vega. Prices outside no-arbitrage bounds
    return NaN rather than a fabricated number.
    """
    price, F, K, T, df = (np.asarray(x, dtype=float) for x in (price, F, K, T, df))
    price, F, K, T, df, is_call = np.broadcast_arrays(price, F, K, T, df, np.asarray(is_call, bool))
    intrinsic = np.where(is_call, df * np.maximum(F - K, 0.0), df * np.maximum(K - F, 0.0))
    upper = np.where(is_call, df * F, df * K)
    valid = (price > intrinsic + 1e-12) & (price < upper) & (T > 0)
    a = np.full(price.shape, lo)
    b = np.full(price.shape, hi)
    for _ in range(iters):
        mid = 0.5 * (a + b)
        pm = black76_price(F, K, T, mid, df, is_call)
        high = pm > price
        b = np.where(high, mid, b)
        a = np.where(high, a, mid)
    iv = 0.5 * (a + b)
    iv = np.where(valid & (iv > lo * 1.01) & (iv < hi * 0.99), iv, np.nan)
    return iv


def forward_delta(k, w, is_call):
    """Black forward delta from log-moneyness k=ln(K/F) and total variance w."""
    sd = np.sqrt(w)
    d1 = (-k + 0.5 * w) / sd
    return np.where(is_call, norm.cdf(d1), -norm.cdf(-d1))


def black76_greeks(F, K, T, sigma, df, is_call) -> dict[str, np.ndarray]:
    """Forward delta, gamma (per unit of forward), vega (per 1.00 vol) and theta-free Black-76 greeks."""
    F, K, T, sigma, df = map(np.asarray, (F, K, T, sigma, df))
    is_call = np.asarray(is_call, dtype=bool)
    sd = np.maximum(sigma * np.sqrt(T), 1e-12)
    d1 = (np.log(F / K) + 0.5 * sd**2) / sd
    delta = np.where(is_call, df * norm.cdf(d1), -df * norm.cdf(-d1))
    gamma = df * norm.pdf(d1) / (F * sd)
    vega = df * F * norm.pdf(d1) * np.sqrt(T)
    return {"delta": delta, "gamma": gamma, "vega": vega}

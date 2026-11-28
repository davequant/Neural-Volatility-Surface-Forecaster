"""Market-implied (risk-neutral) distribution of the index at an expiry, from one SVI smile.

Breeden and Litzenberger (1978): the second strike-derivative of the undiscounted call price
is the risk-neutral density of the price at expiry, and minus the first derivative is the
probability of finishing above the strike. With a smooth, butterfly-free SVI smile both come
out without the noise of differencing raw quotes. Moments (mean, volatility, skewness,
excess kurtosis) are computed on the same grid.

These are risk-neutral probabilities. They include the premium investors pay for crash
protection, so they put more weight on large falls than the real-world odds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from .svi import svi_w


@dataclass
class ImpliedDistribution:
    strikes: np.ndarray
    density: np.ndarray          # per unit of index level
    prob_below: np.ndarray       # P(S_T <= K)
    forward: float
    T: float
    mean: float
    vol: float                   # annualised std of log(S_T / F)
    skew: float
    excess_kurtosis: float
    mass: float                  # integral of the density over the grid (below 1 when the quotes do not span the tails)

    def probability_below(self, level: float) -> float:
        return float(np.interp(level, self.strikes, self.prob_below))


def _undiscounted_call(F, K, w):
    sd = np.sqrt(np.maximum(w, 1e-14))
    d1 = (np.log(F / K) + 0.5 * w) / sd
    return F * norm.cdf(d1) - K * norm.cdf(d1 - sd)


def implied_distribution(slice_, n: int = 2001, k_lo: float = -1.0, k_hi: float = 0.5) -> ImpliedDistribution:
    """Density of S_T for one fitted ``SliceResult``.

    The log-moneyness grid runs from ``k_lo`` to ``k_hi``, narrowed to a little beyond the quoted
    strikes; moments are computed on the density renormalised over that grid.
    """
    F, T, p = slice_.forward, slice_.T, slice_.fit.params
    sd = np.sqrt(max(float(svi_w(0.0, p)), 1e-8))
    k_lo, k_hi = max(k_lo, -8 * sd), min(k_hi, 6 * sd)
    # Stay close to the quoted strikes: far outside them the SVI wings are pure extrapolation
    # and can bend the call price enough to put spurious mass in the tail.
    kq = getattr(slice_, "k", None)
    if kq is not None and len(kq):
        k_lo, k_hi = max(k_lo, float(np.min(kq)) - sd), min(k_hi, float(np.max(kq)) + 0.5 * sd)
    k = np.linspace(k_lo, k_hi, n)
    K = F * np.exp(k)
    C = _undiscounted_call(F, K, svi_w(k, p))
    dC = np.gradient(C, K)
    dens = np.clip(np.gradient(dC, K), 0, None)
    prob_below = np.clip(1 + dC, 0, 1)
    mass = float(np.trapezoid(dens, K))
    q = dens / max(mass, 1e-12)
    x = np.log(K / F)
    m1 = float(np.trapezoid(q * K, K))
    mx = float(np.trapezoid(q * x, K))
    var = float(np.trapezoid(q * (x - mx) ** 2, K))
    skew = float(np.trapezoid(q * (x - mx) ** 3, K) / var**1.5) if var > 0 else np.nan
    kurt = float(np.trapezoid(q * (x - mx) ** 4, K) / var**2 - 3) if var > 0 else np.nan
    return ImpliedDistribution(K, dens, prob_below, F, T, m1, float(np.sqrt(var / T)), skew, kurt, mass)

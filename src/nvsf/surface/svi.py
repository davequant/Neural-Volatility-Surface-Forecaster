"""Raw SVI smile parameterisation (Gatheral 2004) with no-arbitrage diagnostics.

Total implied variance as a function of log-moneyness k = ln(K/F):

    w(k) = a + b * (rho * (k - m) + sqrt((k - m)^2 + sigma^2))
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import least_squares


@dataclass
class SVIParams:
    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def as_array(self) -> np.ndarray:
        return np.array([self.a, self.b, self.rho, self.m, self.sigma])

    def to_dict(self) -> dict:
        return asdict(self)


def svi_w(k, p: SVIParams | np.ndarray):
    a, b, rho, m, s = p.as_array() if isinstance(p, SVIParams) else p
    x = np.asarray(k) - m
    return a + b * (rho * x + np.sqrt(x * x + s * s))


def svi_g(k, p: SVIParams) -> np.ndarray:
    """Gatheral's butterfly density function; g(k) >= 0 everywhere means no butterfly arbitrage."""
    a, b, rho, m, s = p.as_array()
    x = np.asarray(k) - m
    r = np.sqrt(x * x + s * s)
    w = a + b * (rho * x + r)
    w1 = b * (rho + x / r)
    w2 = b * s * s / r**3
    k = np.asarray(k)
    return (1 - k * w1 / (2 * w)) ** 2 - (w1**2 / 4) * (1 / w + 0.25) + w2 / 2


@dataclass
class SVIFit:
    params: SVIParams
    rmse_vol: float          # fit RMSE in implied-vol units (e.g. 0.005 = 0.5 vol pts)
    n_points: int
    butterfly_ok: bool
    min_g: float


def fit_svi(k: np.ndarray, iv: np.ndarray, T: float, weights: np.ndarray | None = None,
            warm_start: SVIParams | None = None, warm_tol_vol: float = 0.01) -> SVIFit:
    """Fit raw SVI to one expiry's smile by multi-start bounded least squares.

    ``warm_start`` (for example the previous day's fit of the same expiry) is tried first.
    If it converges to a butterfly-free fit with RMSE below ``warm_tol_vol`` (1 vol point),
    the multi-start search is skipped. This makes long histories much faster to build and
    keeps day-to-day parameters on the same branch of the fit.
    """
    k = np.asarray(k, float)
    w = np.asarray(iv, float) ** 2 * T
    wts = np.ones_like(w) if weights is None else np.asarray(weights, float)
    wts = wts / wts.mean()
    kmin, kmax = k.min(), k.max()
    wmax = w.max()

    def resid(x):
        r = (svi_w(k, x) - w) * np.sqrt(wts)
        a, b, rho, m, s = x
        # soft constraint: minimum total variance must be non-negative
        floor = a + b * s * np.sqrt(1 - rho * rho)
        return np.append(r, 10.0 * min(floor, 0.0))

    sw = np.sqrt(wts)

    def jac(x):
        a, b, rho, m, s = x
        xk = k - m
        r = np.sqrt(xk * xk + s * s)
        J = np.empty((len(k) + 1, 5))
        J[:-1, 0] = 1.0
        J[:-1, 1] = rho * xk + r
        J[:-1, 2] = b * xk
        J[:-1, 3] = -b * (rho + xk / r)
        J[:-1, 4] = b * s / r
        J[:-1] *= sw[:, None]
        q = np.sqrt(max(1 - rho * rho, 1e-12))
        if a + b * s * q < 0:
            J[-1] = 10.0 * np.array([1.0, s * q, -b * s * rho / q, 0.0, b * q])
        else:
            J[-1] = 0.0
        return J

    lb = [-wmax, 1e-6, -0.999, kmin - 1.0, 1e-4]
    ub = [wmax, 10.0, 0.999, kmax + 1.0, 5.0]
    lo, hi = np.array(lb) + 1e-9, np.array(ub) - 1e-9

    def solve(x0):
        return least_squares(resid, np.clip(x0, lo, hi), jac=jac, bounds=(lb, ub), method="trf",
                             max_nfev=2000)

    if warm_start is not None:
        sol = solve(warm_start.as_array())
        fit = _finish(sol.x, k, iv, T, kmin, kmax)
        if fit.butterfly_ok and fit.rmse_vol < warm_tol_vol:
            return fit
    best = None
    for rho0 in (-0.7, -0.3, 0.0):
        for s0 in (0.05, 0.2, 0.5):
            sol = solve([max(w.min() * 0.5, 1e-6), 0.1, rho0, k[np.argmin(w)], s0])
            if best is None or sol.cost < best.cost:
                best = sol
    return _finish(best.x, k, iv, T, kmin, kmax)


def _finish(x, k, iv, T, kmin, kmax) -> SVIFit:
    p = SVIParams(*x)
    fitted_iv = np.sqrt(np.maximum(svi_w(k, p), 1e-12) / T)
    rmse = float(np.sqrt(np.mean((fitted_iv - iv) ** 2)))
    grid = np.linspace(kmin, kmax, 401)  # quoted range; wings beyond it are extrapolation
    g = svi_g(grid, p)
    wg = svi_w(grid, p)
    min_g = float(np.min(g))
    return SVIFit(p, rmse, len(k), bool(min_g >= -1e-8 and np.all(wg > 0)), min_g)

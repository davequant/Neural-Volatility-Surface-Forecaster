import numpy as np

from nvsf.surface.builder import SliceResult
from nvsf.surface.density import implied_distribution
from nvsf.surface.svi import SVIFit, SVIParams


def _slice(params, T=0.25, F=5000.0):
    fit = SVIFit(params, 0.0, 50, True, 0.0)
    k = np.linspace(-0.6, 0.35, 40)   # quoted range, as in a real SPX 3-month smile
    return SliceResult(None, T, F, 1.0, fit, k, np.full_like(k, 0.2))


def test_flat_smile_gives_the_lognormal():
    T, sig = 0.25, 0.20
    flat = SVIParams(a=sig**2 * T, b=1e-9, rho=0.0, m=0.0, sigma=0.1)   # w(k) = sigma^2 T
    d = implied_distribution(_slice(flat, T))
    assert abs(d.mass - 1) < 1e-3
    assert abs(d.mean / d.forward - 1) < 1e-3          # martingale: E[S_T] = F
    assert abs(d.vol - sig) < 2e-3
    assert abs(d.skew) < 0.05
    # P(S_T < F) under a lognormal is N(sigma sqrt(T) / 2)
    from scipy.stats import norm
    assert abs(d.probability_below(d.forward) - norm.cdf(0.5 * sig * np.sqrt(T))) < 2e-3


def test_put_skew_gives_negative_skewness():
    T = 0.25
    skewed = SVIParams(a=0.002, b=0.06, rho=-0.7, m=0.02, sigma=0.12)
    d = implied_distribution(_slice(skewed, T))
    assert d.skew < -0.3 and abs(d.mass - 1) < 0.01


def test_grid_stays_near_the_quotes():
    T = 0.25
    skewed = SVIParams(a=0.002, b=0.06, rho=-0.7, m=0.02, sigma=0.12)
    s = _slice(skewed, T)
    s.k = np.linspace(-0.2, 0.05, 20)
    d = implied_distribution(s)
    k = np.log(d.strikes / d.forward)
    assert k.max() < 0.05 + 0.1 and k.min() > -0.2 - 0.2

import numpy as np

from nvsf.surface.svi import SVIParams, fit_svi, svi_g, svi_w


def test_fit_recovers_smile():
    T = 0.25
    true = SVIParams(a=0.002, b=0.05, rho=-0.6, m=0.01, sigma=0.15)
    k = np.linspace(-0.4, 0.2, 40)
    iv = np.sqrt(svi_w(k, true) / T)
    fit = fit_svi(k, iv, T)
    assert fit.rmse_vol < 1e-4
    assert fit.butterfly_ok


def test_butterfly_density_detects_arbitrage():
    ok = SVIParams(a=0.01, b=0.05, rho=-0.5, m=0.0, sigma=0.2)
    assert svi_g(np.linspace(-1, 1, 201), ok).min() >= 0
    bad = SVIParams(a=0.0, b=2.0, rho=-0.99, m=0.0, sigma=0.01)  # far too steep a wing
    assert svi_g(np.linspace(-1, 1, 201), bad).min() < 0


def test_warm_start_matches_cold_fit_and_falls_back_when_bad():
    T = 0.25
    true = SVIParams(a=0.002, b=0.05, rho=-0.6, m=0.01, sigma=0.15)
    k = np.linspace(-0.4, 0.2, 40)
    iv = np.sqrt(svi_w(k, true) / T)
    near = SVIParams(a=0.0025, b=0.045, rho=-0.55, m=0.0, sigma=0.17)   # yesterday's fit
    assert fit_svi(k, iv, T, warm_start=near).rmse_vol < 1e-4
    awful = SVIParams(a=-0.05, b=9.0, rho=0.99, m=1.0, sigma=4.9)       # far from the smile
    assert fit_svi(k, iv, T, warm_start=awful).rmse_vol < 1e-4         # multi-start rescues it

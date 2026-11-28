import numpy as np

from nvsf.surface.black_scholes import black76_price, forward_delta, implied_vol


def test_put_call_parity():
    F, K, T, s, df = 100.0, np.array([80, 100, 120.0]), 0.5, 0.25, 0.98
    c = black76_price(F, K, T, s, df, True)
    p = black76_price(F, K, T, s, df, False)
    np.testing.assert_allclose(c - p, df * (F - K), atol=1e-10)


def test_implied_vol_round_trip():
    F, T, df = 100.0, 0.3, 0.99
    K = np.linspace(60, 150, 25)
    sig = 0.15 + 0.3 * (np.log(K / F)) ** 2
    is_call = K >= F
    px = black76_price(F, K, T, sig, df, is_call)
    iv = implied_vol(px, F, K, T, df, is_call)
    np.testing.assert_allclose(iv, sig, atol=1e-6)


def test_implied_vol_rejects_arbitrage_prices():
    # below intrinsic and above the upper bound must give NaN, not a number
    iv = implied_vol(np.array([0.5, 200.0]), 100.0, np.array([90.0, 90.0]), 0.5, 1.0, True)
    assert np.isnan(iv).all()


def test_forward_delta_signs():
    assert 0.45 < float(forward_delta(0.0, 0.04, True)) < 0.6
    assert -0.55 < float(forward_delta(0.0, 0.04, False)) < -0.4

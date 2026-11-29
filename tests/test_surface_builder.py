import numpy as np
import pandas as pd

from nvsf.surface.black_scholes import black76_price
from nvsf.surface.builder import build_surface, grid_to_wide, prefer_pm_settled
from nvsf.surface.rates import RateCurve


def _synthetic_chain(spot=5000.0, r=0.04, atm=0.2):
    qd = pd.Timestamp("2025-06-02")
    rows = []
    for days in (30, 60, 120, 240):
        T = days / 365
        F = spot * np.exp(r * T)
        df = np.exp(-r * T)
        for K in np.arange(0.7 * spot, 1.3 * spot, 25.0):
            k = np.log(K / F)
            vol = atm - 0.25 * k + 0.4 * k * k  # skewed smile, flat ATM term structure
            for typ in ("C", "P"):
                px = float(black76_price(F, K, T, vol, df, typ == "C"))
                if px < 0.05:
                    continue
                rows.append(dict(quote_date=qd, underlying="SYN", spot=spot,
                                 expiry=qd + pd.Timedelta(days=days), strike=K, option_type=typ,
                                 bid=px * 0.995, ask=px * 1.005, last=px, volume=1, open_interest=1,
                                 vendor_iv=np.nan, last_trade=pd.NaT, root="SYN"))
    return pd.DataFrame(rows)


CFG = dict(min_days=7, max_days=730, max_rel_spread=0.5, grid_tenor_days=[30, 60, 91],
           grid_deltas=[-0.25, 0.5, 0.25])


def test_build_surface_recovers_atm_and_skew():
    curve = RateCurve(np.array([30, 365]), np.array([0.04, 0.04]))
    res = build_surface(_synthetic_chain(), curve, CFG)
    assert len(res.slices) == 4
    for s in res.slices:  # forward from put-call parity matches the true forward
        assert abs(s.forward / (5000 * np.exp(0.04 * s.T)) - 1) < 1e-4
        assert s.fit.rmse_vol < 0.002
    wide = grid_to_wide(res.grid)
    np.testing.assert_allclose(wide[["ATM_30d", "ATM_60d", "ATM_91d"]].to_numpy(), 0.2, atol=2e-3)
    assert (wide["25P_30d"] > wide["ATM_30d"]).all() and (wide["25C_30d"] < wide["ATM_30d"]).all()
    assert res.summary()["butterfly_violations"] == 0


def test_prefer_pm_settled_keeps_weekly_class():
    df = pd.DataFrame({"expiry": pd.to_datetime(["2025-06-20"] * 3 + ["2025-06-27"]),
                       "root": ["SPX", "SPXW", "SPXW", "SPXW"]})
    out = prefer_pm_settled(df)
    assert set(out.root) == {"SPXW"} and len(out) == 3


def test_rate_curve_uses_only_past_data():
    idx = pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-06"])
    y = pd.DataFrame({"DGS3MO": [4.0, 4.1, 9.9]}, index=idx)
    c = RateCurve.from_fred(y, {"DGS3MO": 91}, pd.Timestamp("2025-01-03"))
    assert abs(c.rate(0.25) - 2 * np.log1p(4.1 / 200)) < 1e-12


def test_k_for_delta_survives_wild_extrapolated_wing():
    """A steep call wing far outside the quotes makes d1 non-monotonic in k; the root nearest
    the money must still be found (a single [-2, 2] bracket used to fail here)."""
    from types import SimpleNamespace

    from scipy.stats import norm

    from nvsf.surface.builder import _k_for_delta, total_variance
    from nvsf.surface.svi import SVIParams

    def sl(T, p):
        return SimpleNamespace(T=T, fit=SimpleNamespace(params=p))

    calm = SVIParams(a=0.002, b=0.02, rho=-0.6, m=0.0, sigma=0.08)
    wild = SVIParams(a=0.0, b=12.0, rho=0.9, m=0.35, sigma=0.05)   # explodes for k > 0.3
    slices = [sl(20 / 365, calm), sl(40 / 365, calm), sl(45 / 365, wild)]
    T = 30 / 365
    for delta in (-0.25, -0.10, 0.25, 0.10):
        k = _k_for_delta(slices, T, delta)
        assert np.isfinite(k) and abs(k) < 0.3
        w = total_variance(slices, k, T)
        d1 = (-k + 0.5 * w) / np.sqrt(w)
        want = norm.ppf(delta) if delta > 0 else -norm.ppf(-delta)
        assert abs(d1 - want) < 1e-5


def test_closed_market_chain_falls_back_to_last_trades():
    """A chain with no bids (downloaded after hours) is rebuilt from that session's last trades;
    contracts that last traded on an earlier day are left out."""
    from nvsf.surface.builder import last_trade_quotes

    chain = _synthetic_chain()
    chain["last"] = 0.5 * (chain["bid"] + chain["ask"])
    qd = pd.Timestamp(chain["quote_date"].iloc[0])
    chain["last_trade"] = (qd + pd.Timedelta(hours=20)).tz_localize("UTC")      # 15:00 New York
    stale = chain.index[::7]
    chain.loc[stale, "last_trade"] = (qd - pd.Timedelta(days=3) + pd.Timedelta(hours=20)).tz_localize("UTC")
    closed = chain.assign(bid=0.0, ask=0.0)
    assert len(last_trade_quotes(closed)) == len(chain) - len(stale)
    curve = RateCurve(np.array([30, 365]), np.array([0.04, 0.04]))
    open_ = build_surface(chain, curve, CFG)
    shut = build_surface(closed, curve, CFG)
    assert open_.prices == "mid" and shut.prices == "last trade"
    assert len(shut.slices) >= len(open_.slices) - 1
    atm = lambda r: r.grid[(r.grid.tenor_days == 91) & (r.grid.delta == 0.5)].iv.iloc[0]  # noqa: E731
    assert abs(atm(open_) - atm(shut)) < 0.005

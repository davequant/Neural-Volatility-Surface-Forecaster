import numpy as np

from nvsf.data.cboe import parse_cboe_csv
from nvsf.data.fred import parse_fred_csv
from nvsf.evaluation.metrics import diebold_mariano, oos_r2, qlike


def test_oos_r2_and_qlike():
    assert oos_r2(np.array([1.0, 1.0]), np.array([2.0, 2.0])) == 0.75
    assert abs(qlike(np.array([1.0]), np.array([1.0]))) < 1e-12


def test_dm_sign_and_significance():
    rng = np.random.default_rng(0)
    e_good = 0.5 * rng.standard_normal(2000)
    e_bad = rng.standard_normal(2000)
    stat, p = diebold_mariano(e_good, e_bad, h=5)
    assert stat < 0 and p < 0.01
    stat2, p2 = diebold_mariano(e_bad, e_good, h=5)
    assert abs(stat + stat2) < 1e-9


def test_parse_cboe_and_fred():
    s = parse_cboe_csv("DATE,OPEN,HIGH,LOW,CLOSE\n01/02/2020,13,14,12,13.5\n01/03/2020,14,15,13,14.0\n", "VIX")
    assert list(s) == [13.5, 14.0] and s.index[0].year == 2020
    skew = parse_cboe_csv("DATE,SKEW\n01/02/2020,120.1\n", "SKEW")
    assert skew.iloc[0] == 120.1
    f = parse_fred_csv("observation_date,DGS3MO\n2020-01-02,1.5\n2020-01-03,.\n2020-01-06,1.52\n", "DGS3MO")
    assert len(f) == 2 and f.iloc[-1] == 1.52


def test_direction_hit_rate_and_regimes():
    import pandas as pd

    from nvsf.evaluation.metrics import direction_hit_rate, regime_labels

    assert direction_hit_rate(np.array([1.0, -1.0, 1.0]), np.array([2.0, -0.5, -1.0])) == 2 / 3
    assert np.isnan(direction_hit_rate(np.zeros(3), np.ones(3)))
    L = pd.DataFrame({"VIX": np.log([0.30, 0.15, 0.28]), "VIX3M": np.log([0.25, 0.18, 0.30])})
    assert list(regime_labels(L)) == ["backwardation", "contango, VIX<=25", "contango, VIX>25"]


def test_greeks_match_finite_differences():
    from nvsf.surface.black_scholes import black76_greeks, black76_price

    F, K, T, s, df = 100.0, 105.0, 0.5, 0.2, 0.98
    g = black76_greeks(F, K, T, s, df, True)
    eps = 1e-4
    d_num = (black76_price(F + eps, K, T, s, df, True) - black76_price(F - eps, K, T, s, df, True)) / (2 * eps)
    v_num = (black76_price(F, K, T, s + eps, df, True) - black76_price(F, K, T, s - eps, df, True)) / (2 * eps)
    assert abs(g["delta"] - d_num) < 1e-6 and abs(g["vega"] - v_num) < 1e-5

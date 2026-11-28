import numpy as np

from nvsf.features import build_dataset


def test_targets_are_future_log_changes(synthetic_panel):
    levels, exog, price = synthetic_panel
    ds = build_dataset(levels, [1, 5], exog=exog, price=price)
    t = ds.X.index[100]
    pos = levels.index.get_loc(t)
    expected = np.log(levels["VIX"].iloc[pos + 5] / levels["VIX"].iloc[pos])
    assert abs(ds.Y.loc[t, (5, "VIX")] - expected) < 1e-12


def test_features_do_not_look_ahead(synthetic_panel):
    """Changing data after date t must leave every feature at or before t unchanged."""
    levels, exog, price = synthetic_panel
    ds1 = build_dataset(levels, [1, 5, 22], exog=exog, price=price)
    cut = levels.index[500]
    lv2, ex2, pr2 = levels.copy(), exog.copy(), price.copy()
    lv2.loc[lv2.index > cut] *= 3.0
    ex2.loc[ex2.index > cut] += 50
    pr2.loc[pr2.index > cut] *= 0.5
    ds2 = build_dataset(lv2, [1, 5, 22], exog=ex2, price=pr2)
    a = ds1.X.loc[:cut]
    b = ds2.X.loc[:cut]
    np.testing.assert_allclose(a.to_numpy(), b.to_numpy())

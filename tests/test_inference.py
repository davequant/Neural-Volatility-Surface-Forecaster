import numpy as np
import pandas as pd

from nvsf.evaluation.inference import (
    clark_west,
    conformal_intervals,
    holm,
    interval_scores,
    mincer_zarnowitz,
    model_confidence_set,
)


def test_holm_matches_hand_calculation():
    p = holm([0.01, 0.04, 0.03, np.nan])
    # sorted 0.01, 0.03, 0.04 -> 3*0.01=0.03, max(0.03, 2*0.03)=0.06, max(0.06, 0.04)=0.06
    assert np.allclose(p[:3], [0.03, 0.06, 0.06]) and np.isnan(p[3])


def test_clark_west_detects_a_useful_larger_model():
    rng = np.random.default_rng(0)
    x = rng.normal(size=3000)
    y = 0.3 * x + rng.normal(size=3000)
    t, p = clark_west(y, np.zeros_like(y), 0.3 * x, h=1)
    assert t > 3 and p < 0.01
    t0, p0 = clark_west(y, np.zeros_like(y), np.zeros_like(y), h=1)   # identical models
    assert p0 > 0.05 or not np.isfinite(t0)


def test_mincer_zarnowitz_accepts_unbiased_rejects_biased():
    rng = np.random.default_rng(1)
    f = rng.normal(size=4000)
    y = f + rng.normal(size=4000)
    assert mincer_zarnowitz(f, y, 1)["p"] > 0.01
    assert mincer_zarnowitz(0.3 * f + 0.5, y, 1)["p"] < 1e-6


def test_mcs_drops_a_clearly_worse_model():
    rng = np.random.default_rng(2)
    base = rng.normal(size=(2000, 1)) ** 2
    losses = pd.DataFrame({"good": base[:, 0], "same": base[:, 0] + rng.normal(0, 0.01, 2000),
                           "bad": base[:, 0] + 0.5})
    out = model_confidence_set(losses, n_boot=300)
    assert out.loc["good", "in_mcs"] and not out.loc["bad", "in_mcs"]


def test_conformal_intervals_cover_and_never_peek():
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2015-01-01", periods=1500)
    actual = pd.Series(rng.normal(size=1500), index=idx)
    pred = pd.Series(np.zeros(1500), index=idx)
    iv = conformal_intervals(pred, actual, h=5, min_obs=200)
    sc = interval_scores(iv).set_index("level")
    assert abs(sc.loc[0.9, "coverage"] - 0.9) < 0.03
    # changing outcomes after a date leaves earlier intervals unchanged
    actual2 = actual.copy()
    actual2.iloc[1000:] *= 10
    iv2 = conformal_intervals(pred, actual2, h=5, min_obs=200)
    assert np.allclose(iv["hi90"].iloc[:1005].dropna(), iv2["hi90"].iloc[:1005].dropna())

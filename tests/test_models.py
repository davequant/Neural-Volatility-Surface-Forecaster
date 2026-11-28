import numpy as np

from nvsf.features import build_dataset
from nvsf.models import NeuralForecaster


def test_neural_learns_nonlinear_signal(synthetic_panel):
    levels, exog, price = synthetic_panel
    ds = build_dataset(levels, [1], exog=exog, price=price)
    X = ds.X.to_numpy()
    rng = np.random.default_rng(1)
    # target depends non-linearly on the first feature
    z = (X[:, 0] - X[:, 0].mean()) / X[:, 0].std()
    Y = np.column_stack([z**2 + 0.1 * rng.standard_normal(len(z))] * ds.Y.shape[1])
    n = int(0.7 * len(X))
    m = NeuralForecaster(ds.spec, hidden=[16], n_ensemble=1, max_epochs=150, patience=20, threads=1)
    m.fit(X[:n], Y[:n])
    err = np.mean((m.predict(X[n:]) - Y[n:]) ** 2)
    base = np.mean((Y[n:] - Y[:n].mean()) ** 2)
    assert err < 0.5 * base


def test_neural_ignores_masked_targets(synthetic_panel):
    levels, exog, price = synthetic_panel
    ds = build_dataset(levels, [1], exog=exog, price=price)
    X = ds.X.to_numpy()[:300]
    Y = np.zeros((300, ds.Y.shape[1]))
    Y[-20:] = np.nan  # unobservable targets: must not break or bias training
    m = NeuralForecaster(ds.spec, hidden=[8], n_ensemble=1, max_epochs=20, patience=5, threads=1)
    p = m.fit(X, Y).predict(X)
    assert np.isfinite(p).all() and np.abs(p).max() < 1e-2


def test_factor_model_recovers_mean_reversion_of_the_level():
    import numpy as np
    import pandas as pd

    from nvsf.features import build_dataset
    from nvsf.models import FactorAR

    rng = np.random.default_rng(1)
    n = 1500
    lvl = np.zeros(n)
    for t in range(1, n):  # AR(1) common level, strongly mean-reverting
        lvl[t] = 0.9 * lvl[t - 1] + rng.normal(0, 0.05)
    base = np.log(0.2) + lvl
    levels = pd.DataFrame({f"S{i}": 100 * np.exp(base + 0.02 * i + rng.normal(0, 0.002, n))
                           for i in range(4)}, index=pd.bdate_range("2015-01-01", periods=n))
    ds = build_dataset(levels, [1, 5])
    m = FactorAR(ds.spec, n_factors=2).fit(ds.X.to_numpy()[:1000], ds.Y.to_numpy()[:1000])
    pred = m.predict(ds.X.to_numpy()[1000:-5])
    actual = ds.Y.to_numpy()[1000:-5]
    j = list(ds.Y.columns).index((5, "S0"))
    r2 = 1 - np.mean((pred[:, j] - actual[:, j]) ** 2) / np.mean(actual[:, j] ** 2)
    assert r2 > 0.2  # beats the random walk on a mean-reverting level

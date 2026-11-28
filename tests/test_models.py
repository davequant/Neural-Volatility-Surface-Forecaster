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

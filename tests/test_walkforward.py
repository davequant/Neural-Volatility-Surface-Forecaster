import numpy as np

from nvsf.evaluation.walkforward import observable_targets, walk_forward
from nvsf.features import build_dataset
from nvsf.models import HAR, LinearRidge, RandomWalk
from nvsf.models.base import Forecaster


class Spy(Forecaster):
    """Records the training data it was given, to check nothing unobservable leaks in."""

    name = "Spy"
    seen: list = []

    def fit(self, X, Y):
        Spy.seen.append((X.shape[0], Y.copy()))
        self.k = Y.shape[1]
        return self

    def predict(self, X):
        return np.zeros((len(X), self.k))


def test_observable_targets_mask():
    Y = np.ones((10, 2))
    h = np.array([1, 3])
    m = observable_targets(Y, h, origin_pos=9, first_row=0)
    # row s is usable for horizon h only if s + h <= 9
    assert np.isnan(m[9, 0]) and not np.isnan(m[8, 0])
    assert np.isnan(m[7, 1]) and not np.isnan(m[6, 1])


def test_training_never_sees_unrealised_targets(synthetic_panel):
    levels, exog, price = synthetic_panel
    ds = build_dataset(levels, [1, 5, 22], exog=exog, price=price)
    Spy.seen = []
    walk_forward(ds, {"RandomWalk": lambda: RandomWalk(ds.spec), "Spy": lambda: Spy(ds.spec)},
                 initial_train_days=300, refit_every=50)
    h = ds.spec.target_h
    for n_rows, Y in Spy.seen:
        origin = n_rows - 1
        last_ok = np.array([np.max(np.where(~np.isnan(Y[:, j]))[0]) for j in range(Y.shape[1])])
        assert np.all(last_ok + h <= origin)


def test_predictions_invariant_to_future_data(synthetic_panel):
    """Forecasts made before a date must not change if data after that date changes."""
    levels, exog, price = synthetic_panel
    f = lambda ds: {"RandomWalk": lambda: RandomWalk(ds.spec), "HAR": lambda: HAR(ds.spec),  # noqa: E731
                    "Ridge": lambda: LinearRidge(ds.spec, alphas=[1.0, 10.0])}
    ds1 = build_dataset(levels, [1, 5], exog=exog, price=price)
    p1 = walk_forward(ds1, f(ds1), 300, 40)
    cut = ds1.X.index[600]
    lv2 = levels.copy()
    lv2.loc[lv2.index > cut] *= 2.0
    ds2 = build_dataset(lv2, [1, 5], exog=exog, price=price)
    p2 = walk_forward(ds2, f(ds2), 300, 40)
    for m in p1:
        np.testing.assert_allclose(p1[m].loc[:cut].to_numpy(), p2[m].loc[:cut].to_numpy())


def test_har_beats_random_walk_on_mean_reverting_data(synthetic_panel):
    from nvsf.evaluation.metrics import evaluate

    levels, exog, price = synthetic_panel
    ds = build_dataset(levels, [22], exog=exog, price=price)
    preds = walk_forward(ds, {"RandomWalk": lambda: RandomWalk(ds.spec), "HAR": lambda: HAR(ds.spec)}, 300, 50)
    t = evaluate(preds, ds.Y, ds.L)
    assert (t[t.model == "HAR"].r2_vs_rw > 0).all()

"""Benchmark models: random walk, HAR, and a regularised linear model.

The linear model sees exactly the same features as the neural network, so
it isolates what non-linearity adds beyond a richer information set.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge

from .base import Forecaster, mask_overlap, time_split


class RandomWalk(Forecaster):
    """Martingale benchmark: tomorrow's implied vol equals today's."""

    name = "RandomWalk"

    def fit(self, X, Y):
        self.k = Y.shape[1]
        return self

    def predict(self, X):
        return np.zeros((X.shape[0], self.k))


class HAR(Forecaster):
    """HAR on log implied vol (Corsi 2009 structure), one OLS per (horizon, tenor).

    y_{t,h} = a + b_d L_t + b_w mean(L_{t-4..t}) + b_m mean(L_{t-21..t}).
    """

    name = "HAR"

    def fit(self, X, Y):
        self.coefs = []
        for j, (_, s) in enumerate(self.spec.target_cols):
            idx = self.spec.har_idx[s]
            ok = ~np.isnan(Y[:, j])
            A = np.column_stack([np.ones(ok.sum()), X[ok][:, idx]])
            beta, *_ = np.linalg.lstsq(A, Y[ok, j], rcond=None)
            self.coefs.append((idx, beta))
        return self

    def predict(self, X):
        out = np.empty((X.shape[0], len(self.coefs)))
        for j, (idx, beta) in enumerate(self.coefs):
            out[:, j] = beta[0] + X[:, idx] @ beta[1:]
        return out


class LinearRidge(Forecaster):
    """Ridge regression on the full feature set; penalty chosen on a purged, time-ordered validation block."""

    name = "Ridge"

    def __init__(self, spec, alphas=(0.1, 1.0, 10.0, 100.0), val_frac=0.15):
        super().__init__(spec)
        self.alphas = list(alphas)
        self.val_frac = val_frac

    def fit(self, X, Y):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-12
        Z = (X - self.mu) / self.sd
        n = len(Z)
        b = time_split(n, self.val_frac)
        h = self.spec.target_h
        Ytr = mask_overlap(Y[:b], h, b)
        self.models = []
        for j in range(Y.shape[1]):
            tr = ~np.isnan(Ytr[:, j])
            va = ~np.isnan(Y[b:, j])
            best_a, best_err = self.alphas[0], np.inf
            if tr.sum() > 50 and va.sum() > 20:
                for a in self.alphas:
                    m = Ridge(alpha=a).fit(Z[:b][tr], Ytr[tr, j])
                    err = np.mean((m.predict(Z[b:][va]) - Y[b:][va, j]) ** 2)
                    if err < best_err:
                        best_a, best_err = a, err
            ok = ~np.isnan(Y[:, j])
            self.models.append(Ridge(alpha=best_a).fit(Z[ok], Y[ok, j]))
        return self

    def predict(self, X):
        Z = (X - self.mu) / self.sd
        return np.column_stack([m.predict(Z) for m in self.models])

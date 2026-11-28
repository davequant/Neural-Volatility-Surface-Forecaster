"""Neural forecaster: a wide-and-deep MLP trained jointly on all tenors and horizons.

Design choices, and why:
  * One network predicts every (horizon, tenor) target at once, so the shared
    hidden layers learn the common dynamics of the term structure.
  * A linear "wide" path runs alongside the MLP, so the network can fall back
    to linear behaviour and only uses non-linearity where the data supports it.
  * Missing targets (not yet observable at fit time) are masked out of the loss.
  * Early stopping on a purged, time-ordered validation block; no shuffling
    across the train/validation boundary.
  * An ensemble of independently seeded networks is averaged to cut variance.
  * Optionally (``residual_on_har``) the network is trained on the residuals of
    an in-sample HAR fit, so it starts from the strongest simple benchmark and
    only has to learn corrections to it.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .base import Forecaster, mask_overlap, time_split
from .baselines import HAR


class WideDeep(nn.Module):
    def __init__(self, n_in: int, n_out: int, hidden=(64, 32), dropout=0.1, wide=True):
        super().__init__()
        layers, d = [], n_in
        for hdim in hidden:
            layers += [nn.Linear(d, hdim), nn.GELU(), nn.Dropout(dropout)]
            d = hdim
        layers.append(nn.Linear(d, n_out))
        self.deep = nn.Sequential(*layers)
        self.wide = nn.Linear(n_in, n_out) if wide else None

    def forward(self, x):
        out = self.deep(x)
        return out + self.wide(x) if self.wide is not None else out


def masked_mse(pred, target, mask):
    diff = (pred - target) * mask
    return (diff**2).sum() / mask.sum().clamp(min=1.0)


class NeuralForecaster(Forecaster):
    name = "Neural"

    def __init__(self, spec, hidden=(64, 32), dropout=0.1, weight_decay=1e-4, lr=1e-3,
                 batch_size=128, max_epochs=400, patience=25, val_frac=0.15, n_ensemble=5,
                 seed=7, threads=4, residual_on_har=False, wide=True, **_):
        super().__init__(spec)
        self.hp = dict(hidden=tuple(hidden), dropout=dropout, wide=wide)
        self.residual_on_har = residual_on_har
        self.weight_decay, self.lr = weight_decay, lr
        self.batch_size, self.max_epochs, self.patience = batch_size, max_epochs, patience
        self.val_frac, self.n_ensemble, self.seed = val_frac, n_ensemble, seed
        torch.set_num_threads(threads)
        self._fit_count = 0

    def fit(self, X, Y):
        self.har = None
        if self.residual_on_har:
            # HAR supplies the baseline; the network only learns what HAR misses.
            self.har = HAR(self.spec).fit(X, Y)
            Y = Y - self.har.predict(X)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-12
        self.ymu = np.nanmean(Y, 0)
        self.ysd = np.nanstd(Y, 0) + 1e-12
        Z = ((X - self.mu) / self.sd).astype(np.float32)
        T = ((Y - self.ymu) / self.ysd).astype(np.float32)
        b = time_split(len(Z), self.val_frac)
        Ttr = mask_overlap(T[:b], self.spec.target_h, b)
        Tva = T[b:]
        self.nets = []
        for e in range(self.n_ensemble):
            seed = self.seed + 1000 * self._fit_count + e
            self.nets.append(self._train_one(Z[:b], Ttr, Z[b:], Tva, seed))
        self._fit_count += 1
        return self

    def _train_one(self, Xtr, Ytr, Xva, Yva, seed):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = WideDeep(Xtr.shape[1], Ytr.shape[1], **self.hp)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        xtr, xva = torch.from_numpy(Xtr), torch.from_numpy(Xva)
        mtr = torch.from_numpy((~np.isnan(Ytr)).astype(np.float32))
        mva = torch.from_numpy((~np.isnan(Yva)).astype(np.float32))
        ytr = torch.from_numpy(np.nan_to_num(Ytr))
        yva = torch.from_numpy(np.nan_to_num(Yva))
        best, best_state, bad = np.inf, None, 0
        n = len(xtr)
        for _ in range(self.max_epochs):
            net.train()
            perm = rng.permutation(n)  # shuffling *within* the training block only
            for i in range(0, n, self.batch_size):
                idx = torch.from_numpy(perm[i:i + self.batch_size])
                opt.zero_grad()
                loss = masked_mse(net(xtr[idx]), ytr[idx], mtr[idx])
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                v = masked_mse(net(xva), yva, mva).item()
            if v < best - 1e-5:
                best, bad = v, 0
                best_state = {k: t.clone() for k, t in net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        return net

    def predict(self, X):
        Z = torch.from_numpy(((X - self.mu) / self.sd).astype(np.float32))
        with torch.no_grad():
            P = np.mean([net(Z).numpy() for net in self.nets], axis=0)
        P = P * self.ysd + self.ymu
        return P + self.har.predict(X) if self.har is not None else P

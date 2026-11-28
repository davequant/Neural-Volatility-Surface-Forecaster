"""Model-development runs on the pre-holdout period only.

Kept in the repo as a record of what was tried. It truncates the data at
``walkforward.holdout_start`` so no design decision can use holdout data.
Usage: python scripts/dev_tune.py <variant> [<variant> ...]
"""

from __future__ import annotations

import logging
import sys
from functools import partial

from nvsf.config import load_config
from nvsf.models import HAR, LinearRidge, NeuralForecaster, RandomWalk
from nvsf.pipeline import run_term_structure_backtest

VARIANTS = {
    "base": dict(hidden=[64, 32], dropout=0.10, weight_decay=1e-4),
    "small_reg": dict(hidden=[32, 16], dropout=0.20, weight_decay=1e-3),
    "tiny_strong": dict(hidden=[16], dropout=0.20, weight_decay=1e-2),
    "wide_drop": dict(hidden=[128, 64], dropout=0.30, weight_decay=1e-3),
    # Round 2 (after round 1 showed every plain network losing to HAR on the dev period):
    "har_resid_small": dict(hidden=[32, 16], dropout=0.20, weight_decay=1e-3, residual_on_har=True, wide=False),
    "har_resid_tiny": dict(hidden=[16], dropout=0.20, weight_decay=1e-2, residual_on_har=True, wide=False),
    "har_resid_wide": dict(hidden=[128, 64], dropout=0.30, weight_decay=1e-3, residual_on_har=True, wide=False),
    "har_resid_wd": dict(hidden=[32, 16], dropout=0.20, weight_decay=1e-3, residual_on_har=True, wide=True),
}


def main(names):
    logging.basicConfig(level=logging.WARNING)
    cfg = load_config()
    until = cfg["walkforward"]["holdout_start"]
    for name in names:
        nn_cfg = dict(cfg["neural"]) | VARIANTS[name] | dict(n_ensemble=3, threads=1)
        res = _run(cfg, until, nn_cfg)
        t = res["table"]
        piv = t.pivot_table(index=["h", "series"], columns="model", values="r2_vs_rw") * 100
        print(f"\n=== {name}: {VARIANTS[name]}  (dev-period OOS R^2 vs RW, %)")
        print(piv.round(2).to_string())
        print("mean:", piv.mean().round(2).to_dict())


def _run(cfg, until, nn_cfg):
    from nvsf import pipeline

    levels, exog, price = pipeline.load_term_structure(cfg)
    from nvsf.features import build_dataset

    spec = build_dataset(levels.iloc[:300], cfg["term_structure"]["horizons"], exog=exog, price=price).spec
    f = {
        "RandomWalk": partial(RandomWalk, spec),
        "HAR": partial(HAR, spec),
        "Ridge": partial(LinearRidge, spec, alphas=cfg["ridge"]["alphas"]),
        "Neural": partial(NeuralForecaster, spec, **nn_cfg),
    }
    cfg.raw["walkforward"]["refit_every"] = 63
    return run_term_structure_backtest(cfg, until=until, factories=f)


if __name__ == "__main__":
    main(sys.argv[1:] or list(VARIANTS))

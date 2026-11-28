"""Export backtest results and the latest fitted surface to one JSON file for a static results page.

Usage: python scripts/export_web_data.py <output.json>
"""

from __future__ import annotations

import datetime as dt
import json
import sys

import numpy as np

from nvsf.config import load_config
from nvsf.evaluation.metrics import evaluate, evaluate_by_regime
from nvsf.results import load_results, load_surface
from nvsf.surface.svi import svi_w
from nvsf.viz import forecast_levels, surface_mesh


def r(x, d=2):
    a = np.round(np.asarray(x, dtype=float), d)
    return [None if not np.isfinite(v) else float(v) for v in a.ravel()] if a.ndim <= 1 else \
        [[None if not np.isfinite(v) else float(v) for v in row] for row in a]


def main(out):
    cfg = load_config()
    res = load_results(cfg)
    ds, preds, table = res.dataset, res.preds, res.table
    hs = cfg["walkforward"]["holdout_start"]
    oos = next(iter(preds.values())).index
    data = {"meta": {
        "generated": str(dt.date.today()), "sample_start": str(ds.X.index[0].date()),
        "sample_end": str(ds.X.index[-1].date()), "oos_start": str(oos[0].date()),
        "oos_days": len(oos), "holdout_start": hs, "refit_every": cfg["walkforward"]["refit_every"]}}

    surf = load_surface(cfg)
    if surf is not None:
        days, k, Z = surface_mesh(surf, n_k=46, n_t=45)
        sl = surf.slices
        pick = [sl[i] for i in np.linspace(0, len(sl) - 1, min(7, len(sl))).astype(int)]
        data["surface"] = {
            "summary": surf.summary(), "days": r(days, 1), "k": r(k, 3), "z": r(Z, 2),
            "smiles": [{"label": f"{x.expiry.date()} ({x.T * 365:.0f}d)", "k": r(x.k, 3), "iv": r(x.iv * 100, 2),
                        "fit_k": r(np.linspace(x.k.min(), x.k.max(), 80), 3),
                        "fit_iv": r(np.sqrt(svi_w(np.linspace(x.k.min(), x.k.max(), 80), x.fit.params) / x.T) * 100, 2)}
                       for x in pick],
            "grid": [{"tenor": int(g.tenor_days), "delta": float(g.delta), "iv": r([g.iv * 100])[0]}
                     for g in surf.grid.itertuples()],
        }

    lv = res.levels.dropna()
    data["term"] = {"dates": [str(d.date()) for d in lv.index],
                    "series": {c: r(lv[c], 2) for c in lv.columns}}

    fc = {}
    for h in cfg["term_structure"]["horizons"]:
        block = {}
        for s in ds.spec.series:
            fl = forecast_levels(preds, ds, h, s)
            block[s] = {c: r(fl[c], 2) for c in fl.columns}
            block["dates"] = [str(d.date()) for d in fl.index]
        fc[str(h)] = block
    data["forecasts"] = fc

    cols = ["model", "h", "series", "rmse", "mae", "qlike", "r2_vs_rw", "hit_rate", "dm_vs_rw", "p_vs_rw", "dm_vs_har", "p_vs_har"]
    data["metrics"] = json.loads(table[cols].round(5).to_json(orient="records"))
    hsd = np.datetime64(hs)
    split = {
        "development": evaluate({m: p[p.index < hsd] for m, p in preds.items()}, ds.Y, ds.L),
        "holdout": evaluate({m: p[p.index >= hsd] for m, p in preds.items()}, ds.Y, ds.L),
    }
    data["split"] = {k: json.loads(v[["model", "h", "series", "r2_vs_rw", "p_vs_rw", "p_vs_har", "dm_vs_har"]]
                                   .round(5).to_json(orient="records")) for k, v in split.items()}
    data["regimes"] = {str(h): json.loads(evaluate_by_regime(preds, ds.Y, ds.L, h).round(5).reset_index()
                                          .rename(columns={"index": "regime"}).to_json(orient="records"))
                       for h in cfg["term_structure"]["horizons"]}
    with open(out, "w") as f:
        json.dump(data, f, separators=(",", ":"))
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results_page_data.json")

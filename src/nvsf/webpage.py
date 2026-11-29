"""Build the results page: one self-contained HTML file with every number inlined.

The same page is published as a static file (`make web`) and embedded in the
Streamlit app (`streamlit_app.py`), so both always show identical results.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .evaluation.metrics import evaluate, evaluate_by_regime
from .results import load_results, load_surface
from .surface.svi import svi_w
from .viz import forecast_levels, surface_mesh

PLACEHOLDER = "__NVSF_DATA__"


def _r(x, d=2):
    a = np.round(np.asarray(x, dtype=float), d)
    if a.ndim <= 1:
        return [None if not np.isfinite(v) else float(v) for v in a.ravel()]
    return [[None if not np.isfinite(v) else float(v) for v in row] for row in a]


def build_page_data(cfg: Config) -> dict:
    res = load_results(cfg)
    if not res.preds:
        raise FileNotFoundError("no saved forecasts in reports/forecasts; run `nvsf backtest` first")
    ds, preds, table = res.dataset, res.preds, res.table
    hs = cfg["walkforward"]["holdout_start"]
    oos = next(iter(preds.values())).index
    data = {"meta": {
        "generated": str(dt.date.today()), "sample_start": str(ds.X.index[0].date()),
        "sample_end": str(ds.X.index[-1].date()), "oos_start": str(oos[0].date()),
        "oos_days": len(oos), "holdout_start": hs, "refit_every": cfg["walkforward"]["refit_every"]}}

    surf = load_surface(cfg)
    if surf is not None and surf.slices:
        days, k, Z = surface_mesh(surf, n_k=46, n_t=45)
        sl = surf.slices
        pick = [sl[i] for i in np.linspace(0, len(sl) - 1, min(7, len(sl))).astype(int)]
        smiles = []
        for x in pick:
            kk = np.linspace(x.k.min(), x.k.max(), 80)
            smiles.append({"label": f"{x.expiry.date()} ({x.T * 365:.0f}d)", "k": _r(x.k, 3),
                           "iv": _r(x.iv * 100, 2), "fit_k": _r(kk, 3),
                           "fit_iv": _r(np.sqrt(svi_w(kk, x.fit.params) / x.T) * 100, 2)})
        data["surface"] = {
            "summary": surf.summary(), "days": _r(days, 1), "k": _r(k, 3), "z": _r(Z, 2), "smiles": smiles,
            "grid": [{"tenor": int(g.tenor_days), "delta": float(g.delta), "iv": _r([g.iv * 100])[0]}
                     for g in surf.grid.itertuples()],
        }

    lv = res.levels.dropna()
    data["term"] = {"dates": [str(d.date()) for d in lv.index], "series": {c: _r(lv[c]) for c in lv.columns}}
    fc = {}
    for h in cfg["term_structure"]["horizons"]:
        block = {}
        for s in ds.spec.series:
            fl = forecast_levels(preds, ds, h, s)
            block[s] = {c: _r(fl[c]) for c in fl.columns}
            block["dates"] = [str(d.date()) for d in fl.index]
        fc[str(h)] = block
    data["forecasts"] = fc

    if table is None:
        table = evaluate(preds, ds.Y, ds.L)
    cols = ["model", "h", "series", "rmse", "mae", "qlike", "r2_vs_rw", "hit_rate",
            "dm_vs_rw", "p_vs_rw", "dm_vs_har", "p_vs_har"]
    data["metrics"] = json.loads(table[cols].round(5).to_json(orient="records"))
    hsd = np.datetime64(hs)
    split = {"development": evaluate({m: p[p.index < hsd] for m, p in preds.items()}, ds.Y, ds.L),
             "holdout": evaluate({m: p[p.index >= hsd] for m, p in preds.items()}, ds.Y, ds.L)}
    keep = ["model", "h", "series", "r2_vs_rw", "p_vs_rw", "p_vs_har", "dm_vs_har"]
    data["split"] = {k: json.loads(v[keep].round(5).to_json(orient="records")) for k, v in split.items()}
    data["regimes"] = {str(h): json.loads(evaluate_by_regime(preds, ds.Y, ds.L, h).round(5).reset_index()
                                          .rename(columns={"index": "regime"}).to_json(orient="records"))
                       for h in cfg["term_structure"]["horizons"]}
    rd = cfg.reports_dir
    data["inference"] = _inference(rd, "term_structure")
    data["surface_study"] = _surface_study(rd)
    data["futures"] = _futures(rd)
    return data


def _csv(path: Path, **kw) -> pd.DataFrame | None:
    return pd.read_csv(path, **kw) if path.exists() else None


def _records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.round(5).to_json(orient="records"))


def _inference(rd: Path, prefix: str) -> dict | None:
    """Model confidence set p-values and interval coverage, as written by ``nvsf backtest``."""
    mcs, cov = _csv(rd / f"{prefix}_mcs.csv"), _csv(rd / f"{prefix}_interval_coverage.csv")
    if mcs is None:
        return None
    return {"mcs": _records(mcs), "coverage": _records(cov) if cov is not None else []}


def _surface_study(rd: Path) -> dict | None:
    """Mean OOS R² vs random walk across surface points, per model and horizon and period."""
    full = _csv(rd / "surface_metrics.csv")
    if full is None:
        return None
    out = {"points": sorted(full.series.unique().tolist()), "periods": {}}
    for part, name in (("full", "surface_metrics.csv"), ("development", "surface_metrics_development.csv"),
                       ("holdout", "surface_metrics_holdout.csv")):
        t = _csv(rd / name)
        if t is not None:
            out["periods"][part] = _records(t[["model", "h", "series", "r2_vs_rw", "p_vs_rw", "dm_vs_har", "p_vs_har"]])
    out["inference"] = _inference(rd, "surface")
    return out


def _futures(rd: Path) -> dict | None:
    """Summary tables and weekly equity curves of the VIX-futures rule."""
    full = _csv(rd / "futures_full.csv", index_col=0)
    if full is None:
        return None
    out = {"tables": {}}
    for part in ("full", "development", "holdout"):
        t = _csv(rd / f"futures_{part}.csv", index_col=0)
        if t is not None:
            out["tables"][part] = _records(t.rename_axis("rule").reset_index())
    eq = _csv(rd / "forecasts" / "futures_equity.csv.gz", index_col=0, parse_dates=True)
    if eq is not None:
        eq = eq.ffill().resample("W-FRI").last().dropna(how="all")
        out["equity"] = {"dates": [str(d.date()) for d in eq.index], **{c: _r(eq[c]) for c in eq.columns}}
    return out


def render_page(cfg: Config, template: Path, data: dict | None = None) -> str:
    html = Path(template).read_text(encoding="utf-8")
    payload = json.dumps(data or build_page_data(cfg), separators=(",", ":")).replace("</", "<\\/")
    return html.replace(PLACEHOLDER, payload)

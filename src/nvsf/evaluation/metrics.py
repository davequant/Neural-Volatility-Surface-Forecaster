"""Forecast accuracy metrics and the Diebold-Mariano test."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def oos_r2(err_model: np.ndarray, err_bench: np.ndarray) -> float:
    """Out-of-sample R^2 relative to a benchmark (Campbell-Thompson style)."""
    return float(1.0 - np.sum(err_model**2) / np.sum(err_bench**2))


def qlike(var_true: np.ndarray, var_fc: np.ndarray) -> float:
    """QLIKE loss (Patton 2011): robust to noise in the volatility proxy."""
    r = var_true / var_fc
    return float(np.mean(r - np.log(r) - 1.0))


def newey_west_var(d: np.ndarray, lags: int) -> float:
    d = d - d.mean()
    n = len(d)
    v = d @ d / n
    for k in range(1, lags + 1):
        w = 1.0 - k / (lags + 1)
        v += 2 * w * (d[k:] @ d[:-k]) / n
    return v


def diebold_mariano(e1: np.ndarray, e2: np.ndarray, h: int) -> tuple[float, float]:
    """DM test of equal squared-error loss, with the Harvey-Leybourne-Newbold correction.

    Negative statistic: model 1 has lower loss. HAC lag h-1 handles the serial
    correlation that overlapping h-step forecasts induce. Returns (stat, two-sided p).
    """
    d = e1**2 - e2**2
    n = len(d)
    lags = max(h - 1, 0)
    v = newey_west_var(d, lags)
    if v <= 0:
        v = newey_west_var(d, 0)
    stat = d.mean() / np.sqrt(v / n)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat *= hln
    p = 2 * stats.t.sf(abs(stat), df=n - 1)
    return float(stat), float(p)


def direction_hit_rate(pred: np.ndarray, actual: np.ndarray) -> float:
    """Fraction of days the forecast change has the same sign as the realised change.

    The random walk forecasts no change, so it has no direction and returns NaN.
    """
    nz = actual != 0
    if np.allclose(pred, 0):
        return float("nan")
    return float(np.mean(np.sign(pred[nz]) == np.sign(actual[nz])))


def regime_labels(L: pd.DataFrame, short: str = "VIX", long: str = "VIX3M",
                  high_level: float = 25.0) -> pd.Series:
    """Ex-ante market regime on each forecast date, using only that day's closes.

    backwardation: 30-day vol above 3-month vol (stress); otherwise contango.
    Contango days are split by whether the VIX is above ``high_level`` (fixed in
    advance, not estimated from the sample).
    """
    back = L[short] > L[long]
    high = np.exp(L[short]) * 100 > high_level
    lab = np.where(back, "backwardation", np.where(high, "contango, VIX>25", "contango, VIX<=25"))
    return pd.Series(lab, index=L.index, name="regime")


def evaluate_by_regime(preds: dict[str, pd.DataFrame], Y: pd.DataFrame, L: pd.DataFrame,
                       h: int, series: str = "VIX") -> pd.DataFrame:
    """OOS R^2 vs the random walk and day counts within each ex-ante regime."""
    reg = regime_labels(L).reindex(next(iter(preds.values())).index)
    col = (h, series)
    actual = Y.loc[reg.index, col]
    eb = preds["RandomWalk"][col] - actual
    out = {}
    for r in sorted(reg.dropna().unique()):
        m_ = (reg == r) & actual.notna()
        row = {"days": int(m_.sum())}
        for m, p in preds.items():
            if m != "RandomWalk":
                e = (p[col] - actual)[m_]
                row[m] = oos_r2(e.to_numpy(), eb[m_].to_numpy())
        out[r] = row
    return pd.DataFrame(out).T


def evaluate(preds: dict[str, pd.DataFrame], Y: pd.DataFrame, L: pd.DataFrame,
             benchmark: str = "RandomWalk", reference: str = "HAR") -> pd.DataFrame:
    """One row per (model, horizon, series) with RMSE, MAE, QLIKE, OOS R^2 and DM tests."""
    rows = []
    any_pred = next(iter(preds.values()))
    for col in any_pred.columns:
        h, s = col
        actual = Y.loc[any_pred.index, col]
        ok = actual.notna()
        for p in preds.values():
            ok &= p[col].notna()
        a = actual[ok].to_numpy()
        lvl = L.loc[ok[ok].index, s].to_numpy()
        errs = {m: (p.loc[ok, col].to_numpy() - a) for m, p in preds.items()}
        for m, p in preds.items():
            e = errs[m]
            var_true = np.exp(2 * (lvl + a))
            var_fc = np.exp(2 * (lvl + p.loc[ok, col].to_numpy()))
            row = {
                "model": m, "h": h, "series": s, "n": int(ok.sum()),
                "rmse": float(np.sqrt(np.mean(e**2))),
                "mae": float(np.mean(np.abs(e))),
                "qlike": qlike(var_true, var_fc),
                "r2_vs_rw": oos_r2(e, errs[benchmark]) if benchmark in errs else np.nan,
                # share of non-zero realised moves whose direction the model called correctly
                "hit_rate": direction_hit_rate(p.loc[ok, col].to_numpy(), a),
            }
            for ref, tag in ((benchmark, "rw"), (reference, "har")):
                if ref in errs and ref != m:
                    stat, pv = diebold_mariano(e, errs[ref], h)
                else:
                    stat, pv = np.nan, np.nan
                row[f"dm_vs_{tag}"], row[f"p_vs_{tag}"] = stat, pv
            rows.append(row)
    return pd.DataFrame(rows)


def yearly_r2(preds: dict[str, pd.DataFrame], Y: pd.DataFrame, col, benchmark="RandomWalk") -> pd.DataFrame:
    """Calendar-year OOS R^2 vs the benchmark for one target column, to show stability over time."""
    out = {}
    actual = Y.loc[preds[benchmark].index, col]
    for m, p in preds.items():
        if m == benchmark:
            continue
        e = (p[col] - actual).dropna()
        eb = (preds[benchmark][col] - actual).dropna()
        df = pd.DataFrame({"e": e, "eb": eb}).dropna()
        out[m] = df.groupby(df.index.year).apply(lambda g: 1 - (g.e**2).sum() / (g.eb**2).sum())
    return pd.DataFrame(out)

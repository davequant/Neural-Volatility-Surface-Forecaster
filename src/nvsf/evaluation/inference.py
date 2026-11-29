"""Forecast-comparison inference beyond pairwise Diebold-Mariano, and prediction intervals.

* Clark-West (2007): the right test when a small model is nested in a larger one (the
  random walk sits inside every model here, and HAR's inputs sit inside Ridge's and the
  network's). DM is undersized in that case and favours the small model.
* Holm (1979): step-down correction when many tests are run at once.
* Mincer-Zarnowitz: is a forecast unbiased and efficient (actual = a + b * forecast with
  a = 0, b = 1)? HAC standard errors handle overlapping horizons.
* Model confidence set (Hansen, Lunde and Nason 2011): the set of models that cannot be
  told apart from the best at a given confidence level, from a block bootstrap.
* Walk-forward conformal intervals: each day's interval uses only forecast errors that were
  already realised on that day, so coverage is measured out of sample.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .metrics import newey_west_var


def clark_west(actual: np.ndarray, f_small: np.ndarray, f_big: np.ndarray, h: int) -> tuple[float, float]:
    """Clark-West adjusted-MSPE test, H1: the larger model forecasts better.

    Returns (t statistic, one-sided p). Positive t favours the larger model.
    """
    e1, e2 = actual - f_small, actual - f_big
    f = e1**2 - (e2**2 - (f_small - f_big) ** 2)
    n = len(f)
    v = newey_west_var(f, max(h - 1, 0))
    if v <= 0:
        v = newey_west_var(f, 0)
    if v <= 0:  # identical forecasts: nothing to test
        return float("nan"), float("nan")
    t = f.mean() / np.sqrt(v / n)
    return float(t), float(stats.norm.sf(t))


def holm(pvalues) -> np.ndarray:
    """Holm step-down adjusted p-values (family-wise error control), NaNs left as NaN."""
    p = np.asarray(pvalues, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    q = p[ok]
    m = len(q)
    if m == 0:
        return out
    order = np.argsort(q)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * q[i])
        adj[i] = min(running, 1.0)
    out[ok] = adj
    return out


def mincer_zarnowitz(pred: np.ndarray, actual: np.ndarray, h: int) -> dict:
    """Regress actual on forecast; joint Wald test of (a, b) = (0, 1) with Newey-West HAC."""
    X = np.column_stack([np.ones(len(pred)), pred])
    beta, *_ = np.linalg.lstsq(X, actual, rcond=None)
    u = actual - X @ beta
    n, lags = len(u), max(h - 1, 0)
    XtX_inv = np.linalg.inv(X.T @ X)
    Xu = X * u[:, None]
    S = Xu.T @ Xu / n
    for k in range(1, lags + 1):
        w = 1 - k / (lags + 1)
        G = Xu[k:].T @ Xu[:-k] / n
        S += w * (G + G.T)
    V = n * XtX_inv @ S @ XtX_inv
    d = beta - np.array([0.0, 1.0])
    try:
        wald = float(d @ np.linalg.solve(V, d))
    except np.linalg.LinAlgError:
        wald = np.nan
    return {"a": float(beta[0]), "b": float(beta[1]), "wald": wald,
            "p": float(stats.chi2.sf(wald, 2)) if np.isfinite(wald) else np.nan}


def model_confidence_set(losses: pd.DataFrame, alpha: float = 0.10, block: int = 22,
                         n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Hansen-Lunde-Nason model confidence set with the T_max statistic.

    ``losses``: one column per model, one row per forecast date (e.g. squared errors).
    Returns, per model, its MCS p-value and whether it is in the set at level ``alpha``.
    Moving-block bootstrap with blocks of ``block`` days keeps the serial dependence of
    overlapping multi-day forecasts.
    """
    L = losses.dropna().to_numpy()
    names = list(losses.columns)
    n = len(L)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n]
    alive = list(range(len(names)))
    pvals = {}
    running_p = 0.0
    while len(alive) > 1:
        sub = L[:, alive]
        dbar_i = sub.mean(1, keepdims=True)
        d = sub - dbar_i                          # loss of each model minus the average
        dbar = d.mean(0)
        boot = d[idx].mean(1) - dbar              # centred bootstrap means, (n_boot, k)
        se = boot.std(0) + 1e-12
        t = dbar / se
        tmax = t.max()
        p = float(np.mean((boot / se).max(1) >= tmax))
        running_p = max(running_p, p)
        worst = alive[int(np.argmax(t))]
        pvals[names[worst]] = running_p
        if p >= alpha:
            break
        alive.remove(worst)
    for i in alive:
        pvals.setdefault(names[i], 1.0)
    out = pd.DataFrame({"mcs_p": pd.Series(pvals)}).reindex(names)
    out["in_mcs"] = out["mcs_p"] >= alpha
    return out


def conformal_intervals(pred: pd.Series, actual: pd.Series, h: int, levels=(0.5, 0.8, 0.9),
                        window: int = 750, min_obs: int = 250) -> pd.DataFrame:
    """Walk-forward split-conformal intervals for one forecast series.

    On date t the interval is ``pred_t +/- q``, where ``q`` is the empirical quantile of the
    absolute errors of earlier forecasts that were already realised on t (forecast dates
    s with s + h <= t, by row), over the last ``window`` such errors. No future error is
    ever used. Returns lower/upper bounds per level and, where the outcome is known,
    whether it fell inside.
    """
    df = pd.DataFrame({"pred": pred, "actual": actual}).dropna(subset=["pred"])
    err = (df["actual"] - df["pred"]).abs().to_numpy()
    n = len(df)
    out = {f"lo{int(lv * 100)}": np.full(n, np.nan) for lv in levels}
    out |= {f"hi{int(lv * 100)}": np.full(n, np.nan) for lv in levels}
    for t in range(n):
        last = t - h                    # newest forecast whose outcome is known at t
        if last + 1 < min_obs:
            continue
        past = err[max(0, last + 1 - window):last + 1]
        past = past[np.isfinite(past)]
        if len(past) < min_obs:
            continue
        for lv in levels:
            k = int(np.ceil((len(past) + 1) * lv)) - 1
            q = np.sort(past)[min(k, len(past) - 1)]
            out[f"lo{int(lv * 100)}"][t] = df["pred"].iloc[t] - q
            out[f"hi{int(lv * 100)}"][t] = df["pred"].iloc[t] + q
    res = pd.DataFrame(out, index=df.index)
    res.insert(0, "pred", df["pred"])
    res.insert(1, "actual", df["actual"])
    return res


def interval_scores(iv: pd.DataFrame, levels=(0.5, 0.8, 0.9)) -> pd.DataFrame:
    """Empirical coverage, mean width and Winkler interval score per nominal level."""
    rows = []
    for lv in levels:
        lo, hi = iv[f"lo{int(lv * 100)}"], iv[f"hi{int(lv * 100)}"]
        ok = lo.notna() & iv["actual"].notna()
        a, lo, hi = iv["actual"][ok], lo[ok], hi[ok]
        a_ = 1 - lv
        score = (hi - lo) + (2 / a_) * ((lo - a).clip(lower=0) + (a - hi).clip(lower=0))
        rows.append({"level": lv, "n": int(ok.sum()), "coverage": float(((a >= lo) & (a <= hi)).mean()),
                     "width": float((hi - lo).mean()), "interval_score": float(score.mean())})
    return pd.DataFrame(rows)


def inference_tables(preds: dict[str, pd.DataFrame], Y: pd.DataFrame, n_boot: int = 500) -> dict:
    """Clark-West (vs random walk and vs HAR, Holm-adjusted), MCS and Mincer-Zarnowitz tables."""
    first = next(iter(preds.values()))
    cw_rows, mcs_rows, mz_rows = [], [], []
    for col in first.columns:
        h, s = col
        actual = Y.loc[first.index, col]
        ok = actual.notna()
        for p in preds.values():
            ok &= p[col].notna()
        a = actual[ok].to_numpy()
        f = {m: p.loc[ok, col].to_numpy() for m, p in preds.items()}
        for m in f:
            if m == "RandomWalk":
                continue
            row = {"model": m, "h": h, "series": s}
            row["cw_vs_rw"], row["p_cw_vs_rw"] = clark_west(a, f["RandomWalk"], f[m], h) \
                if "RandomWalk" in f else (np.nan, np.nan)
            row["cw_vs_har"], row["p_cw_vs_har"] = clark_west(a, f["HAR"], f[m], h) \
                if "HAR" in f and m in ("Ridge", "Neural") else (np.nan, np.nan)
            cw_rows.append(row)
            mz_rows.append({"model": m, "h": h, "series": s, **mincer_zarnowitz(f[m], a, h)})
        losses = pd.DataFrame({m: (v - a) ** 2 for m, v in f.items()})
        mcs = model_confidence_set(losses, block=max(h, 5), n_boot=n_boot)
        mcs_rows.append({"h": h, "series": s, **{m: r.mcs_p for m, r in mcs.iterrows()}})
    cw = pd.DataFrame(cw_rows)
    for c in ("p_cw_vs_rw", "p_cw_vs_har"):
        cw[c.replace("p_", "holm_")] = holm(cw[c])
    return {"clark_west": cw, "mcs": pd.DataFrame(mcs_rows), "mincer_zarnowitz": pd.DataFrame(mz_rows)}


def interval_table(preds: dict[str, pd.DataFrame], Y: pd.DataFrame, models=("HAR", "Neural"),
                   levels=(0.5, 0.8, 0.9)) -> tuple[pd.DataFrame, dict]:
    """Conformal intervals for every target of the chosen models; coverage table + bounds."""
    rows, bounds = [], {}
    for m in models:
        if m not in preds:
            continue
        p = preds[m]
        cols = {}
        for col in p.columns:
            iv = conformal_intervals(p[col], Y.loc[p.index, col], col[0], levels)
            sc = interval_scores(iv, levels)
            for _, r in sc.iterrows():
                rows.append({"model": m, "h": col[0], "series": col[1], **r.to_dict()})
            cols[col] = iv.drop(columns=["actual"])
        bounds[m] = pd.concat(cols, axis=1)
    return pd.DataFrame(rows), bounds

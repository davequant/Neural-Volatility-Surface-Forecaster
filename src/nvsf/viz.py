"""Interactive Plotly figures shared by the dashboard, the notebook and the HTML export."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .surface.builder import SurfaceResult, total_variance
from .surface.svi import svi_w

MODEL_COLORS = {"RandomWalk": "#8c8c8c", "HAR": "#1f77b4", "Ridge": "#2ca02c", "Neural": "#d62728"}
TENOR_COLORS = {"VIX9D": "#9467bd", "VIX": "#1f77b4", "VIX3M": "#ff7f0e", "VIX6M": "#2ca02c"}


def _layout(fig, title, **kw):
    fig.update_layout(title=title, template="plotly_white", margin=dict(l=40, r=20, t=50, b=40),
                      legend=dict(orientation="h", y=-0.15), **kw)
    return fig


def surface_mesh(s: SurfaceResult, n_k: int = 41, n_t: int = 40, k_range=(-0.30, 0.15)):
    """Implied vol (%) on a (maturity x log-moneyness) mesh from the fitted SVI slices."""
    Ts = np.array([sl.T for sl in s.slices])
    t_grid = np.linspace(Ts[0], Ts[-1], n_t)
    k_grid = np.linspace(*k_range, n_k)
    Z = np.full((n_t, n_k), np.nan)
    for i, T in enumerate(t_grid):
        for j, k in enumerate(k_grid):
            w = total_variance(s.slices, k, T)
            if np.isfinite(w) and w > 0:
                Z[i, j] = np.sqrt(w / T) * 100
    return t_grid * 365, k_grid, Z


def surface_3d(s: SurfaceResult) -> go.Figure:
    days, k, Z = surface_mesh(s)
    fig = go.Figure(go.Surface(x=k, y=days, z=Z, colorscale="Viridis", colorbar=dict(title="IV %"),
                               hovertemplate="ln(K/F) %{x:.2f}<br>%{y:.0f} days<br>IV %{z:.1f}%<extra></extra>"))
    fig.update_scenes(xaxis_title="log-moneyness ln(K/F)", yaxis_title="days to expiry", zaxis_title="implied vol (%)",
                      camera=dict(eye=dict(x=1.6, y=-1.6, z=0.8)))
    return _layout(fig, f"{s.underlying} implied-vol surface (SVI), {s.quote_date.date()}", height=560)


def surface_heatmap(s: SurfaceResult) -> go.Figure:
    days, k, Z = surface_mesh(s)
    fig = go.Figure(go.Heatmap(x=k, y=days, z=Z, colorscale="Viridis", colorbar=dict(title="IV %")))
    fig.update_xaxes(title="log-moneyness ln(K/F)")
    fig.update_yaxes(title="days to expiry")
    return _layout(fig, "Surface heatmap", height=450)


def smiles(s: SurfaceResult, max_slices: int = 8) -> go.Figure:
    sl = s.slices
    pick = sl if len(sl) <= max_slices else [sl[i] for i in np.linspace(0, len(sl) - 1, max_slices).astype(int)]
    fig = go.Figure()
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf"]
    for c, x in zip(palette, pick):
        kk = np.linspace(x.k.min(), x.k.max(), 200)
        name = f"{x.expiry.date()} ({x.T * 365:.0f}d)"
        fig.add_scatter(x=x.k, y=x.iv * 100, mode="markers", marker=dict(size=4, color=c, opacity=0.45),
                        name=name, legendgroup=name, showlegend=False)
        fig.add_scatter(x=kk, y=np.sqrt(svi_w(kk, x.fit.params) / x.T) * 100, mode="lines",
                        line=dict(color=c), name=name, legendgroup=name)
    fig.update_xaxes(title="log-moneyness ln(K/F)")
    fig.update_yaxes(title="implied vol (%)")
    return _layout(fig, "Market quotes (dots) and SVI fits (lines)", height=450)


def term_structure_history(levels: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for c in levels.columns:
        fig.add_scatter(x=levels.index, y=levels[c], mode="lines", name=c,
                        line=dict(width=1, color=TENOR_COLORS.get(c)))
    fig.update_yaxes(title="implied vol (pts)")
    return _layout(fig, "CBOE VIX-family term structure", height=420)


def term_structure_curve(levels: pd.DataFrame, tenor_days: list[int]) -> go.Figure:
    fig = go.Figure()
    last = levels.dropna().index[-1]
    for label, off in (("latest", 0), ("1 month ago", 21), ("1 year ago", 252)):
        if len(levels.dropna()) > off:
            row = levels.dropna().iloc[-1 - off]
            fig.add_scatter(x=tenor_days, y=row.values, mode="lines+markers",
                            name=f"{label} ({row.name.date()})")
    fig.update_xaxes(title="tenor (days)")
    fig.update_yaxes(title="implied vol (pts)")
    return _layout(fig, f"Term structure snapshot, latest {last.date()}", height=420)


def forecast_levels(preds: dict, ds, h: int, series: str, models=None) -> pd.DataFrame:
    """Forecast vs realised implied vol *level*, aligned on the target date t+h."""
    idx = next(iter(preds.values())).index
    pos = ds.X.index.get_indexer(idx)
    valid = pos + h < len(ds.X.index)
    target_dates = ds.X.index[pos[valid] + h]
    L = ds.L.loc[idx, series].to_numpy()[valid]
    out = {"actual": 100 * np.exp(L + ds.Y.loc[idx, (h, series)].to_numpy()[valid])}
    for m in models or preds:
        out[m] = 100 * np.exp(L + preds[m][(h, series)].to_numpy()[valid])
    return pd.DataFrame(out, index=target_dates)


def forecast_vs_actual(preds: dict, ds, h: int, series: str, models=None, start=None, end=None) -> go.Figure:
    df = forecast_levels(preds, ds, h, series, models).loc[start:end]
    fig = go.Figure()
    fig.add_scatter(x=df.index, y=df["actual"], name="realised", mode="lines", line=dict(color="black", width=1.4))
    for m in df.columns.drop("actual"):
        fig.add_scatter(x=df.index, y=df[m], name=f"{m} forecast", mode="lines",
                        line=dict(width=1, color=MODEL_COLORS.get(m)))
    fig.update_yaxes(title=f"{series} (pts)")
    return _layout(fig, f"{series}: {h}-day-ahead forecast vs realised (plotted on the target date)", height=440)


def r2_bars(table: pd.DataFrame, h: int) -> go.Figure:
    t = table[(table.h == h) & (table.model != "RandomWalk")]
    fig = go.Figure()
    for m in [x for x in MODEL_COLORS if x in set(t.model)]:
        g = t[t.model == m]
        fig.add_bar(x=g.series, y=g.r2_vs_rw * 100, name=m, marker_color=MODEL_COLORS[m])
    fig.add_hline(y=0, line_color="black", line_width=1)
    fig.update_yaxes(title="OOS R² vs random walk (%)")
    return _layout(fig, f"Out-of-sample R² vs random walk, h = {h}", barmode="group", height=400)


def rolling_rmse_ratio(preds: dict, ds, h: int, series: str, window: int = 252) -> go.Figure:
    col = (h, series)
    actual = ds.Y.loc[preds["RandomWalk"].index, col]
    eb = (preds["RandomWalk"][col] - actual) ** 2
    fig = go.Figure()
    for m, p in preds.items():
        if m == "RandomWalk":
            continue
        e = (p[col] - actual) ** 2
        r = np.sqrt(e.rolling(window, min_periods=window // 2).mean() / eb.rolling(window, min_periods=window // 2).mean())
        fig.add_scatter(x=r.index, y=r, name=m, mode="lines", line=dict(color=MODEL_COLORS.get(m), width=1.2))
    fig.add_hline(y=1, line_color="black", line_width=1)
    fig.update_yaxes(title="RMSE / random-walk RMSE")
    return _layout(fig, f"Rolling {window}-day RMSE ratio, h = {h}, {series} (below 1 beats the random walk)", height=400)


def metrics_frame(table: pd.DataFrame, h: int) -> pd.DataFrame:
    t = table[table.h == h].copy()
    t["OOS R² vs RW"] = (t.r2_vs_rw * 100).round(1)
    t["DM vs HAR (p)"] = t.p_vs_har.round(3)
    return t[["model", "series", "rmse", "mae", "OOS R² vs RW", "DM vs HAR (p)"]].round(4)

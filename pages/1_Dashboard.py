"""Streamlit dashboard. Launch with `make dashboard` (or `nvsf dashboard`)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from nvsf import viz
from nvsf.config import load_config
from nvsf.results import load_results, load_surface, snapshot_paths

st.set_page_config(page_title="Neural Vol Surface Forecaster", layout="wide")
cfg = load_config()


@st.cache_data(show_spinner="Loading backtest results...")
def _results():
    return load_results(cfg)


@st.cache_data(show_spinner="Fitting surface...")
def _surface(path_str: str | None):
    from pathlib import Path

    return load_surface(cfg, Path(path_str) if path_str else None)


page = st.sidebar.radio("Page", ["Overview", "Vol surface", "Term structure", "Forecasts", "Model comparison"])
st.sidebar.caption("Backtests are research results on historical data and do not guarantee future performance.")

try:
    res = _results()
except FileNotFoundError as e:
    st.error(f"No cached data yet ({e}). Run `make all` first.")
    st.stop()

if not res.preds and page in ("Forecasts", "Model comparison", "Overview"):
    st.warning("No backtest results found. Run `make backtest` to generate them.")

if page == "Overview":
    st.title("Neural Volatility Surface Forecaster")
    ds = res.dataset
    c = st.columns(4)
    c[0].metric("Data", f"{ds.X.index[0].year} to {ds.X.index[-1].date()}")
    if res.preds:
        oos = next(iter(res.preds.values())).index
        c[1].metric("Out-of-sample forecasts", f"{len(oos):,} days")
    c[2].metric("Latest VIX", f"{res.levels['VIX'].dropna().iloc[-1]:.2f}")
    c[3].metric("Option snapshots stored", len(snapshot_paths(cfg)))
    st.markdown(
        "Forecasts the S&P 500 implied-vol term structure (CBOE VIX9D, VIX, VIX3M, VIX6M) 1, 5 and 22 trading "
        "days ahead, walk-forward and out-of-sample, comparing a neural network with random-walk, HAR and "
        "ridge benchmarks. It also builds a daily SPX option surface from Yahoo Finance snapshots.")
    if res.table is not None:
        st.plotly_chart(viz.r2_bars(res.table, max(cfg["term_structure"]["horizons"])), width="stretch")

elif page == "Vol surface":
    st.title("SPX implied-volatility surface")
    paths = snapshot_paths(cfg)
    if not paths:
        st.info("No option snapshots yet. Run `make snapshot` after the market close.")
        st.stop()
    labels = [f"{p.name[:10]} ({p.parent.name.replace('_', '^')})" for p in paths]
    choice = st.select_slider("Snapshot date", options=labels, value=labels[-1]) if len(paths) > 1 else labels[0]
    surf = _surface(str(paths[labels.index(choice)]))
    summ = surf.summary()
    c = st.columns(4)
    c[0].metric("Spot", f"{summ['spot']:,.2f}")
    c[1].metric("Expiries fitted", summ["n_expiries"])
    c[2].metric("Median SVI fit error", f"{summ['median_fit_rmse_volpts']:.2f} vol pts")
    c[3].metric("Butterfly / calendar flags", f"{summ['butterfly_violations']} / {summ['calendar_violations']}")
    st.plotly_chart(viz.surface_3d(surf), width="stretch")
    a, b = st.columns(2)
    a.plotly_chart(viz.smiles(surf), width="stretch")
    b.plotly_chart(viz.surface_heatmap(surf), width="stretch")
    st.subheader("Grid used for forecasting")
    g = surf.grid.copy()
    g["iv"] = (g["iv"] * 100).round(2)
    st.dataframe(g.pivot(index="tenor_days", columns="delta", values="iv"), width="stretch")

elif page == "Term structure":
    st.title("VIX-family term structure")
    st.plotly_chart(viz.term_structure_curve(res.levels, cfg["term_structure"]["tenor_days"]), width="stretch")
    st.plotly_chart(viz.term_structure_history(res.levels), width="stretch")

elif page == "Forecasts" and res.preds:
    st.title("Forecast vs realised")
    c = st.columns(3)
    series = c[0].selectbox("Tenor", res.dataset.spec.series, index=res.dataset.spec.series.index("VIX"))
    h = c[1].selectbox("Horizon (trading days)", cfg["term_structure"]["horizons"], index=2)
    models = c[2].multiselect("Models", list(res.preds), default=["HAR", "Neural"])
    idx = next(iter(res.preds.values())).index
    start, end = st.slider("Period", min_value=idx[0].date(), max_value=idx[-1].date(),
                           value=(pd.Timestamp("2020-01-01").date(), idx[-1].date()))
    st.plotly_chart(viz.forecast_vs_actual(res.preds, res.dataset, h, series, models, start, end),
                    width="stretch")
    st.plotly_chart(viz.rolling_rmse_ratio(res.preds, res.dataset, h, series), width="stretch")

elif page == "Model comparison" and res.table is not None:
    st.title("Model comparison (out-of-sample)")
    h = st.radio("Horizon", cfg["term_structure"]["horizons"], horizontal=True, index=2)
    st.plotly_chart(viz.r2_bars(res.table, h), width="stretch")
    st.dataframe(viz.metrics_frame(res.table, h), width="stretch", hide_index=True)
    st.caption("DM vs HAR p-value: Diebold-Mariano test of equal squared error versus HAR (HLN-corrected). "
               "Full tables, including the development/holdout split, are in reports/RESULTS.md.")

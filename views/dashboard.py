"""Streamlit dashboard. Launch with `make dashboard` (or `nvsf dashboard`)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from nvsf import viz
from nvsf.config import load_config
from nvsf.results import load_results, load_surface, snapshot_paths

cfg = load_config()


@st.cache_data(show_spinner="Loading backtest results...")
def _results():
    return load_results(cfg)


@st.cache_data
def _report_csv(name: str):
    p = cfg.reports_dir / name
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def _intervals():
    out = {}
    for p in sorted((cfg.reports_dir / "forecasts").glob("intervals_*.csv.gz")):
        b = pd.read_csv(p, index_col=0, header=[0, 1, 2], parse_dates=True)
        b.columns = pd.MultiIndex.from_tuples([(int(h), s, c) for h, s, c in b.columns])
        out[p.name[len("intervals_"):-len(".csv.gz")]] = b
    return out


@st.cache_data(show_spinner="Fitting surface...")
def _surface(path_str: str | None):
    from pathlib import Path

    return load_surface(cfg, Path(path_str) if path_str else None)


PAGES = ["Overview", "Vol surface", "Implied distribution", "Term structure", "Forecasts",
         "Model comparison", "Surface study", "Trading test", "Live track record"]
page = st.sidebar.radio("Page", PAGES)
st.sidebar.caption("Backtests are research results on historical data and do not guarantee future performance.")

try:
    res = _results()
except FileNotFoundError as e:
    st.error(f"No cached data yet ({e}). Run `make all` first.")
    st.stop()

if not res.preds and page in ("Forecasts", "Model comparison", "Overview"):
    st.warning("No backtest results found. Run `make backtest` to generate them.")

if page == "Overview":
    st.title("VolFore: SPX Volatility Surface Forecaster")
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
    if summ.get("prices") == "last trade":
        st.caption("The market was closed when this chain was downloaded, so the surface is built from each "
                   "option's last trade of that session instead of bid/ask quotes. Expect a noisier fit.")
    st.plotly_chart(viz.surface_3d(surf), width="stretch")
    a, b = st.columns(2)
    a.plotly_chart(viz.smiles(surf), width="stretch")
    b.plotly_chart(viz.surface_heatmap(surf), width="stretch")
    st.subheader("Grid used for forecasting")
    g = surf.grid.copy()
    g["iv"] = (g["iv"] * 100).round(2)
    st.dataframe(g.pivot(index="tenor_days", columns="delta", values="iv"), width="stretch")

elif page == "Implied distribution":
    from nvsf.surface.density import implied_distribution

    st.title("Market-implied distribution of the S&P 500")
    paths = snapshot_paths(cfg)
    if not paths:
        st.info("No option snapshots yet. Run `make snapshot` after the market close.")
        st.stop()
    surf = _surface(str(paths[-1]))
    usable = [x for x in surf.slices if x.fit.butterfly_ok and 7 <= x.T * 365 <= 400]
    if not usable:
        st.warning("No butterfly-free smile in the latest snapshot.")
        st.stop()
    labels = [f"{x.expiry.date()} ({x.T * 365:.0f} days)" for x in usable]
    default = min(range(len(usable)), key=lambda i: abs(usable[i].T * 365 - 30))
    pick = st.selectbox("Expiry", labels, index=default)
    sl = usable[labels.index(pick)]
    dist = implied_distribution(sl)
    c = st.columns(4)
    c[0].metric("Forward", f"{dist.forward:,.0f}")
    c[1].metric("Implied vol", f"{dist.vol * 100:.1f}%")
    c[2].metric("Skewness", f"{dist.skew:+.2f}")
    c[3].metric("Excess kurtosis", f"{dist.excess_kurtosis:+.2f}")
    st.plotly_chart(viz.implied_density(dist, f"{pick}, from the {surf.quote_date.date()} close"), width="stretch")
    st.subheader("Probability calculator")
    lvl = st.slider("Index level at expiry", min_value=float(round(dist.forward * 0.7, -1)),
                    max_value=float(round(dist.forward * 1.2, -1)), value=float(round(dist.forward * 0.95, -1)),
                    step=10.0)
    pb = dist.probability_below(lvl)
    st.markdown(f"Market-implied chance the S&P 500 ends **below {lvl:,.0f}** on {sl.expiry.date()}: "
                f"**{pb * 100:.1f}%** (above: {(1 - pb) * 100:.1f}%). That is "
                f"{(lvl / surf.spot - 1) * 100:+.1f}% from today's {surf.spot:,.0f}.")
    st.caption("Risk-neutral probabilities from the fitted SVI smile (Breeden-Litzenberger). They include "
               "the premium paid for crash protection, so they overstate the real-world odds of large falls.")

elif page == "Term structure":
    st.title("VIX-family term structure")
    st.plotly_chart(viz.term_structure_curve(res.levels, cfg["term_structure"]["tenor_days"]), width="stretch")
    st.subheader("Playback")
    st.caption("Press Play, or drag the slider, to watch the curve move through every stress episode since 2011.")
    st.plotly_chart(viz.term_structure_playback(res.levels, cfg["term_structure"]["tenor_days"]), width="stretch")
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
    bounds = _intervals()
    if bounds:
        st.subheader("Prediction intervals")
        fm = st.radio("Model", list(bounds), horizontal=True)
        st.plotly_chart(viz.fan_chart(bounds[fm], res.dataset, h, series, fm, start, end), width="stretch")
        cov = _report_csv("term_structure_interval_coverage.csv")
        if cov is not None:
            cv = cov[(cov.model == fm) & (cov.h == h) & (cov.series == series)]
            st.caption("Walk-forward conformal intervals: each day's band uses only errors already realised "
                       "that day. Out-of-sample coverage: " + ", ".join(
                           f"{int(r.level * 100)}% band {r.coverage * 100:.1f}%" for r in cv.itertuples()) + ".")
    st.plotly_chart(viz.rolling_rmse_ratio(res.preds, res.dataset, h, series), width="stretch")

elif page == "Model comparison" and res.table is not None:
    st.title("Model comparison (out-of-sample)")
    h = st.radio("Horizon", cfg["term_structure"]["horizons"], horizontal=True, index=2)
    st.plotly_chart(viz.r2_bars(res.table, h), width="stretch")
    st.dataframe(viz.metrics_frame(res.table, h), width="stretch", hide_index=True)
    st.caption("DM vs HAR p-value: Diebold-Mariano test of equal squared error versus HAR (HLN-corrected). "
               "Full tables, including the development/holdout split, are in reports/RESULTS.md.")

elif page == "Surface study":
    st.title("Forecasting the whole surface")
    st.markdown("SPX surfaces rebuilt for every trading day from OptionsDX end-of-day chains (2010 to 2023) "
                "and the daily snapshots, sampled at ATM and the 25-delta put and call for each tenor. "
                "Same models and walk-forward protocol as the term-structure study, plus a PCA factor model.")
    tab = _report_csv("surface_metrics.csv")
    if tab is None:
        st.info("The surface study has not been run yet (`make history`, then `make backtest`).")
        st.stop()
    period = st.radio("Period", ["Full sample", "Development", "Holdout (2021+)"], horizontal=True)
    t = {"Full sample": tab, "Development": _report_csv("surface_metrics_development.csv"),
         "Holdout (2021+)": _report_csv("surface_metrics_holdout.csv")}[period]
    if t is None:
        st.info("No holdout results yet.")
        st.stop()
    h = st.radio("Horizon", sorted(t.h.unique()), horizontal=True, index=len(t.h.unique()) - 1)
    st.plotly_chart(viz.r2_bars(t, h), width="stretch")
    st.dataframe(viz.metrics_frame(t, h), width="stretch", hide_index=True)
    mcs = _report_csv("surface_mcs.csv")
    if mcs is not None:
        st.subheader("Model confidence set (90%)")
        m = mcs[mcs.h == h].set_index("series").drop(columns="h")
        st.dataframe(m.style.format("{:.2f}").highlight_between(left=0.1, right=1.0, color="#2e7d3240"),
                     width="stretch")
        st.caption("MCS p-values: models with p ≥ 0.10 cannot be told apart from the best for that point.")

elif page == "Trading test":
    st.title("Does a better forecast make money?")
    st.markdown("A pre-registered rule: each day, if a model's 22-day VIX forecast is above the 30-day VIX futures "
                "price, go long one contract for a day; if below, go short. Costs of 0.05 vol points per contract "
                "traded, rolls included. Nothing was tuned.")
    p = cfg.reports_dir / "forecasts" / "futures_equity.csv.gz"
    if not p.exists():
        st.info("Run `make backtest` to produce the trading test.")
        st.stop()
    eq = pd.read_csv(p, index_col=0, parse_dates=True)
    rules = st.multiselect("Rules", list(eq.columns), default=[c for c in ("HAR", "Neural", "Always short", "RandomWalk")
                                                              if c in eq.columns])
    st.plotly_chart(viz.equity_curves(eq, rules), width="stretch")
    period = st.radio("Period", ["full", "development", "holdout"], horizontal=True)
    t = _report_csv(f"futures_{period}.csv")
    if t is not None:
        t = t.rename(columns={"Unnamed: 0": "rule"}).set_index("rule")
        show = t[["pnl_per_year", "cost_per_year", "sharpe", "max_drawdown", "share_long", "psr", "dsr"]]
        st.dataframe(show.style.format("{:.2f}"), width="stretch")
    st.caption("Mostly-short rules behave like the 'always short' carry trade, which collects the volatility risk "
               "premium and loses in spikes. A model adds value only if it beats that line. PSR: probability the "
               "true Sharpe is above zero; DSR deflates it for the number of rules tried.")

elif page == "Live track record":
    from nvsf.track import score, summary, track_path

    st.title("Live track record")
    st.markdown("Every weekday evening the models are refitted on all data up to that close and their forecasts "
                "are committed to the repository **before** the outcome exists. This page scores them as the "
                "future arrives. Unlike a backtest, nothing here can have been fitted to the outcome.")
    tp = track_path(cfg)
    if not tp.exists():
        st.info("The first live forecasts are recorded by the daily workflow after the next US close.")
        st.stop()
    tr = pd.read_csv(tp, dtype={"made_on": str})
    sc = score(tr, res.levels)
    first = pd.to_datetime(tr.made_on).min().date()
    c = st.columns(3)
    c[0].metric("Recording since", str(first))
    c[1].metric("Forecasts made", f"{len(tr):,}")
    c[2].metric("Scored so far", f"{int(sc.actual.notna().sum()):,}")
    sm = summary(sc)
    if sm.empty:
        st.info("No forecast has reached its target date yet. 1-day forecasts are scored after one trading day.")
    else:
        st.dataframe(sm.style.format({"rmse_log": "{:.4f}", "r2_vs_rw": "{:+.1%}", "hit_rate": "{:.1%}"},
                                     na_rep=""), width="stretch", hide_index=True)
    st.subheader("Latest forecasts")
    last = tr[tr.made_on == tr.made_on.max()]
    piv = last.pivot_table(index=["series", "h"], columns="model", values="forecast").round(2)
    piv.insert(0, "today", last.groupby(["series", "h"])["level"].first().round(2))
    st.dataframe(piv, width="stretch")

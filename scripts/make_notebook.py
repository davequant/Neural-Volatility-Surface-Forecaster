"""Generate notebooks/research_walkthrough.ipynb (source of truth for the notebook's cells)."""

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Research walkthrough: forecasting the SPX implied-volatility term structure and surface

This notebook tells the research story end to end. It holds **no core logic**: every step calls the
`nvsf` package, so the notebook and the command-line pipeline cannot drift apart. Run `make all` first
(it downloads the data and runs the backtest), then `make notebook` to re-execute this notebook.

Sections: 1. Data · 2. Building a surface from raw quotes · 3. Features and the look-ahead rule ·
4. Models · 5. Walk-forward results · 6. Where the edge comes from · 7. Which differences are real ·
8. Prediction ranges · 9. The surface study · 10. Does it make money · 11. Implied distribution · 12. Conclusions."""),
code("""import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from nvsf.config import load_config
from nvsf import pipeline
from nvsf.results import load_results, load_surface
from nvsf.evaluation.metrics import evaluate_by_regime
from nvsf.surface.svi import svi_w
pd.set_option("display.precision", 4)
plt.rcParams["figure.figsize"] = (10, 4)
cfg = load_config("../configs/default.toml")"""),
md("""## 1. Data

Three free sources, each behind the same `SeriesSource` interface (`src/nvsf/data/`):

* **CBOE**: VIX9D, VIX, VIX3M, VIX6M (model-free 9/30/91/182-day implied vols) and SKEW.
* **Yahoo Finance**: S&P 500 closes for realized-volatility features, plus daily SPX option-chain snapshots.
* **FRED**: Treasury constant-maturity yields, which discount option prices when we compute our own implied vols."""),
code("""levels, exog, price = pipeline.load_term_structure(cfg)
rates = pipeline.load_rates(cfg)
print(f"term structure {levels.dropna().index[0].date()} to {levels.index[-1].date()}, {len(levels.dropna())} days")
levels.dropna().plot(lw=0.7, title="CBOE VIX-family term structure"); plt.ylabel("vol pts"); plt.show()
levels.dropna().describe().T.round(2)"""),
md("""Implied vol is persistent and mean-reverting, and the curve is usually upward sloping (contango).
It inverts (backwardation) in stress: short-dated vol jumps above long-dated vol."""),
code("""slope = (levels["VIX3M"] - levels["VIX"]).dropna()
print(f"share of days in backwardation (VIX > VIX3M): {(slope < 0).mean():.1%}")
slope.plot(lw=0.6, title="VIX3M minus VIX"); plt.axhline(0, color="k", lw=0.6); plt.show()"""),
md("""## 2. Building a surface from raw option quotes

For each stored snapshot the builder (`src/nvsf/surface/builder.py`):

1. keeps two-sided quotes with a reasonable spread, and prefers PM-settled SPXW over AM-settled SPX on shared dates;
2. discounts at the FRED curve known on that date and infers the forward from put-call parity;
3. inverts Black-76 for out-of-the-money mids with a bisection solver that cannot diverge;
4. fits a raw-SVI smile per expiry and checks butterfly (Gatheral g(k) ≥ 0) and calendar arbitrage;
5. samples a fixed tenor-by-delta grid, so days can be stacked into a forecastable history."""),
code("""surf = load_surface(cfg)
if surf is None:
    print("No snapshot stored yet: run `make snapshot`.")
else:
    display(pd.Series(surf.summary()))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for s in surf.slices[::max(1, len(surf.slices)//6)]:
        kk = np.linspace(s.k.min(), s.k.max(), 200)
        line, = ax.plot(kk, np.sqrt(svi_w(kk, s.fit.params)/s.T)*100, lw=1, label=f"{s.expiry.date()} ({s.T*365:.0f}d)")
        ax.scatter(s.k, s.iv*100, s=4, alpha=0.4, color=line.get_color())
    ax.set(xlabel="ln(K/F)", ylabel="implied vol %", title="Quotes (dots) and SVI fits (lines)"); ax.legend(fontsize=8); plt.show()"""),
code("""if surf is not None:
    g = surf.grid.assign(iv=lambda d: (d.iv*100).round(2))
    display(g.pivot(index="tenor_days", columns="delta", values="iv"))"""),
md("""The grid is the object the surface study forecasts (section 9). Its history comes from OptionsDX
end-of-day files for 2010 to 2023 (`make history`) plus the daily snapshots the scheduled workflow collects."""),
md("""## 3. Features, targets and the look-ahead rule

The target is the change in log implied vol from day t to day t+h. Every feature uses only closes up to day t.
During walk-forward fitting, a training row's target is used only if day t+h is on or before the refit date.
The tests in `tests/test_features.py` and `tests/test_walkforward.py` check this mechanically: changing any
data after a date must leave every earlier feature and forecast unchanged."""),
code("""res = load_results(cfg)
ds = res.dataset
print(ds.X.shape, "features:", ", ".join(ds.X.columns))
ds.X.describe().T[["mean", "std", "min", "max"]].round(3).head(12)"""),
md("""## 4. Models

| Model | Idea |
|---|---|
| RandomWalk | no change; the benchmark to beat |
| HAR | daily/weekly/monthly averages of each tenor's own log vol (Corsi 2009) |
| PCA factors | level, slope and curvature of the log term structure, each forecast by a direct regression (added after the holdout was first seen; settings fixed in advance) |
| Ridge | linear model on all features; isolates the value of non-linearity |
| Neural | ensemble of five small MLPs trained on HAR's residuals, early-stopped on a purged validation block |

The network design was chosen using pre-2021 results only (`scripts/dev_tune.py`, logs in `reports/dev/`).
2021 onwards is an untouched holdout."""),
code("""print(open("../reports/dev/README.md").read())"""),
md("""## 5. Walk-forward results

All numbers below come from `reports/term_structure_metrics.csv`, which the backtest writes.
OOS R² is measured against the random walk."""),
code("""t = res.table
piv = t[t.model != "RandomWalk"].pivot_table(index=["h", "series"], columns="model", values="r2_vs_rw") * 100
piv[["HAR", "PCA", "Ridge", "Neural"]].round(1)"""),
code("""fig, axes = plt.subplots(1, 3, figsize=(14, 3.6), sharey=True)
for ax, h in zip(axes, [1, 5, 22]):
    piv.loc[h][["HAR", "PCA", "Ridge", "Neural"]].plot.bar(ax=ax, rot=0, title=f"h = {h}")
    ax.axhline(0, color="k", lw=0.6)
axes[0].set_ylabel("OOS R² vs random walk (%)"); plt.tight_layout(); plt.show()"""),
md("""**Is the network better than HAR?** A Diebold-Mariano test (HLN-corrected, HAC lag h−1) on squared errors.
A positive statistic means the network has *larger* errors than HAR."""),
code("""t[t.model == "Neural"][["h", "series", "rmse", "dm_vs_har", "p_vs_har"]].round(3)"""),
md("## 6. Where the edge comes from"),
code("""for h in [5, 22]:
    print(f"h = {h}: OOS R² vs random walk by ex-ante regime (VIX tenor)")
    display((evaluate_by_regime(res.preds, ds.Y, ds.L, h)).round(3))"""),
code("""from nvsf.viz import forecast_levels
fl = forecast_levels(res.preds, ds, 22, "VIX", ["HAR", "Neural"]).loc["2020":"2020-12"]
fl.plot(lw=1, title="VIX, 22-day-ahead forecasts vs realised, 2020 (plotted on target date)"); plt.show()"""),
md("""Most of the predictability is mean reversion after spikes: in backwardation, or when the VIX is above 25,
every model beats the random walk by a wide margin. In calm contango markets the edge is small. Forecasts
also lag at the onset of a shock (early 2020), which no model built from past prices can anticipate."""),
md("""## 7. Which differences are real?

The random walk is nested in every model, and HAR's inputs are nested in Ridge's and the network's, so plain
Diebold-Mariano tests favour the smaller model. Clark-West tests fix that (Holm-adjusted across all targets).
The model confidence set (Hansen, Lunde and Nason 2011) keeps every model that can't be told apart from the best
at the 90% level. All tables are written by `nvsf backtest`."""),
code("""R = "../reports/"
cw = pd.read_csv(R + "term_structure_clark_west.csv")
cw.pivot_table(index=["h", "series"], columns="model", values="holm_cw_vs_rw").round(3)"""),
code("""pd.read_csv(R + "term_structure_mcs.csv").set_index(["h", "series"]).round(2)"""),
code("""mz = pd.read_csv(R + "term_structure_mincer_zarnowitz.csv")
mz[mz.h == 22].pivot_table(index="series", columns="model", values="b").round(2)"""),
md("""## 8. Prediction ranges

Walk-forward conformal ranges: on each day the range is set by the errors of earlier forecasts whose outcomes
were already known. If the coverage column matches the nominal level, the ranges are honest."""),
code("""cov = pd.read_csv(R + "term_structure_interval_coverage.csv")
cov[cov.series == "VIX"].pivot_table(index=["model", "h"], columns="level", values="coverage").round(3)"""),
code("""from nvsf.viz import fan_chart
b = pd.read_csv("../reports/forecasts/intervals_HAR.csv.gz", header=[0, 1, 2], index_col=0, parse_dates=True)
b.columns = pd.MultiIndex.from_tuples([(int(h), s, c) for h, s, c in b.columns])
fan_chart(b, ds, 22, "VIX", "HAR", start="2020-01-01", end="2021-06-30")"""),
md("""## 9. The surface study

The same models forecast the ATM and 25-delta vols at each tenor of the fitted surface, on daily history from
2010 to 2023. Missing days never sit inside a target or a feature window."""),
code("""import os
if os.path.exists(R + "surface_metrics.csv"):
    st = pd.read_csv(R + "surface_metrics.csv")
    display((st[st.model != "RandomWalk"].pivot_table(index=["h", "series"], columns="model", values="r2_vs_rw") * 100).round(1))
    for part in ("development", "holdout"):
        sp = pd.read_csv(R + f"surface_metrics_{part}.csv")
        print(part, "mean R² vs random walk (%)")
        display((sp[sp.model != "RandomWalk"].groupby(["h", "model"]).r2_vs_rw.mean().unstack() * 100).round(1))
else:
    print("No surface history yet: run `make history OPTIONSDX=<folder>` and then `make backtest`.")"""),
md("""## 10. Does a better forecast make money?

A pre-registered rule: long the 30-day constant-maturity VIX future for a day when a model's 22-day VIX
forecast is above the futures price, short otherwise, at 0.05 vol points per contract traded."""),
code("""fut = {p: pd.read_csv(R + f"futures_{p}.csv", index_col=0) for p in ("full", "development", "holdout")}
cols = ["pnl_per_year", "cost_per_year", "sharpe", "max_drawdown", "share_long", "psr", "dsr"]
fut["full"][cols].round(2)"""),
code("""from nvsf.viz import equity_curves
eq = pd.read_csv("../reports/forecasts/futures_equity.csv.gz", index_col=0, parse_dates=True)
equity_curves(eq)"""),
md("""Every model rule is short most of the time, so its P&L is mostly the volatility risk premium that
"always short" earns. Compare each model with that line, not with zero, and read the deflated Sharpe (DSR),
which allows for the number of rules tried."""),
md("""## 11. Implied distribution

The fitted smile gives the market's risk-neutral distribution of the index at each expiry (Breeden and
Litzenberger 1978)."""),
code("""from nvsf.surface.density import implied_distribution
if surf is not None:
    sl = min(surf.slices, key=lambda x: abs(x.T * 365 - 30))
    dist = implied_distribution(sl)
    print(f"{sl.expiry.date()}: vol {dist.vol:.1%}, skew {dist.skew:.2f}, excess kurtosis {dist.excess_kurtosis:.2f}, "
          f"P(S_T < 90% of forward) = {dist.probability_below(0.9 * dist.forward):.1%}")
    plt.plot(dist.strikes, dist.density); plt.title("Risk-neutral density of SPX at expiry"); plt.show()"""),
md("""## 12. Conclusions

* Implied vol is forecastable beyond a random walk at 5 and 22 days, mainly through mean reversion after spikes.
* On this data the neural network does **not** beat a simple HAR model. It is statistically worse at 22 days
  and roughly tied at 1 day, and it falls outside the 90% model confidence set at 22 days, while HAR, the PCA
  factor model and Ridge cannot be told apart.
* The full surface (2010 to 2023) is harder: only the 30-day points show a clear 22-day gain, the random walk stays
  in the model confidence set everywhere, and every model over-reacts to day-to-day fit noise.
* The walk-forward prediction ranges are well calibrated.
* In VIX futures, every model rule is mostly short and earns roughly the volatility risk premium; the extra P&L
  over "always short" is small and its deflated Sharpe ratio is far from significant.
* These are research results on historical data, not a trading record, and they do not guarantee future performance."""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, "notebooks/research_walkthrough.ipynb")

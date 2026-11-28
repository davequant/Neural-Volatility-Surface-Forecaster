"""Generate notebooks/research_walkthrough.ipynb (source of truth for the notebook's cells)."""

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Research walkthrough: forecasting the SPX implied-volatility term structure and surface

This notebook tells the research story end to end. It holds **no core logic**: every step calls the
`nvsf` package, so the notebook and the command-line pipeline cannot drift apart. Run `make all` first
(it downloads the data and runs the backtest), then `make notebook` to re-execute this notebook.

Sections: 1. Data · 2. Building a surface from raw quotes · 3. Features and the look-ahead rule ·
4. Models · 5. Walk-forward results · 6. Where the edge comes from · 7. Conclusions."""),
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
md("""The grid is the object the surface study forecasts once 250 daily snapshots exist (about a year of the
scheduled GitHub workflow). Until then the term-structure study below carries the evidence."""),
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
piv[["HAR", "Ridge", "Neural"]].round(1)"""),
code("""fig, axes = plt.subplots(1, 3, figsize=(14, 3.6), sharey=True)
for ax, h in zip(axes, [1, 5, 22]):
    piv.loc[h][["HAR", "Ridge", "Neural"]].plot.bar(ax=ax, rot=0, title=f"h = {h}")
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
md("""## 7. Conclusions

* Implied vol is forecastable beyond a random walk at 5 and 22 days, mainly through mean reversion after spikes.
* On this data the neural network does **not** beat a simple HAR model. It is statistically worse at 22 days
  and roughly tied at 1 day. That matches much of the literature: with ~3,000 daily observations and a
  strongly linear signal, extra flexibility mostly adds estimation noise.
* The more promising place for a neural model is the full surface (skew and curvature dynamics, cross-tenor
  interactions), which needs the snapshot history this project is now collecting, or a paid historical-chain
  vendor plugged into the data interface.
* These are research results on historical data, not a trading record, and they do not guarantee future performance."""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, "notebooks/research_walkthrough.ipynb")

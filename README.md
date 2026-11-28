# Neural Volatility Surface Forecaster

Forecasting the S&P 500 implied-volatility term structure and surface with a
neural network, evaluated walk-forward against random-walk, HAR and linear
benchmarks on real market data.

**Live app: [neuralvol.streamlit.app](https://neuralvol.streamlit.app/)**
([tour below](#app-tour))

[![The results page of the live app](docs/images/app-streamlit-results.png)](https://neuralvol.streamlit.app/)

> **Backtested results are not a guarantee of future performance.** Everything
> below is an out-of-sample research study of forecast accuracy, not a trading
> record. Read the [limitations](#limitations) before relying on any number.

## Contents

- [What it does](#what-it-does)
- [Quick start](#quick-start)
- [Results](#results)
- [Seeing it: app, notebook, results page](#seeing-it-app-notebook-results-page)
  - [App tour](#app-tour)
- [Method](#method)
- [Data](#data)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)
- [Extending it](#extending-it)

## What it does

Two linked studies share one data layer, one model interface and one
walk-forward engine:

1. **Term-structure forecasting (runs today on 15+ years of data).** CBOE's
   VIX9D, VIX, VIX3M and VIX6M are model-free implied vols of the S&P 500 at 9,
   30, 91 and 182 days. Together they are the at-the-money backbone of the SPX
   vol surface. The models forecast the change in each of them 1, 5 and 22
   trading days ahead.
2. **Full-surface forecasting (builds its own history).** Free sources don't
   offer historical option chains, so the project snapshots the SPX chain from
   Yahoo Finance every trading day. It computes its own implied vols (Black-76
   on put-call-parity forwards, FRED Treasury discounting), fits an SVI smile
   per expiry, checks for static arbitrage, and samples a fixed tenor-by-delta
   grid. Once 250 daily surfaces exist, the same models and walk-forward
   evaluation run on the grid automatically.

## Quick start

Requirements: Python 3.10+ and `make` (macOS/Linux; on Windows use WSL or the
`pip` commands below).

```bash
git clone https://github.com/davequant/neural-volatility-surface-forecaster
cd neural-volatility-surface-forecaster
make all          # venv + install + download data + today's option snapshot + full backtest
```

`make all` takes about 10 minutes on a 4-core machine after the one-time install (the walk-forward study is about 7 minutes of that). It writes
[`reports/RESULTS.md`](reports/RESULTS.md) with every table and figure. Other
targets:

| Command | What it does |
|---|---|
| `make quick` | Whole pipeline in about a minute (reduced training; smoke test only) |
| `make data` | Download or refresh CBOE, FRED and Yahoo series into `data/` |
| `make snapshot` | Store today's SPX option chain and rebuild the surface history |
| `make backtest` | Full walk-forward study and report |
| `make report` | Rebuild the report from saved forecasts without retraining |
| `make app` | Streamlit app at http://localhost:8501: the results page, plus the interactive dashboard as a second page |
| `make notebook` | Re-run the research walkthrough notebook |
| `make web` | Static results page (3D surface, forecast explorer, model tables) at http://localhost:8000 |
| `make test` | Offline unit tests, including look-ahead leakage tests |

Without `make`:

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,app,ml]"
nvsf all
```

No API keys are needed. All settings live in
[`configs/default.toml`](configs/default.toml).

**Building surface history automatically.** The workflow
[`.github/workflows/daily-snapshot.yml`](.github/workflows/daily-snapshot.yml)
runs every weekday at 21:30 UTC and commits the day's raw chain to a
`data-snapshots` branch. To use those snapshots locally, check out that
branch's `snapshots/` folder into `data/snapshots/`. Alternatively, schedule
`make snapshot` with cron on your own machine.

## Results

Out-of-sample period 2014-04-03 to 2026-11-27 (3,179 forecast dates), data
downloaded 2026-11-28. Full tables, regime and calendar-year breakdowns, QLIKE
and direction hit rates are in [`reports/RESULTS.md`](reports/RESULTS.md).

**Out-of-sample R² vs the random walk, 22-day horizon** (stars: Diebold-Mariano
vs random walk; * 10%, ** 5%, *** 1%)

| Model | VIX9D | VIX | VIX3M | VIX6M |
|---|---|---|---|---|
| HAR | +24.4%*** | +17.0%*** | +11.3%*** | +7.9%** |
| Ridge | +23.8%*** | +16.6%*** | +9.7%*** | +5.0% |
| Neural | +22.5%*** | +14.1%*** | +7.6%* | +4.2% |

**Mean R² across the four tenors: development period vs untouched holdout**

| Model | Dev h=1 | Dev h=5 | Dev h=22 | Holdout h=1 | Holdout h=5 | Holdout h=22 |
|---|---|---|---|---|---|---|
| HAR | +0.8% | +3.2% | +12.6% | +3.2% | +9.3% | +20.0% |
| Ridge | +1.5% | +3.5% | +10.7% | +3.4% | +9.8% | +19.9% |
| Neural | +0.2% | +1.6% | +9.4% | +3.9% | +8.8% | +17.3% |

What this shows:

1. **Implied vol is forecastable beyond a random walk**, mostly at 5 and 22
   days and mostly at the short end of the curve. At 1 day the gains are small (under 6%).
2. **The neural network does not beat HAR.** It is statistically
   indistinguishable at 1 day and significantly worse at 22 days on all four
   tenors (DM p < 0.05). This held in both periods. In the holdout the network
   was slightly ahead at 1 day (+3.9% vs +3.2% mean R²), which is too small to
   call an edge. Eight network variants were tried on the development period
   (see [`reports/dev/`](reports/dev/)). None beat HAR there either, and the
   best one was frozen, not re-tuned, after the holdout was seen.
3. **The edge lives in stress.** In backwardation (VIX above VIX3M) the 22-day
   R² is about 40% for every model. In calm contango markets with the VIX at or
   below 25 it drops to 5 to 9%. Most of the signal is mean reversion after
   spikes, which a linear model captures well.
4. **2020 was the worst year** for every model at 1 and 5 days: no model built
   from past prices anticipated the March shock.

The honest conclusion: on 15 years of free daily term-structure data, a
well-specified HAR is the model to beat, and this network does not beat it. The
case for a neural model rests on the full surface (skew and curvature
dynamics), where the data is still accumulating. See
[limitations](#limitations).

**Surface pipeline check (2026-11-27 SPX snapshot).** 42 expiries and 8,337
out-of-the-money quotes fitted. The median SVI fit error was 0.39 vol points,
with no butterfly-arbitrage violations. Calendar-arbitrage flags appeared on 6
of 41 adjacent expiry pairs inside the 10-delta range, mostly between weeklies
only a few days apart.

## Seeing it: app, notebook, results page

There are three ways to look at the project, all fed by the same package code:

- **Streamlit app**, live at [neuralvol.streamlit.app](https://neuralvol.streamlit.app/)
  or locally with `make app`, entry point [`streamlit_app.py`](streamlit_app.py)).
  Its home page is the results page: headline findings, the 3D SPX surface, a
  forecast explorer, and model tables that switch between the full sample, the
  development period and the holdout. On each start it downloads fresh CBOE,
  FRED and Yahoo data and takes an option snapshot if none is stored. The
  forecasts come from the last backtest, saved in `reports/forecasts/`. The
  second page, *Dashboard* (tab at the top), has the interactive views: the surface with a
  snapshot-date slider, the term structure, forecasts with rolling error
  ratios, and model metrics.
- **Research notebook** ([`notebooks/research_walkthrough.ipynb`](notebooks/research_walkthrough.ipynb)):
  the study as a narrative, from data and surface fitting through features,
  models and results to conclusions. It calls the package for every step and
  holds no logic of its own, so it can't drift from the pipeline. It renders
  on GitHub with outputs.
- **Static results page** (`make web`): the same page as the app's home view,
  written as one self-contained HTML file in `web/build/` from the template
  [`web/results_page.html`](web/results_page.html).

### App tour

Screenshots from the app as it runs today. Every chart in the app is
interactive: hover for values, drag to rotate the surface, and use the
buttons to change tenor, horizon and period.

**Results page.** The top of the page states the sample, the out-of-sample
window and the holdout date, then the three findings of the backtest in plain
words.

![Results page header and findings](docs/images/app-overview.png)

**Today's SPX volatility surface.** Each expiry of the latest SPX option
snapshot is fitted with SVI and drawn as a 3D surface over moneyness and days
to expiry. Drag to rotate it.

![3D SPX implied-volatility surface](docs/images/app-surface-3d.png)

**Smiles and the surface grid.** The market quotes (dots) next to the SVI fits
(lines) for a few expiries, and the surface read off at fixed tenors and
deltas.

![Volatility smiles and tenor-by-delta grid](docs/images/app-smiles-grid.png)

**Forecast explorer.** Pick a tenor and a horizon to see each model's
out-of-sample forecast against what actually happened.

![Forecast explorer](docs/images/app-forecasts.png)

**Model comparison.** Out-of-sample R² against the random walk for every
model and tenor, with Diebold-Mariano significance, the neural-vs-HAR test,
and the results split by market regime. The period buttons switch between the
full sample, the development period and the 2021+ holdout.

![Model comparison charts and tables](docs/images/app-model-comparison.png)

**Dashboard: overview.** The *Dashboard* tab has the same results as separate
views, picked from the sidebar.

![Dashboard overview](docs/images/dashboard-overview.png)

**Dashboard: vol surface.** The fitted surface with its fit-quality and
no-arbitrage checks, plus the smiles and a heatmap below it.

![Dashboard volatility surface](docs/images/dashboard-vol-surface.png)

**Dashboard: term structure.** The VIX9D/VIX/VIX3M/VIX6M curve today against a
month and a year ago, and its full history.

![Dashboard term structure](docs/images/dashboard-term-structure.png)

**Dashboard: forecasts.** Forecast against realised for any tenor, horizon,
set of models and date range, plus the rolling error ratio against the random
walk.

![Dashboard forecasts](docs/images/dashboard-forecasts.png)

**Dashboard: model comparison.** R² against the random walk for the chosen
horizon, with the full table of RMSE, MAE, R² and the Diebold-Mariano p-value
against HAR for every model and tenor.

![Dashboard model comparison](docs/images/dashboard-model-comparison.png)

### Putting the app online (Streamlit Community Cloud)

The project's own copy runs at
[neuralvol.streamlit.app](https://neuralvol.streamlit.app/) and redeploys on
every push to `main`. To run your own copy, it takes a one-time setup in your
Streamlit account (free):

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub and
   allow it to access this repository. Private repositories are supported.
2. Click **Create app**, choose this repository, branch `main`, and main file
   `streamlit_app.py`. Under advanced settings, pick Python 3.11.
3. Choose a URL (for example `spx-vol-surface.streamlit.app`) and deploy.

The cloud install uses `requirements.txt`, which leaves out PyTorch because the
app only displays saved results. Each new push to `main` redeploys the app.
The app shows charts built from CBOE and Yahoo data. If you make it public,
the data stays on the server and is not offered as a download, but check the
vendors' terms first. Streamlit's sharing settings can limit the app to
viewers you invite.

The Python is plain Python 3.10+: NumPy, pandas, SciPy, scikit-learn and
PyTorch for the research, Plotly and Streamlit for the visuals.

## Method

**Targets.** For each tenor and horizon h ∈ {1, 5, 22} trading days, the
target is the change in log implied vol from the close of day t to the close
of day t+h. Working in logs keeps the targets roughly symmetric and keeps
forecast vols positive.

**Features (all known at the close of day t).** For each tenor: log level and
its 5- and 22-day means (the HAR components), 1- and 5-day changes, and the
slope against the 30-day VIX. Also: CBOE SKEW (z-scored over a trailing year),
S&P 500 5- and 22-day realized vol, the implied-minus-realized spread, and 1-
and 5-day index returns (the leverage effect).

**Models.**

| Model | Description |
|---|---|
| RandomWalk | No change. The benchmark that implied-vol forecasts most often fail to beat. |
| HAR | Corsi (2009) structure on log implied vol: daily, weekly and monthly averages of the tenor's own history. One OLS per tenor and horizon. |
| Ridge | Linear regression on the *same* features as the network, with the penalty chosen on a purged, time-ordered validation block. It isolates what non-linearity adds beyond a richer information set. |
| Neural | An ensemble of five small MLPs (32-16 hidden units, GELU, dropout 0.2, weight decay 1e-3) trained jointly on all tenors and horizons. They learn the *residuals* of an in-sample HAR fit, so the network starts from the strongest simple benchmark. Unobservable targets are masked out of the loss, and training early-stops on a purged, time-ordered validation block. |

**Walk-forward protocol.** The first forecast uses three years of training
data (756 trading days). Every model is refitted every 21 trading days on an
expanding window and then forecasts the next 21 days, using only that day's
features. A training row's target for horizon h is used only if day t+h is on
or before the refit date. Anything later is masked, never filled. The same
purging applies inside the validation split used for early stopping and ridge
penalty selection. Tests in `tests/test_walkforward.py` check this: changing
any data after a date must leave every earlier forecast unchanged.

**Development and holdout periods.** Every design choice (features, network
size, regularization, the HAR-residual structure) was made by looking only at
out-of-sample results *before 2021-01-01*. `scripts/dev_tune.py` truncates
the data at that date and is kept as a record of every variant tried.
2021 onwards is reported separately as the holdout. One disclosure: an early
quick-mode smoke run of the whole pipeline, with a different, under-trained
network configuration, printed full-period numbers before this protocol was
set up. No design choice was based on it.

**Evaluation.** The tables report RMSE and MAE of log-vol changes, out-of-sample
R² relative to the random walk, and QLIKE (Patton 2011) on implied variance.
Significance comes from Diebold-Mariano tests with the Harvey-Leybourne-Newbold
small-sample correction and a Newey-West variance with lag h−1 for the overlap
of multi-day forecasts. Calendar-year R² shows whether any edge is stable or
comes from a few episodes.

**Surface construction (yfinance snapshots).**
1. Keep two-sided quotes with a relative spread ≤ 50% and 7 to 730 days to
   expiry. When AM-settled SPX and PM-settled SPXW share an expiry date, keep
   only SPXW.
2. Per expiry, discount at the FRED Treasury curve: 1M/3M/6M/1Y/2Y
   constant-maturity yields, converted from bond-equivalent to continuous
   compounding, interpolated linearly, using the last print on or before the
   quote date. The forward comes from put-call parity on the five strikes
   nearest the money.
3. Compute Black-76 implied vols with a bisection solver from out-of-the-money
   mid prices. Yahoo's own IV field is stored but never used.
4. Fit a raw SVI smile per expiry (multi-start bounded least squares). Check
   butterfly arbitrage with Gatheral's g(k) ≥ 0 over the quoted range, and
   calendar arbitrage between adjacent expiries.
5. Sample a grid: 30/60/91/182/365 days × {10Δ put, 25Δ put, ATM-forward,
   25Δ call, 10Δ call}, interpolating total variance linearly in maturity with
   no extrapolation.

## Data

| Source | What | Used for | Notes |
|---|---|---|---|
| CBOE (free CSV) | VIX9D, VIX, VIX3M, VIX6M, SKEW daily history | Term-structure study | VIX9D starts 2011-01-04, so the joint sample does too |
| Yahoo Finance via `yfinance` | S&P 500 daily closes; current SPX option chain | Realized-vol features; daily surface snapshots | Unofficial API; may change or rate-limit |
| FRED | DGS1MO, DGS3MO, DGS6MO, DGS1, DGS2 | Discount factors for implied vols | Published with ~1-day lag; last available print used |

Downloaded data is cached under `data/` and git-ignored. Vendor terms
generally allow personal research use but not redistribution, so keep the
`data-snapshots` branch in a private repository.

## Repository layout

```
configs/default.toml        every research parameter
src/nvsf/
  data/                     vendor-neutral interfaces + CBOE, FRED, Yahoo implementations, local cache
  surface/                  Black-76, implied vols, FRED discount curve, SVI, surface builder
  features.py               features and targets (look-ahead-safe)
  models/                   RandomWalk, HAR, Ridge, Neural behind one Forecaster interface
  evaluation/               walk-forward engine, metrics and DM tests, report writer
  viz.py, results.py        Plotly figures and result loaders shared by dashboard, notebook and page
  pipeline.py, cli.py       the `nvsf` command
streamlit_app.py            Streamlit app (results page); views/ holds the dashboard page
notebooks/                  research walkthrough (narrative, calls the package)
web/results_page.html       results page template (filled by src/nvsf/webpage.py)
reports/forecasts/          saved walk-forward forecasts used by the app and report
scripts/dev_tune.py         development-period model selection (record of variants tried)
scripts/build_results_page.py  writes the self-contained results page
tests/                      offline tests on synthetic data, incl. leakage tests
reports/RESULTS.md          generated results (tables + figures)
```

## Limitations

- **Not a trading strategy.** This measures forecast accuracy. It has no
  positions, costs, margin or capacity. VIX indices aren't directly tradable:
  VIX futures, VIX options and SPX variance trade at a basis to them, with roll
  costs. A forecast edge in the index doesn't guarantee a profit in any
  instrument.
- **One market, one free data stack.** Only S&P 500 vol is studied, from free
  end-of-day data. CBOE index methodology changes and Yahoo data errors are
  not corrected. Yahoo's API is unofficial and could change or stop.
- **Development and holdout hygiene isn't perfect.** The holdout (2021+) wasn't
  used for any design choice. However, one early quick-mode smoke run showed
  full-period numbers, and the model families themselves (HAR, ridge) are
  standard choices informed by decades of published research on this data.
- **Statistical power.** Daily vol changes are noisy. Several differences in
  the tables aren't significant. The 22-day forecasts overlap heavily, so the
  effective sample is far smaller than 3,179 days. The DM tests correct for
  this, but the calendar-year R² values are individually noisy.
- **QLIKE caveat.** Forecasts are of log vol, and the variance used in QLIKE
  is exp(2 × forecast) with no bias correction. That favours models with
  smaller error variance and slightly penalises every model in the same way.
- **Surface study not yet evaluated.** It needs about 250 daily snapshots
  (roughly a year of the scheduled workflow). Today's snapshots are
  end-of-day, not synchronised across strikes, and Yahoo's quotes for some
  far-wing strikes are stale. Per-expiry SVI doesn't enforce calendar
  no-arbitrage. An SSVI or eSSVI global fit would.
- **Survivorship and look-ahead.** Indices have no survivorship issue. Every
  feature uses closes up to day t. FRED yields are taken from the last print
  available on the quote date. Automated tests guard against look-ahead, but
  tests can't prove the absence of every subtle leak.

**Backtests do not guarantee live performance.** Use at your own risk.

## Extending it

- **Paid option data (ThetaData, Polygon, ORATS).** Implement
  `OptionChainSource.fetch_chain` in `src/nvsf/data/` so it returns the
  standard schema (`CHAIN_COLUMNS` in `data/base.py`), then register it in
  `data/registry.py`. With historical chains, the surface study can run on
  years of data right away instead of waiting for snapshots to accumulate.
- **New models.** Subclass `Forecaster` (`fit(X, Y)` with NaN-masked targets,
  and `predict(X)`), then add it to `pipeline.model_factories`. It is
  evaluated with the same walk-forward, metrics and report.
- **API / database.** Results are plain CSV files under `data/` and `reports/`.
  If you need to serve forecasts to other tools, a thin FastAPI layer over
  `nvsf.results` would do it. It is left out to keep the research core small.
- **Trading layer.** A natural next step is to turn forecasts into VIX-futures
  or SPX-variance positions, with realistic costs and roll handling. It is
  deliberately not included here: free sources don't provide reliable
  historical futures or option prices to cost such a strategy honestly.

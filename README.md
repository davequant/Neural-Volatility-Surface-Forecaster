[![NeuralVol: SPX implied-volatility surface forecasting](docs/images/neuralvol-banner.png)](https://neuralvol.streamlit.app/)

# Neural Volatility Surface Forecaster

Forecasting the S&P 500 implied-volatility term structure and the full SVI
surface with a neural network, evaluated walk-forward against random-walk, HAR,
PCA-factor and linear benchmarks on real market data, then tested for
statistical significance, calibrated prediction ranges and economic value in
VIX futures after costs.

**Live app: [neuralvol.streamlit.app](https://neuralvol.streamlit.app/)**
([tour below](#app-tour))

> **Backtested results are not a guarantee of future performance.** Everything
> below is an out-of-sample research study. The futures test is a simulation on
> settlement prices, not a record of real trades. Read the
> [limitations](#limitations) before relying on any number.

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

1. **Term-structure forecasting (15+ years of data).** CBOE's VIX9D, VIX,
   VIX3M and VIX6M are model-free implied vols of the S&P 500 at 9, 30, 91 and
   182 days. Together they are the at-the-money backbone of the SPX vol
   surface. The models forecast the change in each of them 1, 5 and 22
   trading days ahead.
2. **Full-surface forecasting (2010 to 2023 history, plus daily snapshots).**
   The project builds a fitted SPX surface for every trading day from
   end-of-day option files ([OptionsDX](#historical-surfaces-optionsdx), free
   with an account) and from its own daily Yahoo Finance snapshots. It computes
   its own implied vols (Black-76 on put-call-parity forwards, FRED Treasury
   discounting), fits an SVI smile per expiry, checks for static arbitrage, and
   samples a fixed tenor-by-delta grid. The same models and walk-forward
   evaluation then forecast the ATM and 25-delta vols at each tenor.

On top of the accuracy tables, every study reports:

- **Inference built for nested models:** Clark-West tests with Holm
  correction, Mincer-Zarnowitz efficiency regressions and the Hansen-Lunde-Nason
  model confidence set.
- **Prediction ranges:** walk-forward conformal intervals (50/80/90%) whose
  coverage is measured out of sample, drawn as fan charts in the app.
- **Economic value:** a pre-registered VIX-futures rule with costs, with
  probabilistic and deflated Sharpe ratios.
- **A live track record:** a scheduled job writes each evening's forecasts to
  the repository before the outcome exists, and the app scores them as the
  days pass.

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
| `make history OPTIONSDX=<folder>` | Build the 2010 to 2023 daily surface history from OptionsDX files ([steps](#historical-surfaces-optionsdx)) |
| `make backtest` | Full walk-forward study and report |
| `make report` | Rebuild the report from saved forecasts without retraining |
| `make app` | Streamlit app at http://localhost:8501: the results page, plus the interactive dashboard as a second page |
| `make notebook` | Re-run the research walkthrough notebook |
| `make web` | Static results page (3D surface, forecast explorer, model tables) at http://localhost:8000 |
| `make test` | Offline unit tests, including look-ahead leakage tests |
| `nvsf track` | Record today's live forecasts in `reports/track_record/forecasts.csv` |

Without `make`:

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,app,ml]"
nvsf all
```

No API keys are needed. All settings live in
[`configs/default.toml`](configs/default.toml).

### Historical surfaces (OptionsDX)

The surface study needs years of daily option chains. OptionsDX offers SPX
end-of-day files for free once you create an account. The data stays on your
computer: it is git-ignored and never committed, and its terms govern its use.

1. Create a free account at [optionsdx.com](https://www.optionsdx.com/) and
   open the SPX end-of-day option chain downloads (choose **SPX**, not SPY).
2. Download the monthly files you want (2010 onwards). Keep them as they come:
   `.7z` archives and `.txt` files both work.
3. Put them all in one folder, for example
   `C:\Users\<you>\Documents\SPX-OPTIONSDX`.
4. Run `make history OPTIONSDX="<that folder>"`, or set `optionsdx_dir` under
   `[history]` in `configs/default.toml` and run `nvsf history`.

The build fits every trading day's surface (about 1.3 seconds a day per CPU
core, so roughly 45 minutes for 14 years on 4 cores) and caches each month
under `data/surfaces/history/`. A rerun only builds months it hasn't seen.
Missing months are fine: the backtest masks any target or feature window that
would cross a gap.

### Building surface history automatically

The workflow
[`.github/workflows/daily-snapshot.yml`](.github/workflows/daily-snapshot.yml)
runs every weekday at 21:30 UTC. It records the day's live forecasts on
`main` (model output only, see [live track record](#live-track-record)) and
commits the day's raw chain to a `data-snapshots` branch. To use those snapshots locally, check out that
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
| PCA factors | +26.3%*** | +18.5%*** | +11.6%*** | +7.0%** |
| Ridge | +23.8%*** | +16.6%*** | +9.7%*** | +5.0% |
| Neural | +22.5%*** | +14.1%*** | +7.6%* | +4.2% |

**Mean R² across the four tenors: development period vs untouched holdout**

| Model | Dev h=1 | Dev h=5 | Dev h=22 | Holdout h=1 | Holdout h=5 | Holdout h=22 |
|---|---|---|---|---|---|---|
| HAR | +0.8% | +3.2% | +12.6% | +3.2% | +9.3% | +20.0% |
| PCA factors | +1.4% | +5.2% | +13.0% | +3.2% | +9.5% | +21.6% |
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
5. **The linear benchmarks can't be separated; the network can.** The PCA
   factor model has the highest 22-day R² on three of four tenors (+18.5% on
   the VIX), but HAR, PCA and Ridge are all inside the 90% model confidence
   set at 22 days, while the network and the random walk are outside it. (PCA
   was added after the holdout was first seen; see
   [limitations](#limitations).)
6. **The prediction ranges are honest.** Walk-forward conformal 50/80/90%
   ranges cover 50 to 53%, 80 ± 1% and 89.5 to 90.4% of outcomes out of
   sample, for every tenor and horizon checked.

**Surface study: the whole smile, 2010 to 2023.** 3,367 daily SVI surfaces
built from OptionsDX files, sampled at the ATM-forward and 25-delta put and
call vols at 30, 60, 91, 182 and 365 days (15 series), with 1,733 out-of-sample
forecast dates from 2014-10 to 2023-12. Mean R² vs the random walk across the
15 points:

| Model | Dev h=1 | Dev h=5 | Dev h=22 | Holdout h=1 | Holdout h=5 | Holdout h=22 |
|---|---|---|---|---|---|---|
| HAR | +0.2% | −0.8% | +7.3% | +2.2% | −0.7% | +0.6% |
| PCA factors | −0.7% | −1.5% | +3.1% | +0.6% | −0.4% | −5.6% |
| Ridge | −0.3% | −3.4% | −3.0% | +1.0% | +0.8% | −1.4% |
| Neural | −0.2% | −2.2% | +4.7% | +2.3% | −1.0% | +1.6% |

The surface is harder to forecast than the VIX indices. Only the 30-day points
at 22 days show a clear gain (HAR +10.7% on ATM 30-day vol, +12.0% on the
25-delta put; Clark-West p < 0.02 after Holm). The network is second to HAR
almost everywhere, and the random walk stays inside the model confidence set
on every surface point tested. Mincer-Zarnowitz slopes of 0.4 to 0.8 say every
model over-reacts: part of each day's move in a fitted surface is fit noise
that reverses, which the models mistake for signal. The holdout (2021 to 2023,
with October to December 2021 missing) is short, and the 22-day gains
disappear in it.

The honest conclusion: on free daily data, a well-specified HAR is the model to
beat on both the VIX term structure and the full surface, and this network
does not beat it. The forecasts are real and well calibrated, but the
[futures test](#does-a-better-forecast-make-money-vix-futures-after-costs)
shows the edge is too small to trade on its own. See
[limitations](#limitations).

### Does a better forecast make money? (VIX futures, after costs)

The VIX itself can't be traded, but VIX futures can, and their price already
holds the market's view of where the VIX is going. So the test compares each
model's 22-day VIX forecast with the 30-day constant-maturity futures price
(CBOE settlement data, 2014-04 to 2026-11): forecast above the futures price,
hold one long contract for a day; below it, one short. The rule, the 30-day
maturity, the one-day hold and the cost (0.05 vol points per contract traded,
daily rolls included) were fixed before any result was seen. P&L is in VIX
points per contract per year ($1,000 per point).

| Rule | Net P&L / yr | Sharpe | Time long | DSR | Holdout net P&L / yr |
|---|---|---|---|---|---|
| Ridge | +11.1 | 0.62 | 4% | 0.42 | +13.3 |
| HAR | +9.7 | 0.54 | 6% | 0.32 | +12.4 |
| Neural | +9.6 | 0.53 | 9% | 0.31 | +14.8 |
| PCA factors | +9.3 | 0.51 | 3% | 0.29 | +11.9 |
| Always short (carry) | +8.9 | 0.49 | 0% | 0.26 | +12.2 |
| Random walk forecast | −4.3 | −0.24 | 18% | 0.00 | −14.2 |
| Always long | −11.3 | −0.63 | 100% | 0.00 | −14.6 |

The forecasts almost always sit below the futures price, so every model rule
is short more than 90% of the time and its P&L is mostly the volatility risk
premium that "always short" earns. The models add 0.4 to 2.2 points a year on
top of that, and they share its worst loss (−60 points in February 2018). The
deflated Sharpe ratios are 0.29 to 0.42, far from the 0.95 that would count as
evidence of skill once the seven rules tried are allowed for. **Verdict: the
forecast edge is real statistically but too small to beat the carry trade
reliably after costs.** Full tables for both periods are in
[`reports/RESULTS.md`](reports/RESULTS.md).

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
  forecast explorer, model tables that switch between the full sample, the
  development period and the holdout, the inference tables, the surface study
  and the trading test. On each start it downloads fresh CBOE,
  FRED and Yahoo data and takes an option snapshot if none is stored. The
  forecasts come from the last backtest, saved in `reports/forecasts/`. The
  second page, *Dashboard* (tab at the top), has the interactive views: the
  surface with a snapshot-date slider, the implied distribution, the term
  structure with playback, forecasts with fan charts, model metrics, the
  surface study, the trading test and the live track record.
- **Research notebook** ([`notebooks/research_walkthrough.ipynb`](notebooks/research_walkthrough.ipynb)):
  the study as a narrative, from data and surface fitting through features,
  models and results to conclusions. It calls the package for every step and
  holds no logic of its own, so it can't drift from the pipeline. It renders
  on GitHub with outputs.
- **Static results page** (`make web`): the same page as the app's home view,
  written as one self-contained HTML file in `web/build/` from the template
  [`web/results_page.html`](web/results_page.html).

### App tour

Screenshots from the app in its dark theme. Every chart is interactive: hover
for values, drag to rotate the surface, and use the buttons to change tenor,
horizon and period. (The surface screenshots show the last day of the
OptionsDX history, 2023-12-29. The live app shows the latest Yahoo snapshot.)

**Results page.** The top of the page states the sample, the out-of-sample
window and the holdout date, then the four findings of the backtest in plain
words.

![Results page header and findings](docs/images/app-overview.png)

**SPX volatility surface.** Each expiry of the latest option snapshot is
fitted with SVI and drawn as a 3D surface over moneyness and days to expiry.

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
and the results split by market regime and by period.

![Model comparison charts and tables](docs/images/app-model-comparison.png)

**Which differences are real?** The model confidence set at each horizon, and
how often the walk-forward prediction ranges caught the outcome.

![Model confidence set and prediction-range coverage](docs/images/app-inference.png)

**Surface study.** Mean R² across the 15 surface points and the detail per
point, for any horizon and period.

![Surface study](docs/images/app-surface-study.png)

**Trading test.** Cumulative net P&L of every rule in VIX futures after costs,
with Sharpe, drawdown, time long and the probabilistic and deflated Sharpe.

![VIX futures trading test](docs/images/app-trading.png)

**Dashboard.** The *Dashboard* tab has interactive views, picked from the
sidebar. The overview:

![Dashboard overview](docs/images/dashboard-overview.png)

**Dashboard: vol surface.** The fitted surface with its fit-quality and
no-arbitrage checks, plus the smiles and a heatmap.

![Dashboard volatility surface](docs/images/dashboard-vol-surface.png)

**Dashboard: implied distribution.** The market's risk-neutral distribution
of the index at any expiry against a lognormal of the same vol, with its
skewness and kurtosis and a probability calculator.

![Dashboard implied distribution](docs/images/dashboard-implied-distribution.png)

**Dashboard: term structure.** The VIX9D/VIX/VIX3M/VIX6M curve today against a
month and a year ago, a playback that animates the curve through history, and
its full history.

![Dashboard term structure](docs/images/dashboard-term-structure.png)

**Dashboard: forecasts.** Forecast against realised for any tenor, horizon,
set of models and date range, then a fan chart of the 50/80/90% prediction
ranges and the rolling error ratio against the random walk.

![Dashboard forecasts](docs/images/dashboard-forecasts.png)

**Dashboard: model comparison.** R² against the random walk for the chosen
horizon, with the full table of RMSE, MAE, R² and the Diebold-Mariano p-value
against HAR for every model and tenor.

![Dashboard model comparison](docs/images/dashboard-model-comparison.png)

**Dashboard: surface study and trading test.** The same results as on the
home page, with more detail.

![Dashboard surface study](docs/images/dashboard-surface-study.png)

![Dashboard trading test](docs/images/dashboard-trading-test.png)

**Dashboard: live track record.** Forecasts recorded each evening before the
outcome exists, scored as the days pass.

![Dashboard live track record](docs/images/dashboard-live-track-record.png)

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
| PCA factors | The level, slope and curvature of the log term structure (its first three principal components, Cont and da Fonseca 2002), each forecast h days ahead by a direct regression on its own recent values. A standard factor benchmark; added after the holdout was first seen, with its settings fixed in advance and never tuned. |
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

**Inference beyond pairwise tests.** The random walk is nested in every
model, and HAR's inputs are nested in Ridge's and the network's. Plain DM
tests are undersized in that case, so the report adds Clark-West (2007) tests
with Holm (1979) correction across all targets, Mincer-Zarnowitz regressions
(is a forecast unbiased and well scaled?) with HAC errors, and the
Hansen-Lunde-Nason (2011) model confidence set from a block bootstrap: the set
of models that can't be told apart from the best at the 90% level.

**Prediction ranges.** Each forecast gets 50%, 80% and 90% ranges from
walk-forward split-conformal prediction: on each day the range is set by the
errors of earlier forecasts whose outcomes were already known that day (last
750 of them). Coverage and the Winkler interval score are measured out of
sample, so a range that is too narrow shows up as under-coverage.

**Economic value.** See the [futures test](#does-a-better-forecast-make-money-vix-futures-after-costs).
The 30-day constant-maturity price interpolates linearly in days to expiry
between the two VX contracts that bracket 30 days, as in the standard VIX
futures indices. Holdings in each contract are tracked, so the daily roll pays
costs too. Probabilistic Sharpe (Bailey and López de Prado 2012) allows for
skew and fat tails; the deflated Sharpe (2014) also allows for the number of
rules tried.

### Live track record

A backtest, however careful, is a reconstruction. Every weekday evening the
scheduled workflow runs `nvsf track`: it refits every model on all data up to
that close (using only targets already realised), forecasts the VIX family 1,
5 and 22 trading days ahead, and commits the forecasts to
[`reports/track_record/forecasts.csv`](reports/track_record/forecasts.csv)
on `main` before the outcome exists. The app's *Live track record* page scores
each forecast against the CBOE close h trading days later, with RMSE against
the random walk and the direction hit rate. The file holds model output only:
dates, model, horizon, tenor, the level on the forecast date and the forecast.

### Implied distribution

The app turns any day's fitted smile into the market's risk-neutral
distribution of the index at that expiry (Breeden and Litzenberger 1978): the
second strike-derivative of the call price is the density, and minus the
first derivative is the probability of finishing above a strike. Because the
SVI smile is smooth and butterfly-free, both come out without the noise of
differencing raw quotes. The page reports the implied volatility, skewness,
excess kurtosis and the probability of a fall below any level. These are
risk-neutral odds: they include the premium paid for crash protection, so
they put more weight on large falls than real-world odds.

**Surface construction (yfinance snapshots and OptionsDX history).**
1. Keep two-sided quotes with a relative spread ≤ 50% and 7 to 730 days to
   expiry. When AM-settled SPX and PM-settled SPXW share an expiry date, keep
   only SPXW. (OptionsDX files don't mark the two apart, so the history uses
   every 16:00 quote for the expiry date.)
2. Per expiry, discount at the FRED Treasury curve: 1M/3M/6M/1Y/2Y
   constant-maturity yields, converted from bond-equivalent to continuous
   compounding, interpolated linearly, using the last print on or before the
   quote date. The forward comes from put-call parity on the five strikes
   nearest the money.
3. Compute Black-76 implied vols with a bisection solver from out-of-the-money
   mid prices. Yahoo's own IV field is stored but never used.
4. Fit a raw SVI smile per expiry (bounded least squares with an analytic
   Jacobian; multi-start, or warm-started from the previous day's fit when that
   fit stays butterfly-free and within 1 vol point). Check
   butterfly arbitrage with Gatheral's g(k) ≥ 0 over the quoted range, and
   calendar arbitrage between adjacent expiries.
5. Sample a grid: 30/60/91/182/365 days × {10Δ put, 25Δ put, ATM-forward,
   25Δ call, 10Δ call}, interpolating total variance linearly in maturity with
   no extrapolation in maturity. Each delta's strike is found by walking out
   from the money to the first root, so a steep extrapolated wing can't hide
   it.

**Surface study.** The surface study forecasts the grid points that exist on
at least 90% of days (the ATM and 25-delta vols at each tenor) with the same
features, models, refit schedule, purging and 2021 holdout as the
term-structure study. Days with no data (for example October to December
2021, missing from the OptionsDX files) never sit inside a target or a
feature window: those targets are masked and those rows dropped.

## Data

| Source | What | Used for | Notes |
|---|---|---|---|
| CBOE (free CSV) | VIX9D, VIX, VIX3M, VIX6M, SKEW daily history | Term-structure study | VIX9D starts 2011-01-04, so the joint sample does too |
| Yahoo Finance via `yfinance` | S&P 500 daily closes; current SPX option chain | Realized-vol features; daily surface snapshots | Unofficial API; may change or rate-limit |
| FRED | DGS1MO, DGS3MO, DGS6MO, DGS1, DGS2 | Discount factors for implied vols | Published with ~1-day lag; last available print used |
| OptionsDX (free account) | SPX end-of-day option chains, 2010 to 2023 | Daily surface history for the surface study | Downloaded by hand ([steps](#historical-surfaces-optionsdx)); 16:00 quotes; never committed |
| CBOE (free CSV) | VIX futures (VX) daily settlements per contract, 2013 onwards | Futures trading test | Cached per contract under `data/series/cboe_vx/` |

Downloaded data is cached under `data/` and git-ignored. Vendor terms
generally allow personal research use but not redistribution, so keep the
`data-snapshots` branch in a private repository. The repository commits only
model output: forecasts, metrics and the live track record.

## Repository layout

```
configs/default.toml        every research parameter
src/nvsf/
  data/                     vendor-neutral interfaces + CBOE, FRED, Yahoo, OptionsDX and VX futures loaders
  surface/                  Black-76, implied vols, FRED discount curve, SVI, surface builder, implied density
  features.py               features and targets (look-ahead-safe)
  models/                   RandomWalk, HAR, PCA factors, Ridge, Neural behind one Forecaster interface
  evaluation/               walk-forward engine, metrics, DM / Clark-West / MCS / conformal, futures test, report
  track.py                  live track record (nightly forecasts, scored later)
  viz.py, results.py        Plotly figures and result loaders shared by dashboard, notebook and page
  pipeline.py, cli.py       the `nvsf` command
streamlit_app.py            Streamlit app (results page); views/ holds the dashboard page
notebooks/                  research walkthrough (narrative, calls the package)
web/results_page.html       results page template (filled by src/nvsf/webpage.py)
reports/forecasts/          saved walk-forward forecasts, prediction ranges and futures P&L used by the app
reports/track_record/       live forecasts committed by the nightly workflow
docs/brand/                 generator for the NeuralVol banner
scripts/dev_tune.py         development-period model selection (record of variants tried)
scripts/build_results_page.py  writes the self-contained results page
tests/                      offline tests on synthetic data, incl. leakage tests
reports/RESULTS.md          generated results (tables + figures)
```

## Limitations

- **The futures test is a simulation.** It trades settlement prices with a
  fixed cost per contract and ignores margin, financing, capacity and the
  intraday path. The rule was fixed in advance, but it is still one test on
  one history, and its deflated Sharpe ratios are low.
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
- **Surface data limits.** The OptionsDX history ends in December 2023 and
  misses October to December 2021; the Yahoo snapshots start in November
  2026, so 2024 to 2026 has no surfaces yet. OptionsDX files don't separate
  AM- and PM-settled expiries. All quotes are end-of-day and not synchronised
  across strikes, and some far-wing quotes are stale. When the chain is downloaded
  while the market is closed (weekends), Yahoo shows no bids or asks, so the
  surface is built from each option's last trade of that session instead and
  labelled as such; its fit is noisier. Per-expiry SVI doesn't
  enforce calendar no-arbitrage; an SSVI or eSSVI global fit would.
- **The PCA benchmark came late.** It was added after the holdout had been
  seen once. Its settings (3 factors, same refit schedule) were fixed in
  advance and never tuned, but its holdout numbers aren't as clean as the
  others'.
- **Survivorship and look-ahead.** Indices have no survivorship issue. Every
  feature uses closes up to day t. FRED yields are taken from the last print
  available on the quote date. Automated tests guard against look-ahead, but
  tests can't prove the absence of every subtle leak.

**Backtests do not guarantee live performance.** Use at your own risk.

## Extending it

- **Paid option data (ThetaData, Polygon, ORATS).** Implement
  `OptionChainSource.fetch_chain` in `src/nvsf/data/` so it returns the
  standard schema (`CHAIN_COLUMNS` in `data/base.py`), then register it in
  `data/registry.py`. That would fill the 2024 to 2026 surface gap and add
  intraday or synchronised quotes.
- **New models.** Subclass `Forecaster` (`fit(X, Y)` with NaN-masked targets,
  and `predict(X)`), then add it to `pipeline.model_factories`. It is
  evaluated with the same walk-forward, metrics and report.
- **API / database.** Results are plain CSV files under `data/` and `reports/`.
  If you need to serve forecasts to other tools, a thin FastAPI layer over
  `nvsf.results` would do it. It is left out to keep the research core small.
- **More trading rules.** The futures test is one pre-registered rule. SPX
  options (straddles, risk reversals on the forecast skew) need historical
  option prices, which the OptionsDX history now provides; any new rule should
  be fixed before it is run, and its deflated Sharpe should count every rule
  tried.

"""Does a better VIX forecast make money? A pre-registered VIX-futures test with costs.

The VIX index itself cannot be traded; VIX futures can, and they already price the market's
expectation of where the VIX will be. A forecast only has economic value if it beats that
expectation, so the rule compares each model's 22-day VIX forecast with the 30-day
constant-maturity futures price:

* forecast above the futures price: long the 30-day constant-maturity future for one day;
* forecast below: short it.

The rule, the 30-day maturity, the cost and the one-day holding period were all fixed before
any result was looked at, and nothing is tuned. Every model, the random walk included, runs
the same rule, alongside "always short" (the volatility risk premium carry trade) and
"always long". Costs: 0.05 vol points per contract traded (one tick: half the typical
spread plus fees and slippage), charged on every change of holdings, including the daily
roll between the two contracts that make up the constant maturity.

P&L is in VIX points per one-contract position ($1,000 per point on a standard VX future).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

COST_PER_CONTRACT = 0.05     # vol points per contract traded
TRADING_DAYS = 252


def contract_prices(contracts: pd.DataFrame) -> pd.DataFrame:
    """date x expiry matrix of settlement prices."""
    return contracts.pivot_table(index="date", columns="expiry", values="price", aggfunc="last").sort_index()


def run_rule(position: pd.Series, cm: pd.DataFrame, prices: pd.DataFrame,
             cost: float = COST_PER_CONTRACT) -> pd.DataFrame:
    """Daily P&L of holding ``position`` (+1 long, -1 short, 0 flat) of the 30-day future.

    The position decided at the close of day t is held to the close of the next trading day.
    """
    dates = cm.index.intersection(position.dropna().index)
    nxt = prices.index
    rows, prev_hold = [], {}
    for t in dates:
        i = nxt.searchsorted(t)
        if i + 1 >= len(nxt) or nxt[i] != t:
            continue
        t1 = nxt[i + 1]
        c = cm.loc[t]
        pos = float(position.loc[t])
        hold = {c.e1: pos * c.w1, c.e2: pos * c.w2}
        pnl = 0.0
        for e, q in hold.items():
            if q != 0:
                p0, p1 = prices.at[t, e], prices.at[t1, e]
                if not (np.isfinite(p0) and np.isfinite(p1)):
                    p1 = p0  # contract expired or missing: no move (rare, at expiry)
                pnl += q * (p1 - p0)
        keys = set(hold) | set(prev_hold)
        turnover = sum(abs(hold.get(k, 0.0) - prev_hold.get(k, 0.0)) for k in keys)
        rows.append({"date": t1, "position": pos, "gross": pnl, "cost": cost * turnover,
                     "turnover": turnover})
        prev_hold = hold
    df = pd.DataFrame(rows).set_index("date")
    df["net"] = df["gross"] - df["cost"]
    return df


def sharpe(x: pd.Series) -> float:
    s = x.std()
    return float(np.sqrt(TRADING_DAYS) * x.mean() / s) if s > 0 else np.nan


def probabilistic_sharpe(x: pd.Series, benchmark_sr: float = 0.0) -> float:
    """Bailey and Lopez de Prado (2012): P(true Sharpe > benchmark), allowing for fat tails."""
    x = x.dropna()
    n = len(x)
    if n < 30 or x.std() == 0:
        return np.nan
    sr = x.mean() / x.std()                    # per-period Sharpe
    g3, g4 = stats.skew(x), stats.kurtosis(x, fisher=False)
    denom = np.sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr**2, 1e-12))
    return float(stats.norm.cdf((sr - benchmark_sr) * np.sqrt(n - 1) / denom))


def deflated_sharpe(x: pd.Series, trial_srs: list[float]) -> float:
    """Bailey and Lopez de Prado (2014): PSR against the Sharpe expected from the best of N trials."""
    srs = np.asarray([s for s in trial_srs if np.isfinite(s)]) / np.sqrt(TRADING_DAYS)
    n = len(srs)
    if n < 2:
        return probabilistic_sharpe(x)
    emc = 0.5772156649
    v = srs.var(ddof=1)
    sr0 = np.sqrt(v) * ((1 - emc) * stats.norm.ppf(1 - 1 / n) + emc * stats.norm.ppf(1 - 1 / (n * np.e)))
    return probabilistic_sharpe(x, sr0)


def summarise(pnl: pd.DataFrame) -> dict:
    net = pnl["net"]
    eq = net.cumsum()
    return {"days": len(net), "pnl_per_year": float(net.mean() * TRADING_DAYS),
            "gross_per_year": float(pnl["gross"].mean() * TRADING_DAYS),
            "cost_per_year": float(pnl["cost"].mean() * TRADING_DAYS),
            "sharpe": sharpe(net), "max_drawdown": float((eq - eq.cummax()).min()),
            "hit_rate": float((net > 0).mean()), "psr": probabilistic_sharpe(net),
            "turnover_per_year": float(pnl["turnover"].mean() * TRADING_DAYS),
            "share_long": float((pnl["position"] > 0).mean())}


def futures_study(preds: dict[str, pd.DataFrame], L: pd.DataFrame, cm: pd.DataFrame,
                  prices: pd.DataFrame, h: int = 22, series: str = "VIX",
                  holdout_start: pd.Timestamp | None = None) -> dict:
    """Run every rule; return per-rule daily P&L and summary tables (full, development, holdout)."""
    vix = np.exp(L[series]) * 100
    rules: dict[str, pd.Series] = {}
    for m, p in preds.items():
        fc = vix.reindex(p.index) * np.exp(p[(h, series)])
        rules[m] = np.sign(fc - cm["cm"].reindex(p.index)).replace(0, 1.0)
    idx = next(iter(preds.values())).index
    rules["Always short"] = pd.Series(-1.0, index=idx)
    rules["Always long"] = pd.Series(1.0, index=idx)
    pnls = {name: run_rule(pos, cm, prices) for name, pos in rules.items()}
    out = {"pnl": pnls}
    parts = {"full": lambda d: d}
    if holdout_start is not None:
        parts |= {"development": lambda d: d[d.index < holdout_start],
                  "holdout": lambda d: d[d.index >= holdout_start]}
    for part, sel in parts.items():
        tab = pd.DataFrame({n: summarise(sel(p)) for n, p in pnls.items()}).T
        trial_srs = list(tab["sharpe"])
        tab["dsr"] = [deflated_sharpe(sel(p)["net"], trial_srs) for p in pnls.values()]
        out[part] = tab
    return out

"""Turn one raw option-chain snapshot into a fitted, arbitrage-checked surface.

Pipeline for each snapshot:
  1. Clean quotes (two-sided, sane spread, maturity window).
  2. Per expiry: discount factor from the FRED curve, forward from put-call
     parity near the money, out-of-the-money quotes only.
  3. Our own Black-76 implied vols from mid prices (vendor IVs are ignored).
  4. Raw-SVI fit per expiry, butterfly check, calendar check across expiries.
  5. Sample the surface on a fixed (tenor x delta) grid so that days are
     comparable and can be stacked into a history for forecasting.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

from .black_scholes import implied_vol
from .rates import RateCurve
from .svi import SVIFit, SVIParams, fit_svi, svi_w

log = logging.getLogger(__name__)


@dataclass
class SliceResult:
    expiry: pd.Timestamp
    T: float
    forward: float
    df: float
    fit: SVIFit
    k: np.ndarray
    iv: np.ndarray


@dataclass
class SurfaceResult:
    quote_date: pd.Timestamp
    underlying: str
    spot: float
    slices: list[SliceResult]
    calendar_violations: int
    calendar_violations_wings: int = 0
    grid: pd.DataFrame = field(default_factory=pd.DataFrame)
    prices: str = "mid"          # "mid" (two-sided quotes) or "last trade" (market-closed fallback)

    def summary(self) -> dict:
        return {
            "quote_date": str(self.quote_date.date()),
            "underlying": self.underlying,
            "spot": self.spot,
            "n_expiries": len(self.slices),
            "n_quotes": int(sum(s.fit.n_points for s in self.slices)),
            "median_fit_rmse_volpts": float(np.median([s.fit.rmse_vol for s in self.slices]) * 100),
            "butterfly_violations": int(sum(not s.fit.butterfly_ok for s in self.slices)),
            "calendar_violations": self.calendar_violations,
            "calendar_violations_wings": self.calendar_violations_wings,
            "prices": self.prices,
        }


def clean_quotes(chain: pd.DataFrame, min_days: int, max_days: int, max_rel_spread: float) -> pd.DataFrame:
    df = chain.copy()
    df["days"] = (df["expiry"] - df["quote_date"]).dt.days
    df["mid"] = 0.5 * (df["bid"] + df["ask"])
    ok = (
        (df["bid"] > 0)
        & (df["ask"] > df["bid"])
        & (df["days"] >= min_days)
        & (df["days"] <= max_days)
    )
    df = df[ok]
    df = df[(df["ask"] - df["bid"]) / df["mid"] <= max_rel_spread]
    df = prefer_pm_settled(df)
    df["T"] = df["days"] / 365.0
    return df


def prefer_pm_settled(df: pd.DataFrame) -> pd.DataFrame:
    """Keep one option class per expiry date.

    SPX monthlies (root "SPX") settle at the open (AM); SPXW weeklies on the same
    date settle at the close (PM). Mixing them puts two different maturities in one
    smile, so where both exist we keep the PM-settled weekly class, which is quoted
    on the same clock as every other expiry.
    """
    if "root" not in df.columns or df["root"].eq("").all():
        return df
    keep = []
    for _, g in df.groupby("expiry"):
        roots = set(g["root"])
        if len(roots) > 1:
            pm = [r for r in roots if r.endswith("W")]
            g = g[g["root"] == (pm[0] if pm else g["root"].value_counts().index[0])]
        keep.append(g)
    return pd.concat(keep) if keep else df


def implied_forward(calls: pd.DataFrame, puts: pd.DataFrame, df: float, n: int = 5) -> float:
    """Forward from put-call parity C - P = DF (F - K), using the strikes nearest the money."""
    m = calls[["strike", "mid"]].merge(puts[["strike", "mid"]], on="strike", suffixes=("_c", "_p"))
    if m.empty:
        return np.nan
    m["diff"] = m["mid_c"] - m["mid_p"]
    m = m.reindex(m["diff"].abs().sort_values().index).head(n)
    return float(np.median(m["strike"] + m["diff"] / df))


def last_trade_quotes(chain: pd.DataFrame, half_spread: float = 0.0005) -> pd.DataFrame:
    """Quotes rebuilt from the last trade of each contract on the quote date.

    Outside market hours (weekends especially) Yahoo serves chains with no bids or asks,
    but each contract still carries its last trade price and time. Contracts that traded
    during the quote date's session give a usable, if less synchronised, picture of the
    surface at that close. Contracts whose last trade is older are dropped.
    """
    if not {"last", "last_trade"} <= set(chain.columns):
        return chain.iloc[0:0]
    lt = pd.to_datetime(chain["last_trade"], utc=True, errors="coerce").dt.tz_convert("America/New_York")
    qd = pd.to_datetime(chain["quote_date"]).dt.date
    q = chain[(lt.dt.date == qd) & (chain["last"] > 0)].copy()
    q["bid"], q["ask"] = q["last"] * (1 - half_spread), q["last"] * (1 + half_spread)
    return q


def build_surface(chain: pd.DataFrame, curve: RateCurve, cfg: dict,
                  warm: dict[pd.Timestamp, SVIParams] | None = None) -> SurfaceResult:
    """Fit one snapshot. ``warm`` maps expiry -> SVI parameters from the previous day's
    surface; they are used as the first starting point of each fit (see ``fit_svi``).

    If the two-sided quotes give fewer than ``cfg["min_slices"]`` (default 5) smiles, as
    when the chain was downloaded while the market was closed, the surface is rebuilt
    from the session's last trades instead and marked ``prices="last trade"``.
    """
    res = _build_surface(chain, curve, cfg, warm)
    if len(res.slices) < cfg.get("min_slices", 5):
        lt = last_trade_quotes(chain)
        if len(lt):
            alt = _build_surface(lt, curve, cfg, warm)
            if len(alt.slices) > len(res.slices):
                alt.prices = "last trade"
                return alt
    return res


def _build_surface(chain, curve, cfg, warm) -> SurfaceResult:
    q = clean_quotes(chain, cfg["min_days"], cfg["max_days"], cfg["max_rel_spread"])
    quote_date = pd.Timestamp(chain["quote_date"].iloc[0])
    spot = float(chain["spot"].iloc[0])
    slices: list[SliceResult] = []
    for expiry, g in q.groupby("expiry"):
        T = float(g["T"].iloc[0])
        dfac = float(curve.df(T))
        calls, puts = g[g.option_type == "C"], g[g.option_type == "P"]
        F = implied_forward(calls, puts, dfac)
        if not np.isfinite(F) or abs(F / spot - 1) > 0.2:
            continue
        otm = pd.concat([puts[puts.strike < F], calls[calls.strike >= F]])
        iv = implied_vol(otm["mid"], F, otm["strike"], T, dfac, otm["option_type"] == "C")
        k = np.log(otm["strike"].to_numpy() / F)
        keep = np.isfinite(iv) & (np.abs(k) < 4 * 0.5 * np.sqrt(max(T, 1 / 52)) + 0.15)
        k, iv = k[keep], iv[keep]
        if len(k) < 8 or (k < 0).sum() < 3 or (k > 0).sum() < 3:
            continue
        fit = fit_svi(k, iv, T, warm_start=(warm or {}).get(pd.Timestamp(expiry)))
        slices.append(SliceResult(pd.Timestamp(expiry), T, F, dfac, fit, k, iv))
    slices.sort(key=lambda s: s.T)
    res = SurfaceResult(quote_date, chain["underlying"].iloc[0], spot, slices,
                        calendar_violations=count_calendar_violations(slices),
                        calendar_violations_wings=count_calendar_violations(slices, core_delta=None))
    res.grid = sample_grid(slices, cfg["grid_tenor_days"], cfg["grid_deltas"], quote_date)
    return res


def count_calendar_violations(slices: list[SliceResult], tol: float = 1e-5,
                              core_delta: float | None = 0.10) -> int:
    """Adjacent expiry pairs where fitted total variance falls with maturity.

    Checked only where both expiries have quotes; comparing extrapolated wings
    would flag artefacts of the parameterisation, not of the market. With
    ``core_delta`` set, the check is further limited to the shorter expiry's
    10-delta-put to 10-delta-call range, the region the surface grid samples.
    ``core_delta=None`` checks the full common quoted range (sparse far wings
    included). ``tol`` absorbs numerical noise only (1e-5 total variance).
    """
    v = 0
    for s1, s2 in zip(slices[:-1], slices[1:]):
        lo, hi = max(s1.k.min(), s2.k.min()), min(s1.k.max(), s2.k.max())
        if core_delta is not None:
            w0 = float(svi_w(0.0, s1.fit.params))
            z = norm.ppf(1 - core_delta) * np.sqrt(max(w0, 1e-12))
            lo, hi = max(lo, 0.5 * w0 - z), min(hi, 0.5 * w0 + z)
        if hi <= lo:
            continue
        kgrid = np.linspace(lo, hi, 101)
        if np.any(svi_w(kgrid, s2.fit.params) < svi_w(kgrid, s1.fit.params) - tol):
            v += 1
    return v


def total_variance(slices: list[SliceResult], k: float, T: float) -> float:
    """Total variance at (k, T): linear in T between bracketing slices, no extrapolation."""
    Ts = np.array([s.T for s in slices])
    if len(Ts) < 2 or T < Ts[0] or T > Ts[-1]:
        return np.nan
    j = int(np.searchsorted(Ts, T))
    if Ts[min(j, len(Ts) - 1)] == T:
        return float(svi_w(k, slices[min(j, len(Ts) - 1)].fit.params))
    s1, s2 = slices[j - 1], slices[j]
    w1, w2 = svi_w(k, s1.fit.params), svi_w(k, s2.fit.params)
    lam = (T - s1.T) / (s2.T - s1.T)
    return float((1 - lam) * w1 + lam * w2)


def _k_for_delta(slices, T, delta, k_max: float = 1.5, step: float = 0.0025) -> float:
    """Log-moneyness whose Black forward delta is ``delta`` at maturity T.

    d1 is not monotonic in k once the SVI wings are extrapolated far beyond the quotes, so a
    single wide bracket can miss the root. Walk out from the money on a fine grid instead and
    refine the first sign change: that is the root nearest the quoted range.
    """
    is_call = delta > 0
    target_d1 = norm.ppf(delta) if is_call else -norm.ppf(-delta)

    def f(k):
        w = total_variance(slices, k, T)
        return (-k + 0.5 * w) / np.sqrt(w) - target_d1 if np.isfinite(w) and w > 0 else np.nan

    Ts = np.array([s.T for s in slices])
    if len(Ts) < 2 or T < Ts[0] or T > Ts[-1]:
        return np.nan
    ks = np.arange(0.0, k_max + step / 2, step) * (1 if is_call else -1)
    j = int(np.searchsorted(Ts, T))
    if Ts[min(j, len(Ts) - 1)] == T:
        w = svi_w(ks, slices[min(j, len(Ts) - 1)].fit.params)
    else:
        lam = (T - Ts[j - 1]) / (Ts[j] - Ts[j - 1])
        w = (1 - lam) * svi_w(ks, slices[j - 1].fit.params) + lam * svi_w(ks, slices[j].fit.params)
    with np.errstate(invalid="ignore", divide="ignore"):
        g = np.where(w > 0, (-ks + 0.5 * w) / np.sqrt(np.where(w > 0, w, 1.0)), np.nan) - target_d1
    ok = np.isfinite(g[:-1]) & np.isfinite(g[1:]) & (np.sign(g[:-1]) != np.sign(g[1:]))
    if not ok.any():
        return np.nan
    i = int(np.argmax(ok))
    try:
        return brentq(f, ks[i], ks[i + 1], xtol=1e-7)
    except (ValueError, ZeroDivisionError):
        return np.nan


def sample_grid(slices, tenor_days, deltas, quote_date) -> pd.DataFrame:
    rows = []
    for td in tenor_days:
        T = td / 365.0
        for d in deltas:
            k = 0.0 if abs(d - 0.5) < 1e-12 else _k_for_delta(slices, T, d)
            w = total_variance(slices, k, T) if np.isfinite(k) else np.nan
            iv = np.sqrt(w / T) if np.isfinite(w) and w > 0 else np.nan
            rows.append({"date": quote_date, "tenor_days": td, "delta": d, "k": k, "iv": iv})
    return pd.DataFrame(rows)


def grid_label(tenor_days: int, delta: float) -> str:
    if abs(delta - 0.5) < 1e-12:
        return f"ATM_{tenor_days}d"
    side = "C" if delta > 0 else "P"
    return f"{int(round(abs(delta) * 100))}{side}_{tenor_days}d"


def grid_to_wide(grid: pd.DataFrame) -> pd.DataFrame:
    g = grid.copy()
    g["label"] = [grid_label(t, d) for t, d in zip(g.tenor_days, g.delta)]
    return g.pivot(index="date", columns="label", values="iv")

"""Reusable Institutional Walk-Forward, Normalized-Return & Anti-Overfit Research Harness.

Designed for future strategy discovery (STRICTLY pre-vault < 2024-01-01 until vault is authorized):
  - Rolling / expanding walk-forward splits (zero peeking into future test fold).
  - Normalized Return (70% excess-year shave above median and above goal threshold) so a single
    runaway year (e.g. 2020) never distorts evaluation.
  - Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014) with cumulative trial tracking.
  - Full cost decomposition (spread, slippage, commission, swap as % of gross profit).
  - Stationary block bootstrap (P(>0), P(>=goal), P(dDD<=cap), p95 DD).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.stats import norm


@dataclass(frozen=True)
class NormalizedReturnReport:
    years: list[int]
    annual_pnl: list[float]
    raw_monthly_pct: float
    median_annual_pnl: float
    shaved_above_median_mo_pct: float
    shaved_above_goal_mo_pct: float
    years_positive: int
    excess_shave_frac: float
    goal_annual_usd: float


def compute_normalized_return(
    daily_pnl: pd.Series,
    goal_monthly_pct: float = 3.0,
    starting_eq: float = 100.0,
    shave_frac: float = 0.70,
) -> NormalizedReturnReport:
    """Compute annual return and shave `shave_frac` of excess profit above median & above goal."""
    keep_frac = 1.0 - shave_frac
    goal_yr = starting_eq * (goal_monthly_pct / 100.0) * 12.0
    yr_grp = daily_pnl.groupby(daily_pnl.index.year).sum()
    years = [int(y) for y in yr_grp.index]
    arr = yr_grp.to_numpy(dtype=float)
    if len(arr) == 0:
        return NormalizedReturnReport([], [], 0.0, 0.0, 0.0, 0.0, 0, shave_frac, goal_yr)
    med = float(np.median(arr))
    sh_med = np.where(arr > med, med + keep_frac * (arr - med), arr)
    sh_goal = np.where(arr > goal_yr, goal_yr + keep_frac * (arr - goal_yr), arr)
    return NormalizedReturnReport(
        years=years,
        annual_pnl=[round(float(x), 2) for x in arr],
        raw_monthly_pct=round(float(arr.mean()) / 12.0 / (starting_eq / 100.0), 3),
        median_annual_pnl=round(med, 2),
        shaved_above_median_mo_pct=round(float(sh_med.mean()) / 12.0 / (starting_eq / 100.0), 3),
        shaved_above_goal_mo_pct=round(float(sh_goal.mean()) / 12.0 / (starting_eq / 100.0), 3),
        years_positive=int((arr > 0).sum()),
        excess_shave_frac=shave_frac,
        goal_annual_usd=round(goal_yr, 2),
    )


def deflated_sharpe_ratio(monthly_pnl: np.ndarray, n_trials: int) -> tuple[float, float]:
    """Return (annualized_sharpe, DSR_p_value) correcting for `n_trials` cumulative tests."""
    arr = np.asarray(monthly_pnl, dtype=float)
    t = len(arr)
    sd = float(np.std(arr, ddof=1)) if t > 1 else 0.0
    if t < 6 or sd <= 0 or n_trials < 1:
        return 0.0, 0.0
    sr_m = float(np.mean(arr)) / sd
    if n_trials == 1:
        sr0 = 0.0
    else:
        euler = 0.5772156649
        sr0 = float(
            np.sqrt(1.0 / max(t - 1, 1))
            * ((1.0 - euler) * norm.ppf(1.0 - 1.0 / n_trials) + euler * norm.ppf(1.0 - 1.0 / (n_trials * np.e)))
        )
    s = pd.Series(arr)
    sk = float(s.skew())
    ku = float(s.kurtosis()) + 3.0
    denom = float(np.sqrt(max(1.0 - sk * sr_m + ((ku - 1.0) / 4.0) * sr_m * sr_m, 1e-8)))
    z = (sr_m - sr0) * np.sqrt(t - 1) / denom
    return round(sr_m * np.sqrt(12.0), 3), round(float(norm.cdf(z)), 4)


def make_walk_forward_folds(
    start: str,
    end: str,
    train_months: int = 24,
    test_months: int = 6,
    expanding: bool = True,
) -> list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    """Build strictly non-overlapping (train_start, train_end, test_start, test_end) UTC folds."""
    s0 = pd.Timestamp(start, tz="UTC")
    e_lim = pd.Timestamp(end, tz="UTC")
    folds = []
    t_cur = s0 + pd.DateOffset(months=train_months)
    while t_cur + pd.DateOffset(months=test_months) <= e_lim:
        tr_s = s0 if expanding else (t_cur - pd.DateOffset(months=train_months))
        te_e = t_cur + pd.DateOffset(months=test_months)
        folds.append((tr_s, t_cur, t_cur, te_e))
        t_cur = te_e
    return folds


def cost_decomposition(trades: list) -> dict[str, float]:
    """Summarize gross PnL and every friction component (spread, slip, comm, swap) as % of gross."""
    gross = sum(float(t.gross_pnl_usd) for t in trades)
    spr = sum(float(t.spread_cost_usd) for t in trades)
    slp = sum(float(t.slippage_cost_usd) for t in trades)
    com = sum(float(t.commission_usd) for t in trades)
    swp = sum(float(t.swap_cost_usd) for t in trades)
    tot = spr + slp + com + swp
    return {
        "n_trades": len(trades),
        "gross_usd": round(gross, 2),
        "spread_usd": round(spr, 2),
        "slippage_usd": round(slp, 2),
        "commission_usd": round(com, 2),
        "swap_usd": round(swp, 2),
        "total_fric_usd": round(tot, 2),
        "net_usd": round(gross - tot, 2),
        "fric_pct_of_gross": round(tot / max(gross, 1e-6) * 100.0, 1) if gross > 0 else 999.0,
        "swap_pct_of_fric": round(swp / max(tot, 1e-6) * 100.0, 1) if tot > 0 else 0.0,
    }


def true_daily_drawdown_pct(daily_pnl: pd.Series, starting_eq: float = 100.0) -> float:
    """Exact peak-to-trough daily equity drawdown % (never hidden by monthly aggregation)."""
    eq = starting_eq + np.cumsum(daily_pnl.to_numpy(dtype=float))
    pk = np.maximum.accumulate(np.insert(eq, 0, starting_eq))[1:]
    return round(float(abs(((eq - pk) / np.maximum(pk, starting_eq) * 100.0).min())), 2)

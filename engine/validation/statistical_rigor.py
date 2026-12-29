"""Statistical rigor suite combining PDF tests & institutional anti-overfitting checks.

Includes:
- 5,000-trial random-entry coin-flip control (same-year random days + shifted calendar)
- Ordinary-day placebo control (Gotobi Fix style)
- Top-3-trades removal check (Apollo Myth #4 / Turtle Soup Trap #4)
- Deflated Sharpe Ratio (DSR) adjusted for cumulative trials
- Prop-firm fixed vs. trailing drawdown simulator (rolling starts on every trade)
- Neutral Invalidator report generator
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import norm

from engine.core_engine.position_manager import TradeRecord


def top_n_removal_check(trades: list[TradeRecord], n: int = 3) -> dict:
    """Remove best N trades and measure whether edge survives (Apollo/Turtle Soup rule)."""
    if not trades:
        return {"total_r": 0.0, "top_n_r": 0.0, "no_top_n_r": 0.0, "flipped_negative": True, "share_pct": 0.0}
    rs = sorted([t.r_multiple for t in trades], reverse=True)
    total_r = float(sum(rs))
    top_r = float(sum(rs[:n]))
    rem_r = total_r - top_r
    share = (top_r / total_r * 100.0) if total_r > 0 else 0.0
    return {
        "total_r": round(total_r, 3),
        "top_n_r": round(top_r, 3),
        "no_top_n_r": round(rem_r, 3),
        "top_n_share_pct": round(share, 2),
        "flipped_negative": bool(total_r > 0 and rem_r <= 0),
        "concentrated_warning": bool(total_r > 0 and share > 60.0),
    }


def random_entry_coin_flip(
    day_outcomes_r: np.ndarray,
    is_signal_mask: np.ndarray,
    years: Optional[np.ndarray] = None,
    n_trials: int = 5000,
    seed: int = 20260923,
) -> dict:
    """Turtle Soup Ch. 15.2 two-mode random-entry control (5,000 trials each)."""
    r = np.asarray(day_outcomes_r, dtype=float)
    mask = np.asarray(is_signal_mask, dtype=bool)
    n_sig = int(mask.sum())
    if n_sig == 0 or len(r) < n_sig:
        return {"real_r": 0.0, "same_year_median": 0.0, "same_year_p": 1.0, "shifted_median": 0.0, "shifted_p": 1.0}

    real_r = float(r[mask].sum())
    rng = np.random.default_rng(seed)

    # Mode 1: random days (stratified by calendar year if provided)
    null_sy = np.empty(n_trials, dtype=float)
    if years is not None:
        yr_arr = np.asarray(years)
        groups = []
        for y in np.unique(yr_arr):
            idx = np.flatnonzero(yr_arr == y)
            k = int(mask[idx].sum())
            if k > 0 and len(idx) >= k:
                groups.append((r[idx], k))
        for t in range(n_trials):
            s = 0.0
            for arr, k in groups:
                s += arr[rng.choice(len(arr), size=k, replace=False)].sum()
            null_sy[t] = s
    else:
        for t in range(n_trials):
            null_sy[t] = r[rng.choice(len(r), size=n_sig, replace=False)].sum()

    # Mode 2: real signal calendar circularly shifted forward (preserves signal clustering!)
    shifts = rng.integers(1, max(2, len(r) - 1), size=n_trials)
    null_sh = np.array([float(r[np.roll(mask, int(sh))].sum()) for sh in shifts], dtype=float)

    return {
        "n_signals": n_sig,
        "real_r": round(real_r, 3),
        "same_year_median": round(float(np.median(null_sy)), 3),
        "same_year_p": round(float(np.mean(null_sy >= real_r)), 4),
        "shifted_median": round(float(np.median(null_sh)), 3),
        "shifted_p": round(float(np.mean(null_sh >= real_r)), 4),
    }


def deflated_sharpe_ratio(
    returns: np.ndarray,
    n_trials: int,
    ann_factor: float = 252.0,
) -> dict:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR)."""
    x = np.asarray(returns, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10 or np.std(x, ddof=1) == 0:
        return {"sr_per_trade": 0.0, "sr_expected_max": 0.0, "dsr_prob": 0.0, "n_trials": n_trials}

    sr = float(np.mean(x) / np.std(x, ddof=1))
    # Skew & excess kurtosis
    m3 = float(np.mean(((x - np.mean(x)) / np.std(x)) ** 3))
    m4 = float(np.mean(((x - np.mean(x)) / np.std(x)) ** 4))

    nt = max(1, int(n_trials))
    if nt == 1:
        sr_star = 0.0
    else:
        euler = 0.5772156649
        sr_var = 1.0 / max(1, n - 1)
        z1 = norm.ppf(1.0 - 1.0 / nt)
        z2 = norm.ppf(1.0 - 1.0 / (nt * math.e))
        sr_star = math.sqrt(sr_var) * ((1.0 - euler) * z1 + euler * z2)

    denom_sq = max(1e-9, 1.0 - m3 * sr + ((m4 - 1.0) / 4.0) * (sr ** 2))
    stat = ((sr - sr_star) * math.sqrt(max(1, n - 1))) / math.sqrt(denom_sq)
    dsr_prob = float(norm.cdf(stat))
    return {
        "sr_per_trade": round(sr, 4),
        "sr_annualized": round(sr * math.sqrt(ann_factor), 3),
        "sr_expected_max_null": round(sr_star, 4),
        "dsr_prob": round(dsr_prob, 4),
        "n_trials": nt,
    }


def prop_firm_challenge_sim(
    r_multiples: np.ndarray,
    account_size: float = 100.0,
    target_pct: float = 10.0,
    max_loss_pct: float = 10.0,
    risk_pct_per_r: float = 1.0,
    trailing: bool = False,
) -> dict:
    """Apollo PDF §10: start a challenge on every trade in real sequence (fixed vs trailing DD)."""
    rs = np.asarray(r_multiples, dtype=float)
    n = len(rs)
    if n == 0:
        return {"challenges": 0, "passed_pct": 0.0, "blown_pct": 0.0, "open_pct": 0.0, "median_trades_to_pass": 0}

    target_usd = account_size * target_pct / 100.0
    loss_usd = account_size * max_loss_pct / 100.0
    r_usd = account_size * risk_pct_per_r / 100.0

    passed = blown = still_open = 0
    pass_lens = []
    for start in range(n):
        bal = 0.0
        peak = 0.0
        status = "open"
        for step, r in enumerate(rs[start:], start=1):
            bal += r * r_usd
            if trailing:
                peak = max(peak, bal)
                if bal <= peak - loss_usd:
                    status = "blown"
                    break
            else:
                if bal <= -loss_usd:
                    status = "blown"
                    break
            if bal >= target_usd:
                status = "passed"
                pass_lens.append(step)
                break
        if status == "passed":
            passed += 1
        elif status == "blown":
            blown += 1
        else:
            still_open += 1

    return {
        "challenges": n,
        "trailing": trailing,
        "risk_pct_per_r": risk_pct_per_r,
        "passed_pct": round(passed / n * 100.0, 2),
        "blown_pct": round(blown / n * 100.0, 2),
        "open_pct": round(still_open / n * 100.0, 2),
        "median_trades_to_pass": int(np.median(pass_lens)) if pass_lens else 0,
    }


def neutral_invalidator_report(
    strategy_name: str,
    summary_dict: dict,
    top3: dict,
    dsr: dict,
    stress_2x_pf: Optional[float] = None,
    rand_p: Optional[float] = None,
    coarser_tf_warning: bool = False,
) -> list[str]:
    """Generate honest red-flag findings trying to break the backtest."""
    flags = []
    if summary_dict.get("total_trades", 0) < 50:
        flags.append(f"LOW_SAMPLE: Only {summary_dict.get('total_trades')} trades (< 50).")
    if top3.get("flipped_negative"):
        flags.append(f"TOP3_FRAGILE: Removing top 3 trades flips total R from {top3['total_r']:+.2f} to {top3['no_top_n_r']:+.2f}.")
    elif top3.get("concentrated_warning"):
        flags.append(f"TOP3_CONCENTRATED: Top 3 trades supply {top3['top_n_share_pct']:.1f}% of net R.")
    if dsr.get("dsr_prob", 0.0) < 0.90:
        flags.append(f"DSR_LOW: Deflated Sharpe p={dsr.get('dsr_prob'):.3f} across {dsr.get('n_trials')} cumulative trials (< 0.90).")
    if stress_2x_pf is not None and stress_2x_pf < 1.0:
        flags.append(f"COST_FRAGILE: 2x cost stress drops PF to {stress_2x_pf:.3f} (< 1.00).")
    if rand_p is not None and rand_p > 0.05:
        flags.append(f"RANDOM_NULL_FAIL: Random-entry p={rand_p:.3f} (> 0.05).")
    if summary_dict.get("total_gross_pnl_usd", 0) > 0 and summary_dict.get("total_swap_usd", 0) > 0.5 * summary_dict["total_gross_pnl_usd"]:
        flags.append(
            f"SWAP_DOMINATED: Swap (${summary_dict['total_swap_usd']:,.0f}) consumes >50% of gross profit (${summary_dict['total_gross_pnl_usd']:,.0f})."
        )
    if coarser_tf_warning:
        flags.append("COARSER_TF_APPROX: Backtest ran on coarser bars than the source rule specifies.")
    if not flags:
        flags.append(f"CLEAN_SURVIVOR: {strategy_name} cleared automated Neutral Invalidator red-flag checks (still requires MT5 tick verification).")
    return flags

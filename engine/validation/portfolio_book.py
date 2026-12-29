"""Portfolio Book builder replicating Day 45 (drawdown correlation) & Day 90 (risk ladder)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from engine.core_engine.position_manager import PerformanceSummary


def build_monthly_matrix(summaries: list[PerformanceSummary]) -> pd.DataFrame:
    cols = {}
    for s in summaries:
        if s.monthly_returns:
            cols[s.strategy_name] = pd.Series(s.monthly_returns, dtype=float)
    if not cols:
        return pd.DataFrame()
    df = pd.DataFrame(cols).fillna(0.0).sort_index()
    return df


def drawdown_correlation_matrix(monthly_df: pd.DataFrame) -> pd.DataFrame:
    """Day 45 key metric: correlate UNDERWATER drawdown curves, not just raw returns."""
    if monthly_df.empty:
        return pd.DataFrame()
    dd_cols = {}
    for col in monthly_df.columns:
        eq = monthly_df[col].cumsum()
        peak = eq.cummax()
        dd_cols[col] = eq - peak  # <= 0 underwater series
    return pd.DataFrame(dd_cols).corr()


def simulate_risk_ladder(
    monthly_df: pd.DataFrame,
    risk_multipliers: dict[str, float] | None = None,
    starting_equity: float = 100.0,
) -> list[dict]:
    """Day 90 risk ladder: compare fixed-size vs compounded book across risk scales."""
    if monthly_df.empty:
        return []
    if risk_multipliers is None:
        risk_multipliers = {
            "conservative_0.25x": 0.25,
            "low_0.5x": 0.50,
            "moderate_0.75x": 0.75,
            "medium_1.0x": 1.00,
        }
    base = monthly_df.sum(axis=1)  # equal-weight sum in % of base eq
    rows = []
    for label, mult in risk_multipliers.items():
        r = base * mult / 100.0
        # Fixed base (prop firm style)
        eq_fix = starting_equity * (1.0 + np.concatenate([[0.0], np.cumsum(r.to_numpy())]))
        pk_fix = np.maximum.accumulate(eq_fix)
        dd_fix = float(np.max((pk_fix - eq_fix) / np.maximum(pk_fix, 1.0)) * 100.0)
        # Compounded (personal account style)
        eq_cmp = starting_equity * np.concatenate([[1.0], np.cumprod(np.maximum(0.01, 1.0 + r.to_numpy()))])
        pk_cmp = np.maximum.accumulate(eq_cmp)
        dd_cmp = float(np.max((pk_cmp - eq_cmp) / np.maximum(pk_cmp, 1.0)) * 100.0)
        rows.append({
            "tier": label,
            "mult": mult,
            "fixed_end_usd": round(float(eq_fix[-1]), 2),
            "fixed_ret_pct": round(float((eq_fix[-1] - starting_equity) / starting_equity * 100.0), 2),
            "fixed_max_dd_pct": round(dd_fix, 2),
            "comp_end_usd": round(float(eq_cmp[-1]), 2),
            "comp_ret_pct": round(float((eq_cmp[-1] - starting_equity) / starting_equity * 100.0), 2),
            "comp_max_dd_pct": round(dd_cmp, 2),
        })
    return rows

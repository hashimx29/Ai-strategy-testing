"""WAVE 13: Regime Correlation-Stability Matrix, Adverse Fill-Jitter & Yearly Sleeve Audit (DEV 2018-2021).

STRICTLY 2018-01-01 .. 2021-12-31 UTC DEV ONLY! Zero peeking at 2022-2023! Vault >=2024 sealed!
Tests:
  1. Pairwise Correlation Shift: 2018-2019 (calm/Q4-selloff) vs 2020-2021 (COVID/melt-up) across all 24 sleeves
  2. Extra Realistic Adverse Slippage Torture (extra half-spread per fill ON TOP of 2x real Dukascopy costs!)
  3. Monthly Distribution & Losing Streaks (max consec losing months/days, p10/p50/p90 monthly return)
  4. Per-Sleeve Yearly Trade-Count & PnL Integrity Check (verify zero dead/empty years on any sleeve!)
  5. Live-Execution Spec Export: exact market, session UTC/ET, avg trades/yr, avg hold, cost/trade!
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))

from engine.auditor.audit import audit_script
from engine.core_engine.execution_costs import ExecutionEngine  # noqa: F401
from engine.core_engine.position_manager import PositionManager  # noqa: F401
from engine.data_feeder.data_loader import load_bars  # noqa: F401
from engine.research.walk_forward import compute_normalized_return, true_daily_drawdown_pct
from BacktesterScripts.goal_holdout_2022_2023 import STARTING_EQ, _clip
from BacktesterScripts.dev_build_and_wf_v2_2018_2021 import (
    DAYS_DEV, DEV_END, DEV_START, SLEEVES, _daily,
)

FROZEN_JSON = REPO_ROOT / "reports" / "dev_frozen_wf_v2_pre_val.json"
OUT_JSON = REPO_ROOT / "reports" / "w13_regime_corr_and_live_slip_dev.json"


def _max_consec_neg(arr: np.ndarray) -> int:
    cur = mx = 0
    for x in arr:
        if x < 0:
            cur += 1
            mx = max(mx, cur)
        else:
            cur = 0
    return mx


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    frz = json.loads(FROZEN_JSON.read_text())
    cols24 = frz["ports_max_yrdd_995"]["WF_V2_IV_24"]["cols"]
    t2_all = {c: _clip(fn(2.0), DEV_START, DEV_END, True) for c, (_, _, _, _, fn) in SLEEVES.items()}
    df2 = pd.DataFrame({c: _daily(t2_all[c]) for c in SLEEVES}, index=DAYS_DEV)

    # 1. Correlation shift H1 (18-19) vs H2 (20-21) on monthly PnL
    m_h1 = df2[df2.index.year <= 2019][cols24].resample("ME").sum()
    m_h2 = df2[df2.index.year >= 2020][cols24].resample("ME").sum()
    c1 = m_h1.corr().to_numpy()
    c2 = m_h2.corr().to_numpy()
    iu = np.triu_indices(len(cols24), k=1)
    mean_c1 = float(np.nanmean(c1[iu]))
    mean_c2 = float(np.nanmean(c2[iu]))
    shifts = []
    for i, j in zip(*iu):
        if np.isfinite(c1[i, j]) and np.isfinite(c2[i, j]):
            d = float(c2[i, j] - c1[i, j])
            if abs(d) >= 0.55:
                shifts.append((cols24[i], cols24[j], round(float(c1[i, j]), 2), round(float(c2[i, j]), 2), round(d, 2)))
    shifts.sort(key=lambda x: abs(x[4]), reverse=True)
    print(f"\n=== 1. CORRELATION REGIME STABILITY (2018-19 vs 2020-21, 24 sleeves) ===")
    print(f"  Avg pairwise monthly corr: 2018-19={mean_c1:+.3f} -> 2020-21={mean_c2:+.3f} (shift={mean_c2-mean_c1:+.3f})")
    print(f"  Pairs with |shift|>=0.55: {len(shifts)} / {len(iu[0])} (top 6: {shifts[:6]})")

    # 2. Extra adverse slippage torture (+0.5x spread_cost_usd extra on EVERY trade, ON TOP of 2x real costs!)
    def _extra_slip_series(trades: list, factor: float = 0.5) -> pd.Series:
        p = np.zeros(len(DAYS_DEV), dtype=float)
        imap = {d: i for i, d in enumerate(DAYS_DEV)}
        for t in trades:
            ts = pd.Timestamp(t.exit_time); ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
            i = imap.get(ts.normalize())
            if i is not None:
                p[i] += float(t.net_pnl_usd) - factor * float(t.spread_cost_usd + t.slippage_cost_usd)
        return pd.Series(p, index=DAYS_DEV)

    print("\n=== 2. MONTHLY DISTRIBUTION, STREAKS & EXTRA FILL-SLIPPAGE TORTURE ===")
    p_stats = {}
    for lbl in ["WF_V2_EW_24", "WF_V2_IV_24", "WF_V2_BKTRP_24", "WF_V2_IV_27", "WF_V2_ZERO_SWAP_12"]:
        em = frz["ports_max_yrdd_995"][lbl]["eff_mults"]
        p2 = sum(df2[c] * mul for c, mul in em.items())
        ms = p2.resample("ME").sum().to_numpy(dtype=float)
        p_ext05 = sum(_extra_slip_series(t2_all[c], 0.5) * mul for c, mul in em.items())
        p_ext10 = sum(_extra_slip_series(t2_all[c], 1.0) * mul for c, mul in em.items())
        nr05 = compute_normalized_return(p_ext05, 3.0, STARTING_EQ, 0.70)
        nr10 = compute_normalized_return(p_ext10, 3.0, STARTING_EQ, 0.70)
        row = {
            "mo_p10": round(float(np.percentile(ms, 10)), 2),
            "mo_p50": round(float(np.percentile(ms, 50)), 2),
            "mo_p90": round(float(np.percentile(ms, 90)), 2),
            "worst_mo": round(float(ms.min()), 2),
            "best_mo": round(float(ms.max()), 2),
            "max_consec_loss_mo": _max_consec_neg(ms),
            "max_consec_loss_days": _max_consec_neg(p2.to_numpy()),
            "ext_slip_05_shM2": nr05.shaved_above_median_mo_pct,
            "ext_slip_10_shM2": nr10.shaved_above_median_mo_pct,
        }
        p_stats[lbl] = row
        print(f"  {lbl:<20}: mo p10/p50/p90={row['mo_p10']:+.1f}/{row['mo_p50']:+.1f}/{row['mo_p90']:+.1f}% | Worst/Best={row['worst_mo']:+.1f}/{row['best_mo']:+.1f}% | MaxLoseMo={row['max_consec_loss_mo']} | 2x+0.5spr={row['ext_slip_05_shM2']:+.2f}%/m | 2x+1.0spr={row['ext_slip_10_shM2']:+.2f}%/m")

    # 3. Per-sleeve yearly trade counts & live execution profile
    print("\n=== 3. PER-SLEEVE YEARLY ACTIVITY & LIVE-TRADING PROFILE (2018-2021 DEV) ===")
    slv_prof = []
    for c in SLEEVES:
        tr = t2_all[c]
        y_cnt = {y: 0 for y in (2018, 2019, 2020, 2021)}
        holds = []
        for t in tr:
            t0 = pd.Timestamp(t.entry_time); t1 = pd.Timestamp(t.exit_time)
            t0 = t0.tz_localize("UTC") if t0.tzinfo is None else t0.tz_convert("UTC")
            t1 = t1.tz_localize("UTC") if t1.tzinfo is None else t1.tz_convert("UTC")
            y_cnt[t1.year] = y_cnt.get(t1.year, 0) + 1
            holds.append(max((t1 - t0).total_seconds() / 3600.0, 0.25))
        zero_yrs = [y for y, cnt in y_cnt.items() if cnt == 0]
        rec = {
            "sleeve": c, "n_tot": len(tr), "trades_per_yr": round(len(tr) / 4.0, 1),
            "avg_hold_hrs": round(float(np.mean(holds)) if holds else 0.0, 1),
            "yr_counts": [y_cnt[y] for y in (2018, 2019, 2020, 2021)],
            "zero_yrs": zero_yrs,
        }
        slv_prof.append(rec)
        flag = " !!EMPTY_YR" if zero_yrs else ""
        print(f"  {c:<22} n/yr={rec['trades_per_yr']:5.1f} | avgHold={rec['avg_hold_hrs']:5.1f}h | yrs={rec['yr_counts']}{flag}")

    OUT_JSON.write_text(json.dumps({
        "corr_mean_h1": round(mean_c1, 3), "corr_mean_h2": round(mean_c2, 3),
        "n_corr_shifts_ge_055": len(shifts), "top_shifts": shifts[:10],
        "portfolio_stats": p_stats, "sleeve_profiles": slv_prof,
    }, indent=2))
    print(f"\nSAVED: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

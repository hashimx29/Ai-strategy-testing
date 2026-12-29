"""WAVE 20: Engineering-Gate Ablation (WF_V3_27 vs ROCKSOLID_23 & ROCKSOLID_ZSW_14, STRICTLY 2018-2021 DEV).

Objective, NON-PnL-peeking ablation testing whether removing ONLY the sleeves flagged by our
independent hard engineering gates improves out-of-sample durability:
  - Flagged by Wave 14 (±15% neighborhood edge warn): GRVR_EU_S_11_h5 (0.87/1.47/0.77),
    GRVR_UJ_L_11_h5 (0.99/1.35/1.03), GRVR_BR_S_12_h7 (0.92/1.48/1.49),
    EOMR_EURUSD_l18_h2 (0.98/1.54/1.51), S004_EURGBP_l10_r25 (1.17/1.25/0.89)
  - Flagged by Wave 19 (+15m latency dip): ZAR_NY_US100 (1.17->0.99)
Compares:
  1. ROCKSOLID_21 : Keeps ONLY the 21 sleeves that passed ALL engineering gates cleanly!
  2. ROCKSOLID_ZSW_14 : Pure ZERO-SWAP 14-sleeve book (all 14 rock-solid zero-swap sleeves!)
  3. WF_V3_IV_27 (baseline pre-reg for comparison)
Saves reports/dev_frozen_rocksolid_ablation.json for one-shot comparison during blind 2022-2023 VAL!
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
from engine.research.walk_forward import (
    compute_normalized_return,
    cost_decomposition,
    deflated_sharpe_ratio,
    make_walk_forward_folds,
    true_daily_drawdown_pct,
)
from BacktesterScripts.goal_holdout_2022_2023 import STARTING_EQ, _clip
from BacktesterScripts.dev_build_and_wf_v2_2018_2021 import DAYS_DEV, DEV_END, DEV_START, SLEEVES, _daily
from BacktesterScripts.dev_wf_v3_with_outd_freeze import OUTD_SLEEVES

OUT_JSON = REPO_ROOT / "reports" / "dev_frozen_rocksolid_ablation.json"
FLAGGED = {"ZAR_NY_US100", "GRVR_BR_S_12_h7", "GRVR_EU_S_11_h5", "GRVR_UJ_L_11_h5", "EOMR_EURUSD_l18_h2", "S004_EURGBP_l10_r25"}
N_TRIALS = 1350


def _max_yr_dd(dser: pd.Series) -> float:
    return max(true_daily_drawdown_pct(dser[dser.index.year == y], STARTING_EQ) for y in (2018, 2019, 2020, 2021))


def _scale_yrdd(dser: pd.Series, cap: float = 9.95) -> float:
    lo, hi = 0.05, 80.0
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        if _max_yr_dd(dser * mid) <= cap:
            lo = mid
        else:
            hi = mid
    return round(lo, 4)


def _combine(df: pd.DataFrame, w: dict[str, float]) -> pd.Series:
    cols = list(w.keys()); mu = float(np.mean(list(w.values())))
    return sum(df[c] * (w[c] / (len(cols) * mu)) for c in cols)


def _invvol(df: pd.DataFrame, cols: list[str]) -> dict[str, float]:
    iv = {c: 1.0 / max(float(df[c].resample("ME").sum().std(ddof=1)), 0.10) for c in cols}
    mu = float(np.mean(list(iv.values())))
    return {c: round(iv[c] / mu, 4) for c in cols}


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    if not rep.passed:
        raise RuntimeError(rep.format())

    cols24 = [k for k, v in SLEEVES.items() if v[0] != "Anchor"]
    fns = {c: SLEEVES[c][4] for c in cols24}
    fns.update(OUTD_SLEEVES)
    cols27 = list(fns.keys())
    zsw15 = [k for k, v in SLEEVES.items() if v[2]] + list(OUTD_SLEEVES.keys())
    rs21 = [c for c in cols27 if c not in FLAGGED]
    rs_zsw14 = [c for c in zsw15 if c not in FLAGGED]

    t1 = {c: _clip(fn(1.0), DEV_START, DEV_END, True) for c, fn in fns.items()}
    t2 = {c: _clip(fn(2.0), DEV_START, DEV_END, True) for c, fn in fns.items()}
    df1 = pd.DataFrame({c: _daily(t1[c]) for c in cols27}, index=DAYS_DEV)
    df2 = pd.DataFrame({c: _daily(t2[c]) for c in cols27}, index=DAYS_DEV)
    folds = make_walk_forward_folds("2018-01-01", "2022-01-01", train_months=24, test_months=6, expanding=True)

    specs = [
        ("RS_IV_21",     _invvol(df2, rs21)),
        ("RS_EW_21",     {c: 1.0 for c in rs21}),
        ("RS_ZSW_14",    {c: 1.0 for c in rs_zsw14}),
        ("RS_ZSW_IV_14", _invvol(df2, rs_zsw14)),
    ]
    out = {}
    print("\n=== WAVE 20: ENGINEERING-GATE ABLATION (MAX FRESH-$100 yrDD2 <= 9.95%, DEV 2018-2021) ===")
    print(f"{'Portfolio':<16} {'Sc':>5} {'Raw2%':>6} {'ShM2%':>6} {'ShG2%':>6} {'ShM1%':>6} {'yrDD2':>5} {'dDD2':>5} {'Sh2':>5} {'DSR':>5} {'Swp%':>5} {'WF'}")
    for lbl, w in specs:
        b2 = _combine(df2, w); sc = _scale_yrdd(b2, 9.95)
        d2 = b2 * sc; d1 = _combine(df1, w) * sc
        nr2 = compute_normalized_return(d2, 3.0, STARTING_EQ, 0.70)
        nr1 = compute_normalized_return(d1, 3.0, STARTING_EQ, 0.70)
        sh2, dsr2 = deflated_sharpe_ratio(d2.resample("ME").sum().to_numpy(float), N_TRIALS)
        cols = list(w.keys()); mu = float(np.mean(list(w.values())))
        em = {c: round((w[c] / (len(cols) * mu)) * sc, 4) for c in cols}
        swp = sum(cost_decomposition(t1[c])["swap_usd"] * em[c] for c in cols)
        tf = sum(cost_decomposition(t1[c])["total_fric_usd"] * em[c] for c in cols)
        fp = sum(1 for _, _, ts, te in folds if float(d2[(d2.index >= ts) & (d2.index < te)].sum()) > 0)
        out[lbl] = {"cols": cols, "eff_mults": em, "scale": sc, "raw_m2": nr2.raw_monthly_pct, "sh_med_m2": nr2.shaved_above_median_mo_pct, "sh_g36_m2": nr2.shaved_above_goal_mo_pct, "sh_med_m1": nr1.shaved_above_median_mo_pct, "max_yrDD2": _max_yr_dd(d2), "dDD2": true_daily_drawdown_pct(d2, STARTING_EQ), "sh2": sh2, "dsr2_p": dsr2, "swap_pct_fric": round(swp / max(tf, 1e-6) * 100.0, 1), "wf_pos_folds": fp}
        print(f"{lbl:<16} {sc:>5.2f} {nr2.raw_monthly_pct:>6.2f} {nr2.shaved_above_median_mo_pct:>6.2f} {nr2.shaved_above_goal_mo_pct:>6.2f} {nr1.shaved_above_median_mo_pct:>6.2f} {out[lbl]['max_yrDD2']:>5.2f} {out[lbl]['dDD2']:>5.2f} {sh2:>5.2f} {dsr2:>5.3f} {out[lbl]['swap_pct_fric']:>5.1f} {fp}/4")
    OUT_JSON.write_text(json.dumps({"flagged_excluded": sorted(FLAGGED), "portfolios": out}, indent=2))
    print(f"SAVED: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

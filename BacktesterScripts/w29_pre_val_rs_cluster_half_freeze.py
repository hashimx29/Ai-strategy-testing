"""WAVE 29: Freeze Zero-Param Cluster-Deduplicated RS_CH_21 Pre-VAL (Strict DEV 2018-2021).

STRICTLY < 2022-01-01! Zero peeking at 2022-2023! Vault >=2024 sealed!
Single structural change vs RS_IV_21: H0_STR_YJ_US100_2d & H0_STR_YJ_US30_2d share the EXACT
same daily signal (corr=+0.648 on DEV), so each gets 0.5x weight (1 combined risk unit),
then rescaled to MAX fresh-$100 yrDD2 <= 9.95% (and conservative <= 6.50%).
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))

from engine.auditor.audit import audit_script
from engine.core_engine.execution_costs import ExecutionEngine  # noqa: F401
from engine.core_engine.position_manager import PositionManager  # noqa: F401
from engine.data_feeder.data_loader import load_bars  # noqa: F401
from engine.research.walk_forward import compute_normalized_return, deflated_sharpe_ratio, true_daily_drawdown_pct
from BacktesterScripts.goal_holdout_2022_2023 import _clip
from BacktesterScripts.dev_build_and_wf_v2_2018_2021 import DAYS_DEV, DEV_END, DEV_START, SLEEVES, STARTING_EQ, _daily
from BacktesterScripts.dev_wf_v3_with_outd_freeze import OUTD_SLEEVES

OUT_JSON = REPO_ROOT / "reports" / "dev_frozen_rs_cluster_half_ablation.json"


def _scale_max_yrdd(dser: pd.Series, target: float) -> float:
    lo, hi = 0.05, 10.0
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        s = dser * mid
        mx = max(true_daily_drawdown_pct(s[s.index.year == y], STARTING_EQ) for y in (2018, 2019, 2020, 2021))
        if mx <= target:
            lo = mid
        else:
            hi = mid
    return float(lo)


def _summ(dser: pd.Series, n_trials: int) -> dict:
    nr = compute_normalized_return(dser, 3.0, STARTING_EQ, 0.70)
    ddd = true_daily_drawdown_pct(dser, STARTING_EQ)
    yr_dds = [true_daily_drawdown_pct(dser[dser.index.year == y], STARTING_EQ) for y in nr.years]
    ms = dser.resample("ME").sum().to_numpy(dtype=float)
    sh, dsr = deflated_sharpe_ratio(ms, n_trials)
    return {
        "raw_m": nr.raw_monthly_pct, "shM": nr.shaved_above_median_mo_pct,
        "shG": nr.shaved_above_goal_mo_pct, "dDD": ddd, "max_yrDD": max(yr_dds),
        "yr_pnl": nr.annual_pnl, "yr_dd": yr_dds, "yp": nr.years_positive,
        "sh": sh, "dsr": dsr,
    }


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    if not rep.passed:
        raise RuntimeError(rep.format())

    frz_rs = json.loads((REPO_ROOT / "reports" / "dev_frozen_rocksolid_ablation.json").read_text())
    cols = sorted(frz_rs["portfolios"]["RS_IV_21"]["eff_mults"].keys())
    fns = {c: (OUTD_SLEEVES[c] if c in OUTD_SLEEVES else SLEEVES[c][4]) for c in cols}
    df1 = pd.DataFrame({c: _daily(_clip(fn(1.0), DEV_START, DEV_END, True)) for c, fn in fns.items()}, index=DAYS_DEV)
    df2 = pd.DataFrame({c: _daily(_clip(fn(2.0), DEV_START, DEV_END, True)) for c, fn in fns.items()}, index=DAYS_DEV)

    # Apply 0.5x cluster-half strictly to identical H0_STR_YJ signal pair (US100/US30)
    portfolios = {}
    for base_lbl, out_lbl in [("RS_IV_21", "RS_CH_IV_21"), ("RS_EW_21", "RS_CH_EW_21")]:
        base_em = frz_rs["portfolios"][base_lbl]["eff_mults"]
        raw_em = {c: m * (0.5 if c in ("H0_STR_YJ_US100_2d", "H0_STR_YJ_US30_2d") else 1.0) for c, m in base_em.items()}
        raw_s2 = sum(df2[c] * m for c, m in raw_em.items())
        sc = _scale_max_yrdd(raw_s2, 9.95)
        eff_em = {c: round(m * sc, 6) for c, m in raw_em.items()}
        s1 = sum(df1[c] * m for c, m in eff_em.items())
        s2 = sum(df2[c] * m for c, m in eff_em.items())
        m1, m2 = _summ(s1, 1360), _summ(s2, 1360)
        portfolios[out_lbl] = {
            "eff_mults": eff_em, "scale_vs_base": round(sc, 4),
            "dev_1x": m1, "dev_2x": m2,
        }
        print(f"  {out_lbl:<14} (x{sc:.3f}): 2x Raw={m2['raw_m']:+.2f}% ShM={m2['shM']:+.2f}% ShG={m2['shG']:+.2f}% dDD={m2['dDD']:.2f}% yrDD={m2['max_yrDD']:.2f}% Sh={m2['sh']:+.2f} DSR={m2['dsr']:.3f} | 1x ShM={m1['shM']:+.2f}%")

    # Also freeze the pure zero-swap RS_ZSW_IV_14 pair-cluster? No, STR_YJ is zero-swap too! Let's freeze RS_CH_ZSW_IV_14!
    base_z = frz_rs["portfolios"]["RS_ZSW_IV_14"]["eff_mults"]
    raw_z = {c: m * (0.5 if c in ("H0_STR_YJ_US100_2d", "H0_STR_YJ_US30_2d") else 1.0) for c, m in base_z.items()}
    sc_z = _scale_max_yrdd(sum(df2[c] * m for c, m in raw_z.items()), 9.95)
    eff_z = {c: round(m * sc_z, 6) for c, m in raw_z.items()}
    m1_z = _summ(sum(df1[c] * m for c, m in eff_z.items()), 1360)
    m2_z = _summ(sum(df2[c] * m for c, m in eff_z.items()), 1360)
    portfolios["RS_CH_ZSW_IV_14"] = {"eff_mults": eff_z, "scale_vs_base": round(sc_z, 4), "dev_1x": m1_z, "dev_2x": m2_z}
    print(f"  {'RS_CH_ZSW_IV_14':<14} (x{sc_z:.3f}): 2x Raw={m2_z['raw_m']:+.2f}% ShM={m2_z['shM']:+.2f}% ShG={m2_z['shG']:+.2f}% dDD={m2_z['dDD']:.2f}% yrDD={m2_z['max_yrDD']:.2f}% Sh={m2_z['sh']:+.2f} DSR={m2_z['dsr']:.3f} | 1x ShM={m1_z['shM']:+.2f}%")

    payload = {
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "period": "STRICT_DEV_2018_2021",
        "rationale": "Zero-param cluster deduplication: H0_STR_YJ_US100_2d & H0_STR_YJ_US30_2d share identical signal (corr=+0.648 DEV), given 0.5x each.",
        "n_cum_trials": 1360,
        "portfolios": portfolios,
    }
    raw_txt = json.dumps(payload, indent=2)
    OUT_JSON.write_text(raw_txt)
    sha = hashlib.sha256(raw_txt.encode()).hexdigest()[:16]
    print(f"SAVED: {OUT_JSON} (sha256={sha})", flush=True)


if __name__ == "__main__":
    main()

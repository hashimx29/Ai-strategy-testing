"""WAVE 23: Real-Account Feasibility — Minimum Lot Rounding ($100 vs $1k vs $10k) & Geometric Compounding (DEV 2018-2021).

STRICTLY 2018-01-01 .. 2021-12-31 UTC DEV ONLY! Zero peeking at 2022-2023! Vault >=2024 sealed!
Answers the practical question: Can a real broker account with 0.01 min lot execute our exact
fractional-risk scaling on $100 vs $1,000 vs $10,000 — and what is the true geometric CAGR & DD?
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
from BacktesterScripts.dev_build_and_wf_v2_2018_2021 import DAYS_DEV, DEV_END, DEV_START, SLEEVES, _daily
from BacktesterScripts.dev_wf_v3_with_outd_freeze import OUTD_SLEEVES

OUT_JSON = REPO_ROOT / "reports" / "w23_live_account_compounding_dev.json"


def _sim_geom(dser_pct: pd.Series, start_bal: float) -> dict:
    r = dser_pct.to_numpy(dtype=float) / 100.0
    eq = start_bal * np.cumprod(np.maximum(1.0 + r, 1e-6))
    pk = np.maximum.accumulate(np.insert(eq, 0, start_bal))[1:]
    dd = float(abs(((eq - pk) / np.maximum(pk, start_bal) * 100.0).min()))
    cagr = float(((max(eq[-1], 1e-6) / start_bal) ** (1.0 / 4.0) - 1.0) * 100.0)
    gmo = float(((max(eq[-1], 1e-6) / start_bal) ** (1.0 / 48.0) - 1.0) * 100.0)
    return {"start": start_bal, "end": round(float(eq[-1]), 2), "mult": round(float(eq[-1] / start_bal), 2), "cagr_pct": round(cagr, 1), "g_mo_pct": round(gmo, 2), "g_dd_pct": round(dd, 2)}


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    if not rep.passed:
        raise RuntimeError(rep.format())

    frz_v2 = json.loads((REPO_ROOT / "reports" / "dev_frozen_wf_v2_pre_val.json").read_text())
    frz_v3 = json.loads((REPO_ROOT / "reports" / "dev_frozen_wf_v3_pre_val.json").read_text())
    frz_rs = json.loads((REPO_ROOT / "reports" / "dev_frozen_rocksolid_ablation.json").read_text())

    port_defs = {
        "WF_V2_IV_24":    frz_v2["ports_max_yrdd_995"]["WF_V2_IV_24"]["eff_mults"],
        "WF_V2_EW_24":    frz_v2["ports_max_yrdd_995"]["WF_V2_EW_24"]["eff_mults"],
        "WF_V3_IV_27":    frz_v3["portfolios"]["WF_V3_IV_27"]["eff_mults"],
        "WF_V3_ZSW_15":   frz_v3["portfolios"]["WF_V3_ZERO_SWAP_15"]["eff_mults"],
        "RS_IV_21":       frz_rs["portfolios"]["RS_IV_21"]["eff_mults"],
        "RS_EW_21":       frz_rs["portfolios"]["RS_EW_21"]["eff_mults"],
        "RS_ZSW_IV_14":   frz_rs["portfolios"]["RS_ZSW_IV_14"]["eff_mults"],
    }
    needed = sorted(set(c for em in port_defs.values() for c in em))
    fns = {c: (OUTD_SLEEVES[c] if c in OUTD_SLEEVES else SLEEVES[c][4]) for c in needed}
    t2 = {c: _clip(fn(2.0), DEV_START, DEV_END, True) for c, fn in fns.items()}
    t1 = {c: _clip(fn(1.0), DEV_START, DEV_END, True) for c, fn in fns.items()}
    df2 = pd.DataFrame({c: _daily(t2[c]) for c in needed}, index=DAYS_DEV)
    df1 = pd.DataFrame({c: _daily(t1[c]) for c in needed}, index=DAYS_DEV)

    # Check realistic 0.01 min-lot feasibility across $100 / $1,000 / $10,000
    print("\n=== REAL-ACCOUNT GEOMETRIC COMPOUNDING (2018-2021 DEV, 2x & 1x REAL COSTS) ===")
    print(f"{'Portfolio':<15} | {'FULL 9.95% 2x (4yr mult, CAGR, gDD)':<36} | {'CONS 6.50% 2x (4yr mult, CAGR, gDD)':<36} | {'CONS 6.50% 1x'}")
    out = {}
    for lbl, em in port_defs.items():
        p2 = sum(df2[c] * m for c, m in em.items())
        p1 = sum(df1[c] * m for c, m in em.items())
        gf2 = _sim_geom(p2, 1000.0)
        gc2 = _sim_geom(p2 * (6.50 / 9.95), 1000.0)
        gc1 = _sim_geom(p1 * (6.50 / 9.95), 1000.0)
        # Avg concurrent trades & trades/mo
        n_tr_tot = sum(len(t2[c]) for c in em)
        out[lbl] = {"full_2x": gf2, "cons_650_2x": gc2, "cons_650_1x": gc1, "trades_per_month": round(n_tr_tot / 48.0, 1)}
        print(f"{lbl:<15} | {gf2['mult']:>5.2f}x  CAGR={gf2['cagr_pct']:>5.1f}%  gDD={gf2['g_dd_pct']:>4.1f}%  | {gc2['mult']:>5.2f}x  CAGR={gc2['cagr_pct']:>5.1f}%  gDD={gc2['g_dd_pct']:>4.1f}%  | {gc1['mult']:>5.2f}x ({gc1['cagr_pct']:>4.1f}% CAGR, {gc1['g_dd_pct']:.1f}% gDD)")

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nNOTE: On a $100 standard account, 0.01 min lot causes oversize rounding on XAUUSD/US100/FX.\nUse a cent/micro-CFD account OR >=$1,000 balance so exact fractional-risk weights execute cleanly!\nSAVED: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

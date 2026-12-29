"""WAVE 26: Pre-VAL DEV (2018-2021) Expectation Band & Complete RS_IV_21 Sleeve Ledger.

Strictly < 2022-01-01! Zero peeking at 2022-2023!
Computes:
1. Rolling 24-month (504 trading-day) & 10,000-draw 2-year block-bootstrap expectation bands
   (P5 / P25 / P50 / P75 / P95) for WF_V2_IV_24, WF_V3_IV_27, and RS_IV_21 at 1x & 2x costs
   — both at 0% decay and 50% edge decay (what a realistic blind 2-yr OOS draw looks like!).
2. Exact sleeve-by-sleeve DEV ledger for RS_IV_21 (trades, WR, PF2, Net2, Gross1, Fr1%, Swap%1,
   avg hold days, L/S balance, eff_mult in RS_IV_21).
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
from engine.research.walk_forward import cost_decomposition
from BacktesterScripts.goal_holdout_2022_2023 import _clip, _trade_metrics
from BacktesterScripts.dev_build_and_wf_v2_2018_2021 import (
    DAYS_DEV, DEV_END, DEV_START, SLEEVES, STARTING_EQ, _daily,
)
from BacktesterScripts.dev_wf_v3_with_outd_freeze import OUTD_SLEEVES

OUT_JSON = REPO_ROOT / "reports" / "w26_dev_expectation_band_and_ledger.json"


def _bs_2yr(darr: np.ndarray, scale_edge: float = 1.0, n_sim: int = 10000, blk: int = 10) -> dict:
    rng = np.random.default_rng(2026)
    n_src = len(darr)
    # 2-year horizon = ~520 weekday trading days (~24 months)
    n_out = len(darr) // 2
    n_mo = 24.0
    n_blk = int(np.ceil(n_out / blk))
    mu = float(darr.mean())
    adj = darr - mu * (1.0 - scale_edge)
    mos = np.empty(n_sim)
    dds = np.empty(n_sim)
    for b in range(n_sim):
        starts = rng.integers(0, n_src - blk + 1, size=n_blk)
        sim = adj[np.concatenate([np.arange(s, s + blk) for s in starts])[:n_out]]
        eq = STARTING_EQ + np.cumsum(sim)
        pk = np.maximum.accumulate(np.insert(eq, 0, STARTING_EQ))[1:]
        mos[b] = sim.sum() / n_mo
        dds[b] = abs(((eq - pk) / np.maximum(pk, STARTING_EQ) * 100.0).min())
    return {
        "mo_p5": round(float(np.percentile(mos, 5)), 2),
        "mo_p25": round(float(np.percentile(mos, 25)), 2),
        "mo_p50": round(float(np.percentile(mos, 50)), 2),
        "mo_p75": round(float(np.percentile(mos, 75)), 2),
        "mo_p95": round(float(np.percentile(mos, 95)), 2),
        "p_pos": round(float((mos > 0).mean()), 4),
        "p_ge3": round(float((mos >= 3.0).mean()), 4),
        "dd_p50": round(float(np.percentile(dds, 50)), 2),
        "dd_p95": round(float(np.percentile(dds, 95)), 2),
        "p_dd_le10": round(float((dds <= 10.0).mean()), 4),
    }


def _avg_hold_days(trades: list) -> float:
    if not trades:
        return 0.0
    hrs = []
    for t in trades:
        tin = pd.Timestamp(t.entry_time)
        tout = pd.Timestamp(t.exit_time)
        hrs.append(max(0.0, (tout - tin).total_seconds() / 86400.0))
    return round(float(np.mean(hrs)), 2)


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    if not rep.passed:
        raise RuntimeError(rep.format())

    frz_v2 = json.loads((REPO_ROOT / "reports" / "dev_frozen_wf_v2_pre_val.json").read_text())
    frz_v3 = json.loads((REPO_ROOT / "reports" / "dev_frozen_wf_v3_pre_val.json").read_text())
    frz_rs = json.loads((REPO_ROOT / "reports" / "dev_frozen_rocksolid_ablation.json").read_text())

    port_ems = {
        "WF_V2_IV_24": frz_v2["ports_max_yrdd_995"]["WF_V2_IV_24"]["eff_mults"],
        "WF_V3_IV_27": frz_v3["portfolios"]["WF_V3_IV_27"]["eff_mults"],
        "RS_IV_21": frz_rs["portfolios"]["RS_IV_21"]["eff_mults"],
        "RS_ZSW_IV_14": frz_rs["portfolios"]["RS_ZSW_IV_14"]["eff_mults"],
    }
    needed = sorted({c for em in port_ems.values() for c in em})
    fns = {c: (OUTD_SLEEVES[c] if c in OUTD_SLEEVES else SLEEVES[c][4]) for c in needed}

    tr1 = {c: _clip(fn(1.0), DEV_START, DEV_END, True) for c, fn in fns.items()}
    tr2 = {c: _clip(fn(2.0), DEV_START, DEV_END, True) for c, fn in fns.items()}
    df1 = pd.DataFrame({c: _daily(tr1[c]) for c in needed}, index=DAYS_DEV)
    df2 = pd.DataFrame({c: _daily(tr2[c]) for c in needed}, index=DAYS_DEV)

    bands = {}
    print("=== WAVE 26: 2-YR BLIND-HORIZON EXPECTATION BANDS (10k 10d-Block Bootstrap from DEV 2018-2021) ===")
    print(f"{'Portfolio':<15} {'Cost':>4} {'Decay':>5} | {'P5':>6} {'P25':>6} {'P50':>6} {'P75':>6} {'P95':>6} | {'P(>0)':>6} {'P(>=3)':>6} {'DD50':>5} {'DD95':>5} {'P(<=10)':>7}")
    for lbl, em in port_ems.items():
        bands[lbl] = {}
        for cm_lbl, df in [("1x", df1), ("2x", df2)]:
            arr = sum(df[c] * m for c, m in em.items()).to_numpy(dtype=float)
            for dec_lbl, sc in [("0%", 1.0), ("50%", 0.5)]:
                res = _bs_2yr(arr, scale_edge=sc)
                bands[lbl][f"{cm_lbl}_dec{dec_lbl}"] = res
                print(f"{lbl:<15} {cm_lbl:>4} {dec_lbl:>5} | {res['mo_p5']:>+6.2f} {res['mo_p25']:>+6.2f} {res['mo_p50']:>+6.2f} {res['mo_p75']:>+6.2f} {res['mo_p95']:>+6.2f} | {res['p_pos']*100:>5.1f}% {res['p_ge3']*100:>5.1f}% {res['dd_p50']:>5.1f} {res['dd_p95']:>5.1f} {res['p_dd_le10']*100:>6.1f}%")

    # Full sleeve ledger for RS_IV_21
    print("\n=== RS_IV_21 COMPLETE 21-SLEEVE DEV LEDGER (2018-2021, 1x & 2x Real Costs) ===")
    print(f"{'Sleeve':<22} {'Mult':>5} {'n':>4} {'L/S':>7} {'Hold':>5} {'PF1':>5} {'PF2':>5} {'Net2':>6} {'Fr1%':>5} {'Swp1%':>5}")
    ledger = []
    for c, mult in sorted(port_ems["RS_IV_21"].items(), key=lambda kv: -kv[1]):
        t1_c, t2_c = tr1[c], tr2[c]
        m1 = _trade_metrics(t1_c, 1.0, 4.0)
        m2 = _trade_metrics(t2_c, 1.0, 4.0)
        dec = cost_decomposition(t1_c)
        n_l = sum(1 for t in t2_c if int(t.direction) > 0)
        n_s = len(t2_c) - n_l
        hd = _avg_hold_days(t2_c)
        row = {
            "sleeve": c, "eff_mult": round(float(mult), 3), "n": len(t2_c),
            "n_long": n_l, "n_short": n_s, "avg_hold_d": hd,
            "pf1": round(m1["pf"], 2), "pf2": round(m2["pf"], 2),
            "net1": round(m1["net"], 2), "net2": round(m2["net"], 2),
            "fric_pct_gross_1x": dec["fric_pct_of_gross"],
            "swap_pct_fric_1x": dec["swap_pct_of_fric"],
        }
        ledger.append(row)
        print(f"{c:<22} {mult:>5.2f} {len(t2_c):>4} {n_l:>3}/{n_s:<3} {hd:>4.1f}d {m1['pf']:>5.2f} {m2['pf']:>5.2f} {m2['net']:>+6.1f} {dec['fric_pct_of_gross']:>5.1f} {dec['swap_pct_of_fric']:>5.1f}")

    # Rolling 24-month actual DEV windows (step 1 month)
    r24 = {}
    for lbl, em in port_ems.items():
        ms2 = sum(df2[c] * m for c, m in em.items()).resample("ME").sum()
        wins = [float(ms2.iloc[i:i + 24].sum() / 24.0) for i in range(0, len(ms2) - 23)]
        r24[lbl] = {"n_windows": len(wins), "min_mo": round(min(wins), 2), "med_mo": round(float(np.median(wins)), 2), "max_mo": round(max(wins), 2)}
    print("\n=== ROLLING 24-MO ACTUAL DEV WINDOWS (2x Raw %/mo, 25 windows in 2018-2021) ===")
    for lbl, d in r24.items():
        print(f"  {lbl:<15}: min={d['min_mo']:+.2f}%  med={d['med_mo']:+.2f}%  max={d['max_mo']:+.2f}%  (n={d['n_windows']})")

    OUT_JSON.write_text(json.dumps({
        "period": "STRICT_DEV_2018_2021",
        "expectation_bands_2yr": bands,
        "rolling_24mo_dev_2x": r24,
        "rs_iv_21_sleeve_ledger": ledger,
    }, indent=2))
    print(f"\nSAVED: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

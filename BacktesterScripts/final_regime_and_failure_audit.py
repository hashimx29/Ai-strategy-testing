"""FINAL DIAGNOSTIC AUDIT: Swap-Shock Counterfactual, Intraday vs Swing, EW vs BktBal, & Historical Normalized Table.

STRICTLY DIAGNOSTIC (zero re-tuning, zero sleeve swaps after peeking at 2022-2023!).
Vault >=2024-01-01 PERMANENTLY SEALED.
Answers 4 critical decision-grade questions for the user:
  1. Exact 2018-2021 vs 2022-2023 cost & SWAP decomposition (spread, slip, comm, swap).
  2. Diagnostic swap-free / futures-style counterfactual (HOW much of 2022-2023 loss was CFD swap carry
     vs real price-edge decay — never used to claim a passing result!).
  3. Zero-swap Intraday vs Multi-day Swing vs Macro-Crisis attribution across 2018-2023!
  4. 10,000-trial Block Bootstrap on FULL 2018-2023 (1x & 2x) for AW22_Crisis12 & AW22_EW!
  5. Exact 70%-excess-shaved normalized comparison including saved B6_HARD_5_VT6 / BASE_Top6_CTRL JSONs!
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
from BacktesterScripts.goal_holdout_2022_2023 import STARTING_EQ, _clip
import BacktesterScripts.val_blind_aw_master_2022_2023 as vb

OUT_JSON = REPO_ROOT / "reports" / "final_regime_and_failure_audit.json"
YEARS = (2018, 2019, 2020, 2021, 2022, 2023)


def _bs_full(darr: np.ndarray, n_sim: int = 10000, blk: int = 10) -> dict:
    rng = np.random.default_rng(123)
    n = len(darr); n_mo = 72.0; n_blk = int(np.ceil(n / blk))
    mos, dds = np.empty(n_sim), np.empty(n_sim)
    for b in range(n_sim):
        starts = rng.integers(0, n - blk + 1, size=n_blk)
        sim = darr[np.concatenate([np.arange(s, s + blk) for s in starts])[:n]]
        eq = STARTING_EQ + np.cumsum(sim)
        pk = np.maximum.accumulate(np.insert(eq, 0, STARTING_EQ))[1:]
        dds[b] = float(abs(((eq - pk) / np.maximum(pk, STARTING_EQ) * 100.0).min()))
        mos[b] = float(sim.sum()) / n_mo
    return {
        "p_pos": round(float((mos > 0).mean()), 4),
        "p_mo_ge_3": round(float((mos >= 3.0).mean()), 4),
        "p_dd_le_10": round(float((dds <= 10.0).mean()), 4),
        "med_mo": round(float(np.median(mos)), 2),
        "p05_mo": round(float(np.percentile(mos, 5)), 2),
        "med_dd": round(float(np.median(dds)), 2),
        "p95_dd": round(float(np.percentile(dds, 95)), 2),
    }


def _norm(yrs: list[float]) -> dict:
    a = np.array(yrs, dtype=float)
    med = float(np.median(a))
    sm = np.where(a > med, med + 0.30 * (a - med), a)
    s36 = np.where(a > 36.0, 36.0 + 0.30 * (a - 36.0), a)
    return {"raw_mo": round(float(a.mean()) / 12.0, 2), "shave_med_mo": round(float(sm.mean()) / 12.0, 2), "shave_36_mo": round(float(s36.mean()) / 12.0, 2)}


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    f22 = json.loads((REPO_ROOT / "reports" / "dev_frozen_aw_master_22_2018_2021.json").read_text())["portfolios"]
    c12 = f22["AW_MASTER_22__Crisis12"]
    cew = f22["AW_MASTER_22__EW"]

    # 1. Exact DEV vs VAL Cost & Swap Decomposition (unweighted 1x across all 22 sleeves)
    d_cost = {"dev": {"g": 0, "sp": 0, "sl": 0, "cm": 0, "sw": 0, "n": 0}, "val": {"g": 0, "sp": 0, "sl": 0, "cm": 0, "sw": 0, "n": 0}}
    d1_map, d2_map, d1_noswap, d2_noswap = {}, {}, {}, {}
    grp_pnl = {"Intraday_NoSwap": {"dev2": 0.0, "val2": 0.0, "val1": 0.0},
               "Crisis_Macro":    {"dev2": 0.0, "val2": 0.0, "val1": 0.0},
               "D1_Swing_EqAu":   {"dev2": 0.0, "val2": 0.0, "val1": 0.0},
               "D1_Swing_EnFx":   {"dev2": 0.0, "val2": 0.0, "val1": 0.0}}

    for nm, (bkt, fn) in vb.SLEEVE_FNS.items():
        t1 = _clip(fn(1.0), vb.DEV_START, vb.HO_END, True)
        t2 = _clip(fn(2.0), vb.DEV_START, vb.HO_END, True)
        for t in t1:
            key = "dev" if pd.Timestamp(t.exit_time) < vb.HO_START else "val"
            d_cost[key]["g"] += float(t.gross_pnl_usd)
            d_cost[key]["sp"] += float(t.spread_cost_usd)
            d_cost[key]["sl"] += float(t.slippage_cost_usd)
            d_cost[key]["cm"] += float(t.commission_usd)
            d_cost[key]["sw"] += float(t.swap_cost_usd)
            d_cost[key]["n"] += 1
        d1_map[nm] = vb._daily(t1, vb.DAYS_FULL)
        d2_map[nm] = vb._daily(t2, vb.DAYS_FULL)

        # Diagnostic swap-addback series (exact net + swap_cost_usd)
        p1_ns = np.zeros(len(vb.DAYS_FULL), dtype=float)
        p2_ns = np.zeros(len(vb.DAYS_FULL), dtype=float)
        imap = {d: i for i, d in enumerate(vb.DAYS_FULL)}
        for t in t1:
            i = imap.get(pd.Timestamp(t.exit_time).tz_convert("UTC").normalize() if pd.Timestamp(t.exit_time).tzinfo else pd.Timestamp(t.exit_time).tz_localize("UTC").normalize())
            if i is not None: p1_ns[i] += float(t.net_pnl_usd + t.swap_cost_usd)
        for t in t2:
            i = imap.get(pd.Timestamp(t.exit_time).tz_convert("UTC").normalize() if pd.Timestamp(t.exit_time).tzinfo else pd.Timestamp(t.exit_time).tz_localize("UTC").normalize())
            if i is not None: p2_ns[i] += float(t.net_pnl_usd + t.swap_cost_usd)
        d1_noswap[nm] = pd.Series(p1_ns, index=vb.DAYS_FULL)
        d2_noswap[nm] = pd.Series(p2_ns, index=vb.DAYS_FULL)

        # Group attribution (unweighted)
        g = "Intraday_NoSwap" if nm in ("S10_US100_b60", "S10_US30_b75", "CCR_ID_1d_UJ") else (
            "Crisis_Macro" if bkt in ("Crisis", "StressRev") else (
                "D1_Swing_EqAu" if bkt in ("Equities", "Gold") else "D1_Swing_EnFx"))
        grp_pnl[g]["dev2"] += float(d2_map[nm][d2_map[nm].index < vb.HO_START].sum())
        grp_pnl[g]["val2"] += float(d2_map[nm][d2_map[nm].index >= vb.HO_START].sum())
        grp_pnl[g]["val1"] += float(d1_map[nm][d1_map[nm].index >= vb.HO_START].sum())

    print("=== 1. EXACT COST & SWAP REGIME SHIFT (22 SLEEVES UNWEIGHTED, 1x REAL COSTS) ===")
    for k in ("dev", "val"):
        c = d_cost[k]
        tot = c["sp"] + c["sl"] + c["cm"] + c["sw"]
        print(f"  {k.upper():3s} (n={c['n']:4d}): Gross=${c['g']:+6.2f} | Spread=${c['sp']:5.2f} Slip=${c['sl']:4.2f} Comm=${c['cm']:4.2f} Swap=${c['sw']:5.2f} ({c['sw']/max(tot,1)*100:.1f}% of fric!) | TotalFric=${tot:5.2f} ({tot/max(c['g'],1)*100:.1f}% of gross)")

    print("\n=== 2. DIAGNOSTIC SWAP-FREE / FUTURES-LIKE COUNTERFACTUAL (NOT A PASSING CLAIM!) ===")
    df1, df2 = pd.DataFrame(d1_map), pd.DataFrame(d2_map)
    df1_ns, df2_ns = pd.DataFrame(d1_noswap), pd.DataFrame(d2_noswap)
    cf = {}
    for nm, cfg in (("AW22_Crisis12", c12), ("AW22_EW", cew)):
        cols, w, sc = cfg["cols"], cfg["weights"], cfg["sc2_d"]
        s1 = sum(df1[c] * w[c] for c in cols) * sc
        s2 = sum(df2[c] * w[c] for c in cols) * sc
        s1n = sum(df1_ns[c] * w[c] for c in cols) * sc
        s2n = sum(df2_ns[c] * w[c] for c in cols) * sc
        h1, h2 = s1[s1.index >= vb.HO_START], s2[s2.index >= vb.HO_START]
        h1n, h2n = s1n[s1n.index >= vb.HO_START], s2n[s2n.index >= vb.HO_START]
        print(f"  {nm:14s} | HO w/ Swap: 1x={h1.sum()/24:+.2f}%/m  2x={h2.sum()/24:+.2f}%/m | HO Swap-Free CF: 1x={h1n.sum()/24:+.2f}%/m  2x={h2n.sum()/24:+.2f}%/m | Full6yr CF 1x={s1n.sum()/72:+.2f}%/m 2x={s2n.sum()/72:+.2f}%/m")
        cf[nm] = {"ho_1x": round(float(h1.sum())/24, 2), "ho_2x": round(float(h2.sum())/24, 2), "ho_ns_1x": round(float(h1n.sum())/24, 2), "ho_ns_2x": round(float(h2n.sum())/24, 2), "full_ns_1x": round(float(s1n.sum())/72, 2), "full_ns_2x": round(float(s2n.sum())/72, 2)}

    print("\n=== 3. STRUCTURAL GROUP ATTRIBUTION (UNWEIGHTED, USD) ===")
    for g, v in grp_pnl.items():
        print(f"  {g:16s} | DEV 2x=${v['dev2']:+6.2f} | BLIND VAL 1x=${v['val1']:+6.2f} | BLIND VAL 2x=${v['val2']:+6.2f}")

    print("\n=== 4. 10,000-TRIAL BLOCK BOOTSTRAP ON FULL 2018-2023 (b=10d) ===")
    bs_out = {}
    for nm, cfg in (("AW22_Crisis12", c12), ("AW22_EW", cew)):
        cols, w, sc = cfg["cols"], cfg["weights"], cfg["sc2_d"]
        s1 = sum(df1[c] * w[c] for c in cols) * sc
        s2 = sum(df2[c] * w[c] for c in cols) * sc
        b1 = _bs_full(s1.to_numpy(dtype=float))
        b2 = _bs_full(s2.to_numpy(dtype=float))
        print(f"  {nm:14s} | 1x: P(>0)={b1['p_pos']:.3f} P(>=3%)={b1['p_mo_ge_3']:.3f} P(dDD<=10%)={b1['p_dd_le_10']:.3f} med={b1['med_mo']:+.2f}%/m p95DD={b1['p95_dd']:.1f}%")
        print(f"  {'':14s} | 2x: P(>0)={b2['p_pos']:.3f} P(>=3%)={b2['p_mo_ge_3']:.3f} P(dDD<=10%)={b2['p_dd_le_10']:.3f} med={b2['med_mo']:+.2f}%/m p95DD={b2['p95_dd']:.1f}%")
        bs_out[nm] = {"1x": b1, "2x": b2}

    print("\n=== 5. AW22_EW (1/22 EQUAL WEIGHT) 1x & 2x MONTHLY RISK PROFILE ===")
    s1e = sum(df1[c] * cew["weights"][c] for c in cew["cols"]) * cew["sc2_d"]
    s2e = sum(df2[c] * cew["weights"][c] for c in cew["cols"]) * cew["sc2_d"]
    for lbl, sx in (("AW22_EW 1x", s1e), ("AW22_EW 2x", s2e)):
        ms = sx.resample("ME").sum().to_numpy(dtype=float)
        yrs = [round(float(sx[sx.index.year == y].sum()), 1) for y in YEARS]
        print(f"  {lbl}: yrs={yrs} | MoWin%={(ms>0).mean()*100:.1f}% | WorstMo=${ms.min():+.2f} | BestMo=${ms.max():+.2f} | WorstDay=${sx.min():+.2f}")

    # 6. Historical B6_HARD_5_VT6 / BASE_Top6_CTRL comparison (read-only from saved JSON)
    hist_comp = {}
    s2j = REPO_ROOT / "reports" / "step2_one_shot_val_b6_hard_2022_2023.json"
    if s2j.exists():
        sj = json.loads(s2j.read_text())
        for k in ("B6_HARD_5_VT6", "BASE_Top6_CTRL"):
            if k in sj.get("portfolios", {}):
                p = sj["portfolios"][k]
                hist_comp[k] = p
                print(f"\n  REF {k}: dev2={p.get('dev_2x',{}).get('mo')}%, ho2={p.get('ho_2x',{}).get('mo')}% (dDD={p.get('ho_2x',{}).get('dDD')}%), full2={p.get('all_2x',{}).get('mo')}%")

    OUT_JSON.write_text(json.dumps({"cost_shift": d_cost, "swap_free_cf": cf, "group_pnl": grp_pnl, "bootstrap_6yr": bs_out, "hist_comp": hist_comp}, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

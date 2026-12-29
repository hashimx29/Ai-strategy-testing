"""Final Risk-Committee Audit for ALL18_invvol (& Family-Parity / ALL17_noFR_invdd).

Verifies:
  1. Exact scale at: (a) Full 6-yr Fixed DD <= 10%, (b) Full 6-yr Compounded DD <= 10%,
     (c) Worst standalone sub-window DD (2018-21 vs 2022-23 reset to $100) <= 10%.
  2. Equal-Risk-Per-Family (8 orthogonal families, zero 2022-23 peeking!) vs ALL18_invvol.
  3. Exact Risk Ladder for ALL18_invvol & ALL17_noFR_invdd (Fixed + Compounded + 2x Stress).
  4. Honest trade-by-trade cost audit (total spread, slip, comm, swap across all 18 sleeves!).
  5. Saves reports/goal_final_risk_audit.json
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
from BacktesterScripts.goal_holdout_2022_2023 import (
    DEV_END,
    DEV_START,
    HO_END,
    MONTHS_ALL,
    MONTHS_DEV,
    MONTHS_HO,
    STARTING_EQ,
    _clip,
    _cstats,
    _monthly,
    _w_from_dev,
    r_connors,
    r_day_bo_m15,
    r_donchian,
    r_fri_short,
    r_h4_sma,
    r_s01,
    r_s03,
    r_s08,
    r_s10,
    r_s11,
    r_s12,
    r_tom,
    r_wk_mom4,
)

REPORT_PATH = REPO_ROOT / "reports" / "goal_final_risk_audit.json"


def _cost_totals(trades: list, sc: float = 1.0) -> dict:
    ts = _clip(trades, DEV_START, HO_END, True)
    return {
        "n": len(ts),
        "gross_usd": round(sum(float(t.gross_pnl_usd) for t in ts) * sc, 2),
        "spread_usd": round(sum(float(t.spread_cost_usd) for t in ts) * sc, 2),
        "slip_usd": round(sum(float(t.slippage_cost_usd) for t in ts) * sc, 2),
        "comm_usd": round(sum(float(t.commission_usd) for t in ts) * sc, 2),
        "swap_usd": round(sum(float(t.swap_cost_usd) for t in ts) * sc, 2),
        "net_usd": round(sum(float(t.net_pnl_usd) for t in ts) * sc, 2),
    }


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    def run_all(cm: float):
        return {
            "S01_TokyoCoil":     (r_s01(cm, False), 1.0),
            "S03_Apollo_SMA50":  (r_s03(cm, False), 1.0),
            "S08_BO43h_US100":   (r_s08(cm, False), 1.0),
            "S10_OpenMom_US100": (r_s10(cm, False), 1.0),
            "S11_IBS_3Mkt":      (r_s11(cm, ("US100", "EURGBP", "BRENTCMDUSD"), "prev_hi"), 1.0 / 3.0),
            "S12_FR_US100":      (r_s12("US100", cm, 60, (10, 5), "lon_ny", 4.5), 1.0),
            "N_ID_USDJPY":       (r_day_bo_m15("USDJPY", cm, "id"), 1.0),
            "N_ID_XAUUSD":       (r_day_bo_m15("XAUUSD", cm, "id"), 1.0),
            "N_NR7_EURUSD":      (r_day_bo_m15("EURUSD", cm, "nr7"), 1.0),
            "N_NR7_US100":       (r_day_bo_m15("US100", cm, "nr7"), 1.0),
            "N_H4SMA_US100":     (r_h4_sma("US100", cm), 1.0),
            "N_DC10_US100":      (r_donchian("US100", cm, 10, 5, True), 1.0),
            "N_DC20_BRENT":      (r_donchian("BRENTCMDUSD", cm, 20, 10, False), 1.0),
            "N_WK_Mom4_US100":   (r_wk_mom4("US100", cm), 1.0),
            "N_TOM_XAUUSD":      (r_tom("XAUUSD", cm), 1.0),
            "N_FriS_USDJPY":     (r_fri_short("USDJPY", cm), 1.0),
            "N_CRSI2_BRENT":     (r_connors("BRENTCMDUSD", cm, False), 1.0),
            "N_CumRSI2_US30":    (r_connors("US30", cm, True), 1.0),
        }

    tr1 = run_all(1.0); tr2 = run_all(2.0)
    m1 = pd.DataFrame({k: _monthly(v[0], MONTHS_ALL, v[1]) for k, v in tr1.items()}, index=MONTHS_ALL)
    m2 = pd.DataFrame({k: _monthly(v[0], MONTHS_ALL, v[1]) for k, v in tr2.items()}, index=MONTHS_ALL)
    all18 = list(m1.columns)
    all17 = [c for c in all18 if c != "S12_FR_US100"]

    # 1. Cost ledger for all 18 sleeves
    tot_n = tot_g = tot_sp = tot_sl = tot_cm = tot_sw = tot_net = 0.0
    for k, (ts, sc) in tr1.items():
        ct = _cost_totals(ts, sc)
        tot_n += ct["n"]; tot_g += ct["gross_usd"]; tot_sp += ct["spread_usd"]; tot_sl += ct["slip_usd"]
        tot_cm += ct["comm_usd"]; tot_sw += ct["swap_usd"]; tot_net += ct["net_usd"]
    cost_ledger = {
        "total_trades_6yr": int(tot_n),
        "gross_pnl_sum_1x": round(tot_g, 2),
        "spread_cost_sum": round(tot_sp, 2),
        "slippage_cost_sum": round(tot_sl, 2),
        "commission_cost_sum": round(tot_cm, 2),
        "swap_cost_sum": round(tot_sw, 2),
        "total_friction_paid": round(tot_sp + tot_sl + tot_cm + tot_sw, 2),
        "net_pnl_sum_1x": round(tot_net, 2),
        "friction_pct_of_gross": round((tot_sp + tot_sl + tot_cm + tot_sw) / max(tot_g, 1.0) * 100.0, 1),
    }
    print("=== TOTAL 6-YEAR COST LEDGER (ALL 18 SLEEVES UNWEIGHTED) ===")
    print(" ", cost_ledger)

    # 2. Compare ALL18_invvol vs ALL17_noFR_invdd vs Equal-Risk-Per-Family (8 families, zero peeking!)
    fam_map = {
        "FX_AsiaCoil": ["S01_TokyoCoil"],
        "Idx_RedRev":  ["S03_Apollo_SMA50"],
        "Idx_VolBO":   ["S08_BO43h_US100"],
        "Idx_OpenMom": ["S10_OpenMom_US100"],
        "MeanRev_D1":  ["S11_IBS_3Mkt", "N_CRSI2_BRENT", "N_CumRSI2_US30"],
        "Idx_FrontR":  ["S12_FR_US100"],
        "Crabel_Comp": ["N_ID_USDJPY", "N_ID_XAUUSD", "N_NR7_EURUSD", "N_NR7_US100"],
        "Trend_Cal":   ["N_H4SMA_US100", "N_DC10_US100", "N_DC20_BRENT", "N_WK_Mom4_US100", "N_TOM_XAUUSD", "N_FriS_USDJPY"],
    }
    fam_ser1 = pd.DataFrame({f: sum(m1[c] * _w_from_dev(m1.loc[MONTHS_DEV], cols, "inv_vol")[c] for c in cols) / len(cols) for f, cols in fam_map.items()}, index=MONTHS_ALL)
    fam_ser2 = pd.DataFrame({f: sum(m2[c] * _w_from_dev(m1.loc[MONTHS_DEV], cols, "inv_vol")[c] for c in cols) / len(cols) for f, cols in fam_map.items()}, index=MONTHS_ALL)
    fw = _w_from_dev(fam_ser1.loc[MONTHS_DEV], list(fam_map.keys()), "inv_vol")

    books = {
        "ALL18_invvol":      (sum(m1[c] * _w_from_dev(m1.loc[MONTHS_DEV], all18, "inv_vol")[c] for c in all18),
                              sum(m2[c] * _w_from_dev(m1.loc[MONTHS_DEV], all18, "inv_vol")[c] for c in all18),
                              {k: round(v, 4) for k, v in _w_from_dev(m1.loc[MONTHS_DEV], all18, "inv_vol").items()}),
        "ALL17_noFR_invdd":  (sum(m1[c] * _w_from_dev(m1.loc[MONTHS_DEV], all17, "inv_dd")[c] for c in all17),
                              sum(m2[c] * _w_from_dev(m1.loc[MONTHS_DEV], all17, "inv_dd")[c] for c in all17),
                              {k: round(v, 4) for k, v in _w_from_dev(m1.loc[MONTHS_DEV], all17, "inv_dd").items()}),
        "FAM8_Parity_invvol": (sum(fam_ser1[f] * fw[f] for f in fam_map),
                               sum(fam_ser2[f] * fw[f] for f in fam_map),
                               {k: round(v, 4) for k, v in fw.items()}),
    }

    print("\n=== STRICT RISK-COMMITTEE CHECK: 3 DEFINITIONS OF 'MAX DD <= 10.0%' ===")
    out_books = {}
    for bn, (s1, s2, w) in books.items():
        # Binary-search exact multiplier for (a) 6yr Fixed DD=9.9%, (b) 6yr Comp DD=9.9%, (c) Worst sub-window reset DD=9.9%
        def _find_sc(kind: str) -> float:
            lo, hi = 0.05, 5.0
            for _ in range(30):
                mid = 0.5 * (lo + hi)
                if kind == "fix6": dd = _cstats(s1 * mid, 6.0)["dd"]
                elif kind == "comp6": dd = _cstats(s1 * mid, 6.0)["comp_dd"]
                else: dd = max(_cstats(s1.loc[MONTHS_DEV] * mid, 4.0)["dd"], _cstats(s1.loc[MONTHS_HO] * mid, 2.0)["dd"])
                if dd <= 9.95: lo = mid
                else: hi = mid
            return lo

        sc_fix = _find_sc("fix6")
        sc_comp = _find_sc("comp6")
        sc_sub = _find_sc("sub")
        a = _cstats(s1 * sc_fix, 6.0); a2 = _cstats(s2 * sc_fix, 6.0)
        b = _cstats(s1 * sc_comp, 6.0); b2 = _cstats(s2 * sc_comp, 6.0)
        c = _cstats(s1 * sc_sub, 6.0); c2 = _cstats(s2 * sc_sub, 6.0)
        cagr_b = ((b["comp_end"] / 100.0) ** (1.0 / 6.0) - 1.0) * 100.0
        geo_mo_b = ((b["comp_end"] / 100.0) ** (1.0 / 72.0) - 1.0) * 100.0
        print(f"\n  [{bn}]")
        print(f"    (a) 6yr Fixed DD<=10% (mult={sc_fix:.2f}x):  {a['mo_pct']:.2f}%/mo fixed (${a['end']:.0f}, DD={a['dd']:.2f}%, Cal={a['calmar']:.2f}, Sh={a['sharpe']:.2f}, 2x=${a2['end']:.0f}) | Comp=${a['comp_end']:.0f} (CompDD={a['comp_dd']:.2f}%)")
        print(f"    (b) 6yr Comp  DD<=10% (mult={sc_comp:.2f}x):  {geo_mo_b:.2f}%/mo geo / {b['mo_pct']:.2f}%/mo fix (Comp=${b['comp_end']:.0f}, CAGR={cagr_b:.1f}%, CompDD={b['comp_dd']:.2f}%, 2xFix=${b2['end']:.0f})")
        print(f"    (c) Sub-Win   DD<=10% (mult={sc_sub:.2f}x):  {c['mo_pct']:.2f}%/mo fix (${c['end']:.0f}, 6yrDD={c['dd']:.2f}%, 2xFix=${c2['end']:.0f}) | HO22-23 resetDD={_cstats(s1.loc[MONTHS_HO]*sc_sub,2.0)['dd']:.2f}%")
        out_books[bn] = {
            "weights": w,
            "fix6_dd10": {"mult": round(sc_fix, 3), **{k: v for k, v in a.items() if not k.startswith("_")}, "end_2x": a2["end"]},
            "comp6_dd10": {"mult": round(sc_comp, 3), "geo_mo_pct": round(geo_mo_b, 2), "comp_cagr": round(cagr_b, 2), **{k: v for k, v in b.items() if not k.startswith("_")}, "end_2x_fix": b2["end"]},
            "subwin_dd10": {"mult": round(sc_sub, 3), **{k: v for k, v in c.items() if not k.startswith("_")}, "ho_reset_dd": _cstats(s1.loc[MONTHS_HO] * sc_sub, 2.0)["dd"], "end_2x_fix": c2["end"]},
        }

    REPORT_PATH.write_text(json.dumps({"cost_ledger_18_sleeves": cost_ledger, "books": out_books}, indent=2))
    print(f"\nSAVED: {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()

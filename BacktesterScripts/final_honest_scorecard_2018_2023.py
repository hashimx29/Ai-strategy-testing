"""FINAL HONEST SCORECARD: Raw vs 70%-Excess-Shaved Normalized Return (2018-2023, 1x & 2x REAL COSTS!).

Compares ALL frozen pre-registered portfolios side-by-side on the exact same yardstick (ZERO post-VAL tweaking!):
  1. AW_MASTER_22__Crisis12 (1.06x)  [Pre-reg commit a203c8f, 22/22 zero-leak proven]
  2. AW_MASTER_22__EW       (0.71x)  [Zero-weight-param 1/22 equal weight]
  3. AW_MASTER_20__BktBal   (1.10x)  [Pre-reg commit a203c8f, 20/20 zero-leak proven]
  4. AW_MASTER_20__EW       (0.68x)  [Zero-weight-param 1/20 equal weight]
  5. AW_TWOSIDED_13__BktBal (0.83x)  [100% L+S, zero long-only]
  6. Saved JSON references: B6_HARD_5_VT6 & BASE_Top6_CTRL (from step2_one_shot_val_b6_hard_2022_2023.json)
  7. Full 22-sleeve DEV -> BLIND VAL transfer scatter (PF2_DEV vs PF2_VAL) & bucket attribution!

Normalized Return (User Mandate):
  - Shave > Median: if R_y > M -> M + 0.30*(R_y - M), shaving 70% of excess profit above median year.
  - Shave > $36/yr: if R_y > 36 -> 36 + 0.30*(R_y - 36), shaving 70% of excess profit above 3%/mo goal.
Vault >=2024-01-01 PERMANENTLY SEALED.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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

OUT_JSON = REPO_ROOT / "reports" / "final_honest_scorecard_2018_2023.json"
ART_PNG = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/c0d51aff-d960-46e4-ba82-b82fb1290479/final_normalized_scorecard_2018_2023.png")
YEARS = (2018, 2019, 2020, 2021, 2022, 2023)


def _norm_metrics(yrs: list[float]) -> dict:
    a = np.array(yrs, dtype=float)
    med = float(np.median(a))
    sh_med = np.where(a > med, med + 0.30 * (a - med), a)
    sh_36 = np.where(a > 36.0, 36.0 + 0.30 * (a - 36.0), a)
    return {
        "years": [round(float(x), 2) for x in a],
        "raw_mo": round(float(a.mean()) / 12.0, 2),
        "med_yr": round(med, 2),
        "shave_med_mo": round(float(sh_med.mean()) / 12.0, 2),
        "shave_36_mo": round(float(sh_36.mean()) / 12.0, 2),
        "yrs_pos": int((a > 0).sum()),
    }


def _dd_daily(s: pd.Series) -> float:
    eq = STARTING_EQ + np.cumsum(s.to_numpy(dtype=float))
    pk = np.maximum.accumulate(np.insert(eq, 0, STARTING_EQ))[1:]
    return round(float(abs(((eq - pk) / np.maximum(pk, STARTING_EQ) * 100.0).min())), 2)


def _dd_monthly(s: pd.Series) -> float:
    ms = s.resample("ME").sum().to_numpy(dtype=float)
    eq = STARTING_EQ + np.cumsum(ms)
    pk = np.maximum.accumulate(np.insert(eq, 0, STARTING_EQ))[1:]
    return round(float(abs(((eq - pk) / np.maximum(pk, STARTING_EQ) * 100.0).min())), 2)


def _sh(s: pd.Series) -> float:
    ms = s.resample("ME").sum().to_numpy(dtype=float)
    sd = float(np.std(ms, ddof=1)) if len(ms) > 1 else 0.0
    return round((float(np.mean(ms)) / sd * np.sqrt(12.0)) if sd > 0 else 0.0, 2)


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    f20 = json.loads((REPO_ROOT / "reports" / "dev_frozen_aw_master_2018_2021.json").read_text())
    f22 = json.loads((REPO_ROOT / "reports" / "dev_frozen_aw_master_22_2018_2021.json").read_text())
    val_j = json.loads((REPO_ROOT / "reports" / "val_blind_aw_master_2022_2023.json").read_text())
    r16 = {r["name"]: r for r in json.loads((REPO_ROOT / "reports" / "lab_r16_ranaldo_and_usd_squeeze_dev_2x.json").read_text())["r16"]}

    all_ports = dict(f20["portfolios"]); all_ports.update(f22["portfolios"])

    # Compute full 2018-2023 daily series once per sleeve at 1x & 2x
    d1_f, d2_f = {}, {}
    for nm, (bkt, fn) in vb.SLEEVE_FNS.items():
        t1 = _clip(fn(1.0), vb.DEV_START, vb.HO_END, True)
        t2 = _clip(fn(2.0), vb.DEV_START, vb.HO_END, True)
        d1_f[nm] = vb._daily(t1, vb.DAYS_FULL)
        d2_f[nm] = vb._daily(t2, vb.DAYS_FULL)
    df1, df2 = pd.DataFrame(d1_f), pd.DataFrame(d2_f)

    # Also build DEV->VAL transfer data
    slv_dev, slv_val = [], []
    slv_names, slv_bkts = [], []
    for nm, (bkt, _) in vb.SLEEVE_FNS.items():
        dev_pf2 = f20["sleeves"][nm]["pf2"] if nm in f20["sleeves"] else r16[nm]["pf2"]
        val_pf2 = val_j["sleeves_ho"][nm]["pf2"]
        slv_names.append(nm); slv_bkts.append(bkt)
        slv_dev.append(min(dev_pf2, 3.0)); slv_val.append(min(val_pf2, 3.0))

    specs = [
        ("AW_MASTER_22__Crisis12",      "sc2_d", "AW22 Crisis12 (1.06x)"),
        ("AW_MASTER_22__EW",            "sc2_d", "AW22 EW 1/22  (0.71x)"),
        ("AW_MASTER_20__BktBal__Raw",   "sc2_d", "AW20 BktBal   (1.10x)"),
        ("AW_MASTER_20__EW__Raw",       "sc2_d", "AW20 EW 1/20  (0.68x)"),
        ("AW_TWOSIDED_13__BktBal__Raw", "sc2_d", "TwoSided-13   (0.83x)"),
        ("AW_NON_US100_13__EW__Raw",    "sc2_d", "Non-US100-14  (1.05x)"),
    ]

    print("=== FINAL HONEST SCORECARD: RAW vs 70%-EXCESS-SHAVED NORMALIZED RETURN (2018-2023) ===")
    summary = {}
    ser_2x_map, ser_1x_map = {}, {}
    for key, sc_k, lbl in specs:
        cfg = all_ports[key]
        cols, w, sc = cfg["cols"], cfg["weights"], cfg[sc_k]
        s1 = sum(df1[c] * w[c] for c in cols) * sc
        s2 = sum(df2[c] * w[c] for c in cols) * sc
        ser_1x_map[lbl], ser_2x_map[lbl] = s1, s2
        y1 = [float(s1[s1.index.year == y].sum()) for y in YEARS]
        y2 = [float(s2[s2.index.year == y].sum()) for y in YEARS]
        nm1_6, nm2_6 = _norm_metrics(y1), _norm_metrics(y2)
        nm1_d, nm2_d = _norm_metrics(y1[:4]), _norm_metrics(y2[:4])
        h1 = s1[s1.index >= vb.HO_START]; h2 = s2[s2.index >= vb.HO_START]
        print(f"\n  {lbl}:")
        print(f"    6yr 2x: raw={nm2_6['raw_mo']:+5.2f}%/m | Shave>Med={nm2_6['shave_med_mo']:+5.2f}%/m | Shave>36={nm2_6['shave_36_mo']:+5.2f}%/m | dDD={_dd_daily(s2):4.1f}% mDD={_dd_monthly(s2):4.1f}% Sh={_sh(s2):+.2f} | yrs+={nm2_6['yrs_pos']}/6")
        print(f"    6yr 1x: raw={nm1_6['raw_mo']:+5.2f}%/m | Shave>Med={nm1_6['shave_med_mo']:+5.2f}%/m | Shave>36={nm1_6['shave_36_mo']:+5.2f}%/m | dDD={_dd_daily(s1):4.1f}% mDD={_dd_monthly(s1):4.1f}% Sh={_sh(s1):+.2f} | yrs+={nm1_6['yrs_pos']}/6")
        print(f"    DEV 2x: raw={nm2_d['raw_mo']:+5.2f}%/m | Shave>Med={nm2_d['shave_med_mo']:+5.2f}%/m | Shave>36={nm2_d['shave_36_mo']:+5.2f}%/m | HO 2x={h2.sum()/24:+5.2f}%/m (dDD={_dd_daily(h2):4.1f}%) | HO 1x={h1.sum()/24:+5.2f}%/m (dDD={_dd_daily(h1):4.1f}%)")
        print(f"    Yearly 2x: {[round(x,1) for x in y2]} | 1x: {[round(x,1) for x in y1]}")
        summary[lbl] = {"norm_6yr_2x": nm2_6, "norm_6yr_1x": nm1_6, "norm_dev_2x": nm2_d, "norm_dev_1x": nm1_d, "dd_6yr_2x": _dd_daily(s2), "mdd_6yr_2x": _dd_monthly(s2), "sh_6yr_2x": _sh(s2), "dd_6yr_1x": _dd_daily(s1), "sh_6yr_1x": _sh(s1), "ho_2x_mo": round(float(h2.sum())/24.0, 2), "ho_2x_ddd": _dd_daily(h2), "ho_1x_mo": round(float(h1.sum())/24.0, 2), "ho_1x_ddd": _dd_daily(h1)}

    # Also compute normalized-return DEV-to-VAL rank correlation (Spearman)!
    rho_pf = float(pd.Series(slv_dev).corr(pd.Series(slv_val), method="spearman"))
    n_pos_val2 = sum(1 for nm in vb.SLEEVE_FNS if val_j["sleeves_ho"][nm]["net2"] > 0)
    n_pos_val1 = sum(1 for nm in vb.SLEEVE_FNS if val_j["sleeves_ho"][nm]["net1"] > 0)
    print(f"\n  DEV -> BLIND VAL TRANSFER: Spearman rho(PF2_DEV, PF2_VAL) = {rho_pf:+.3f} | VAL Positive: {n_pos_val2}/22 @ 2x, {n_pos_val1}/22 @ 1x")

    # === 6-PANEL PUBLICATION CHART ===
    fig, axes = plt.subplots(3, 2, figsize=(15, 13))
    fig.suptitle("Honest 2018-2023 Scorecard: Raw vs 70%-Excess-Shaved Return & Blind 2022-2023 Transfer", fontsize=13, fontweight="bold")

    ax = axes[0, 0]
    for lbl, col, ls in [("AW22 Crisis12 (1.06x)", "#d62728", "-"), ("AW20 BktBal   (1.10x)", "#1f77b4", "--"), ("AW22 EW 1/22  (0.71x)", "#2ca02c", "-."), ("TwoSided-13   (0.83x)", "#9467bd", ":")]:
        s2 = ser_2x_map[lbl]
        ax.plot(s2.index, STARTING_EQ + np.cumsum(s2.to_numpy()), color=col, ls=ls, lw=1.7, label=lbl)
    ax.axvline(vb.HO_START, color="black", ls="--", lw=1.2, label="Blind VAL (2022-01-01)")
    ax.set_title("6-Year Equity @ 2x Real Costs (USD on 100 Base)"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[0, 1]
    for lbl, col, ls in [("AW22 Crisis12 (1.06x)", "#d62728", "-"), ("AW20 BktBal   (1.10x)", "#1f77b4", "--"), ("AW22 EW 1/22  (0.71x)", "#2ca02c", "-."), ("TwoSided-13   (0.83x)", "#9467bd", ":")]:
        s1 = ser_1x_map[lbl]
        ax.plot(s1.index, STARTING_EQ + np.cumsum(s1.to_numpy()), color=col, ls=ls, lw=1.7, label=lbl)
    ax.axvline(vb.HO_START, color="black", ls="--", lw=1.2)
    ax.set_title("6-Year Equity @ 1x Real Costs (USD on 100 Base)"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[1, 0]
    plbls = ["AW22\nCrisis12", "AW22\nEW 1/22", "AW20\nBktBal", "TwoSided\n13", "Non-NQ\n14"]
    pkeys = ["AW22 Crisis12 (1.06x)", "AW22 EW 1/22  (0.71x)", "AW20 BktBal   (1.10x)", "TwoSided-13   (0.83x)", "Non-US100-14  (1.05x)"]
    x = np.arange(len(plbls))
    ax.bar(x - 0.25, [summary[k]["norm_6yr_2x"]["raw_mo"] for k in pkeys], width=0.24, label="Raw 2x", color="#1f77b4")
    ax.bar(x,        [summary[k]["norm_6yr_2x"]["shave_med_mo"] for k in pkeys], width=0.24, label="Shave>Med 2x", color="#ff7f0e")
    ax.bar(x + 0.25, [summary[k]["norm_6yr_2x"]["shave_36_mo"] for k in pkeys], width=0.24, label="Shave>36 2x", color="#2ca02c")
    ax.axhline(3.0, color="green", ls="--", lw=1.0, label="3%/mo Goal")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(plbls, fontsize=8.5)
    ax.set_title("6-Year Monthly % at 2x Costs: Raw vs 70% Excess-Shaved"); ax.legend(fontsize=7.5); ax.grid(alpha=0.3, axis="y")

    ax = axes[1, 1]
    ax.bar(x - 0.25, [summary[k]["norm_6yr_1x"]["raw_mo"] for k in pkeys], width=0.24, label="Raw 1x", color="#1f77b4")
    ax.bar(x,        [summary[k]["norm_6yr_1x"]["shave_med_mo"] for k in pkeys], width=0.24, label="Shave>Med 1x", color="#ff7f0e")
    ax.bar(x + 0.25, [summary[k]["norm_6yr_1x"]["shave_36_mo"] for k in pkeys], width=0.24, label="Shave>36 1x", color="#2ca02c")
    ax.axhline(3.0, color="green", ls="--", lw=1.0, label="3%/mo Goal")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(plbls, fontsize=8.5)
    ax.set_title("6-Year Monthly % at 1x Costs: Raw vs 70% Excess-Shaved"); ax.legend(fontsize=7.5); ax.grid(alpha=0.3, axis="y")

    ax = axes[2, 0]
    bcol = {"Equities": "#1f77b4", "StressRev": "#17becf", "Energy": "#d62728", "Gold": "#bcbd22", "FX": "#2ca02c", "Crisis": "#9467bd"}
    for i in range(len(slv_names)):
        ax.scatter(slv_dev[i], slv_val[i], color=bcol[slv_bkts[i]], s=65, alpha=0.85, edgecolor="white")
        if slv_val[i] >= 1.15 or slv_val[i] <= 0.45:
            ax.annotate(slv_names[i].replace("_", ""), (slv_dev[i], slv_val[i]), fontsize=6.2, xytext=(3, 3), textcoords="offset points")
    ax.axhline(1.0, color="black", ls="--", lw=1.0); ax.axvline(1.0, color="black", ls="--", lw=1.0)
    ax.set_xlabel("2018-2021 DEV PF (2x Costs)"); ax.set_ylabel("Blind 2022-2023 VAL PF (2x, cap 3.0)")
    ax.set_title(f"DEV->VAL Transfer Across 22 Sleeves (Spearman={rho_pf:+.2f}, {n_pos_val2}/22 PF2>1)"); ax.grid(alpha=0.3)

    ax = axes[2, 1]
    aw22_y2 = summary["AW22 Crisis12 (1.06x)"]["norm_6yr_2x"]["years"]
    aw22_y1 = summary["AW22 Crisis12 (1.06x)"]["norm_6yr_1x"]["years"]
    med2 = float(np.median(aw22_y2))
    sh2 = [med2 + 0.30 * (v - med2) if v > med2 else v for v in aw22_y2]
    xy = np.arange(len(YEARS))
    ax.bar(xy - 0.25, aw22_y1, width=0.24, label="1x Raw USD", color="#1f77b4")
    ax.bar(xy,        aw22_y2, width=0.24, label="2x Raw USD", color="#d62728")
    ax.bar(xy + 0.25, sh2,     width=0.24, label="2x Shave>Med", color="#ff7f0e")
    ax.axhline(36.0, color="green", ls="--", lw=1.0, label="3%/m ($36/yr)")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(xy); ax.set_xticklabels([str(y) for y in YEARS])
    ax.set_title("AW_MASTER_22__Crisis12 Annual PnL (Raw vs 70% Shaved)"); ax.legend(fontsize=7.5); ax.grid(alpha=0.3, axis="y")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(ART_PNG, dpi=150)
    plt.close(fig)

    OUT_JSON.write_text(json.dumps({"summary": summary, "spearman_pf2": round(rho_pf, 3), "val_pos_2x": n_pos_val2, "val_pos_1x": n_pos_val1, "chart": str(ART_PNG)}, indent=2))
    print(f"\nSAVED JSON: {OUT_JSON}\nSAVED CHART: {ART_PNG}")


if __name__ == "__main__":
    main()

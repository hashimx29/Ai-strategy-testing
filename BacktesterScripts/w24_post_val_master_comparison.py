"""POST-VAL MASTER COMPARISON CHART: AW22 vs WF_V2 vs WF_V3 vs ROCKSOLID (Blind 2022-2023 + Full 2018-2023).

Runs ONLY after val_blind_wf_v2_2022_2023.py, val_blind_wf_v3_2022_2023.py, and
val_blind_rs_ablation_2022_2023.py finish post-07:02:03 UTC!
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))

from engine.auditor.audit import audit_script
from engine.core_engine.execution_costs import ExecutionEngine  # noqa: F401
from engine.core_engine.position_manager import PositionManager  # noqa: F401
from engine.data_feeder.data_loader import load_bars  # noqa: F401

OUT_PNG = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/c0d51aff-d960-46e4-ba82-b82fb1290479/master_blind_val_comparison_2018_2023.png")
OUT_JSON = REPO_ROOT / "reports" / "master_blind_val_comparison_2018_2023.json"


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    if not rep.passed:
        raise RuntimeError(rep.format())

    aw = json.loads((REPO_ROOT / "reports" / "final_honest_scorecard_2018_2023.json").read_text())["summary"]
    v2 = json.loads((REPO_ROOT / "reports" / "val_blind_wf_v2_2022_2023.json").read_text())
    v3 = json.loads((REPO_ROOT / "reports" / "val_blind_wf_v3_2022_2023.json").read_text())
    rs = json.loads((REPO_ROOT / "reports" / "val_blind_rocksolid_2022_2023.json").read_text())
    rs_ch_path = REPO_ROOT / "reports" / "val_blind_rs_ch_2022_2023.json"
    rs_ch = json.loads(rs_ch_path.read_text()) if rs_ch_path.exists() else None

    rows = [
        ("AW22_EW",        aw["AW22 EW 1/22  (0.71x)"]["ho_1x_mo"], aw["AW22 EW 1/22  (0.71x)"]["ho_2x_mo"], aw["AW22 EW 1/22  (0.71x)"]["norm_6yr_1x"]["shave_med_mo"], aw["AW22 EW 1/22  (0.71x)"]["norm_6yr_2x"]["shave_med_mo"], aw["AW22 EW 1/22  (0.71x)"]["dd_6yr_2x"], aw["AW22 EW 1/22  (0.71x)"]["norm_6yr_1x"]["yrs_pos"], 47.2),
        ("AW22_Cri12",     aw["AW22 Crisis12 (1.06x)"]["ho_1x_mo"], aw["AW22 Crisis12 (1.06x)"]["ho_2x_mo"], aw["AW22 Crisis12 (1.06x)"]["norm_6yr_1x"]["shave_med_mo"], aw["AW22 Crisis12 (1.06x)"]["norm_6yr_2x"]["shave_med_mo"], aw["AW22 Crisis12 (1.06x)"]["dd_6yr_2x"], aw["AW22 Crisis12 (1.06x)"]["norm_6yr_1x"]["yrs_pos"], 47.2),
    ]
    items = [
        ("WF_V2_EW24",   v2["portfolios"]["ports_max_yrdd_995"]["WF_V2_EW_24"]),
        ("WF_V2_IV24",   v2["portfolios"]["ports_max_yrdd_995"]["WF_V2_IV_24"]),
        ("WF_V2_ZSW12",  v2["portfolios"]["ports_max_yrdd_995"]["WF_V2_ZERO_SWAP_12"]),
        ("WF_V3_IV27",   v3["portfolios"]["WF_V3_IV_27"]),
        ("WF_V3_EW27",   v3["portfolios"]["WF_V3_EW_27"]),
        ("WF_V3_ZSW15",  v3["portfolios"]["WF_V3_ZERO_SWAP_15"]),
        ("RS_IV21",      rs["portfolios"]["RS_IV_21"]),
        ("RS_EW21",      rs["portfolios"]["RS_EW_21"]),
        ("RS_ZSW_IV14",  rs["portfolios"]["RS_ZSW_IV_14"]),
    ]
    if rs_ch is not None:
        items.extend([
            ("RS_CH_IV21",  rs_ch["portfolios"]["RS_CH_IV_21"]),
            ("RS_CH_ZSW14", rs_ch["portfolios"]["RS_CH_ZSW_IV_14"]),
        ])
    for lbl, d in items:
        swp = d["val_cost_1x"]["swap_pct_fric"] if "val_cost_1x" in d else d["val_swap_pct_fric"]
        rows.append((lbl, d["ho_1x"]["raw_m"], d["ho_2x"]["raw_m"], d["full_1x"]["sh_med_m"], d["full_2x"]["sh_med_m"], d["full_2x"]["dDD"], d["full_1x"]["yp"], swp))

    names = [r[0] for r in rows]
    x = np.arange(len(rows))
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.6))
    fig.suptitle("MASTER HEAD-TO-HEAD: Blind 2022-2023 VAL & Full 6-Yr 2018-2023 (70%-Excess-Shaved Normalized Returns)", fontsize=13, fontweight="bold")

    ax = axes[0, 0]
    ax.bar(x - 0.18, [r[1] for r in rows], width=0.35, color="#1f77b4", label="Blind HO 1x (%/m)")
    ax.bar(x + 0.18, [r[2] for r in rows], width=0.35, color="#d62728", label="Blind HO 2x (%/m)")
    ax.axhline(0, color="black", lw=0.9); ax.axhline(3.0, color="green", ls=":", lw=1.0)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=28, fontsize=8.0)
    ax.set_title("Standalone Blind 2022-2023 VAL Monthly Return (Fresh $100)"); ax.legend(fontsize=8.0); ax.grid(alpha=0.3, axis="y")

    ax = axes[0, 1]
    ax.bar(x - 0.18, [r[3] for r in rows], width=0.35, color="#1f77b4", label="6yr 1x Shave>Med (%/m)")
    ax.bar(x + 0.18, [r[4] for r in rows], width=0.35, color="#2ca02c", label="6yr 2x Shave>Med (%/m)")
    ax.axhline(3.0, color="green", ls=":", lw=1.0, label="3%/mo Goal")
    ax.set_ylim(0, max(r[3] for r in rows) * 1.24)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=28, fontsize=8.0)
    ax.set_title("Full 6-Year (2018-2023) 70%-Excess-Shaved Monthly Return"); ax.legend(loc="upper left", fontsize=7.6, ncol=2); ax.grid(alpha=0.3, axis="y")

    ax = axes[1, 0]
    ax.bar(x, [r[5] for r in rows], color=["#2ca02c" if r[5] <= 10.0 else "#ff7f0e" if r[5] <= 15.0 else "#d62728" for r in rows])
    ax.axhline(10.0, color="black", ls="--", lw=1.1, label="10% DD Cap")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=28, fontsize=8.0)
    ax.set_title("Full 6-Year (2018-2023) TRUE Daily DD % @ 2x Real Costs"); ax.legend(fontsize=8.0); ax.grid(alpha=0.3, axis="y")

    ax = axes[1, 1]
    ax.bar(x, [r[7] for r in rows], color=["#2ca02c" if r[7] < 20.0 else "#ff7f0e" if r[7] < 35.0 else "#d62728" for r in rows])
    ax.axhline(47.2, color="red", ls="--", lw=1.0, label="AW22 VAL Swap Drag (47.2%)")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=28, fontsize=8.0)
    ax.set_title("Blind 2022-2023 Swap Share of Friction (%) — Lower = More Swap-Immune!"); ax.legend(fontsize=8.0); ax.grid(alpha=0.3, axis="y")

    plt.tight_layout(rect=[0, 0, 1, 0.96]); fig.savefig(OUT_PNG, dpi=150); plt.close(fig)
    OUT_JSON.write_text(json.dumps({"rows": [dict(zip(["name", "ho1", "ho2", "f6_shM1", "f6_shM2", "f6_dDD2", "f6_yp1", "val_swp_pct"], r)) for r in rows]}, indent=2))
    print(f"SAVED: {OUT_JSON}\nSAVED: {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()

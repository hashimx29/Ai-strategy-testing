"""WAVE 16: DEV Institutional Visual Dashboard — PCA Scree, ±15% Neighborhood, 2x-3.5x Stress, & Crisis Alpha (2018-2021).

Generates a single publication-grade 4-panel PNG strictly summarizing Waves 10-14 DEV torture audits
(ZERO peeking at 2022-2023; vault >=2024 permanently sealed!).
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

OUT_PNG = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/c0d51aff-d960-46e4-ba82-b82fb1290479/wf_v2_dev_torture_dashboard.png")


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    if not rep.passed:
        raise RuntimeError(rep.format())

    w10 = json.loads((REPO_ROOT / "reports" / "w10_calm_trend_and_harder_stress_dev_2x.json").read_text())["brutal_stress"]
    w12 = json.loads((REPO_ROOT / "reports" / "w12_allocator_torture_and_beta_audit_dev.json").read_text())
    w14 = json.loads((REPO_ROOT / "reports" / "w14_all27_param_neighborhood_stability_dev.json").read_text())["portfolios"]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.6))
    fig.suptitle("WF_V2 Institutional Torture & Robustness Dashboard (Strictly 2018-2021 DEV | Pre-VAL Commit eff85f4)", fontsize=13, fontweight="bold")

    # Panel 1: Whole-portfolio ±15% parameter neighborhood
    ax = axes[0, 0]
    pnames = ["EW_24", "IV_24", "BKTRP_24", "IV_27", "ZERO_SWAP_12"]
    x = np.arange(len(pnames))
    ax.bar(x - 0.25, [w14[f"WF_V2_{p}"]["ALL_LOW"]["sh_med_m"] for p in pnames], width=0.25, color="#ff7f0e", label="ALL -15% Params")
    ax.bar(x, [w14[f"WF_V2_{p}"]["BASE"]["sh_med_m"] for p in pnames], width=0.25, color="#2ca02c", label="BASE (Frozen)")
    ax.bar(x + 0.25, [w14[f"WF_V2_{p}"]["ALL_HIGH"]["sh_med_m"] for p in pnames], width=0.25, color="#1f77b4", label="ALL +15% Params")
    ax.axhline(0, color="black", lw=0.8)
    ax.axhline(3.0, color="green", ls=":", lw=1.0, label="3%/mo Goal")
    ax.set_xticks(x); ax.set_xticklabels(pnames, rotation=14, fontsize=8.5)
    ax.set_ylabel("70%-Shaved Monthly Return (2x Costs)")
    ax.set_title("Simultaneous ±15% Shift Across ALL 24/27 Sleeves (21/27 3/3 Pass)"); ax.legend(fontsize=7.8); ax.grid(alpha=0.3, axis="y")

    # Panel 2: Cost Stress Ladder 2.0x .. 3.5x + Drop Top 3
    ax = axes[0, 1]
    tags = ["2.0x", "2.5x", "3.0x", "3.5x", "2x_DROP_TOP3"]
    lbls_t = ["2.0x", "2.5x", "3.0x", "3.5x", "2x Drop\nTop-3/Slv"]
    xt = np.arange(len(tags))
    for nm, col, mk in [("WF_V2_BKTRP_24", "#2ca02c", "o"), ("WF_V2_IV_24", "#1f77b4", "s"), ("WF_V2_EW_24", "#ff7f0e", "^"), ("WF_V2_ZERO_SWAP_12", "#9467bd", "D")]:
        ax.plot(xt, [w10[nm][t]["sh_med_m"] for t in tags], color=col, marker=mk, lw=1.8, label=nm.replace("WF_V2_", ""))
    ax.axhline(0, color="black", ls="--", lw=0.9)
    ax.set_xticks(xt); ax.set_xticklabels(lbls_t, fontsize=8.5)
    ax.set_ylabel("70%-Shaved Monthly Return %")
    ax.set_title("Brutal Cost Stress (up to 3.5x!) & Tail-Drop Survival (DEV)"); ax.legend(fontsize=8.0); ax.grid(alpha=0.3)

    # Panel 3: Crisis-Day Alpha (US100 Worst 20, Worst 50, 2018-Q4, 2020-COVID)
    ax = axes[1, 0]
    wcols = ["crisis_w20_usd", "crisis_w50_usd", "q4_2018_usd", "covid_2020_usd"]
    wlbls = ["Worst 20\nUS100 Days", "Worst 50\nUS100 Days", "2018 Q4\nSelloff", "2020 COVID\nCrash"]
    xw = np.arange(len(wcols))
    ax.bar(xw - 0.25, [w12["portfolios"]["WF_V2_EW_24"][k] for k in wcols], width=0.25, color="#ff7f0e", label="EW_24")
    ax.bar(xw, [w12["portfolios"]["WF_V2_BKTRP_24"][k] for k in wcols], width=0.25, color="#2ca02c", label="BKTRP_24")
    ax.bar(xw + 0.25, [w12["portfolios"]["WF_V2_ZERO_SWAP_12"][k] for k in wcols], width=0.25, color="#9467bd", label="ZERO_SWAP_12")
    ax.axhline(0, color="black", lw=0.9)
    ax.set_xticks(xw); ax.set_xticklabels(wlbls, fontsize=8.5)
    ax.set_ylabel("Net USD PnL @ 2x Real Costs")
    ax.set_title("True Crisis Alpha During Equity Selloffs (DEV 2018-2021)"); ax.legend(fontsize=8.0); ax.grid(alpha=0.3, axis="y")

    # Panel 4: Drop-1-Market Survival (no_US100 .. no_FX)
    ax = axes[1, 1]
    mkts = ["no_US100", "no_US30", "no_GOLD", "no_BRENT", "no_FX"]
    xm = np.arange(len(mkts))
    ax.bar(xm - 0.25, [w12["portfolios"]["WF_V2_EW_24"]["drop_market_shM2"][k] for k in mkts], width=0.25, color="#ff7f0e", label="EW_24")
    ax.bar(xm, [w12["portfolios"]["WF_V2_IV_24"]["drop_market_shM2"][k] for k in mkts], width=0.25, color="#1f77b4", label="IV_24")
    ax.bar(xm + 0.25, [w12["portfolios"]["WF_V2_BKTRP_24"]["drop_market_shM2"][k] for k in mkts], width=0.25, color="#2ca02c", label="BKTRP_24")
    ax.axhline(0, color="black", lw=0.9)
    ax.set_xticks(xm); ax.set_xticklabels([m.replace("no_", "No ") for m in mkts], fontsize=8.8)
    ax.set_ylabel("70%-Shaved Monthly Return % (2x)")
    ax.set_title(f"Single-Market Removal Test | PCA N_eff = {w12['pca_n_eff_24']:.1f}/24"); ax.legend(fontsize=8.0); ax.grid(alpha=0.3, axis="y")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_PNG, dpi=150)
    plt.close(fig)
    print(f"SAVED: {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()

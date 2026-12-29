"""WAVE 25: DEV Monthly-Returns Heatmap (2018-01 .. 2021-12) for RS_IV_21 & WF_V3_IV_27 (2x Real Costs).

Visual check for hidden seasonal clusters or single-month windfalls strictly on DEV 2018-2021.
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
from BacktesterScripts.goal_holdout_2022_2023 import _clip
from BacktesterScripts.dev_build_and_wf_v2_2018_2021 import DAYS_DEV, DEV_END, DEV_START, SLEEVES, _daily
from BacktesterScripts.dev_wf_v3_with_outd_freeze import OUTD_SLEEVES

OUT_PNG = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/c0d51aff-d960-46e4-ba82-b82fb1290479/wf_v3_rs_monthly_heatmap_dev.png")


def _grid(dser: pd.Series) -> tuple[np.ndarray, list[int]]:
    ms = dser.resample("ME").sum()
    yrs = [2018, 2019, 2020, 2021]
    mat = np.zeros((4, 12), dtype=float)
    for ts, val in ms.items():
        if ts.year in yrs:
            mat[yrs.index(ts.year), ts.month - 1] = float(val)
    return mat, yrs


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    if not rep.passed:
        raise RuntimeError(rep.format())

    frz_v3 = json.loads((REPO_ROOT / "reports" / "dev_frozen_wf_v3_pre_val.json").read_text())
    frz_rs = json.loads((REPO_ROOT / "reports" / "dev_frozen_rocksolid_ablation.json").read_text())
    em_v3 = frz_v3["portfolios"]["WF_V3_IV_27"]["eff_mults"]
    em_rs = frz_rs["portfolios"]["RS_IV_21"]["eff_mults"]
    needed = sorted(set(em_v3) | set(em_rs))
    fns = {c: (OUTD_SLEEVES[c] if c in OUTD_SLEEVES else SLEEVES[c][4]) for c in needed}
    df2 = pd.DataFrame({c: _daily(_clip(fn(2.0), DEV_START, DEV_END, True)) for c, fn in fns.items()}, index=DAYS_DEV)

    p_v3 = sum(df2[c] * m for c, m in em_v3.items())
    p_rs = sum(df2[c] * m for c, m in em_rs.items())

    fig, axes = plt.subplots(2, 1, figsize=(14.5, 6.8))
    fig.suptitle("Monthly Return % Heatmap (2x Real Costs, MAX Fresh-$100 yrDD2 <= 9.96%, DEV 2018-2021)", fontsize=13, fontweight="bold")
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    for ax, title, s in [(axes[0], "WF_V3_IV_27 (27 Sleeves, DSR=0.993, Swap=18.4%)", p_v3), (axes[1], "RS_IV_21 (21 Rock-Solid Sleeves, DSR=0.984, Swap=16.4%)", p_rs)]:
        mat, yrs = _grid(s)
        im = ax.imshow(mat, cmap="RdYlGn", vmin=-8, vmax=14, aspect="auto")
        for r in range(4):
            for c in range(12):
                ax.text(c, r, f"{mat[r, c]:+.1f}%", ha="center", va="center", fontsize=8.0, color="black")
        ax.set_xticks(range(12)); ax.set_xticklabels(months)
        ax.set_yticks(range(4)); ax.set_yticklabels([f"{y} (Σ={mat[i].sum():+.0f}%)" for i, y in enumerate(yrs)])
        pos_m = int((mat > 0).sum())
        ax.set_title(f"{title} | {pos_m}/48 Months Positive ({pos_m/48*100:.1f}%)")
        fig.colorbar(im, ax=ax, shrink=0.85, pad=0.01)

    plt.tight_layout(rect=[0, 0, 1, 0.94]); fig.savefig(OUT_PNG, dpi=150); plt.close(fig)
    print(f"SAVED: {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()

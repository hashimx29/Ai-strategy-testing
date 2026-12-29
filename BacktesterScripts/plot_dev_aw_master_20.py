"""DEV-ONLY 4-Panel Visual Diagnostics for Frozen Clean-Slate AW_MASTER_20 (2018-2021 DEV ONLY!)."""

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
from BacktesterScripts.step1b_exact_base6_replication_dev_2x import DEV_END, DEV_START, _daily
from BacktesterScripts.dev_freeze_aw_master_20 import MASTER_META, _bucket_rp

OUT_PNG = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/c0d51aff-d960-46e4-ba82-b82fb1290479/aw_master_20_dev_diagnostics.png")


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    if not rep.passed:
        raise RuntimeError(rep.format())
    frozen = json.loads((REPO_ROOT / "reports" / "dev_frozen_aw_master_2018_2021.json").read_text())
    r14 = json.loads((REPO_ROOT / "reports" / "lab_r14_harder_dev_stress_and_crisis.json").read_text())
    cfg = frozen["portfolios"]["AW_MASTER_20__BktBal__Raw"]
    cols, w, sc = cfg["cols"], cfg["weights"], cfg["sc2_d"]

    d1 = pd.DataFrame({c: _daily(_clip(MASTER_META[c][2](1.0), DEV_START, DEV_END, True)) for c in cols})
    d2 = pd.DataFrame({c: _daily(_clip(MASTER_META[c][2](2.0), DEV_START, DEV_END, True)) for c in cols})
    p1 = sum(d1[c] * w[c] for c in cols) * sc
    p2 = sum(d2[c] * w[c] for c in cols) * sc

    dd_mat = {}
    for c in cols:
        eq = STARTING_EQ + d2[c].cumsum()
        pk = eq.cummax().clip(lower=STARTING_EQ)
        dd_mat[c] = (eq - pk) / pk
    dd_corr = pd.DataFrame(dd_mat).corr().to_numpy(dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    fig.suptitle("AW_MASTER_20 Clean-Slate DEV Diagnostics (2018-2021 Strictly | Zero 2022-2023 Peeking)", fontsize=13, fontweight="bold")

    ax = axes[0, 0]
    eq1 = STARTING_EQ + np.cumsum(p1.to_numpy()); eq2 = STARTING_EQ + np.cumsum(p2.to_numpy())
    pk2 = np.maximum.accumulate(np.insert(eq2, 0, STARTING_EQ))[1:]
    dd2 = (eq2 - pk2) / np.maximum(pk2, STARTING_EQ) * 100.0
    ax.plot(p1.index, eq1, color="#1f77b4", lw=1.8, label=f"1x Costs (+{p1.sum()/48:.2f}%/m, Sh=+3.01)")
    ax.plot(p2.index, eq2, color="#d62728", lw=1.8, label=f"2x Costs (+{p2.sum()/48:.2f}%/m, Sh=+2.03)")
    ax.set_title("2018-2021 DEV Equity Curve (USD on 100 Base, 1.10x Scale)"); ax.legend(fontsize=8.5); ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.fill_between(p2.index, dd2, 0, color="#d62728", alpha=0.18)
    ax2.set_ylim(-25, 5); ax2.set_ylabel("2x Daily DD %", fontsize=8, color="#d62728")

    ax = axes[0, 1]
    im = ax.imshow(dd_corr, cmap="RdBu_r", vmin=-0.6, vmax=0.8, aspect="auto")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=90, fontsize=6.5)
    ax.set_yticks(range(len(cols))); ax.set_yticklabels(cols, fontsize=6.5)
    ax.set_title("DEV Drawdown Correlation Matrix (avg = +0.078)")
    fig.colorbar(im, ax=ax, shrink=0.82)

    ax = axes[1, 0]
    cl = r14["cost_ladder"]
    xs = list(cl.keys())
    ax.plot(xs, [cl[k]["BktBal"]["mo"] for k in xs], "o-", color="#d62728", lw=2, label="BktBal (1.10x)")
    ax.plot(xs, [cl[k]["EW"]["mo"] for k in xs], "s--", color="#2ca02c", lw=1.7, label="EW (0.68x)")
    ax.axhline(3.0, color="green", ls="--", lw=1.0, label="3%/mo Goal")
    ax.axhline(0.0, color="black", lw=0.8)
    for i, k in enumerate(xs):
        ax.annotate(f"DD {cl[k]['BktBal']['dDD']:.1f}%", (i, cl[k]["BktBal"]["mo"]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.5)
    ax.set_title("DEV Cost Stress Ladder (1.0x to 3.5x Real Dukascopy Spreads)"); ax.legend(fontsize=8.5); ax.grid(alpha=0.3)

    ax = axes[1, 1]
    rng = np.random.default_rng(7)
    base_caps = np.array([0.25, 0.12, 0.22, 0.18, 0.18, 0.05])
    bn = ["Equities", "StressRev", "Energy", "Gold", "FX", "Crisis"]
    mos = []
    for _ in range(500):
        jit = base_caps * rng.uniform(0.6, 1.4, size=6)
        wt = _bucket_rp(d2, cols, {bn[i]: float(jit[i]) for i in range(6)})
        px = sum(d2[c] * wt[c] for c in cols) * sc
        mos.append(float(px.sum()) / 48.0)
    ax.hist(mos, bins=24, color="#1f77b4", alpha=0.75, edgecolor="white")
    ax.axvline(3.0, color="green", ls="--", lw=1.4, label="3.0%/mo Goal")
    ax.axvline(np.median(mos), color="#d62728", lw=1.6, label=f"Median ({np.median(mos):.2f}%/m)")
    ax.set_title("Bucket-Weight Perturbation (±40%, 500 draws, 2x DEV)"); ax.legend(fontsize=8.5); ax.grid(alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_PNG, dpi=150)
    plt.close(fig)
    print(f"SAVED DEV CHART: {OUT_PNG}")


if __name__ == "__main__":
    main()

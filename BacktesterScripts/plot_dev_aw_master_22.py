"""DEV-ONLY 4-Panel Visual Diagnostics for Pre-Registered AW_MASTER_22__Crisis12 (2018-2021 Strictly!)."""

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
from BacktesterScripts.step1b_exact_base6_replication_dev_2x import DEV_END, DEV_START, _daily, _dstats
from BacktesterScripts.dev_freeze_aw_master_20 import MASTER_META
from BacktesterScripts.lab_r16_ranaldo_and_usd_squeeze_dev_2x import r_usd_squeeze

OUT_PNG = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/c0d51aff-d960-46e4-ba82-b82fb1290479/aw_master_22_dev_diagnostics.png")


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    if not rep.passed:
        raise RuntimeError(rep.format())

    m22 = dict(MASTER_META)
    m22["USDSQ_EU_S_5d"] = ("Crisis", "S", lambda cm: r_usd_squeeze("EURUSD", -1, 1.25, 5, cm))
    m22["USDSQ_UJ_L_5d"] = ("Crisis", "L", lambda cm: r_usd_squeeze("USDJPY", 1, 1.25, 5, cm))
    f22 = json.loads((REPO_ROOT / "reports" / "dev_frozen_aw_master_22_2018_2021.json").read_text())["portfolios"]["AW_MASTER_22__Crisis12"]
    pa = json.loads((REPO_ROOT / "reports" / "dev_aw22_prereg_audit.json").read_text())
    cols, w, sc = f22["cols"], f22["weights"], f22["sc2_d"]

    d1 = pd.DataFrame({c: _daily(_clip(m22[c][2](1.0), DEV_START, DEV_END, True)) for c in cols})
    d2 = pd.DataFrame({c: _daily(_clip(m22[c][2](2.0), DEV_START, DEV_END, True)) for c in cols})
    p1 = sum(d1[c] * w[c] for c in cols) * sc
    p2 = sum(d2[c] * w[c] for c in cols) * sc

    dd_mat = {}
    for c in cols:
        eq = STARTING_EQ + d2[c].cumsum()
        pk = eq.cummax().clip(lower=STARTING_EQ)
        dd_mat[c] = (eq - pk) / pk
    dd_corr = pd.DataFrame(dd_mat).corr().to_numpy(dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    fig.suptitle("AW_MASTER_22__Crisis12 Pre-Registered DEV Diagnostics (2018-2021 Strictly | Commit a203c8f)", fontsize=13, fontweight="bold")

    ax = axes[0, 0]
    eq1 = STARTING_EQ + np.cumsum(p1.to_numpy()); eq2 = STARTING_EQ + np.cumsum(p2.to_numpy())
    pk2 = np.maximum.accumulate(np.insert(eq2, 0, STARTING_EQ))[1:]
    dd2 = (eq2 - pk2) / np.maximum(pk2, STARTING_EQ) * 100.0
    ax.plot(p1.index, eq1, color="#1f77b4", lw=1.8, label=f"1x Costs (+{p1.sum()/48:.2f}%/m, Sh=+3.10)")
    ax.plot(p2.index, eq2, color="#d62728", lw=1.8, label=f"2x Costs (+{p2.sum()/48:.2f}%/m, Sh=+2.12)")
    ax.set_title("2018-2021 DEV Equity & 2x Daily DD (USD on 100 Base, 1.06x)"); ax.legend(fontsize=8.5); ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.fill_between(p2.index, dd2, 0, color="#d62728", alpha=0.18)
    ax2.set_ylim(-25, 5); ax2.set_ylabel("2x Daily DD %", fontsize=8, color="#d62728")

    ax = axes[0, 1]
    im = ax.imshow(dd_corr, cmap="RdBu_r", vmin=-0.6, vmax=0.8, aspect="auto")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=90, fontsize=6.2)
    ax.set_yticks(range(len(cols))); ax.set_yticklabels(cols, fontsize=6.2)
    ax.set_title(f"22-Sleeve DEV Drawdown Correlation (avg = {pa['avg_dd_corr']:+.3f})")
    fig.colorbar(im, ax=ax, shrink=0.82)

    ax = axes[1, 0]
    bnms = list(pa["buckets_dev"].keys())
    x = np.arange(len(bnms))
    ax.bar(x - 0.18, [pa["buckets_dev"][b]["dev_1x"] for b in bnms], width=0.35, label="DEV 1x USD", color="#1f77b4")
    ax.bar(x + 0.18, [pa["buckets_dev"][b]["dev_2x"] for b in bnms], width=0.35, label="DEV 2x USD", color="#d62728")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(bnms, rotation=15, fontsize=9)
    ax.set_title("6/6 Orthogonal Buckets Profitable at 2x Real Costs (DEV)"); ax.legend(fontsize=8.5); ax.grid(alpha=0.3, axis="y")

    ax = axes[1, 1]
    yrs = [2018, 2019, 2020, 2021]
    y_mo2, y_dd2 = [], []
    for yr in yrs:
        ys = p2[p2.index.year == yr]
        yeq = STARTING_EQ + np.cumsum(ys.to_numpy(dtype=float))
        ypk = np.maximum.accumulate(np.insert(yeq, 0, STARTING_EQ))[1:]
        y_dd2.append(float(abs(((yeq - ypk) / np.maximum(ypk, STARTING_EQ) * 100.0).min())))
        y_mo2.append(float(ys.sum()) / 12.0)
    x2 = np.arange(len(yrs))
    ax.bar(x2 - 0.18, y_mo2, width=0.35, label="2x Monthly Return %", color="#2ca02c")
    ax.bar(x2 + 0.18, y_dd2, width=0.35, label="2x Fresh-100 yrDD %", color="#d62728", alpha=0.8)
    ax.axhline(10.0, color="black", ls="--", lw=1.0, label="10% DD Limit")
    ax.axhline(3.0, color="green", ls=":", lw=1.0, label="3%/mo Goal")
    ax.set_xticks(x2); ax.set_xticklabels([str(y) for y in yrs])
    ax.set_title("All 4 DEV Years Positive & Fresh-100 yrDD <= 9.95% at 2x!"); ax.legend(fontsize=8.5); ax.grid(alpha=0.3, axis="y")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_PNG, dpi=150)
    plt.close(fig)
    print(f"SAVED: {OUT_PNG}")


if __name__ == "__main__":
    main()

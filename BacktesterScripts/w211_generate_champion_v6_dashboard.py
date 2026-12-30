"""W211: Generate publication-grade 4-panel dashboard PNG for CHAMPION_V6 (03_V5+IBS2_U75_50)
from verified JSON summaries (w181, w205, w206, monthly CSV) — zero extra holdout runs!
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
REPORTS = REPO_ROOT / "reports"
ART_DIR = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/c0d51aff-d960-46e4-ba82-b82fb1290479")
OUT_PNG = ART_DIR / "champion_v6_final_dashboard.png"


def main():
    w205 = json.loads((REPORTS / "w205_bonus_holdout12_ibs2_us100_2018_2026.json").read_text())
    w206 = json.loads((REPORTS / "w206_champion_v6_audit10_stress_dev_val.json").read_text())
    mdf = pd.read_csv(REPORTS / "champion_v6_monthly_2021_2026_1x.csv")

    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5), dpi=130)
    fig.patch.set_facecolor("#0f141c")
    for ax in axes.flat:
        ax.set_facecolor("#141b26")
        ax.grid(color="#2a3545", linewidth=0.6, alpha=0.7)

    # Panel 1: Yearly Returns 1x (V5 vs V6)
    ax = axes[0, 0]
    y_v5 = w205["years_1x"]["00_CHAMP_V5"]
    y_v6 = w205["years_1x"]["03_V5+IBS2_U75_50"]
    yrs = list(y_v6.keys())
    x = np.arange(len(yrs))
    w = 0.36
    b1 = ax.bar(x - w / 2, [y_v5[y] for y in yrs], w, color="#64748b", label="CHAMPION_V5 (11 slv)")
    b2 = ax.bar(x + w / 2, [y_v6[y] for y in yrs], w, color="#22c55e", label="CHAMPION_V6 (12 slv)")
    for rect in b2:
        hv = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, hv + 0.8, f"{hv:+.1f}%", ha="center", va="bottom", fontsize=7.5, color="#e2e8f0")
    ax.set_xticks(x)
    ax.set_xticklabels(yrs)
    ax.set_title("Annual Returns (1× Real Costs, Static $10k) — 9/9 Green Years", fontsize=11, fontweight="bold", color="#f8fafc")
    ax.set_ylabel("Return (%)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    # Panel 2: Cost Stress Ladder (RawCal & ShavCal20, DEV+VAL)
    ax = axes[0, 1]
    cl = w206["cost_ladder"]
    cms = list(cl.keys())
    xc = np.arange(len(cms))
    rc = [cl[k]["raw_cal"] for k in cms]
    sc = [cl[k]["shav_cal_20"] for k in cms]
    ax.plot(xc, rc, marker="o", linewidth=2.4, color="#38bdf8", label="Raw Calmar")
    ax.plot(xc, sc, marker="s", linewidth=2.4, color="#f59e0b", label="Shaved Calmar (cap 20%)")
    for i, (r, s) in enumerate(zip(rc, sc)):
        ax.text(i, r + 0.18, f"{r:.2f}", ha="center", fontsize=8, color="#38bdf8")
        ax.text(i, s - 0.35, f"{s:.2f}", ha="center", fontsize=8, color="#f59e0b")
    ax.set_xticks(xc)
    ax.set_xticklabels(cms)
    ax.set_ylim(0, max(rc) + 1.1)
    ax.set_title("Cost Stress Ladder (1.0× → 3.0× Real Costs + Swaps, DEV+VAL)", fontsize=11, fontweight="bold", color="#f8fafc")
    ax.set_ylabel("Calmar Ratio")
    ax.legend(frameon=False, fontsize=8.5)

    # Panel 3: Asset PnL Share (1x, DEV+VAL)
    ax = axes[1, 0]
    ash = w206["asset_share_1x"]
    labels = list(ash.keys())
    vals = list(ash.values())
    colors = ["#38bdf8", "#facc15", "#a78bfa", "#fb7185", "#94a3b8"]
    bars = ax.barh(labels[::-1], vals[::-1], color=colors[: len(labels)][::-1], height=0.58)
    for rect, v in zip(bars, vals[::-1]):
        ax.text(v + 0.7, rect.get_y() + rect.get_height() / 2, f"{v:.1f}%", va="center", fontsize=9, fontweight="bold", color="#f8fafc")
    ax.set_xlim(0, max(vals) + 9)
    ax.set_title("CHAMPION_V6 Asset PnL Share (1×, Balanced 5-Asset Book)", fontsize=11, fontweight="bold", color="#f8fafc")
    ax.set_xlabel("% of Total Scaled PnL")

    # Panel 4: Cumulative Return Curve (2021–Jul 2026, 1x) + Key Stats Box
    ax = axes[1, 1]
    t = pd.to_datetime(mdf["month"])
    cum = mdf["cum_ret_pct"].to_numpy()
    ax.plot(t, cum, color="#22c55e", linewidth=2.3, label="CHAMPION_V6 Cum Ret (1×)")
    ax.fill_between(t, 0, cum, color="#22c55e", alpha=0.14)
    f1 = w205["full_1x"]["03_V5+IBS2_U75_50"]
    f2 = w205["full_2x"]["03_V5+IBS2_U75_50"]
    h1 = w205["holdout_1x"]["03_V5+IBS2_U75_50"]
    h2 = w205["holdout_2x"]["03_V5+IBS2_U75_50"]
    box = (
        f"FULL 2018–Jul 2026 (Static $10k)\n"
        f"1×: +{f1['ret_pct']:.1f}% | DD {f1['dd_pct']:.1f}% | RCal {f1['raw_cal']:.2f} | Sh20 {f1['shav_cal_20']:.2f}\n"
        f"2×: +{f2['ret_pct']:.1f}% | DD {f2['dd_pct']:.1f}% | RCal {f2['raw_cal']:.2f} | Sh20 {f2['shav_cal_20']:.2f}\n\n"
        f"HOLDOUT 2018–2020\n"
        f"1×: +{h1['ret_pct']:.1f}% | DD {h1['dd_pct']:.1f}% | RCal {h1['raw_cal']:.2f} | Sh20 {h1['shav_cal_20']:.2f}\n"
        f"2×: +{h2['ret_pct']:.1f}% | DD {h2['dd_pct']:.1f}% | RCal {h2['raw_cal']:.2f} | Sh20 {h2['shav_cal_20']:.2f}\n"
        f"12 Sleeves | Zero-Lookahead (max diff = 0.0)"
    )
    ax.text(0.03, 0.96, box, transform=ax.transAxes, va="top", fontsize=8.0, color="#e2e8f0",
            family="monospace", bbox=dict(boxstyle="round,pad=0.45", facecolor="#0f172a", edgecolor="#334155", alpha=0.92))
    ax.set_title("Cumulative Equity Curve (DEV + VAL 2021–Jul 2026, 1×)", fontsize=11, fontweight="bold", color="#f8fafc")
    ax.set_ylabel("Cumulative Return (%)")

    fig.suptitle("CHAMPION_V6 (03_V5+IBS2_U75_50) — Final Production Dashboard", fontsize=14.5, fontweight="bold", color="#f8fafc", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(OUT_PNG, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved dashboard -> {OUT_PNG}")


if __name__ == "__main__":
    main()

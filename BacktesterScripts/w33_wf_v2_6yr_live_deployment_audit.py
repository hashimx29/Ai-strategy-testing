"""WAVE 33: Production Live-Deployment Audit for Pre-Registered WF_V2 Winners (2018-2023, NO Re-Tuning).

Vault >= 2024-01-01 permanently sealed via _load_full_pre2024!
Produces:
1. Full 72-month (2018-01 .. 2023-12) monthly return heatmap PNG for WF_V2_ZERO_SWAP_12 & WF_V2_IV_24 @ 2x real costs.
2. Exact concurrent open-position stats (P50 / P95 / Max) & trades/month.
3. Exact per-year PnL & TRUE Daily DD across 2018..2023 at both 1x & 2x (FULL 9.95% & SAFE 0.75x CONS).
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
from engine.research.walk_forward import true_daily_drawdown_pct
from BacktesterScripts.goal_holdout_2022_2023 import _clip
import BacktesterScripts.val_blind_wf_v2_2022_2023 as v2

OUT_JSON = REPO_ROOT / "reports" / "w33_wf_v2_live_deployment_audit.json"
OUT_PNG = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/c0d51aff-d960-46e4-ba82-b82fb1290479/wf_v2_72mo_heatmap_2018_2023.png")


def _grid72(dser: pd.Series) -> tuple[np.ndarray, list[int]]:
    ms = dser.resample("ME").sum()
    yrs = sorted(set(dser.index.year))
    mat = np.zeros((len(yrs), 12), dtype=float)
    for ts, val in ms.items():
        if ts.year in yrs:
            mat[yrs.index(ts.year), ts.month - 1] = float(val)
    return mat, yrs


def _concurrency(trades_by_slv: dict[str, list], days: pd.DatetimeIndex) -> dict:
    cnt = np.zeros(len(days), dtype=int)
    imap = {d: i for i, d in enumerate(days)}
    tot = 0
    for trs in trades_by_slv.values():
        tot += len(trs)
        for t in trs:
            tin = pd.Timestamp(t.entry_time)
            tout = pd.Timestamp(t.exit_time)
            tin = (tin.tz_localize("UTC") if tin.tzinfo is None else tin.tz_convert("UTC")).normalize()
            tout = (tout.tz_localize("UTC") if tout.tzinfo is None else tout.tz_convert("UTC")).normalize()
            i0 = imap.get(tin); i1 = imap.get(tout, i0)
            if i0 is not None:
                cnt[i0:max(i0, i1) + 1] += 1
    active = cnt[cnt > 0]
    return {
        "total_trades_6yr": int(tot),
        "trades_per_month": round(tot / 72.0, 1),
        "conc_p50": int(np.median(active)) if len(active) else 0,
        "conc_p95": int(np.percentile(active, 95)) if len(active) else 0,
        "conc_max": int(cnt.max()),
        "pct_days_in_market": round(float((cnt > 0).mean() * 100.0), 1),
    }


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    if not rep.passed:
        raise RuntimeError(rep.format())

    frz = json.loads((REPO_ROOT / "reports" / "dev_frozen_wf_v2_pre_val.json").read_text())
    v2._LOAD_END = v2.HO_END
    t1 = {c: _clip(fn(1.0), v2.DEV_START, v2.HO_END, True) for c, fn in v2.SLEEVES.items()}
    t2 = {c: _clip(fn(2.0), v2.DEV_START, v2.HO_END, True) for c, fn in v2.SLEEVES.items()}

    out = {}
    fig, axes = plt.subplots(2, 1, figsize=(14.8, 8.2))
    fig.suptitle("WF_V2 Final 72-Month Return Heatmap (2018-2023 @ 2x Real Costs | Dashed Line = Blind 2022-2023 VAL)", fontsize=12.5, fontweight="bold")
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    for idx_ax, lbl in enumerate(("WF_V2_ZERO_SWAP_12", "WF_V2_IV_24", "WF_V2_EW_24")):
        em = frz["ports_max_yrdd_995"][lbl]["eff_mults"]
        s1 = sum(v2._daily(t1[c], v2.DAYS_FULL) * m for c, m in em.items())
        s2 = sum(v2._daily(t2[c], v2.DAYS_FULL) * m for c, m in em.items())
        yrs = sorted(set(s2.index.year))
        yr_stats = {}
        for y in yrs:
            y1 = s1[s1.index.year == y]; y2 = s2[s2.index.year == y]
            yr_stats[str(y)] = {
                "pnl_1x": round(float(y1.sum()), 2), "dDD_1x": true_daily_drawdown_pct(y1, v2.STARTING_EQ),
                "pnl_2x": round(float(y2.sum()), 2), "dDD_2x": true_daily_drawdown_pct(y2, v2.STARTING_EQ),
            }
        conc = _concurrency({c: t2[c] for c in em}, v2.DAYS_FULL)
        # Safe live scale targeting ~5% max DEV annual DD (~0.5x of FULL, or 0.75x CONS 6.5%)
        safe_sc = 6.50 / 9.95
        s2_safe = s2 * safe_sc
        g_dd_safe2 = true_daily_drawdown_pct(s2_safe, v2.STARTING_EQ)
        mat2, yrs2 = _grid72(s2)
        pos_m = int((mat2 > 0).sum())
        out[lbl] = {
            "n_sleeves": len(em),
            "eff_mults": {k: round(v, 5) for k, v in em.items()},
            "concurrency": conc,
            "months_pos_2x": f"{pos_m}/72 ({pos_m/72*100:.1f}%)",
            "cons650_6yr_dDD2_linear": g_dd_safe2,
            "annual_1x_2x": yr_stats,
        }
        print(f"=== {lbl} ({len(em)} slv) | {conc['trades_per_month']} tr/mo | conc P50={conc['conc_p50']} P95={conc['conc_p95']} max={conc['conc_max']} | inMkt={conc['pct_days_in_market']}% | {pos_m}/72 mo+ @2x ===")
        for y in yrs:
            d = yr_stats[str(y)]
            print(f"  {y}: 1x={d['pnl_1x']:+6.1f}$ (dDD={d['dDD_1x']:.1f}%) | 2x={d['pnl_2x']:+6.1f}$ (dDD={d['dDD_2x']:.1f}%)")
        if idx_ax < 2:
            ax = axes[idx_ax]
            im = ax.imshow(mat2, cmap="RdYlGn", vmin=-6, vmax=12, aspect="auto")
            for r in range(len(yrs2)):
                for c in range(12):
                    ax.text(c, r, f"{mat2[r, c]:+.1f}%", ha="center", va="center", fontsize=7.8, color="black")
            ax.axhline(3.5, color="black", ls="--", lw=1.8)
            ax.set_xticks(range(12)); ax.set_xticklabels(months)
            ax.set_yticks(range(len(yrs2))); ax.set_yticklabels([f"{y} ({'VAL' if y >= 2022 else 'DEV'} Σ={mat2[i].sum():+.0f}%)" for i, y in enumerate(yrs2)])
            ax.set_title(f"{lbl} ({len(em)} Sleeves) | {pos_m}/72 Months Positive @ 2x ({pos_m/72*100:.1f}%) | {conc['trades_per_month']} tr/mo")
            fig.colorbar(im, ax=ax, shrink=0.85, pad=0.01)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT_PNG, dpi=150)
    plt.close(fig)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"SAVED JSON: {OUT_JSON}\nSAVED PNG:  {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()

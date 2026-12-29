"""WAVE 27: RS_IV_21 21x21 Correlation Matrix, Asset-Class & L/S Exposure, and Worst-5-Day Anatomy (DEV 2018-2021).

STRICTLY < 2022-01-01! Zero peeking at 2022-2023! Vault >=2024 sealed!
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

OUT_JSON = REPO_ROOT / "reports" / "w27_rs_iv_21_corr_and_exposure_dev.json"
OUT_PNG = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/c0d51aff-d960-46e4-ba82-b82fb1290479/rs_iv_21_corr_and_exposure_dev.png")


def _asset_of(name: str) -> str:
    for k, v in [("US100", "US100"), ("US30", "US30"), ("XAUUSD", "XAUUSD"), ("_AU_", "XAUUSD"), ("BRENT", "BRENT"), ("_BR_", "BRENT"), ("EURGBP", "EURGBP"), ("USDJPY", "USDJPY"), ("_UJ_", "USDJPY")]:
        if k in name:
            return v
    return "OTHER"


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    if not rep.passed:
        raise RuntimeError(rep.format())

    frz_rs = json.loads((REPO_ROOT / "reports" / "dev_frozen_rocksolid_ablation.json").read_text())
    em = frz_rs["portfolios"]["RS_IV_21"]["eff_mults"]
    cols = sorted(em.keys())
    fns = {c: (OUTD_SLEEVES[c] if c in OUTD_SLEEVES else SLEEVES[c][4]) for c in cols}
    tr2 = {c: _clip(fn(2.0), DEV_START, DEV_END, True) for c, fn in fns.items()}
    df2 = pd.DataFrame({c: _daily(tr2[c]) for c in cols}, index=DAYS_DEV)
    df2_w = pd.DataFrame({c: df2[c] * em[c] for c in cols}, index=DAYS_DEV)

    # 1. Pairwise daily correlation matrix
    corr = df2.corr().fillna(0.0)
    iu = np.triu_indices(len(cols), k=1)
    vals = corr.to_numpy()[iu]
    high_pairs = []
    for r, c in zip(*iu):
        rv = float(corr.iloc[r, c])
        if abs(rv) >= 0.25:
            high_pairs.append({"a": cols[r], "b": cols[c], "corr": round(rv, 3)})
    high_pairs.sort(key=lambda x: -abs(x["corr"]))

    # 2. Asset-class & directional exposure (by PnL contribution & by daily std contribution)
    pnl_by_asset: dict[str, float] = {}
    vol_by_asset: dict[str, float] = {}
    dir_pnl = {"Long-Only": 0.0, "Short-Only": 0.0, "Two-Sided": 0.0}
    dir_cnt = {"Long-Only": 0, "Short-Only": 0, "Two-Sided": 0}
    dir_risk = {"Long-Only": 0.0, "Short-Only": 0.0, "Two-Sided": 0.0}
    for c in cols:
        a = _asset_of(c)
        pnl_by_asset[a] = pnl_by_asset.get(a, 0.0) + float(df2_w[c].sum())
        vol_by_asset[a] = vol_by_asset.get(a, 0.0) + float(df2_w[c].std())
        n_l = sum(1 for t in tr2[c] if int(t.direction) > 0)
        n_s = len(tr2[c]) - n_l
        dk = "Long-Only" if n_s == 0 else ("Short-Only" if n_l == 0 else "Two-Sided")
        dir_pnl[dk] += float(df2_w[c].sum())
        dir_cnt[dk] += 1
        dir_risk[dk] += float(df2_w[c].std())

    # 3. Portfolio worst 5 days anatomy
    port_d = df2_w.sum(axis=1)
    worst5 = []
    for dt in port_d.nsmallest(5).index:
        row_c = df2_w.loc[dt]
        top_losers = [{"sleeve": k, "usd": round(float(v), 2)} for k, v in row_c.nsmallest(3).items() if v < -0.1]
        worst5.append({"date": dt.strftime("%Y-%m-%d"), "port_usd": round(float(port_d.loc[dt]), 2), "n_losing_sleeves": int((row_c < 0).sum()), "top_losers": top_losers})

    # 4. Effective diversification ratio (sum std / port std)
    div_ratio = float(df2_w.std().sum() / max(port_d.std(), 1e-9))

    print("=== WAVE 27: RS_IV_21 CORRELATION, EXPOSURE & TAIL ANATOMY (DEV 2018-2021, 2x) ===")
    print(f"Pairwise daily corr (210 pairs): min={vals.min():+.3f} med={np.median(vals):+.3f} p95={np.percentile(vals,95):+.3f} max={vals.max():+.3f}")
    print(f"Diversification Ratio (sum sigma / port sigma): {div_ratio:.2f}x")
    print(f"Pairs with |corr| >= 0.25 ({len(high_pairs)}):")
    for hp in high_pairs[:8]:
        print(f"  {hp['a']} <-> {hp['b']}: {hp['corr']:+.3f}")
    print("Asset-class weighted 2x PnL share & standalone sigma sum:")
    tot_p = sum(pnl_by_asset.values())
    tot_v = sum(vol_by_asset.values())
    for a in sorted(pnl_by_asset, key=lambda k: -pnl_by_asset[k]):
        print(f"  {a:<8}: PnL=${pnl_by_asset[a]:+6.1f} ({pnl_by_asset[a]/tot_p*100:4.1f}%) | sigma_share={vol_by_asset[a]/tot_v*100:4.1f}%")
    print("Directional balance:")
    for dk in ("Two-Sided", "Long-Only", "Short-Only"):
        print(f"  {dk:<11}: {dir_cnt[dk]:2d} slv | PnL=${dir_pnl[dk]:+6.1f} ({dir_pnl[dk]/tot_p*100:4.1f}%) | sigma_share={dir_risk[dk]/tot_v*100:4.1f}%")
    print("Worst 5 days (@2x, FULL yrDD<=9.96%):")
    for w in worst5:
        print(f"  {w['date']}: ${w['port_usd']:+.2f} ({w['n_losing_sleeves']} losers) -> {w['top_losers']}")

    # Plot 3-panel diagnostic PNG
    fig = plt.figure(figsize=(17.0, 7.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.55, 0.85, 0.85])
    fig.suptitle("RS_IV_21 Correlation, Asset-Class & Directional Balance (Strict DEV 2018-2021, 2x Real Costs)", fontsize=13, fontweight="bold")

    ax0 = fig.add_subplot(gs[0])
    im = ax0.imshow(corr.to_numpy(), cmap="coolwarm", vmin=-0.5, vmax=0.5, aspect="auto")
    short = [c.replace("_z125_h5", "").replace("_l18_h2", "").replace("_l10_r25", "").replace("_s10_", "_")[:14] for c in cols]
    ax0.set_xticks(range(len(cols))); ax0.set_xticklabels(short, rotation=65, ha="right", fontsize=7.0)
    ax0.set_yticks(range(len(cols))); ax0.set_yticklabels(short, fontsize=7.0)
    ax0.set_title(f"21x21 Daily PnL Corr (med={np.median(vals):+.3f}, p95={np.percentile(vals,95):+.3f}, DR={div_ratio:.2f}x)")
    fig.colorbar(im, ax=ax0, shrink=0.80, pad=0.01)

    ax1 = fig.add_subplot(gs[1])
    ak = sorted(pnl_by_asset, key=lambda k: -pnl_by_asset[k])
    xp = np.arange(len(ak))
    ax1.bar(xp - 0.18, [pnl_by_asset[k] / tot_p * 100.0 for k in ak], width=0.35, color="#1f77b4", label="PnL Share %")
    ax1.bar(xp + 0.18, [vol_by_asset[k] / tot_v * 100.0 for k in ak], width=0.35, color="#ff7f0e", label="Sigma Share %")
    ax1.set_xticks(xp); ax1.set_xticklabels(ak, rotation=25, fontsize=8.5)
    ax1.set_title("Asset-Class Share (%)"); ax1.legend(fontsize=8.0); ax1.grid(alpha=0.3, axis="y")

    ax2 = fig.add_subplot(gs[2])
    dk_list = ["Two-Sided", "Long-Only", "Short-Only"]
    xd = np.arange(len(dk_list))
    ax2.bar(xd - 0.18, [dir_pnl[k] / tot_p * 100.0 for k in dk_list], width=0.35, color="#2ca02c", label="PnL Share %")
    ax2.bar(xd + 0.18, [dir_risk[k] / tot_v * 100.0 for k in dk_list], width=0.35, color="#9467bd", label="Sigma Share %")
    ax2.set_xticks(xd); ax2.set_xticklabels([f"{k}\n({dir_cnt[k]})" for k in dk_list], fontsize=8.5)
    ax2.set_title("Directional Balance (%)"); ax2.legend(fontsize=8.0); ax2.grid(alpha=0.3, axis="y")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_PNG, dpi=150)
    plt.close(fig)

    OUT_JSON.write_text(json.dumps({
        "corr_stats": {"min": round(float(vals.min()), 3), "med": round(float(np.median(vals)), 3), "p95": round(float(np.percentile(vals, 95)), 3), "max": round(float(vals.max()), 3)},
        "diversification_ratio": round(div_ratio, 3),
        "high_corr_pairs_ge_025": high_pairs,
        "asset_pnl_usd": {k: round(v, 2) for k, v in pnl_by_asset.items()},
        "asset_sigma_share_pct": {k: round(v / tot_v * 100.0, 1) for k, v in vol_by_asset.items()},
        "directional_balance": {"counts": dir_cnt, "pnl_usd": {k: round(v, 2) for k, v in dir_pnl.items()}, "sigma_share_pct": {k: round(v / tot_v * 100.0, 1) for k, v in dir_risk.items()}},
        "worst_5_days": worst5,
    }, indent=2))
    print(f"\nSAVED JSON: {OUT_JSON}\nSAVED PNG:  {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()

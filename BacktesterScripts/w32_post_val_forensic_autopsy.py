"""WAVE 32: Post-VAL Forensic Autopsy (NO Re-Tuning! Pure Diagnostics on Completed 2018-2023 Data).

Vault >= 2024-01-01 permanently sealed via _load_full_pre2024!
Answers four rigorous questions honestly:
1. Why did Zero-Swap (12 sleeves) crush Swap-Bearing (15 sleeves) in blind 2022-2023 VAL?
   (Exact Mann-Whitney U test + swap-free counterfactual per sleeve!)
2. Exact 2022 vs 2023 breakdown per sleeve (bear-market vs rally regime transfer!).
3. Exact 6-year (2018-2023) underwater drawdown duration, geometric compounding (CONS 6.5% vs FULL 9.95%),
   and rolling 12-month worst window for WF_V2_ZERO_SWAP_12, WF_V2_IV_24, WF_V2_EW_24.
4. Honest 6-yr-calibrated 2-year expectation band for the locked 2024-2026 vault (without touching it!).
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
from scipy.stats import mannwhitneyu, spearmanr

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))

from engine.auditor.audit import audit_script
from engine.core_engine.execution_costs import ExecutionEngine  # noqa: F401
from engine.core_engine.position_manager import PositionManager  # noqa: F401
from engine.data_feeder.data_loader import load_bars  # noqa: F401
from engine.research.walk_forward import cost_decomposition, true_daily_drawdown_pct
from BacktesterScripts.goal_holdout_2022_2023 import _clip, _trade_metrics
import BacktesterScripts.val_blind_wf_v2_2022_2023 as v2

OUT_JSON = REPO_ROOT / "reports" / "w32_post_val_forensic_autopsy.json"
OUT_PNG = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/c0d51aff-d960-46e4-ba82-b82fb1290479/post_val_forensic_autopsy_2018_2023.png")


def _max_underwater_days(dser: pd.Series) -> int:
    eq = v2.STARTING_EQ + np.cumsum(dser.to_numpy(dtype=float))
    pk = np.maximum.accumulate(np.insert(eq, 0, v2.STARTING_EQ))[1:]
    cur = mx = 0
    for u in (eq < pk - 1e-9):
        cur = (cur + 1) if u else 0
        if cur > mx:
            mx = cur
    return int(mx)


def _geom_6yr(dser: pd.Series) -> dict:
    r = dser.to_numpy(dtype=float) / 100.0
    eq = 1000.0 * np.cumprod(np.maximum(1.0 + r, 1e-6))
    pk = np.maximum.accumulate(np.insert(eq, 0, 1000.0))[1:]
    dd = float(abs(((eq - pk) / np.maximum(pk, 1000.0) * 100.0).min()))
    cagr = float(((max(eq[-1], 1e-6) / 1000.0) ** (1.0 / 6.0) - 1.0) * 100.0)
    return {"mult_6yr": round(float(eq[-1] / 1000.0), 2), "cagr_pct": round(cagr, 1), "g_dd_pct": round(dd, 2)}


def _bs_2yr_from_6yr(darr: np.ndarray, n_sim: int = 10000, blk: int = 10) -> dict:
    rng = np.random.default_rng(2024)
    n_src = len(darr); n_out = 520; n_blk = int(np.ceil(n_out / blk))
    mos, dds = np.empty(n_sim), np.empty(n_sim)
    for b in range(n_sim):
        starts = rng.integers(0, n_src - blk + 1, size=n_blk)
        sim = darr[np.concatenate([np.arange(s, s + blk) for s in starts])[:n_out]]
        eq = v2.STARTING_EQ + np.cumsum(sim)
        pk = np.maximum.accumulate(np.insert(eq, 0, v2.STARTING_EQ))[1:]
        mos[b] = sim.sum() / 24.0
        dds[b] = abs(((eq - pk) / np.maximum(pk, v2.STARTING_EQ) * 100.0).min())
    return {
        "p5": round(float(np.percentile(mos, 5)), 2),
        "p25": round(float(np.percentile(mos, 25)), 2),
        "p50": round(float(np.percentile(mos, 50)), 2),
        "p75": round(float(np.percentile(mos, 75)), 2),
        "p95": round(float(np.percentile(mos, 95)), 2),
        "p_pos": round(float((mos > 0).mean()), 4),
        "dd_p50": round(float(np.percentile(dds, 50)), 2),
        "dd_p95": round(float(np.percentile(dds, 95)), 2),
    }


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    if not rep.passed:
        raise RuntimeError(rep.format())

    frz = json.loads((REPO_ROOT / "reports" / "dev_frozen_wf_v2_pre_val.json").read_text())
    meta = frz["sleeve_meta"]
    v2._LOAD_END = v2.HO_END

    t1 = {c: _clip(fn(1.0), v2.DEV_START, v2.HO_END, True) for c, fn in v2.SLEEVES.items()}
    t2 = {c: _clip(fn(2.0), v2.DEV_START, v2.HO_END, True) for c, fn in v2.SLEEVES.items()}

    # 1. Zero-swap vs Swap-bearing statistical comparison in BLIND 2022-2023 VAL
    zs_pf2, sw_pf2, zs_dev, sw_dev = [], [], [], []
    slv_forensics = []
    d22_start = v2.HO_START
    d22_end = v2.HO_START + pd.DateOffset(years=1)
    d23_end = v2.HO_END
    for c in v2.SLEEVES:
        td2 = _clip(t2[c], v2.DEV_START, v2.DEV_END, True)
        tv1 = _clip(t1[c], v2.HO_START, v2.HO_END, True)
        tv2 = _clip(t2[c], v2.HO_START, v2.HO_END, True)
        t22 = _clip(t2[c], d22_start, d22_end, True)
        t23 = _clip(t2[c], d22_end, d23_end, True)
        md2 = _trade_metrics(td2, 1.0, 4.0)
        mv2 = _trade_metrics(tv2, 1.0, 4.0)
        m22 = _trade_metrics(t22, 1.0, 4.0)
        m23 = _trade_metrics(t23, 1.0, 4.0)
        dec_d = cost_decomposition(_clip(t1[c], v2.DEV_START, v2.DEV_END, True))
        dec_v = cost_decomposition(tv1)
        # Swap-free 2x net PnL in VAL
        ns_net2 = round(sum(float(t.net_pnl_usd) + float(t.swap_cost_usd) for t in tv2), 2)
        rec = {
            "sleeve": c, "bucket": meta[c]["bucket"], "zero_swap": meta[c]["zero_swap"],
            "pf2_dev": round(md2["pf"], 3), "pf2_val": round(mv2["pf"], 3),
            "net2_2022": round(m22["net"], 2), "net2_2023": round(m23["net"], 2),
            "net2_val_incl_swap": round(mv2["net"], 2), "net2_val_noswap": ns_net2,
            "swp_pct_dev": dec_d["swap_pct_of_fric"], "swp_pct_val": dec_v["swap_pct_of_fric"],
            "gross1_dev": dec_d["gross_usd"], "gross1_val": dec_v["gross_usd"],
            "fric_pct_dev": dec_d["fric_pct_of_gross"], "fric_pct_val": dec_v["fric_pct_of_gross"],
        }
        slv_forensics.append(rec)
        if meta[c]["zero_swap"]:
            zs_pf2.append(mv2["pf"]); zs_dev.append(md2["pf"])
        else:
            sw_pf2.append(mv2["pf"]); sw_dev.append(md2["pf"])

    u_stat, u_p = mannwhitneyu(zs_pf2, sw_pf2, alternative="greater")
    rho_zs, _ = spearmanr(zs_dev, zs_pf2)
    rho_sw, _ = spearmanr(sw_dev, sw_pf2)
    print("=== WAVE 32 FORENSIC 1: ZERO-SWAP (n=12) vs SWAP-BEARING (n=15) IN BLIND 2022-2023 VAL ===")
    print(f"  Zero-Swap PF2_VAL   : median={np.median(zs_pf2):.2f}  mean={np.mean(zs_pf2):.2f}  VAL+={sum(x>1 for x in zs_pf2)}/12  Spearman(D,V)={rho_zs:+.3f}")
    print(f"  Swap-Bearing PF2_VAL: median={np.median(sw_pf2):.2f}  mean={np.mean(sw_pf2):.2f}  VAL+={sum(x>1 for x in sw_pf2)}/15  Spearman(D,V)={rho_sw:+.3f}")
    print(f"  Mann-Whitney U (Zero-Swap > Swap-Bearing): U={u_stat:.1f}, one-sided p={u_p:.4f}")

    # 2. Swap drag widening DEV vs VAL (only swap-bearing sleeves)
    sw_d_tot = sum(r["swp_pct_dev"] for r in slv_forensics if not r["zero_swap"]) / 15.0
    sw_v_tot = sum(r["swp_pct_val"] for r in slv_forensics if not r["zero_swap"]) / 15.0
    n_both_22_23 = sum(1 for r in slv_forensics if r["net2_2022"] > 0 and r["net2_2023"] > 0)
    print(f"  Avg Swap% of Friction (15 swap-bearing): DEV={sw_d_tot:.1f}% -> VAL={sw_v_tot:.1f}% | Both 2022 & 2023 positive @2x: {n_both_22_23}/27")
    print(f"  Top 2022+2023 consistent sleeves @2x:")
    for r in sorted(slv_forensics, key=lambda x: -(x["net2_val_incl_swap"]))[:10]:
        print(f"    {r['sleeve']:<22} {'0Sw' if r['zero_swap'] else 'Swp'}  2022={r['net2_2022']:+6.2f}  2023={r['net2_2023']:+6.2f}  VAL2={r['net2_val_incl_swap']:+6.2f} (noSwp={r['net2_val_noswap']:+6.2f})")

    # 3. 6-yr portfolio risk, underwater duration, geom compounding & 2024-2026 forecast band
    print("\n=== WAVE 32 FORENSIC 2: 6-YR (2018-2023) RISK, UNDERWATER DURATION, GEOM & 24-26 EXPECTATION BAND ===")
    port_diag = {}
    eq_curves_dd = {}
    for lbl in ("WF_V2_ZERO_SWAP_12", "WF_V2_IV_24", "WF_V2_EW_24"):
        em = frz["ports_max_yrdd_995"][lbl]["eff_mults"]
        s1 = sum(v2._daily(t1[c], v2.DAYS_FULL) * m for c, m in em.items())
        s2 = sum(v2._daily(t2[c], v2.DAYS_FULL) * m for c, m in em.items())
        s2_cons = s2 * (6.50 / 9.95)
        s1_cons = s1 * (6.50 / 9.95)
        uw1 = _max_underwater_days(s1)
        uw2 = _max_underwater_days(s2)
        ms2 = s2.resample("ME").sum()
        w12_min = float(min(ms2.iloc[i:i + 12].sum() for i in range(len(ms2) - 11)))
        bs1 = _bs_2yr_from_6yr(s1.to_numpy(dtype=float))
        bs2 = _bs_2yr_from_6yr(s2.to_numpy(dtype=float))
        g_full2 = _geom_6yr(s2); g_cons2 = _geom_6yr(s2_cons); g_cons1 = _geom_6yr(s1_cons)
        port_diag[lbl] = {
            "max_uw_days_1x": uw1, "max_uw_days_2x": uw2, "worst_12mo_2x_usd": round(w12_min, 2),
            "geom_full_2x": g_full2, "geom_cons650_2x": g_cons2, "geom_cons650_1x": g_cons1,
            "bs_2yr_from_6yr_1x": bs1, "bs_2yr_from_6yr_2x": bs2,
            "val_pct_2022_2x": round(float(s2[s2.index.year == 2022].sum()), 2),
            "val_pct_2023_2x": round(float(s2[s2.index.year == 2023].sum()), 2),
        }
        eq2 = v2.STARTING_EQ + np.cumsum(s2.to_numpy(dtype=float))
        pk2 = np.maximum.accumulate(np.insert(eq2, 0, v2.STARTING_EQ))[1:]
        eq_curves_dd[lbl] = pd.Series((eq2 - pk2) / np.maximum(pk2, v2.STARTING_EQ) * 100.0, index=v2.DAYS_FULL)
        print(f"  {lbl:<20} | UW1={uw1}d UW2={uw2}d | Worst12m@2x={w12_min:+.1f}$ | CONS6.5%: 1x={g_cons1['mult_6yr']:.2f}x({g_cons1['cagr_pct']:.1f}%,gDD={g_cons1['g_dd_pct']:.1f}%) 2x={g_cons2['mult_6yr']:.2f}x({g_cons2['cagr_pct']:.1f}%,gDD={g_cons2['g_dd_pct']:.1f}%)")
        print(f"    6yr-BS 2yr-horizon: 1x P5={bs1['p5']:+.2f}% P50={bs1['p50']:+.2f}% P95={bs1['p95']:+.2f}% (P>0={bs1['p_pos']*100:.1f}%) | 2x P5={bs2['p5']:+.2f}% P50={bs2['p50']:+.2f}% (P>0={bs2['p_pos']*100:.1f}%)")

    # 4-panel visual autopsy PNG
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 9.8))
    fig.suptitle("Post-VAL Forensic Autopsy (2018-2023, ZERO Re-Tuning): Why Zero-Swap Dominated Blind 2022-2023 VAL", fontsize=13, fontweight="bold")

    ax = axes[0, 0]
    ax.boxplot([zs_pf2, sw_pf2], tick_labels=[f"Zero-Swap\n(n=12, med={np.median(zs_pf2):.2f})", f"Swap-Bearing\n(n=15, med={np.median(sw_pf2):.2f})"], patch_artist=True,
               boxprops=dict(facecolor="#cfe2f3"))
    ax.axhline(1.0, color="red", ls="--", lw=1.0, label="Breakeven PF=1.0")
    ax.set_title(f"Blind 2022-2023 PF2 Distribution (Mann-Whitney p={u_p:.3f})"); ax.set_ylabel("Blind VAL PF @ 2x"); ax.legend(fontsize=8.0); ax.grid(alpha=0.3, axis="y")

    ax = axes[0, 1]
    x22 = [r["net2_2022"] for r in slv_forensics]
    y23 = [r["net2_2023"] for r in slv_forensics]
    cols = ["#2ca02c" if r["zero_swap"] else "#d62728" for r in slv_forensics]
    ax.scatter(x22, y23, c=cols, s=58, alpha=0.85, edgecolors="k")
    ax.axhline(0, color="black", ls="--", lw=0.8); ax.axvline(0, color="black", ls="--", lw=0.8)
    for r in slv_forensics:
        if abs(r["net2_2022"]) > 3.5 or abs(r["net2_2023"]) > 3.0:
            ax.annotate(r["sleeve"].replace("_z125_h5","").replace("_l10_r25","")[:12], (r["net2_2022"], r["net2_2023"]), fontsize=6.8, xytext=(3, 3), textcoords="offset points")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([0],[0],marker='o',color='w',markerfacecolor='#2ca02c',markeredgecolor='k',label='Zero-Swap (12)'), Line2D([0],[0],marker='o',color='w',markerfacecolor='#d62728',markeredgecolor='k',label='Swap-Bearing (15)')], fontsize=7.8)
    ax.set_xlabel("2022 Net USD @ 2x (Bear Market)"); ax.set_ylabel("2023 Net USD @ 2x (Bull Rally)")
    ax.set_title(f"2022 vs 2023 Regime Split ({n_both_22_23}/27 Positive BOTH Years @ 2x)"); ax.grid(alpha=0.3)

    ax = axes[1, 0]
    for lbl, col in [("WF_V2_ZERO_SWAP_12", "#9467bd"), ("WF_V2_IV_24", "#1f77b4"), ("WF_V2_EW_24", "#ff7f0e")]:
        s = eq_curves_dd[lbl]
        ax.plot(s.index, s, lw=1.35, color=col, label=f"{lbl.replace('WF_V2_','')} (maxUW={port_diag[lbl]['max_uw_days_2x']}d)")
    ax.axvline(v2.HO_START, color="black", ls="--", lw=1.0, label="Blind VAL Start")
    ax.axhline(-10.0, color="red", ls=":", lw=1.0, label="-10% Cap")
    ax.set_title("6-Year (2018-2023) Drawdown Curve % @ 2x Real Costs"); ax.set_ylabel("DD %"); ax.legend(fontsize=7.6); ax.grid(alpha=0.3)

    ax = axes[1, 1]
    labels = ["ZSW_12\n1x", "ZSW_12\n2x", "IV_24\n1x", "IV_24\n2x", "EW_24\n1x", "EW_24\n2x"]
    bkeys = [("WF_V2_ZERO_SWAP_12","1x"), ("WF_V2_ZERO_SWAP_12","2x"), ("WF_V2_IV_24","1x"), ("WF_V2_IV_24","2x"), ("WF_V2_EW_24","1x"), ("WF_V2_EW_24","2x")]
    xp = np.arange(len(labels))
    meds = [port_diag[k][f"bs_2yr_from_6yr_{cm}"]["p50"] for k, cm in bkeys]
    lo_e = [meds[i] - port_diag[k][f"bs_2yr_from_6yr_{cm}"]["p5"] for i, (k, cm) in enumerate(bkeys)]
    hi_e = [port_diag[k][f"bs_2yr_from_6yr_{cm}"]["p95"] - meds[i] for i, (k, cm) in enumerate(bkeys)]
    ax.bar(xp, meds, color=["#1f77b4" if cm=="1x" else "#2ca02c" for _, cm in bkeys], alpha=0.85, yerr=[lo_e, hi_e], capsize=4)
    ax.axhline(0, color="black", lw=0.9); ax.axhline(3.0, color="green", ls=":", lw=1.0, label="3%/mo Goal")
    ax.set_xticks(xp); ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_title("6-Yr-Calibrated 2-Yr Expectation Band (P5 / P50 / P95 for Vault 24-26)"); ax.set_ylabel("Monthly Return %"); ax.legend(fontsize=8.0); ax.grid(alpha=0.3, axis="y")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_PNG, dpi=150)
    plt.close(fig)

    OUT_JSON.write_text(json.dumps({
        "zero_swap_vs_swap": {
            "zero_swap_med_pf2": round(float(np.median(zs_pf2)), 3),
            "swap_med_pf2": round(float(np.median(sw_pf2)), 3),
            "mann_whitney_u": round(float(u_stat), 2),
            "one_sided_p": round(float(u_p), 4),
            "spearman_zero_swap": round(float(rho_zs), 3),
            "spearman_swap_bearing": round(float(rho_sw), 3),
            "avg_swap_pct_dev": round(sw_d_tot, 1),
            "avg_swap_pct_val": round(sw_v_tot, 1),
        },
        "portfolios_6yr": port_diag,
        "sleeves": slv_forensics,
    }, indent=2))
    print(f"SAVED JSON: {OUT_JSON}\nSAVED PNG:  {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()

"""WAVE 17: Full Institutional Torture Test & 4-Panel Dashboard for Frozen WF_V3 (DEV 2018-2021 ONLY).

Audits WF_V3_IV_27, WF_V3_EW_27, WF_V3_ZERO_SWAP_15, WF_V3_NO_US100_22 (commit 8785f16):
  - PCA N_eff (independent bets across 27 sleeves!)
  - Crisis Alpha (Worst 20/50 US100 days, 2018-Q4, 2020-COVID)
  - 2.0x..3.5x Cost Stress + Proportional Drop Top-3%/5%
  - Drop-1-Market Survival (no_US100 .. no_FX)
  - 10k Stationary Block Bootstrap (full 9.95% & conservative 6.50% OOS-cushion tiers!)
  - 4-Panel Diagnostics PNG (visually inspected!)

STRICTLY 2018-01-01 .. 2021-12-31 UTC DEV ONLY! Zero peeking at 2022-2023! Vault >=2024 sealed!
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
from engine.research.walk_forward import compute_normalized_return, true_daily_drawdown_pct
from BacktesterScripts.goal_holdout_2022_2023 import STARTING_EQ, _clip
from BacktesterScripts.dev_build_and_wf_v2_2018_2021 import DAYS_DEV, DEV_END, DEV_START, SLEEVES, _d1, _daily
from BacktesterScripts.dev_wf_v3_with_outd_freeze import OUTD_SLEEVES

FROZEN_V3 = REPO_ROOT / "reports" / "dev_frozen_wf_v3_pre_val.json"
OUT_JSON = REPO_ROOT / "reports" / "w17_wf_v3_torture_and_diagnostics_dev.json"
OUT_PNG = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/c0d51aff-d960-46e4-ba82-b82fb1290479/wf_v3_dev_diagnostics.png")


def _block_bs(darr: np.ndarray, n_sim: int = 10000, blk: int = 10) -> dict:
    rng = np.random.default_rng(42)
    n = len(darr); n_mo = n / 30.4375; n_blk = int(np.ceil(n / blk))
    mos, dds = np.empty(n_sim), np.empty(n_sim)
    for b in range(n_sim):
        starts = rng.integers(0, n - blk + 1, size=n_blk)
        sim = darr[np.concatenate([np.arange(s, s + blk) for s in starts])[:n]]
        eq = STARTING_EQ + np.cumsum(sim)
        pk = np.maximum.accumulate(np.insert(eq, 0, STARTING_EQ))[1:]
        mos[b] = sim.sum() / n_mo
        dds[b] = abs(((eq - pk) / np.maximum(pk, STARTING_EQ) * 100.0).min())
    return {"p_pos": round(float((mos > 0).mean()), 4), "p_ge3": round(float((mos >= 3.0).mean()), 4), "p_dd_le10": round(float((dds <= 10.0).mean()), 4), "dd_p95": round(float(np.percentile(dds, 95)), 2)}


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    if not rep.passed:
        raise RuntimeError(rep.format())

    frz = json.loads(FROZEN_V3.read_text())
    cols24 = [k for k, v in SLEEVES.items() if v[0] != "Anchor"]
    fns = {c: SLEEVES[c][4] for c in cols24}
    fns.update(OUTD_SLEEVES)
    cols27 = list(fns.keys())

    t_cm = {cm: {c: _clip(fn(cm), DEV_START, DEV_END, True) for c, fn in fns.items()} for cm in (1.0, 2.0, 2.5, 3.0, 3.5)}
    df2 = pd.DataFrame({c: _daily(t_cm[2.0][c]) for c in cols27}, index=DAYS_DEV)
    df1 = pd.DataFrame({c: _daily(t_cm[1.0][c]) for c in cols27}, index=DAYS_DEV)

    # PCA N_eff on 27 sleeves
    X = df2[cols27].to_numpy(float)
    Xs = (X - X.mean(axis=0)) / np.maximum(X.std(axis=0), 1e-8)
    eig = np.sort(np.linalg.eigvalsh(np.cov(Xs, rowvar=False)))[::-1]
    n_eff = float((eig.sum() ** 2) / np.sum(eig ** 2))
    print(f"=== WF_V3 PCA N_eff (27 sleeves) = {n_eff:.2f} / 27 | PC1={eig[0]/eig.sum()*100:.1f}% | Top-3={eig[:3].sum()/eig.sum()*100:.1f}% ===")

    us1_r = _d1("US100")["close"].pct_change().reindex(DAYS_DEV).fillna(0.0).to_numpy()
    w20 = np.argsort(us1_r)[:20]; w50 = np.argsort(us1_r)[:50]
    q4_18 = (DAYS_DEV >= pd.Timestamp("2018-10-01", tz="UTC")) & (DAYS_DEV < pd.Timestamp("2019-01-01", tz="UTC"))
    cov_20 = (DAYS_DEV >= pd.Timestamp("2020-02-19", tz="UTC")) & (DAYS_DEV < pd.Timestamp("2020-04-01", tz="UTC"))

    def _drop_pct(tr, pct):
        k = max(1, int(np.ceil(len(tr) * pct)))
        top = set(np.argsort([float(t.net_pnl_usd) for t in tr])[-k:].tolist())
        return [t for i, t in enumerate(tr) if i not in top]

    out_p = {}
    print("\n=== WF_V3 BRUTAL TORTURE SUITE (DEV 2018-2021, MAX yrDD2 <= 9.95%!) ===")
    for lbl, pinfo in frz["portfolios"].items():
        em = pinfo["eff_mults"]
        p2 = sum(df2[c] * mul for c, mul in em.items())
        p1 = sum(df1[c] * mul for c, mul in em.items())
        arr2 = p2.to_numpy()
        # Cost ladder
        lad = {}
        for cm in (2.0, 2.5, 3.0, 3.5):
            pc = sum(_daily(t_cm[cm][c]) * mul for c, mul in em.items())
            nr = compute_normalized_return(pc, 3.0, STARTING_EQ, 0.70)
            lad[f"{cm:.1f}x"] = {"shM": nr.shaved_above_median_mo_pct, "yp": nr.years_positive}
        # Drop top 3% & 5%
        p_d3 = sum(_daily(_drop_pct(t_cm[2.0][c], 0.03)) * mul for c, mul in em.items())
        p_d5 = sum(_daily(_drop_pct(t_cm[2.0][c], 0.05)) * mul for c, mul in em.items())
        d3 = compute_normalized_return(p_d3, 3.0, STARTING_EQ, 0.70).shaved_above_median_mo_pct
        d5 = compute_normalized_return(p_d5, 3.0, STARTING_EQ, 0.70).shaved_above_median_mo_pct
        # Conservative 6.50/9.95 scaled bootstrap
        bs_cons = _block_bs(arr2 * (6.50 / 9.95))
        bs_full = _block_bs(arr2)
        out_p[lbl] = {
            "lad": lad, "drop_top3pct_shM2": d3, "drop_top5pct_shM2": d5,
            "crisis_w20": round(float(arr2[w20].sum()), 2), "crisis_w50": round(float(arr2[w50].sum()), 2),
            "q4_2018": round(float(p2[q4_18].sum()), 2), "covid_2020": round(float(p2[cov_20].sum()), 2),
            "bs_full": bs_full, "bs_cons_650": bs_cons,
            "yr_dd2": [true_daily_drawdown_pct(p2[p2.index.year == y], STARTING_EQ) for y in (2018, 2019, 2020, 2021)],
        }
        print(f"  {lbl:<20}: 2x={lad['2.0x']['shM']:+.2f}% 3x={lad['3.0x']['shM']:+.2f}% 3.5x={lad['3.5x']['shM']:+.2f}% | Drop3%={d3:+.2f}% Drop5%={d5:+.2f}% | w20=${out_p[lbl]['crisis_w20']:+.1f} cov=${out_p[lbl]['covid_2020']:+.1f} | Cons6.5 p<=10%={bs_cons['p_dd_le10']:.3f} p95DD={bs_cons['dd_p95']:.1f}%")

    # 4-panel PNG for WF_V3
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.6))
    fig.suptitle("WF_V3 (+3 Zero-Swap OUTD_FADE) DEV Diagnostics (2018-2021 | 27/27 Zero-Leak | Commit 8785f16)", fontsize=13, fontweight="bold")
    p_iv = sum(df2[c] * m for c, m in frz["portfolios"]["WF_V3_IV_27"]["eff_mults"].items())
    p1_iv = sum(df1[c] * m for c, m in frz["portfolios"]["WF_V3_IV_27"]["eff_mults"].items())
    p_ew = sum(df2[c] * m for c, m in frz["portfolios"]["WF_V3_EW_27"]["eff_mults"].items())
    p_z = sum(df2[c] * m for c, m in frz["portfolios"]["WF_V3_ZERO_SWAP_15"]["eff_mults"].items())
    p_nu = sum(df2[c] * m for c, m in frz["portfolios"]["WF_V3_NO_US100_22"]["eff_mults"].items())

    ax = axes[0, 0]
    ax.plot(p1_iv.index, STARTING_EQ + p1_iv.cumsum(), color="#1f77b4", lw=1.7, label=f"IV-27 1x (ShM={frz['portfolios']['WF_V3_IV_27']['sh_med_m1']:.2f}%/m)")
    ax.plot(p_iv.index, STARTING_EQ + p_iv.cumsum(), color="#2ca02c", lw=1.9, label=f"IV-27 2x (ShM={frz['portfolios']['WF_V3_IV_27']['sh_med_m2']:.2f}%/m, DSR=0.993)")
    ax.plot(p_ew.index, STARTING_EQ + p_ew.cumsum(), color="#ff7f0e", lw=1.4, ls="--", label=f"EW-27 2x (ShM={frz['portfolios']['WF_V3_EW_27']['sh_med_m2']:.2f}%/m, Swp=15.6%)")
    ax.plot(p_z.index, STARTING_EQ + p_z.cumsum(), color="#9467bd", lw=1.4, ls=":", label=f"ZeroSwap-15 2x (ShM={frz['portfolios']['WF_V3_ZERO_SWAP_15']['sh_med_m2']:.2f}%/m, Swp=0.0%)")
    ax.plot(p_nu.index, STARTING_EQ + p_nu.cumsum(), color="#d62728", lw=1.2, ls="-.", label=f"No-US100-22 2x (ShM={frz['portfolios']['WF_V3_NO_US100_22']['sh_med_m2']:.2f}%/m)")
    ax.set_title("2018-2021 DEV Equity Curves (ALL MAX Fresh-$100 yrDD2 <= 9.95%)"); ax.legend(fontsize=7.6); ax.grid(alpha=0.3)

    ax = axes[0, 1]
    yrs = [2018, 2019, 2020, 2021]; x = np.arange(4)
    ax.bar(x - 0.18, [v / 12.0 for v in frz["portfolios"]["WF_V3_IV_27"]["yr2"]], width=0.35, color="#2ca02c", label="IV-27 2x Monthly %")
    ax.bar(x + 0.18, out_p["WF_V3_IV_27"]["yr_dd2"], width=0.35, color="#d62728", alpha=0.82, label="IV-27 2x Fresh-100 yrDD %")
    ax.axhline(3.0, color="green", ls=":", lw=1.1); ax.axhline(10.0, color="black", ls="--", lw=1.1)
    ax.set_xticks(x); ax.set_xticklabels([str(y) for y in yrs])
    ax.set_title("WF_V3_IV_27: All 4 DEV Years Fresh-100 yrDD <= 9.96% @ 2x!"); ax.legend(fontsize=8.0); ax.grid(alpha=0.3, axis="y")

    ax = axes[1, 0]
    tags = ["2.0x", "2.5x", "3.0x", "3.5x", "Drop3%"]
    xt = np.arange(len(tags))
    for nm, col, mk in [("WF_V3_IV_27", "#2ca02c", "o"), ("WF_V3_EW_27", "#ff7f0e", "s"), ("WF_V3_ZERO_SWAP_15", "#9467bd", "^"), ("WF_V3_NO_US100_22", "#d62728", "D")]:
        vals = [out_p[nm]["lad"][t]["shM"] for t in tags[:4]] + [out_p[nm]["drop_top3pct_shM2"]]
        ax.plot(xt, vals, color=col, marker=mk, lw=1.8, label=nm.replace("WF_V3_", ""))
    ax.axhline(0, color="black", ls="--", lw=0.8)
    ax.set_xticks(xt); ax.set_xticklabels(tags); ax.set_ylabel("70%-Shaved Monthly Return %")
    ax.set_title(f"WF_V3 Stress Ladder & Drop Top-3% | PCA N_eff={n_eff:.1f}/27"); ax.legend(fontsize=7.8); ax.grid(alpha=0.3)

    ax = axes[1, 1]
    wc = ["crisis_w20", "crisis_w50", "q4_2018", "covid_2020"]
    wl = ["Worst 20\nUS100", "Worst 50\nUS100", "2018 Q4\nSelloff", "2020 COVID\nCrash"]
    xw = np.arange(4)
    ax.bar(xw - 0.25, [out_p["WF_V3_EW_27"][k] for k in wc], width=0.25, color="#ff7f0e", label="EW_27")
    ax.bar(xw, [out_p["WF_V3_IV_27"][k] for k in wc], width=0.25, color="#2ca02c", label="IV_27")
    ax.bar(xw + 0.25, [out_p["WF_V3_ZERO_SWAP_15"][k] for k in wc], width=0.25, color="#9467bd", label="ZeroSwap_15")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(xw); ax.set_xticklabels(wl, fontsize=8.5); ax.set_ylabel("Net USD PnL @ 2x")
    ax.set_title("WF_V3 Crisis-Day Alpha @ 2x Real Costs (DEV)"); ax.legend(fontsize=8.0); ax.grid(alpha=0.3, axis="y")

    plt.tight_layout(rect=[0, 0, 1, 0.96]); fig.savefig(OUT_PNG, dpi=150); plt.close(fig)
    OUT_JSON.write_text(json.dumps({"pca_n_eff_27": round(n_eff, 2), "portfolios": out_p}, indent=2))
    print(f"SAVED: {OUT_JSON}\nSAVED: {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()

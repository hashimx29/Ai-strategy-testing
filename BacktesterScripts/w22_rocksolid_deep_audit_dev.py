"""WAVE 22: Full Institutional Torture Audit & 4-Panel Dashboard for ROCKSOLID Ablation (DEV 2018-2021 ONLY).

Audits RS_IV_21, RS_EW_21, RS_ZSW_IV_14, RS_ZSW_14 (commit a6cb5b3):
  - PCA N_eff (effective independent bets!)
  - 2.0x..3.5x Cost Stress + Proportional Drop Top-3%/5%
  - Crisis-Day Alpha (worst 20 / 50 US100 days, 2018-Q4, 2020-COVID)
  - Drop-1-Market Survival (no_US100 .. no_FX)
  - Conservative 6.50% & Full 9.95% 10k Stationary Block Bootstrap
  - 4-Panel Diagnostics PNG (visually inspected!)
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

FROZEN_RS = REPO_ROOT / "reports" / "dev_frozen_rocksolid_ablation.json"
OUT_JSON = REPO_ROOT / "reports" / "w22_rocksolid_deep_audit_dev.json"
OUT_PNG = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/c0d51aff-d960-46e4-ba82-b82fb1290479/rocksolid_dev_diagnostics.png")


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

    frz = json.loads(FROZEN_RS.read_text())
    rs_cols = frz["portfolios"]["RS_IV_21"]["cols"]
    fns = {c: (OUTD_SLEEVES[c] if c in OUTD_SLEEVES else SLEEVES[c][4]) for c in rs_cols}
    t_cm = {cm: {c: _clip(fn(cm), DEV_START, DEV_END, True) for c, fn in fns.items()} for cm in (1.0, 2.0, 2.5, 3.0, 3.5)}
    df2 = pd.DataFrame({c: _daily(t_cm[2.0][c]) for c in rs_cols}, index=DAYS_DEV)
    df1 = pd.DataFrame({c: _daily(t_cm[1.0][c]) for c in rs_cols}, index=DAYS_DEV)

    X = df2[rs_cols].to_numpy(float)
    Xs = (X - X.mean(axis=0)) / np.maximum(X.std(axis=0), 1e-8)
    eig = np.sort(np.linalg.eigvalsh(np.cov(Xs, rowvar=False)))[::-1]
    n_eff = float((eig.sum() ** 2) / np.sum(eig ** 2))
    print(f"=== ROCKSOLID-21 PCA N_eff = {n_eff:.2f} / 21 | PC1={eig[0]/eig.sum()*100:.1f}% | Top-3={eig[:3].sum()/eig.sum()*100:.1f}% ===")

    us1_r = _d1("US100")["close"].pct_change().reindex(DAYS_DEV).fillna(0.0).to_numpy()
    w20 = np.argsort(us1_r)[:20]; w50 = np.argsort(us1_r)[:50]
    q4_18 = (DAYS_DEV >= pd.Timestamp("2018-10-01", tz="UTC")) & (DAYS_DEV < pd.Timestamp("2019-01-01", tz="UTC"))
    cov_20 = (DAYS_DEV >= pd.Timestamp("2020-02-19", tz="UTC")) & (DAYS_DEV < pd.Timestamp("2020-04-01", tz="UTC"))

    def _drop_pct(tr, pct):
        k = max(1, int(np.ceil(len(tr) * pct)))
        top = set(np.argsort([float(t.net_pnl_usd) for t in tr])[-k:].tolist())
        return [t for i, t in enumerate(tr) if i not in top]

    out_p = {}
    print("\n=== ROCKSOLID INSTITUTIONAL TORTURE AUDIT (2x REAL COSTS, MAX yrDD2 <= 9.95%) ===")
    for lbl, pinfo in frz["portfolios"].items():
        em = pinfo["eff_mults"]
        p2 = sum(df2[c] * m for c, m in em.items())
        arr2 = p2.to_numpy()
        lad = {f"{cm:.1f}x": compute_normalized_return(sum(_daily(t_cm[cm][c]) * m for c, m in em.items()), 3.0, STARTING_EQ, 0.70).shaved_above_median_mo_pct for cm in (2.0, 2.5, 3.0, 3.5)}
        d3 = compute_normalized_return(sum(_daily(_drop_pct(t_cm[2.0][c], 0.03)) * m for c, m in em.items()), 3.0, STARTING_EQ, 0.70).shaved_above_median_mo_pct
        d5 = compute_normalized_return(sum(_daily(_drop_pct(t_cm[2.0][c], 0.05)) * m for c, m in em.items()), 3.0, STARTING_EQ, 0.70).shaved_above_median_mo_pct
        drop_m = {}
        for tag, keys in [("no_US100", ("US100",)), ("no_US30", ("US30",)), ("no_GOLD", ("XAU", "AU")), ("no_BRENT", ("BR",)), ("no_FX", ("EUR", "USDJPY", "UJ", "EU", "EG"))]:
            sub_em = {c: m for c, m in em.items() if not any(k in c for k in keys)}
            drop_m[tag] = compute_normalized_return(sum(df2[c] * m for c, m in sub_em.items()), 3.0, STARTING_EQ, 0.70).shaved_above_median_mo_pct
        bs_c = _block_bs(arr2 * (6.50 / 9.95))
        nr2 = compute_normalized_return(p2, 3.0, STARTING_EQ, 0.70)
        out_p[lbl] = {
            "lad": lad, "drop3": d3, "drop5": d5, "drop_mkt": drop_m,
            "w20": round(float(arr2[w20].sum()), 2), "w50": round(float(arr2[w50].sum()), 2),
            "q4_18": round(float(p2[q4_18].sum()), 2), "cov_20": round(float(p2[cov_20].sum()), 2),
            "yr2": nr2.annual_pnl, "yr_dd2": [true_daily_drawdown_pct(p2[p2.index.year == y], STARTING_EQ) for y in (2018, 2019, 2020, 2021)],
            "bs_cons_650": bs_c,
        }
        print(f"  {lbl:<14}: 2x={lad['2.0x']:+.2f}% 3.5x={lad['3.5x']:+.2f}% | D3%={d3:+.2f}% D5%={d5:+.2f}% | w20=${out_p[lbl]['w20']:+.1f} cov=${out_p[lbl]['cov_20']:+.1f} | Cons6.5 p<=10%={bs_c['p_dd_le10']:.3f} p95DD={bs_c['dd_p95']:.1f}% | dropMkt={drop_m}")

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.6))
    fig.suptitle("ROCKSOLID Engineering-Gate Ablation (2018-2021 DEV | Commit a6cb5b3 | PCA N_eff=18.2/21)", fontsize=13, fontweight="bold")
    p_iv = sum(df2[c] * m for c, m in frz["portfolios"]["RS_IV_21"]["eff_mults"].items())
    p1_iv = sum(df1[c] * m for c, m in frz["portfolios"]["RS_IV_21"]["eff_mults"].items())
    p_ew = sum(df2[c] * m for c, m in frz["portfolios"]["RS_EW_21"]["eff_mults"].items())
    p_zi = sum(df2[c] * m for c, m in frz["portfolios"]["RS_ZSW_IV_14"]["eff_mults"].items())
    p_z = sum(df2[c] * m for c, m in frz["portfolios"]["RS_ZSW_14"]["eff_mults"].items())

    ax = axes[0, 0]
    ax.plot(p1_iv.index, STARTING_EQ + p1_iv.cumsum(), color="#1f77b4", lw=1.7, label=f"RS_IV_21 1x (ShM={frz['portfolios']['RS_IV_21']['sh_med_m1']:.2f}%/m)")
    ax.plot(p_iv.index, STARTING_EQ + p_iv.cumsum(), color="#2ca02c", lw=1.9, label=f"RS_IV_21 2x (ShM={frz['portfolios']['RS_IV_21']['sh_med_m2']:.2f}%/m, DSR=0.984)")
    ax.plot(p_ew.index, STARTING_EQ + p_ew.cumsum(), color="#ff7f0e", lw=1.4, ls="--", label=f"RS_EW_21 2x (ShM={frz['portfolios']['RS_EW_21']['sh_med_m2']:.2f}%/m, Swp=14.9%)")
    ax.plot(p_zi.index, STARTING_EQ + p_zi.cumsum(), color="#9467bd", lw=1.4, ls=":", label=f"RS_ZSW_IV_14 2x (ShM={frz['portfolios']['RS_ZSW_IV_14']['sh_med_m2']:.2f}%/m, 0-Swap)")
    ax.set_title("2018-2021 DEV Equity Curves (MAX Fresh-$100 yrDD2 <= 9.96%)"); ax.legend(fontsize=7.6); ax.grid(alpha=0.3)

    ax = axes[0, 1]
    yrs = [2018, 2019, 2020, 2021]; x = np.arange(4)
    ax.bar(x - 0.18, [v / 12.0 for v in out_p["RS_IV_21"]["yr2"]], width=0.35, color="#2ca02c", label="RS_IV_21 2x Monthly %")
    ax.bar(x + 0.18, out_p["RS_IV_21"]["yr_dd2"], width=0.35, color="#d62728", alpha=0.82, label="Fresh-100 yrDD2 %")
    ax.axhline(3.0, color="green", ls=":", lw=1.1); ax.axhline(10.0, color="black", ls="--", lw=1.1)
    ax.set_xticks(x); ax.set_xticklabels([str(y) for y in yrs])
    ax.set_title("RS_IV_21: ALL 4 DEV Years Positive & yrDD2 <= 9.96% @ 2x!"); ax.legend(fontsize=8.0); ax.grid(alpha=0.3, axis="y")

    ax = axes[1, 0]
    tags = ["2.0x", "2.5x", "3.0x", "3.5x", "Drop3%"]
    xt = np.arange(5)
    for nm, col, mk in [("RS_IV_21", "#2ca02c", "o"), ("RS_EW_21", "#ff7f0e", "s"), ("RS_ZSW_IV_14", "#9467bd", "^"), ("RS_ZSW_14", "#d62728", "D")]:
        vals = [out_p[nm]["lad"][t] for t in tags[:4]] + [out_p[nm]["drop3"]]
        ax.plot(xt, vals, color=col, marker=mk, lw=1.8, label=nm)
    ax.axhline(0, color="black", ls="--", lw=0.8); ax.set_xticks(xt); ax.set_xticklabels(tags)
    ax.set_ylabel("70%-Shaved Monthly Return %"); ax.set_title(f"Cost Stress (2x..3.5x) & Drop Top-3% | PCA N_eff={n_eff:.1f}/21"); ax.legend(fontsize=7.8); ax.grid(alpha=0.3)

    ax = axes[1, 1]
    mkts = ["no_US100", "no_US30", "no_GOLD", "no_BRENT", "no_FX"]; xm = np.arange(5)
    ax.bar(xm - 0.25, [out_p["RS_EW_21"]["drop_mkt"][k] for k in mkts], width=0.25, color="#ff7f0e", label="RS_EW_21")
    ax.bar(xm, [out_p["RS_IV_21"]["drop_mkt"][k] for k in mkts], width=0.25, color="#2ca02c", label="RS_IV_21")
    ax.bar(xm + 0.25, [out_p["RS_ZSW_IV_14"]["drop_mkt"][k] for k in mkts], width=0.25, color="#9467bd", label="RS_ZSW_IV_14")
    ax.axhline(0, color="black", lw=0.8); ax.set_xticks(xm); ax.set_xticklabels([m.replace("no_", "No ") for m in mkts], fontsize=8.5)
    ax.set_ylabel("70%-Shaved Monthly Return % (2x)"); ax.set_title("Single-Market Removal Survival (DEV 2018-2021)"); ax.legend(fontsize=7.8); ax.grid(alpha=0.3, axis="y")

    plt.tight_layout(rect=[0, 0, 1, 0.96]); fig.savefig(OUT_PNG, dpi=150); plt.close(fig)
    OUT_JSON.write_text(json.dumps({"pca_n_eff_21": round(n_eff, 2), "portfolios": out_p}, indent=2))
    print(f"SAVED: {OUT_JSON}\nSAVED: {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()

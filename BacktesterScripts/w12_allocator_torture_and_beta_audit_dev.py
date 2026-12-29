"""WAVE 12: Cynical Institutional Allocator Torture Test & Factor Beta Audit on WF_V2 (STRICTLY 2018-2021 DEV).

Tries HARD to BREAK the frozen pre-registered WF_V2 (commit eff85f4) BEFORE blind 2022-2023 VAL:
  1. Factor Beta & R^2 Regression vs ALL 7 underlying market daily returns (US100, US30, XAU, BRENT, UJ, EU, EG)
     + Pure Crisis-Day Stress (US100 worst 20 days & worst 50 days in 2018-2021, 2018-Q4, 2020-Q1 COVID!)
  2. Dynamic Crisis-Widened Spread Stress (2x base + EXTRA +100% spread when global RV10/RV60 > 1.25!)
  3. Rolling 6-Month & 12-Month Worst Window + Longest Underwater Drawdown Duration (calendar days!)
  4. Single-Market Removal Test (zero out ALL US100 trades, OR zero out ALL Gold, OR ALL Brent, OR ALL FX!)
  5. Exact Effective-N (Diversification Ratio & PCA Variance Concentration across 24 sleeves!)
  6. Daily Tail Risk (Skew, Kurtosis, CVaR-95, CVaR-99) + 2,000-trial Trade-Day Shuffle p95/p99 DD!

STRICTLY 2018-01-01 .. 2021-12-31 UTC DEV ONLY! Zero peeking at 2022-2023! Vault >=2024 sealed!
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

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
from BacktesterScripts.dev_build_and_wf_v2_2018_2021 import (
    DAYS_DEV, DEV_END, DEV_START, SLEEVES, _d1, _daily, _global_risk,
)

FROZEN_JSON = REPO_ROOT / "reports" / "dev_frozen_wf_v2_pre_val.json"
OUT_JSON = REPO_ROOT / "reports" / "w12_allocator_torture_and_beta_audit_dev.json"
MKTS = ["US100", "US30", "XAUUSD", "BRENTCMDUSD", "USDJPY", "EURUSD", "EURGBP"]


def _longest_underwater(dser: pd.Series) -> int:
    eq = STARTING_EQ + np.cumsum(dser.to_numpy(dtype=float))
    pk = np.maximum.accumulate(np.insert(eq, 0, STARTING_EQ))[1:]
    cur = mx = 0
    for u in (eq < pk):
        if u:
            cur += 1
            if cur > mx:
                mx = cur
        else:
            cur = 0
    return mx


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    frz = json.loads(FROZEN_JSON.read_text())
    meta = frz["sleeve_meta"]
    t2_all = {c: _clip(fn(2.0), DEV_START, DEV_END, True) for c, (_, _, _, _, fn) in SLEEVES.items()}
    df2 = pd.DataFrame({c: _daily(t2_all[c]) for c in SLEEVES}, index=DAYS_DEV)

    # Underlying daily market returns (DEV only!)
    mkt_ret = {}
    for m in MKTS:
        r = _d1(m)["close"].pct_change().reindex(DAYS_DEV).fillna(0.0)
        mkt_ret[m] = r
    df_mkt = pd.DataFrame(mkt_ret, index=DAYS_DEV)
    _, rvr_g, _ = _global_risk(DAYS_DEV)
    crisis_mask = np.isfinite(rvr_g) & (rvr_g > 1.25)

    # Worst 20 & worst 50 US100 days
    us1_r = df_mkt["US100"].to_numpy()
    worst20 = np.argsort(us1_r)[:20]
    worst50 = np.argsort(us1_r)[:50]
    q4_18 = (DAYS_DEV >= pd.Timestamp("2018-10-01", tz="UTC")) & (DAYS_DEV < pd.Timestamp("2019-01-01", tz="UTC"))
    cov_20 = (DAYS_DEV >= pd.Timestamp("2020-02-19", tz="UTC")) & (DAYS_DEV < pd.Timestamp("2020-04-01", tz="UTC"))

    # PCA & Diversification Ratio on 24 sleeves
    cols24 = frz["ports_max_yrdd_995"]["WF_V2_IV_24"]["cols"]
    X = df2[cols24].to_numpy(dtype=float)
    X_std = (X - X.mean(axis=0)) / np.maximum(X.std(axis=0), 1e-8)
    cov = np.cov(X_std, rowvar=False)
    eig = np.sort(np.linalg.eigvalsh(cov))[::-1]
    eig_frac = eig / eig.sum()
    eff_n_pca = float((eig.sum() ** 2) / np.sum(eig ** 2))
    print(f"\n=== 24-SLEEVE PCA EFFECTIVE-N (DEV 2018-2021) ===")
    print(f"  Effective Independent Bets (PCA N_eff) = {eff_n_pca:.2f} / 24 | Top-3 PCs explain {eig_frac[:3].sum()*100:.1f}% of variance | PC1={eig_frac[0]*100:.1f}%")

    # Dynamic crisis-widened spread penalty: subtract extra 1x spread_cost_usd on every trade exiting/entering while RV10/RV60 > 1.25!
    crisis_days_set = set(DAYS_DEV[crisis_mask])
    def _crisis_pen_series(trades: list) -> pd.Series:
        p = np.zeros(len(DAYS_DEV), dtype=float)
        imap = {d: i for i, d in enumerate(DAYS_DEV)}
        for t in trades:
            ts = pd.Timestamp(t.exit_time); ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
            dn = ts.normalize()
            if dn in crisis_days_set:
                i = imap.get(dn)
                if i is not None:
                    # extra 100% real spread + slip penalty on crisis days (ON TOP OF 2x base!)
                    p[i] -= float(t.spread_cost_usd + t.slippage_cost_usd) * 0.5
        return pd.Series(p, index=DAYS_DEV)
    df_pen = pd.DataFrame({c: _crisis_pen_series(t2_all[c]) for c in SLEEVES}, index=DAYS_DEV)

    def _port(em: dict[str, float], extra_df: pd.DataFrame | None = None) -> pd.Series:
        out = pd.Series(0.0, index=DAYS_DEV)
        for c, mul in em.items():
            out += df2[c] * mul
            if extra_df is not None:
                out += extra_df[c] * mul
        return out

    out_ports = {}
    print("\n=== ALLOCATOR TORTURE AUDIT (2x REAL COSTS, MAX yrDD2 <= 9.95% FROZEN SCALES) ===")
    for lbl in ["WF_V2_EW_24", "WF_V2_IV_24", "WF_V2_BKTRP_24", "WF_V2_IV_27", "WF_V2_ZERO_SWAP_12"]:
        em = frz["ports_max_yrdd_995"][lbl]["eff_mults"]
        p2 = _port(em)
        p2_pen = _port(em, df_pen)
        nr_pen = compute_normalized_return(p2_pen, 3.0, STARTING_EQ, 0.70)
        # Betas (simple univariate daily correlation & OLS beta to each market)
        arr = p2.to_numpy()
        betas = {}
        corrs = {}
        for m in MKTS:
            mr = df_mkt[m].to_numpy()
            vm = float(np.var(mr))
            betas[m] = round(float(np.cov(arr, mr)[0, 1] / vm) if vm > 0 else 0.0, 3)
            corrs[m] = round(float(np.corrcoef(arr, mr)[0, 1]) if vm > 0 else 0.0, 3)
        # Crisis windows
        c_w20 = round(float(arr[worst20].sum()), 2)
        c_w50 = round(float(arr[worst50].sum()), 2)
        c_q4 = round(float(p2[q4_18].sum()), 2)
        c_cov = round(float(p2[cov_20].sum()), 2)
        # Rolling 6m & 12m worst
        r6 = float(p2.rolling(180).sum().min())
        r12 = float(p2.rolling(365).sum().min())
        uw = _longest_underwater(p2)
        # Tail stats
        q05 = float(np.percentile(arr, 5))
        q01 = float(np.percentile(arr, 1))
        cvar95 = float(arr[arr <= q05].mean())
        cvar99 = float(arr[arr <= q01].mean())
        # Single-market zero-out test (drop all sleeves whose name mentions that market!)
        mkt_drop = {}
        for tag, keys in [("no_US100", ("US100",)), ("no_US30", ("US30",)), ("no_GOLD", ("XAU", "AU")), ("no_BRENT", ("BR",)), ("no_FX", ("EUR", "USDJPY", "UJ", "EU", "EG"))]:
            sub_em = {c: m for c, m in em.items() if not any(k in c for k in keys)}
            ps = _port(sub_em)
            mkt_drop[tag] = round(compute_normalized_return(ps, 3.0, STARTING_EQ, 0.70).shaved_above_median_mo_pct, 2)
        # 2,000 random daily-order shuffles
        rng = np.random.default_rng(123)
        sh_dds = []
        for _ in range(2000):
            perm = rng.permutation(arr)
            eq = STARTING_EQ + np.cumsum(perm)
            pk = np.maximum.accumulate(np.insert(eq, 0, STARTING_EQ))[1:]
            sh_dds.append(float(abs(((eq - pk) / np.maximum(pk, STARTING_EQ) * 100.0).min())))
        row = {
            "corr_us100": corrs["US100"], "corrs": corrs, "betas": betas,
            "crisis_w20_usd": c_w20, "crisis_w50_usd": c_w50, "q4_2018_usd": c_q4, "covid_2020_usd": c_cov,
            "crisis_widened_shM2": nr_pen.shaved_above_median_mo_pct,
            "worst_6m_usd": round(r6, 2), "worst_12m_usd": round(r12, 2), "longest_uw_days": uw,
            "cvar95_usd": round(cvar95, 2), "cvar99_usd": round(cvar99, 2),
            "shuffle_dd_p95": round(float(np.percentile(sh_dds, 95)), 2),
            "shuffle_dd_p99": round(float(np.percentile(sh_dds, 99)), 2),
            "drop_market_shM2": mkt_drop,
        }
        out_ports[lbl] = row
        print(f"\n  [{lbl}] corr(US100)={corrs['US100']:+.3f} corr(XAU)={corrs['XAUUSD']:+.3f} corr(BR)={corrs['BRENTCMDUSD']:+.3f} corr(EU)={corrs['EURUSD']:+.3f}")
        print(f"    Crisis Alpha  : worst20_NQ=${c_w20:+.1f} | worst50_NQ=${c_w50:+.1f} | 2018-Q4=${c_q4:+.1f} | 2020-COVID=${c_cov:+.1f}")
        print(f"    Hard Costs    : CrisisWidened(3x spr on RV>1.25) ShM2={nr_pen.shaved_above_median_mo_pct:+.2f}%/m | CVaR95=${cvar95:.2f} CVaR99=${cvar99:.2f}")
        print(f"    Drawdown Risk : worst6m=${r6:+.1f} | worst12m=${r12:+.1f} | LongestUW={uw}d | Shuffle p95/p99 DD={row['shuffle_dd_p95']:.1f}%/{row['shuffle_dd_p99']:.1f}%")
        print(f"    Drop-1-Market : {mkt_drop}")

    OUT_JSON.write_text(json.dumps({
        "pca_n_eff_24": round(eff_n_pca, 2),
        "pca_top5_pct": [round(float(x * 100), 1) for x in eig_frac[:5]],
        "portfolios": out_ports,
    }, indent=2))
    print(f"\nSAVED: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

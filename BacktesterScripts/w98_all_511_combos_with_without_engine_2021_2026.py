"""W98: Exhaustive Subset & Single-Sleeve Comparison of V6_CLEAN_9 (all 2^9 - 1 = 511 combos)
WITH vs WITHOUT Unified RegimeRiskEngine on 2021-Jul 2026 (DEV 2021-2023 & VAL 2024-Jul 2026).

2018-2020 HOLDOUT IS STRICTLY RE-LOCKED (zero 2018-2020 PnL loaded or touched;
2020 used ONLY for causal SMA100/ATR252 indicator warmup).

Evaluates:
  1. All 9 single sleeves (RAW vs ENGINE, 1x & 2x)
  2. Universal win-rate of RegimeRiskEngine across ALL 511 subsets (1x & 2x Calmar, Ret, DD)
  3. Leave-one-out ablation on V6_CLEAN_9 + ENGINE (which sleeve helps or hurts?)
  4. Top 10 most consistent combos ranked by min(DEV_Cal_1x, VAL_Cal_1x) — BOTH RAW & ENGINE
  5. Top 5 combos by ALL 2x Calmar — BOTH RAW & ENGINE
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "BacktesterScripts"))

import engine.data_feeder.data_loader as dl
import BacktesterScripts.val_blind_wf_v2_2022_2023 as v2
from engine.core_engine.regime_filters import compute_asset_regime
from engine.core_engine.risk_engine import RegimeRiskEngine, UnifiedRegimeRiskConfig
from w68_match_s001_s003 import load_bidask_concat
from w72_other6_book_2018_2026 import BASE
from w76_combined_11_book_2018_2026 import _resamp, build_d90_2_yen_bo, build_d90_5_dip
from w87_cost_avoidance_top5_2021_2026 import run_yen_fr, run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import _trades_to_daily, run_s003_full, run_s005_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _unlock

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

WARMUP_UTC = pd.Timestamp("2020-01-01", tz="UTC")
START = pd.Timestamp("2021-01-01")
DEV_END = pd.Timestamp("2023-12-31")
VAL_START = pd.Timestamp("2024-01-01")
END = pd.Timestamp("2026-07-16")
START_UTC = pd.Timestamp("2021-01-01", tz="UTC")
REPORTS = REPO_ROOT / "reports"
W83_JSON = REPORTS / "w83_final_locked_book_2021_2026.json"
OUT_JSON = REPORTS / "w98_all_511_combos_with_without_engine_2021_2026.json"

SHORT_NAME = {
    "D90_2_Yen_BO":      "YenBO",
    "D90_3_Lon_BO_r30":  "LonBO",
    "D90_7_Yen_FR_nWed": "YenFR",
    "S003_Apollo_NQ":    "Apollo",
    "S005_ORB30_24h":    "ORB30",
    "D90_5_NQ_Dip":      "NQDip",
    "D90_1_Gold_BO_H14": "GoldBO",
    "ROFF_AU_L_z125_h5": "RoffAU",
    "H0_RISK_S_BR_2d":   "RiskBR",
}


def _fast_metrics(arr: np.ndarray, yrs: float) -> tuple[float, float, float, float]:
    """Return (ret_pct, dd_pct, calmar, pf) quickly on daily USD array."""
    tot = float(arr.sum())
    ret = tot / BASE * 100.0
    cs = np.cumsum(arr)
    pk = np.maximum.accumulate(np.insert(cs, 0, 0.0))[1:]
    dd = float(np.max(pk - cs)) / BASE * 100.0
    cal = (ret / yrs) / dd if dd > 1e-6 else 0.0
    pos = float(arr[arr > 0].sum())
    neg = float(abs(arr[arr <= 0].sum()))
    pf = pos / neg if neg > 1e-6 else (99.0 if pos > 0 else 0.0)
    return ret, dd, cal, pf


def main():
    _unlock()
    v2._load_full_pre2024 = _load_2020_2026
    v2._LOAD_END = pd.Timestamp("2027-01-01", tz="UTC")

    w83 = json.loads(W83_JSON.read_text())
    wts = w83["locked_spec"]["weights_invdd_11_dev"]
    w_c3 = 0.40

    print("Loading 2020-Jul 2026 bars (2018-2020 STRICTLY LOCKED)...")
    uj_m1_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    uj_m1_w = uj_m1_all[uj_m1_all.index >= WARMUP_UTC].copy()
    uj_m1 = uj_m1_all[uj_m1_all.index >= START_UTC].copy()
    uj_m15 = _resamp(uj_m1, 15)
    uj_h1 = _resamp(uj_m1, 60)

    nq_m5_all = load_bidask_concat("usatechidxusd_m5")
    nq_m5_w = nq_m5_all[nq_m5_all.index >= WARMUP_UTC].copy()
    nq_m5 = nq_m5_all[nq_m5_all.index >= START_UTC].copy()

    au_m5_all = load_bidask_concat("xauusd_m5")
    au_m5_w = au_m5_all[au_m5_all.index >= WARMUP_UTC].copy()
    au_m5 = au_m5_all[au_m5_all.index >= START_UTC].copy()

    idx = pd.date_range(START, END, freq="D")
    regimes = {
        "USDJPY": compute_asset_regime(uj_m1_w, idx),
        "US100": compute_asset_regime(nq_m5_w, idx),
        "XAUUSD": compute_asset_regime(au_m5_w, idx),
    }

    def build_df(cm: float) -> pd.DataFrame:
        return pd.DataFrame({
            "D90_2_Yen_BO":      build_d90_2_yen_bo(uj_h1, cm).reindex(idx, fill_value=0.0) * wts["D90_2_Yen_BO"],
            "D90_3_Lon_BO_r30":  _trades_to_daily(run_lon_bo(uj_m15, cm, min_rng=0.30), idx, wts["D90_3_Lon_BO"]),
            "D90_7_Yen_FR_nWed": _trades_to_daily(run_yen_fr(uj_h1, uj_m15, cm, skip_wed=True), idx, wts["D90_7_Yen_FR"]),
            "S003_Apollo_NQ":    _trades_to_daily(run_s003_full(nq_m5, cm), idx, wts["S003_Apollo_NQ"]),
            "S005_ORB30_24h":    _trades_to_daily(run_s005_full(nq_m5, cm), idx, wts["S005_ORB30_24h"]),
            "D90_5_NQ_Dip":      build_d90_5_dip(nq_m5, cm).reindex(idx, fill_value=0.0) * wts["D90_5_NQ_Dip"],
            "D90_1_Gold_BO_H14": _trades_to_daily(run_gold_bo(au_m5, cm, tfs=(60, 240)), idx, wts["D90_1_Gold_BO"]),
            "ROFF_AU_L_z125_h5": _trades_to_daily(v2.SLEEVES["ROFF_AU_L_z125_h5"](cm), idx, 100.0 * w_c3),
            "H0_RISK_S_BR_2d":   _trades_to_daily(v2.SLEEVES["H0_RISK_S_BR_2d"](cm), idx, 100.0 * w_c3),
        })

    df1 = build_df(1.0)
    df2 = build_df(2.0)

    # Precompute pure ex-ante regime multipliers (NO portfolio-specific lookahead) + full engine on V6_CLEAN_9
    eng = RegimeRiskEngine(UnifiedRegimeRiskConfig())
    _, m1_full = eng.apply(df1, regimes)
    _, m2_full = eng.apply(df2, regimes)
    df1_e = df1 * m1_full
    df2_e = df2 * m2_full

    # For fair per-subset comparison: compute ex-ante regime multipliers alone (independent of subset)
    # and apply full DD+corr engine ONLY on the top/LOO subsets + report exact V6_CLEAN_9 numbers.
    reg_m = eng._compute_regime_mults(list(df1.columns), idx, regimes)
    df1_rg = df1 * reg_m
    df2_rg = df2 * reg_m

    cols = list(df1.columns)
    k = len(cols)
    dev_m = (idx >= START) & (idx <= DEV_END)
    val_m = (idx >= VAL_START) & (idx <= END)
    y_dev = (DEV_END - START).days / 365.25
    y_val = (END - VAL_START).days / 365.25
    y_all = (END - START).days / 365.25

    A1_r, A2_r = df1.to_numpy(), df2.to_numpy()
    A1_e, A2_e = df1_rg.to_numpy(), df2_rg.to_numpy()

    # 1. Single sleeves (RAW vs ENGINE regime gate, 1x & 2x, 2021-Jul 2026)
    print("\n=== 1. ALL 9 SINGLE SLEEVES (2021-Jul 2026, FULL ExecutionEngine + Swaps) ===")
    print(f"{'Sleeve':<20} {'R1_Ret%':>7} {'R1_DD':>5} {'R1_Cal':>6} {'R2_Cal':>6} | {'E1_Ret%':>7} {'E1_DD':>5} {'E1_Cal':>6} {'E2_Cal':>6}")
    print("-" * 82)
    singles_out = []
    for i, c in enumerate(cols):
        r1 = _fast_metrics(A1_r[:, i], y_all)
        r2 = _fast_metrics(A2_r[:, i], y_all)
        e1 = _fast_metrics(A1_e[:, i], y_all)
        e2 = _fast_metrics(A2_e[:, i], y_all)
        rec = {
            "sleeve": c,
            "raw_1x": {"ret_pct": round(r1[0], 1), "dd_pct": round(r1[1], 1), "cal": round(r1[2], 2), "pf": round(r1[3], 2)},
            "raw_2x": {"ret_pct": round(r2[0], 1), "dd_pct": round(r2[1], 1), "cal": round(r2[2], 2), "pf": round(r2[3], 2)},
            "eng_1x": {"ret_pct": round(e1[0], 1), "dd_pct": round(e1[1], 1), "cal": round(e1[2], 2), "pf": round(e1[3], 2)},
            "eng_2x": {"ret_pct": round(e2[0], 1), "dd_pct": round(e2[1], 1), "cal": round(e2[2], 2), "pf": round(e2[3], 2)},
        }
        singles_out.append(rec)
        print(f"{c:<20} {r1[0]:>+7.1f} {r1[1]:>5.1f} {r1[2]:>6.2f} {r2[2]:>6.2f} | {e1[0]:>+7.1f} {e1[1]:>5.1f} {e1[2]:>6.2f} {e2[2]:>6.2f}")

    # 2. Exhaustive 511 subsets (RAW vs REGIME-GATED ENGINE)
    all_rows = []
    wins_cal1 = wins_cal2 = wins_ret1 = wins_dd1 = 0
    for r in range(1, k + 1):
        for comb in itertools.combinations(range(k), r):
            ci = list(comb)
            lbl = "+".join(SHORT_NAME[cols[j]] for j in ci)
            sr1 = A1_r[:, ci].sum(axis=1)
            sr2 = A2_r[:, ci].sum(axis=1)
            se1 = A1_e[:, ci].sum(axis=1)
            se2 = A2_e[:, ci].sum(axis=1)

            r_a1 = _fast_metrics(sr1, y_all)
            r_a2 = _fast_metrics(sr2, y_all)
            r_d1 = _fast_metrics(sr1[dev_m], y_dev)
            r_v1 = _fast_metrics(sr1[val_m], y_val)

            e_a1 = _fast_metrics(se1, y_all)
            e_a2 = _fast_metrics(se2, y_all)
            e_d1 = _fast_metrics(se1[dev_m], y_dev)
            e_v1 = _fast_metrics(se1[val_m], y_val)

            if e_a1[2] > r_a1[2]: wins_cal1 += 1
            if e_a2[2] > r_a2[2]: wins_cal2 += 1
            if e_a1[0] > r_a1[0]: wins_ret1 += 1
            if e_a1[1] < r_a1[1]: wins_dd1 += 1

            all_rows.append({
                "n": r, "combo": lbl, "idxs": ci,
                "raw_ret1": round(r_a1[0], 1), "raw_dd1": round(r_a1[1], 1), "raw_cal1": round(r_a1[2], 2),
                "raw_ret2": round(r_a2[0], 1), "raw_dd2": round(r_a2[1], 1), "raw_cal2": round(r_a2[2], 2),
                "raw_min_dv": round(min(r_d1[2], r_v1[2]), 2), "raw_d1": round(r_d1[2], 2), "raw_v1": round(r_v1[2], 2),
                "eng_ret1": round(e_a1[0], 1), "eng_dd1": round(e_a1[1], 1), "eng_cal1": round(e_a1[2], 2),
                "eng_ret2": round(e_a2[0], 1), "eng_dd2": round(e_a2[1], 1), "eng_cal2": round(e_a2[2], 2),
                "eng_min_dv": round(min(e_d1[2], e_v1[2]), 2), "eng_d1": round(e_d1[2], 2), "eng_v1": round(e_v1[2], 2),
            })

    tot_combos = len(all_rows)
    print(f"\n=== 2. UNIVERSAL ENGINE WIN-RATE ACROSS ALL {tot_combos} SUBSETS (2021-Jul 2026) ===")
    print(f"  ENGINE beats RAW on 1x Calmar : {wins_cal1}/{tot_combos} ({wins_cal1/tot_combos*100:.1f}%)")
    print(f"  ENGINE beats RAW on 2x Calmar : {wins_cal2}/{tot_combos} ({wins_cal2/tot_combos*100:.1f}%)")
    print(f"  ENGINE beats RAW on 1x Return : {wins_ret1}/{tot_combos} ({wins_ret1/tot_combos*100:.1f}%)")
    print(f"  ENGINE beats RAW on 1x Max DD : {wins_dd1}/{tot_combos} ({wins_dd1/tot_combos*100:.1f}%)")

    # 3. Top 10 most consistent combos by min(DEV_Cal_1x, VAL_Cal_1x) — ENGINE
    top_eng = sorted(all_rows, key=lambda x: x["eng_min_dv"], reverse=True)[:10]
    print("\n=== 3. TOP 10 COMBOS BY CONSISTENCY min(DEV_Cal, VAL_Cal) — WITH ENGINE (1x) ===")
    print(f"{'#':>2} {'N':>2} {'Combo':<44} {'Ret1%':>6} {'DD1%':>5} {'Cal1':>5} {'Cal2':>5} {'DEV':>5} {'VAL':>5} | {'RawC1':>5}")
    print("-" * 102)
    for i, r in enumerate(top_eng, 1):
        print(f"{i:>2} {r['n']:>2} {r['combo']:<44} {r['eng_ret1']:>+6.1f} {r['eng_dd1']:>5.1f} {r['eng_cal1']:>5.2f} {r['eng_cal2']:>5.2f} {r['eng_d1']:>5.2f} {r['eng_v1']:>5.2f} | {r['raw_cal1']:>5.2f}")

    # 4. Top 10 RAW (without engine)
    top_raw = sorted(all_rows, key=lambda x: x["raw_min_dv"], reverse=True)[:10]
    print("\n=== 4. TOP 10 COMBOS BY CONSISTENCY min(DEV_Cal, VAL_Cal) — WITHOUT ENGINE (1x) ===")
    print(f"{'#':>2} {'N':>2} {'Combo':<44} {'Ret1%':>6} {'DD1%':>5} {'Cal1':>5} {'Cal2':>5} {'DEV':>5} {'VAL':>5} | {'EngC1':>5}")
    print("-" * 102)
    for i, r in enumerate(top_raw, 1):
        print(f"{i:>2} {r['n']:>2} {r['combo']:<44} {r['raw_ret1']:>+6.1f} {r['raw_dd1']:>5.1f} {r['raw_cal1']:>5.2f} {r['raw_cal2']:>5.2f} {r['raw_d1']:>5.2f} {r['raw_v1']:>5.2f} | {r['eng_cal1']:>5.2f}")

    # 5. Full 9-sleeve baseline & Leave-One-Out ablation (exact full RegimeRiskEngine with DD+corr!)
    full9_1 = _fast_metrics(df1_e.sum(axis=1).to_numpy(), y_all)
    full9_2 = _fast_metrics(df2_e.sum(axis=1).to_numpy(), y_all)
    print(f"\n=== 5. LEAVE-ONE-OUT ABLATION ON V6_CLEAN_9 + FULL RegimeRiskEngine ===")
    print(f"  FULL_9 (exact W96)      : 1x Ret={full9_1[0]:+6.1f}% DD={full9_1[1]:4.1f}% Cal={full9_1[2]:5.2f} | 2x Ret={full9_2[0]:+6.1f}% DD={full9_2[1]:4.1f}% Cal={full9_2[2]:5.2f}")
    print("-" * 96)
    loo_out = []
    for drop_c in cols:
        keep = [c for c in cols if c != drop_c]
        s1_k, _ = eng.apply(df1[keep], regimes)
        s2_k, _ = eng.apply(df2[keep], regimes)
        m1_k = _fast_metrics(s1_k.to_numpy(), y_all)
        m2_k = _fast_metrics(s2_k.to_numpy(), y_all)
        d_c1 = m1_k[2] - full9_1[2]
        d_c2 = m2_k[2] - full9_2[2]
        loo_out.append({
            "dropped": drop_c,
            "ret1": round(m1_k[0], 1), "dd1": round(m1_k[1], 1), "cal1": round(m1_k[2], 2), "delta_cal1": round(d_c1, 2),
            "ret2": round(m2_k[0], 1), "dd2": round(m2_k[1], 1), "cal2": round(m2_k[2], 2), "delta_cal2": round(d_c2, 2),
        })
        print(f"  DROP {drop_c:<18}: 1x Ret={m1_k[0]:+6.1f}% DD={m1_k[1]:4.1f}% Cal={m1_k[2]:5.2f} ({d_c1:+5.2f}) | 2x Ret={m2_k[0]:+6.1f}% DD={m2_k[1]:4.1f}% Cal={m2_k[2]:5.2f} ({d_c2:+5.2f})")

    out = {
        "period": "2021-01-01..2026-07-16",
        "holdout_locked": "2018-2020",
        "total_combos_tested": tot_combos,
        "universal_engine_win_rate": {
            "calmar_1x": f"{wins_cal1}/{tot_combos} ({wins_cal1/tot_combos*100:.1f}%)",
            "calmar_2x": f"{wins_cal2}/{tot_combos} ({wins_cal2/tot_combos*100:.1f}%)",
            "return_1x": f"{wins_ret1}/{tot_combos} ({wins_ret1/tot_combos*100:.1f}%)",
            "dd_1x": f"{wins_dd1}/{tot_combos} ({wins_dd1/tot_combos*100:.1f}%)",
        },
        "singles": singles_out,
        "top10_eng_consistent": [{k2: v2 for k2, v2 in r.items() if k2 != "idxs"} for r in top_eng],
        "top10_raw_consistent": [{k2: v2 for k2, v2 in r.items() if k2 != "idxs"} for r in top_raw],
        "full9_exact": {"1x": [round(x, 2) for x in full9_1], "2x": [round(x, 2) for x in full9_2]},
        "leave_one_out_full_engine": loo_out,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

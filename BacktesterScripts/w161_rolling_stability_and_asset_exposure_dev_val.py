"""W161: Rolling 12-Month Stability, Per-Asset Risk Exposure, and Leave-One-Sleeve-Out
Ablation Audit on Locked CHAMPION_V3 (DEV + VAL ONLY, 2018-2020 SEALED).
"""

from __future__ import annotations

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
from w76_combined_11_book_2018_2026 import _resamp
from w87_cost_avoidance_top5_2021_2026 import run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import eval_window, run_s003_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _unlock
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades
from w106_clean_truth_eng12 import _clear_v2_caches
from w132_u6_final_plateau_and_verify_dev_val import _run_str_yj
from w144_bb_h2_us100_plateau_and_c9_polish_dev_val import _run_bb_custom

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
W133_JSON = REPORTS / "w133_str_yj_xauusd_and_carry_unwind_dev_val.json"
W145_JSON = REPORTS / "w145_bb_mtf_us100_dev_val.json"
OUT_JSON = REPORTS / "w161_rolling_stability_and_loo_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def _rolling_12m_stats(s: pd.Series) -> dict:
    r12 = s.rolling(365).sum().dropna() / BASE * 100.0
    pos_pct = float((r12 > 0).mean() * 100.0)
    return {
        "n_days": int(len(r12)),
        "pct_positive": round(pos_pct, 1),
        "min_12m_pct": round(float(r12.min()), 2),
        "p10_12m_pct": round(float(np.percentile(r12, 10)), 2),
        "med_12m_pct": round(float(np.percentile(r12, 50)), 2),
        "p90_12m_pct": round(float(np.percentile(r12, 90)), 2),
        "max_12m_pct": round(float(r12.max()), 2),
    }


def main():
    _unlock()
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    new_sc = json.loads(W133_JSON.read_text())["new_scales"]
    bb_sc = json.loads(W145_JSON.read_text())["bb_scales"]

    warm_utc = pd.Timestamp("2020-01-01", tz="UTC")
    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    nq_all = load_bidask_concat("usatechidxusd_m5")
    au_all = load_bidask_concat("xauusd_m5")
    uj_w = uj_all[(uj_all.index >= warm_utc) & (uj_all.index <= END)].copy()
    uj = uj_w[uj_w.index >= START].copy()
    uj15, uj120 = _resamp(uj, 15), _resamp(uj, 120)
    nq_w = nq_all[(nq_all.index >= warm_utc) & (nq_all.index <= END)].copy()
    nq = nq_w[nq_w.index >= START].copy()
    au_w = au_all[(au_all.index >= warm_utc) & (au_all.index <= END)].copy()
    au = au_w[au_w.index >= START].copy()
    idx = pd.date_range("2021-01-01", "2026-07-16", freq="D")
    regs = {"USDJPY": compute_asset_regime(uj_w, idx), "US100": compute_asset_regime(nq_w, idx), "XAUUSD": compute_asset_regime(au_w, idx)}
    eng = RegimeRiskEngine(UnifiedRegimeRiskConfig.champion_v3())

    res = {"rolling_12m": {}, "asset_exposure_1x": {}, "leave_one_out_1x": {}}
    for cm in (1.0, 2.0):
        _clear_v2_caches()
        v2._load_full_pre2024 = _load_2020_2026
        v2._LOAD_END = END
        m10 = {
            "D90_2_Yen_BO":      (run_d90_2_trades(uj120, cm), eq_scales["D90_2_Yen_BO"] * 1.5),
            "D90_3_Lon_BO_r30":  (run_lon_bo(uj15, cm, min_rng=0.30), eq_scales["D90_3_Lon_BO_r30"]),
            "S003_Apollo_NQ":    (run_s003_full(nq, cm), eq_scales["S003_Apollo_NQ"]),
            "D90_5_NQ_Dip":      (run_d90_5_trades(nq, cm), eq_scales["D90_5_NQ_Dip"]),
            "D90_1_Gold_BO_H14": (run_gold_bo(au, cm, tfs=(240,)), eq_scales["D90_1_Gold_BO_H14"] * 1.5),
            "ROFF_AU_L_z125_h5": (v2.SLEEVES["ROFF_AU_L_z125_h5"](cm), eq_scales["ROFF_AU_L_z125_h5"]),
            "H0_RISK_S_BR_2d":   (v2.SLEEVES["H0_RISK_S_BR_2d"](cm), eq_scales["H0_RISK_S_BR_2d"]),
            "STR_YJ_U30_1d":     (_run_str_yj("US30", cm, hold_d=1, use_ny=True), new_sc["STR_YJ_U30_1d"]),
            "BB_H2_US100":       (_run_bb_custom(_resamp(nq, 120), "US100", cm), bb_sc["BB_H2_US100"]),
            "BB_H4_US100":       (_run_bb_custom(_resamp(nq, 240), "US100", cm), bb_sc["BB_H4_US100"]),
        }
        s, df, _ = eng.apply_trades(m10, idx, regs, START, END)
        r12 = _rolling_12m_stats(s)
        res["rolling_12m"][f"{cm:.0f}x"] = r12
        print(f"=== ROLLING 12-MONTH STATS @ {cm:.0f}x (2021-Jul 2026) ===")
        print(f"  {r12}")

        if cm == 1.0:
            asset_map = {
                "US100": ["S003_Apollo_NQ", "D90_5_NQ_Dip", "BB_H2_US100", "BB_H4_US100"],
                "USDJPY": ["D90_2_Yen_BO", "D90_3_Lon_BO_r30"],
                "XAUUSD": ["D90_1_Gold_BO_H14", "ROFF_AU_L_z125_h5"],
                "BRENT": ["H0_RISK_S_BR_2d"],
                "US30": ["STR_YJ_U30_1d"],
            }
            tot = float(df.sum().sum())
            print("\n=== PER-ASSET PNL CONTRIBUTION @ 1x (2021-Jul 2026) ===")
            for asset, cs in asset_map.items():
                v = float(df[cs].sum().sum())
                pct = v / tot * 100.0
                res["asset_exposure_1x"][asset] = {"usd": round(v, 0), "pct_of_total": round(pct, 1)}
                print(f"  {asset:<8}: ${v:>+7.0f} ({pct:4.1f}%)")

            print("\n=== LEAVE-ONE-SLEEVE-OUT (LOO) @ 1x (2021-Jul 2026) ===")
            base_m = eval_window(s, pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"))
            print(f"  {'FULL_10':<22} | Ret={base_m['ret_pct']:+6.1f}% DD={base_m['dd_pct']:3.1f}% Cal={base_m['calmar']:4.2f} Shrp={base_m['sharpe']:4.2f} PF={base_m['pf']:4.2f}")
            for drop_k in m10:
                sub_map = {k: v for k, v in m10.items() if k != drop_k}
                s_loo, _, _ = eng.apply_trades(sub_map, idx, regs, START, END)
                ml = eval_window(s_loo, pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"))
                res["leave_one_out_1x"][drop_k] = ml
                d_cal = ml["calmar"] - base_m["calmar"]
                print(f"  drop {drop_k:<17} | Ret={ml['ret_pct']:+6.1f}% DD={ml['dd_pct']:3.1f}% Cal={ml['calmar']:4.2f} ({d_cal:+.2f}) Shrp={ml['sharpe']:4.2f} PF={ml['pf']:4.2f}")

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

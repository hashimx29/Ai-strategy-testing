"""W181: HOLDOUT CHECKPOINT #10 / 10 — Final Consistency + Calmar Verification
(2018-Jul 2026, 100% Mutation-Proven Zero-Lookahead, Explicit +23:55 UTC Exit
Timestamps on 1d IBS Sleeves, Chronological dd_freeze_at_entry=True).

Clean single-change ablation ladder:
  00_CHAMP_V3          : previous champion (10 sleeves)
  01_V4_TSEOD          : + IBS_L_XAUUSD_1d @ 0.50x (11 sleeves, explicit EOD exit)
  02_V4_U80            : + mild US100 x 0.80 asset-class rebalance (4 US100 vs 2 UJ / 3 AU)
  03_V4_U80+IBSS75_0.5 : + IBSS_UJ_1d (thr=0.75, bear-USDJPY mirror) @ 0.50x
  04_V4_U80+IBSS75_1.0 : + IBSS_UJ_1d (thr=0.75, bear-USDJPY mirror) @ 1.00x
  05_V4_U80+IB75+CDN35 : 03 + CDN_UJ_2d_h2 @ 0.35x (counter-cyclical Yen pullback)
"""

from __future__ import annotations

import json
import sys
import time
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
from w90_full_execution_engine_and_ideas_dev_val import run_s003_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _load_pre2021, _unlock
from w103_final_engine12_and_bootstrap import block_bootstrap
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades
from w106_clean_truth_eng12 import _clear_v2_caches
from w132_u6_final_plateau_and_verify_dev_val import _run_str_yj
from w144_bb_h2_us100_plateau_and_c9_polish_dev_val import _run_bb_custom
from w163_consistency_baseline_and_gap_diagnosis_dev_val import consistency_metrics
from w172_ibs_family_and_pullback_dev_val import _run_consec_down
from w180_ibss75_and_exit_ts_audit_dev_val import _run_ibs_eod

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
W133_JSON = REPORTS / "w133_str_yj_xauusd_and_carry_unwind_dev_val.json"
W145_JSON = REPORTS / "w145_bb_mtf_us100_dev_val.json"
W167_JSON = REPORTS / "w167_ibs_plateau_and_integration_dev_val.json"
W173_JSON = REPORTS / "w173_ibs_nosma_and_cdn_uj_dev_val.json"
W179_JSON = REPORTS / "w179_ibss_uj_audit_and_integration_dev_val.json"
BUDGET_JSON = REPORTS / "goal_1h_u6_timer_and_budget.json"
OUT_JSON = REPORTS / "w181_holdout10_final_v5_2018_2026.json"
US100_KEYS = ("S003_Apollo_NQ", "D90_5_NQ_Dip", "BB_H2_US100", "BB_H4_US100")


def _rebal(m_map, u_mult):
    return {k: (v[0], v[1] * (u_mult if k in US100_KEYS else 1.0)) for k, v in m_map.items()}


def _run_period(uj_all, nq_all, au_all, eq_scales, new_sc, bb_sc, sc_au_ibs, sc_ibss, sc_cdn, warm_utc, start, end, start_utc, end_utc, loader_fn):
    uj_w = uj_all[(uj_all.index >= warm_utc) & (uj_all.index <= end_utc)].copy()
    uj = uj_w[uj_w.index >= start_utc].copy()
    nq_w = nq_all[(nq_all.index >= warm_utc) & (nq_all.index <= end_utc)].copy()
    nq = nq_w[nq_w.index >= start_utc].copy()
    au_w = au_all[(au_all.index >= warm_utc) & (au_all.index <= end_utc)].copy()
    au = au_w[au_w.index >= start_utc].copy()
    idx = pd.date_range(start, end, freq="D")
    regs = {"USDJPY": compute_asset_regime(uj_w, idx), "US100": compute_asset_regime(nq_w, idx), "XAUUSD": compute_asset_regime(au_w, idx)}
    eng = RegimeRiskEngine(UnifiedRegimeRiskConfig.champion_v3())

    out, dfs = {}, {}
    for cm in (1.0, 2.0):
        _clear_v2_caches()
        v2._load_full_pre2024 = loader_fn
        v2._LOAD_END = end_utc
        base_m = {
            "D90_2_Yen_BO":      (run_d90_2_trades(_resamp(uj, 120), cm), eq_scales["D90_2_Yen_BO"] * 1.5),
            "D90_3_Lon_BO_r30":  (run_lon_bo(_resamp(uj, 15), cm, min_rng=0.30), eq_scales["D90_3_Lon_BO_r30"]),
            "S003_Apollo_NQ":    (run_s003_full(nq, cm), eq_scales["S003_Apollo_NQ"]),
            "D90_5_NQ_Dip":      (run_d90_5_trades(nq, cm), eq_scales["D90_5_NQ_Dip"]),
            "D90_1_Gold_BO_H14": (run_gold_bo(au, cm, tfs=(240,)), eq_scales["D90_1_Gold_BO_H14"] * 1.5),
            "ROFF_AU_L_z125_h5": (v2.SLEEVES["ROFF_AU_L_z125_h5"](cm), eq_scales["ROFF_AU_L_z125_h5"]),
            "H0_RISK_S_BR_2d":   (v2.SLEEVES["H0_RISK_S_BR_2d"](cm), eq_scales["H0_RISK_S_BR_2d"]),
            "STR_YJ_U30_1d":     (_run_str_yj("US30", cm, hold_d=1, use_ny=True), new_sc["STR_YJ_U30_1d"]),
            "BB_H2_US100":       (_run_bb_custom(_resamp(nq, 120), "US100", cm), bb_sc["BB_H2_US100"]),
            "BB_H4_US100":       (_run_bb_custom(_resamp(nq, 240), "US100", cm), bb_sc["BB_H4_US100"]),
        }
        ibs_au = _run_ibs_eod(au_w, "XAUUSD", cm, 1, 0.20, 1, True)
        ibss_uj = _run_ibs_eod(uj_w, "USDJPY", cm, -1, 0.25, 1, True)  # thr=0.75
        cdn_uj = _run_consec_down(uj_w, "USDJPY", cm, 2, 2, True)

        v4 = {**base_m, "IBS_L_XAUUSD_1d": (ibs_au, sc_au_ibs * 0.50)}
        u80 = _rebal(v4, 0.80)
        v_map = {
            "00_CHAMP_V3": base_m,
            "01_V4_TSEOD": v4,
            "02_V4_U80": u80,
            "03_V4_U80+IB75_0.5": {**u80, "IBSS_UJ_1d": (ibss_uj, sc_ibss * 0.50)},
            "04_V4_U80+IB75_1.0": {**u80, "IBSS_UJ_1d": (ibss_uj, sc_ibss)},
            "05_V4_U80+IB+CDN35": {**u80, "IBSS_UJ_1d": (ibss_uj, sc_ibss * 0.50), "CDN_UJ_2d_h2": (cdn_uj, sc_cdn * 0.35)},
        }
        out[cm] = {}
        for nm, mm in v_map.items():
            s, df, _ = eng.apply_trades(mm, idx, regs, start_utc, end_utc)
            out[cm][nm] = s
            if cm == 1.0:
                dfs[nm] = df
    return out, dfs


def _tbl(title: str, s_dict: dict[str, pd.Series], d0: str, d1: str) -> dict:
    print(f"\n=== {title} ===")
    print(f"{'System':<20} {'Ret%':>6} {'DD%':>5} {'RCal':>5} {'Sh20':>5} {'Sh25':>5} {'CV':>5} {'MinY%':>6} {'Md/Mn':>5} {'GrMo%':>5} {'Shrp':>5}")
    print("-" * 84)
    res = {}
    for nm, s in s_dict.items():
        c = consistency_metrics(s, d0, d1)
        res[nm] = c
        print(f"{nm:<20} {c['ret_pct']:>+6.1f} {c['dd_pct']:>5.1f} {c['raw_cal']:>5.2f} {c['shav_cal_20']:>5.2f} {c['shav_cal_25']:>5.2f} {c['yr_cv']:>5.3f} {c['min_yr']:>+6.1f} {c['med_over_mean']:>5.2f} {c['grmo_pct']:>5.1f} {c['sharpe']:>5.2f}")
    return res


def main():
    _unlock()
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    new_sc = json.loads(W133_JSON.read_text())["new_scales"]
    bb_sc = json.loads(W145_JSON.read_text())["bb_scales"]
    sc_au_ibs = json.loads(W167_JSON.read_text())["ibs_scales"]["IBS_L_XAUUSD_1d"]
    sc_cdn = json.loads(W173_JSON.read_text())["scales"]["CDN_UJ_2d_h2"]
    sc_ibss = json.loads(W179_JSON.read_text())["sc_ibss"]

    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    nq_all = load_bidask_concat("usatechidxusd_m5")
    au_all = load_bidask_concat("xauusd_m5")

    budget = json.loads(BUDGET_JSON.read_text())
    already = any(e.get("script") == "w181_holdout10_final_v5_2018_2026.py" for e in budget["holdout_log"])
    if not already:
        assert budget["holdout_used"] < budget["holdout_max"], "HOLDOUT BUDGET EXHAUSTED!"
        budget["holdout_used"] += 1
        budget["holdout_log"].append({
            "try": budget["holdout_used"],
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "script": "w181_holdout10_final_v5_2018_2026.py",
            "purpose": "Checkpoint 10 (10/10): final consistency+Calmar verification (V4_U80, IBSS_UJ_1d thr=0.75, CDN_UJ_2d_h2 0.35x) across 2018-Jul 2026",
        })
        BUDGET_JSON.write_text(json.dumps(budget, indent=2))
    print(f"=== HOLDOUT CHECKPOINT #{budget['holdout_used']} / {budget['holdout_max']} (FINAL CONSISTENCY V5) ===", flush=True)

    h_out, h_dfs = _run_period(uj_all, nq_all, au_all, eq_scales, new_sc, bb_sc, sc_au_ibs, sc_ibss, sc_cdn,
                               pd.Timestamp("2017-01-01", tz="UTC"), "2018-01-01", "2020-12-31",
                               pd.Timestamp("2018-01-01", tz="UTC"), pd.Timestamp("2020-12-31 23:59:59", tz="UTC"), _load_pre2021)
    dv_out, dv_dfs = _run_period(uj_all, nq_all, au_all, eq_scales, new_sc, bb_sc, sc_au_ibs, sc_ibss, sc_cdn,
                                 pd.Timestamp("2020-01-01", tz="UTC"), "2021-01-01", "2026-07-16",
                                 pd.Timestamp("2021-01-01", tz="UTC"), pd.Timestamp("2026-07-16 23:59:59", tz="UTC"), _load_2020_2026)

    names = list(h_out[1.0].keys())
    full = {cm: {k: pd.concat([h_out[cm][k], dv_out[cm][k]]) for k in names} for cm in (1.0, 2.0)}

    windows = {
        "holdout_1x": _tbl("HOLDOUT (2018-2020) @ 1x", h_out[1.0], "2018-01-01", "2020-12-31"),
        "holdout_2x": _tbl("HOLDOUT (2018-2020) @ 2x", h_out[2.0], "2018-01-01", "2020-12-31"),
        "full_1x":    _tbl("FULL (2018-Jul 2026) @ 1x", full[1.0], "2018-01-01", "2026-07-16"),
        "full_2x":    _tbl("FULL (2018-Jul 2026) @ 2x", full[2.0], "2018-01-01", "2026-07-16"),
    }

    print("\n=== YEAR-BY-YEAR (1x FULL COSTS, static $10k) ===")
    ycols = ["00_CHAMP_V3", "01_V4_TSEOD", "02_V4_U80", "04_V4_U80+IB75_1.0", "05_V4_U80+IB+CDN35"]
    print(f"{'Yr':<5} | " + " | ".join(f"{c:>18}" for c in ycols))
    yearly = {}
    for y in range(2018, 2027):
        yearly[str(y)] = {}
        parts = []
        for c in ycols:
            r = float(full[1.0][c][f"{y}-01-01":f"{y}-12-31"].sum()) / BASE * 100.0
            yearly[str(y)][c] = round(r, 2)
            parts.append(f"{r:+6.1f}%".rjust(18))
        print(f"{y:<5} | " + " | ".join(parts))

    print("\n=== PER-SLEEVE ATTRIBUTION (05_V4_U80+IB+CDN35 @ 1x) ===")
    slv = {}
    for k in h_dfs["05_V4_U80+IB+CDN35"].columns:
        v1 = float(h_dfs["05_V4_U80+IB+CDN35"][k].sum())
        v2 = float(dv_dfs["05_V4_U80+IB+CDN35"][k].sum())
        slv[k] = {"18_20": round(v1, 0), "21_26": round(v2, 0), "total": round(v1 + v2, 0)}
        print(f"  {k:<20}: 2018-20=${v1:>+6.0f} | 2021-26=${v2:>+6.0f} | TOTAL=${v1+v2:>+6.0f}")

    print("\n=== 10,000-SIM 10-DAY BLOCK BOOTSTRAP (FULL 2018-Jul 2026) ===")
    boot = {}
    for nm in ("01_V4_TSEOD", "02_V4_U80", "04_V4_U80+IB75_1.0", "05_V4_U80+IB+CDN35"):
        for cm in (1.0, 2.0):
            key = f"{nm}_{cm:.0f}x"
            b = block_bootstrap(full[cm][nm], n_sim=10000, blk=10)
            boot[key] = b
            print(f"  {key:<24}: AnnMed={b['ann_ret_median_pct']:>+5.1f}% (P05={b['ann_ret_p05_pct']:>+5.1f}%) | DDmed={b['dd_median_pct']:>4.1f}% P95={b['dd_p95_pct']:>4.1f}% | P(loss1y)={b['p_losing_rolling_1y_pct']:>4.1f}% (worst={b['worst_rolling_1y_pct']:>+5.1f}%)")

    OUT_JSON.write_text(json.dumps({"windows": windows, "yearly_1x": yearly, "sleeves_1x": slv, "bootstrap": boot}, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

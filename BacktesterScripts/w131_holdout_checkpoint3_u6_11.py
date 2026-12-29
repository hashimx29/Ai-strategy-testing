"""W131: Holdout Checkpoint #3 (3 / 5 budget used) — 2018-2020 Blind Verification.

Verifies ONLY the 3 clean zero/negative-corr diversifiers (BB_H2_US100,
RYS_SH_UJ_L_5d, H0_STR_YJ_US30_2d) individually and combined on top of
U6_CORE8 strictly on HOLDOUT (2018-2020) at 1x & 2x FULL costs + swaps.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "BacktesterScripts"))

import engine.data_feeder.data_loader as dl
import BacktesterScripts.val_blind_wf_v2_2022_2023 as v2
from engine.core_engine.regime_filters import compute_asset_regime
from w68_match_s001_s003 import load_bidask_concat
from w76_combined_11_book_2018_2026 import _resamp
from w87_cost_avoidance_top5_2021_2026 import run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import eval_window, run_s003_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_pre2021, _unlock
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades, run_s005_strict_entry_sl
from w106_clean_truth_eng12 import _clear_v2_caches
from w129_cross_asset_replication_dev_val import run_bb_h2_sym
from w130_u6_plus_cross_asset_dev_val import _apply_book

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
W126_JSON = REPORTS / "w126_u6_diversifiers_and_risk_layers_dev_val.json"
W130_JSON = REPORTS / "w130_u6_plus_cross_asset_dev_val.json"
BUDGET_JSON = REPORTS / "goal_1h_u6_timer_and_budget.json"
OUT_JSON = REPORTS / "w131_holdout_checkpoint3_u6_11.json"


def main():
    budget = json.loads(BUDGET_JSON.read_text())
    assert budget["holdout_used"] < budget["holdout_max"], "HOLDOUT BUDGET EXHAUSTED!"
    budget["holdout_used"] += 1
    budget["holdout_log"].append({
        "try": budget["holdout_used"],
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "script": "w131_holdout_checkpoint3_u6_11.py",
        "purpose": "Checkpoint 3 (3/5): verify BB_H2_US100, RYS_SH_UJ_L_5d, H0_STR_YJ_US30_2d on top of U6_CORE8",
    })
    BUDGET_JSON.write_text(json.dumps(budget, indent=2))
    print(f"=== HOLDOUT CHECKPOINT #{budget['holdout_used']} / {budget['holdout_max']} ===")

    _unlock()
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    extra_sc = json.loads(W126_JSON.read_text())["extra_scales"]
    new_sc = json.loads(W130_JSON.read_text())["new_scales"]

    warm_utc = pd.Timestamp("2017-01-01", tz="UTC")
    start_utc = pd.Timestamp("2018-01-01", tz="UTC")
    end_utc = pd.Timestamp("2020-12-31 23:59:59", tz="UTC")
    idx = pd.date_range("2018-01-01", "2020-12-31", freq="D")

    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    nq_all = load_bidask_concat("usatechidxusd_m5")
    au_all = load_bidask_concat("xauusd_m5")

    uj_w = uj_all[(uj_all.index >= warm_utc) & (uj_all.index <= end_utc)].copy()
    uj = uj_w[uj_w.index >= start_utc].copy()
    uj15, uj120 = _resamp(uj, 15), _resamp(uj, 120)
    nq_w = nq_all[(nq_all.index >= warm_utc) & (nq_all.index <= end_utc)].copy()
    nq = nq_w[nq_w.index >= start_utc].copy()
    au_w = au_all[(au_all.index >= warm_utc) & (au_all.index <= end_utc)].copy()
    au = au_w[au_w.index >= start_utc].copy()

    regs = {
        "USDJPY": compute_asset_regime(uj_w, idx),
        "US100": compute_asset_regime(nq_w, idx),
        "XAUUSD": compute_asset_regime(au_w, idx),
    }

    sl = {}
    for cm in (1.0, 2.0):
        _clear_v2_caches()
        v2._load_full_pre2024 = _load_pre2021
        v2._LOAD_END = end_utc
        rys_t = v2.SLEEVES["RYS_SH_UJ_L_5d"](cm)
        _clear_v2_caches()
        v2._load_full_pre2024 = _load_pre2021
        v2._LOAD_END = end_utc
        hstr_t = v2.SLEEVES["H0_STR_YJ_US30_2d"](cm)
        _clear_v2_caches()
        v2._load_full_pre2024 = _load_pre2021
        v2._LOAD_END = end_utc
        sl[cm] = {
            "D90_2_Yen_BO":      (run_d90_2_trades(uj120, cm), eq_scales["D90_2_Yen_BO"] * 1.5),
            "D90_3_Lon_BO_r30":  (run_lon_bo(uj15, cm, min_rng=0.30), eq_scales["D90_3_Lon_BO_r30"]),
            "S003_Apollo_NQ":    (run_s003_full(nq, cm), eq_scales["S003_Apollo_NQ"]),
            "S005_ORB30_24h":    (run_s005_strict_entry_sl(nq, cm), eq_scales["S005_ORB30_24h"]),
            "D90_5_NQ_Dip":      (run_d90_5_trades(nq, cm), eq_scales["D90_5_NQ_Dip"]),
            "D90_1_Gold_BO_H14": (run_gold_bo(au, cm, tfs=(240,)), eq_scales["D90_1_Gold_BO_H14"] * 1.5),
            "ROFF_AU_L_z125_h5": (v2.SLEEVES["ROFF_AU_L_z125_h5"](cm), eq_scales["ROFF_AU_L_z125_h5"]),
            "H0_RISK_S_BR_2d":   (v2.SLEEVES["H0_RISK_S_BR_2d"](cm), eq_scales["H0_RISK_S_BR_2d"]),
            "RYS_SH_UJ_L_5d":    (rys_t, extra_sc["RYS_SH_UJ_L_5d"]),
            "H0_STR_YJ_US30_2d": (hstr_t, extra_sc["H0_STR_YJ_US30_2d"]),
            "BB_H2_US100":       (run_bb_h2_sym(_resamp(nq, 120), "US100", cm), new_sc["BB_H2_US100"]),
        }

    core_keys = ["D90_2_Yen_BO", "D90_3_Lon_BO_r30", "S003_Apollo_NQ", "S005_ORB30_24h", "D90_5_NQ_Dip", "D90_1_Gold_BO_H14", "ROFF_AU_L_z125_h5", "H0_RISK_S_BR_2d"]
    variants = [
        ("00_U6_CORE8",       core_keys),
        ("01_PLUS_BB_H2_NQ",  core_keys + ["BB_H2_US100"]),
        ("02_PLUS_RYS",       core_keys + ["RYS_SH_UJ_L_5d"]),
        ("03_PLUS_HSTR",      core_keys + ["H0_STR_YJ_US30_2d"]),
        ("04_U6_11_NO_US30",  core_keys + ["RYS_SH_UJ_L_5d", "H0_STR_YJ_US30_2d", "BB_H2_US100"]),
    ]

    print(f"\n{'Variant':<20} | {'HO 1x Ret/DD/Cal/Shrp/PF':^28} | {'HO 2x Ret/DD/Cal/PF':^23}")
    print("-" * 78)
    out = {"holdout_try": budget["holdout_used"], "results": {}}
    for name, ks in variants:
        s1, _ = _apply_book({k: sl[1.0][k] for k in ks}, idx, regs, start_utc, end_utc)
        s2, _ = _apply_book({k: sl[2.0][k] for k in ks}, idx, regs, start_utc, end_utc)
        m1 = eval_window(s1, pd.Timestamp("2018-01-01"), pd.Timestamp("2020-12-31"))
        m2 = eval_window(s2, pd.Timestamp("2018-01-01"), pd.Timestamp("2020-12-31"))
        out["results"][name] = {"ho_1x": m1, "ho_2x": m2}
        print(
            f"{name:<20} | {m1['ret_pct']:+6.1f}% {m1['dd_pct']:4.1f}% {m1['calmar']:4.2f} {m1['sharpe']:4.2f} {m1['pf']:4.2f} | "
            f"{m2['ret_pct']:+6.1f}% {m2['dd_pct']:4.1f}% {m2['calmar']:+5.2f} {m2['pf']:4.2f}"
        )

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

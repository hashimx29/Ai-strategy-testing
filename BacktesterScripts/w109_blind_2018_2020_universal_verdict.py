"""W109: Single-Shot Blind 2018-2020 Verdict for Universal Anti-Overfit Books (U4 / U1).

Zero numeric values printed or saved! Outputs ONLY qualitative verdicts:
  GOOD / DECENT / BAD / WORSE  (and relative to U0_REF_W83_ENG8).

Uses:
  - Frozen eq_scales from W108 JSON (zero 2018-2020 fitting!)
  - Strict ENTRY-DAY gating via RegimeRiskEngine.apply_trades()
  - Cleared WF_V2 caches (ROFF_AU_L & H0_RISK_BR guaranteed populated!)
  - Strict S005 entry-bar SL check
  - 1x FULL ExecutionEngine costs + overnight swaps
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

import BacktesterScripts.val_blind_wf_v2_2022_2023 as v2
from engine.core_engine.regime_filters import compute_asset_regime
from engine.core_engine.risk_engine import RegimeRiskEngine, UnifiedRegimeRiskConfig
from w68_match_s001_s003 import load_bidask_concat
from w72_other6_book_2018_2026 import BASE
from w76_combined_11_book_2018_2026 import _resamp
from w87_cost_avoidance_top5_2021_2026 import run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import run_s003_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import (
    _blind_rel,
    _blind_verdict,
    _load_pre2021,
    _to_daily_range,
)
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades, run_s005_strict_entry_sl
from w106_clean_truth_eng12 import _clear_v2_caches

H_WARM_UTC = pd.Timestamp("2017-01-01", tz="UTC")
H_START = pd.Timestamp("2018-01-01")
H_END = pd.Timestamp("2020-12-31")
H_START_UTC = pd.Timestamp("2018-01-01", tz="UTC")
H_END_UTC = pd.Timestamp("2020-12-31 23:59:59", tz="UTC")
REPORTS = REPO_ROOT / "reports"
W83_JSON = REPORTS / "w83_final_locked_book_2021_2026.json"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
OUT_JSON = REPORTS / "w109_blind_2018_2020_universal_verdict.json"


def main():
    _clear_v2_caches()
    v2._load_full_pre2024 = _load_pre2021
    v2._LOAD_END = H_END_UTC

    w83 = json.loads(W83_JSON.read_text())
    wts = w83["locked_spec"]["weights_invdd_11_dev"]
    w108 = json.loads(W108_JSON.read_text())
    eq_scales = w108["eq_scales_0.30pct"]
    w_c3 = 0.40

    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    uj_w = uj_all[(uj_all.index >= H_WARM_UTC) & (uj_all.index <= H_END_UTC)].copy()
    uj = uj_w[uj_w.index >= H_START_UTC].copy()
    uj15, uj60 = _resamp(uj, 15), _resamp(uj, 60)

    nq_all = load_bidask_concat("usatechidxusd_m5")
    nq_w = nq_all[(nq_all.index >= H_WARM_UTC) & (nq_all.index <= H_END_UTC)].copy()
    nq = nq_w[nq_w.index >= H_START_UTC].copy()

    au_all = load_bidask_concat("xauusd_m5")
    au_w = au_all[(au_all.index >= H_WARM_UTC) & (au_all.index <= H_END_UTC)].copy()
    au = au_w[au_w.index >= H_START_UTC].copy()

    idx = pd.date_range(H_START, H_END, freq="D")
    regs = {
        "USDJPY": compute_asset_regime(uj_w, idx),
        "US100": compute_asset_regime(nq_w, idx),
        "XAUUSD": compute_asset_regime(au_w, idx),
    }

    cm = 1.0
    _clear_v2_caches()
    t1 = {
        "D90_2_Yen_BO":      run_d90_2_trades(uj60, cm),
        "D90_3_Lon_BO_r30":  run_lon_bo(uj15, cm, min_rng=0.30),
        "S003_Apollo_NQ":    run_s003_full(nq, cm),
        "S005_ORB30_24h":    run_s005_strict_entry_sl(nq, cm),
        "D90_5_NQ_Dip":      run_d90_5_trades(nq, cm),
        "D90_1_Gold_BO_H14": run_gold_bo(au, cm, tfs=(60, 240)),
        "ROFF_AU_L_z125_h5": v2.SLEEVES["ROFF_AU_L_z125_h5"](cm),
        "H0_RISK_S_BR_2d":   v2.SLEEVES["H0_RISK_S_BR_2d"](cm),
    }
    assert sum(1 for t in t1["ROFF_AU_L_z125_h5"] if H_START_UTC <= pd.Timestamp(t.exit_time) <= H_END_UTC) > 0
    assert sum(1 for t in t1["H0_RISK_S_BR_2d"] if H_START_UTC <= pd.Timestamp(t.exit_time) <= H_END_UTC) > 0

    keys = list(t1.keys())
    w_ref = {
        "D90_2_Yen_BO": wts["D90_2_Yen_BO"],
        "D90_3_Lon_BO_r30": wts["D90_3_Lon_BO"],
        "S003_Apollo_NQ": wts["S003_Apollo_NQ"],
        "S005_ORB30_24h": wts["S005_ORB30_24h"],
        "D90_5_NQ_Dip": wts["D90_5_NQ_Dip"],
        "D90_1_Gold_BO_H14": wts["D90_1_Gold_BO"],
        "ROFF_AU_L_z125_h5": 100.0 * w_c3,
        "H0_RISK_S_BR_2d": 100.0 * w_c3,
    }

    eng_ref = RegimeRiskEngine(UnifiedRegimeRiskConfig())
    eng_s100_wd = RegimeRiskEngine(UnifiedRegimeRiskConfig(
        trend_ma_col="above_sma100", hostile_mult=0.0, neutral_mult=1.0, prime_mult=1.0,
        use_dd_throttle=True, dd_tiers=((4.0, 0.50), (8.0, 0.25)), dd_hysteresis_pct=0.75,
        use_corr_guard=False,
    ))
    eng_s200_wd = RegimeRiskEngine(UnifiedRegimeRiskConfig(
        trend_ma_col="above_sma200", hostile_mult=0.0, neutral_mult=1.0, prime_mult=1.0,
        use_dd_throttle=True, dd_tiers=((4.0, 0.50), (8.0, 0.25)), dd_hysteresis_pct=0.75,
        use_corr_guard=False,
    ))

    s_ref, _, _ = eng_ref.apply_trades({k: (t1[k], w_ref[k]) for k in keys}, idx, regs, H_START_UTC, H_END_UTC)
    s_raw_eq = sum(_to_daily_range(t1[k], idx, H_START_UTC, H_END_UTC, eq_scales[k]) for k in keys)
    s_u4_100, _, _ = eng_s100_wd.apply_trades({k: (t1[k], eq_scales[k]) for k in keys}, idx, regs, H_START_UTC, H_END_UTC)
    s_u4_200, _, _ = eng_s200_wd.apply_trades({k: (t1[k], eq_scales[k]) for k in keys}, idx, regs, H_START_UTC, H_END_UTC)

    out = {
        "period": "2018-2020_HOLDOUT_BLIND",
        "cost_model": "1x_FULL_ExecutionEngine_plus_swaps",
        "strict_entry_day_gating": True,
        "numeric_values_suppressed": True,
        "verdicts": {
            "U0_REF_W83_ENG8": _blind_verdict(s_ref, H_START, H_END),
            "U1_EQ_RISK_RAW8": _blind_verdict(s_raw_eq, H_START, H_END),
            "U4_EQ_SMA100_WIDEDD_8": _blind_verdict(s_u4_100, H_START, H_END),
            "U4_EQ_SMA200_WIDEDD_8": _blind_verdict(s_u4_200, H_START, H_END),
        },
        "vs_U0_REF_W83_ENG8": {
            "U1_EQ_RISK_RAW8": _blind_rel(s_raw_eq, s_ref, H_START, H_END),
            "U4_EQ_SMA100_WIDEDD_8": _blind_rel(s_u4_100, s_ref, H_START, H_END),
            "U4_EQ_SMA200_WIDEDD_8": _blind_rel(s_u4_200, s_ref, H_START, H_END),
        },
    }

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

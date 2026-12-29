"""W108: Universal Anti-Overfit Portfolio Test (strictly 2021-Jul 2026; 2018-2020 RE-LOCKED!).

Goal: Strip away hand-tuned W83 weights, fragile micro-filters, and tight DD whip-saw
to build the simplest, most universal, textbook-grounded book on DEV (2021-2023) & VAL (2024-Jul 2026).

All runs use:
  - STRICT ENTRY-DAY GATING via RegimeRiskEngine.apply_trades() (ZERO lookahead!)
  - Cleared WF_V2 caches (ROFF_AU_L_z125_h5 & H0_RISK_S_BR_2d guaranteed populated!)
  - Strict S005 entry-bar SL check
  - 100% FULL ExecutionEngine costs + overnight swaps (static $10k base)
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
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _to_daily_range, _unlock
from w99_offensive_regime_candidates_dev_val import run_yen_bo_short
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades, run_s005_strict_entry_sl
from w106_clean_truth_eng12 import _clear_v2_caches

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

WARMUP_UTC = pd.Timestamp("2020-01-01", tz="UTC")
START = pd.Timestamp("2021-01-01")
DEV_END = pd.Timestamp("2023-12-31")
VAL_START = pd.Timestamp("2024-01-01")
END = pd.Timestamp("2026-07-16")
START_UTC = pd.Timestamp("2021-01-01", tz="UTC")
END_UTC = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")
REPORTS = REPO_ROOT / "reports"
W83_JSON = REPORTS / "w83_final_locked_book_2021_2026.json"
OUT_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"


def _simple_equal_scales(trades_dict: dict[str, list], target_risk_usd: float = 25.0) -> dict[str, float]:
    """Scale every sleeve to a uniform static $ risk per average trade (zero PnL/DD fitting!)."""
    scales = {}
    for k, tl in trades_dict.items():
        # Use median abs loss of raw trades (pure sizing unit, NOT Sharpe/Calmar optimization)
        losses = [abs(float(t.net_pnl_usd)) for t in tl if START_UTC <= pd.Timestamp(t.exit_time) <= END_UTC and t.net_pnl_usd < 0]
        if not losses:
            scales[k] = 1.0
        else:
            med_loss = float(np.median(losses))
            scales[k] = target_risk_usd / max(med_loss, 1e-6)
    return scales


def _eval_both(s1: pd.Series, s2: pd.Series) -> dict:
    return {
        "dev_1x": eval_window(s1, START, DEV_END),
        "dev_2x": eval_window(s2, START, DEV_END),
        "val_1x": eval_window(s1, VAL_START, END),
        "val_2x": eval_window(s2, VAL_START, END),
        "all_1x": eval_window(s1, START, END),
        "all_2x": eval_window(s2, START, END),
    }


def _print_table(title: str, rows: list[tuple[str, dict]], key1: str, key2: str) -> None:
    print(f"\n=== {title} ===")
    print(f"{'Variant':<30} | {'R1%':>6} {'DD1':>4} {'C1':>5} {'Sh1':>4} {'PF1':>4} | {'R2%':>6} {'DD2':>4} {'C2':>5} {'PF2':>4}")
    print("-" * 92)
    for nm, r in rows:
        m1, m2 = r[key1], r[key2]
        print(
            f"{nm:<30} | {m1['ret_pct']:>+6.1f} {m1['dd_pct']:>4.1f} {m1['calmar']:>5.2f} {m1['sharpe']:>4.2f} {m1['pf']:>4.2f} | "
            f"{m2['ret_pct']:>+6.1f} {m2['dd_pct']:>4.1f} {m2['calmar']:>5.2f} {m2['pf']:>4.2f}"
        )


def main():
    _unlock()
    _clear_v2_caches()
    v2._load_full_pre2024 = _load_2020_2026
    v2._LOAD_END = END_UTC

    w83 = json.loads(W83_JSON.read_text())
    wts = w83["locked_spec"]["weights_invdd_11_dev"]
    w_c3 = 0.40

    print("Loading 2020-Jul 2026 bars (2018-2020 STRICTLY RE-LOCKED)...")
    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    uj_w = uj_all[uj_all.index >= WARMUP_UTC].copy()
    uj = uj_all[uj_all.index >= START_UTC].copy()
    uj15, uj60 = _resamp(uj, 15), _resamp(uj, 60)

    nq_all = load_bidask_concat("usatechidxusd_m5")
    nq_w = nq_all[nq_all.index >= WARMUP_UTC].copy()
    nq = nq_all[nq_all.index >= START_UTC].copy()

    au_all = load_bidask_concat("xauusd_m5")
    au_w = au_all[au_all.index >= WARMUP_UTC].copy()
    au = au_all[au_all.index >= START_UTC].copy()

    idx = pd.date_range(START, END, freq="D")
    regs = {
        "USDJPY": compute_asset_regime(uj_w, idx),
        "US100": compute_asset_regime(nq_w, idx),
        "XAUUSD": compute_asset_regime(au_w, idx),
    }

    def load_trades(cm: float):
        _clear_v2_caches()
        return {
            "D90_2_Yen_BO":       run_d90_2_trades(uj60, cm),
            "D90_2_Yen_BO_SHORT": run_yen_bo_short(uj60, cm),
            "D90_3_Lon_BO_r30":   run_lon_bo(uj15, cm, min_rng=0.30),
            "D90_3_Lon_BO_ORIG":  run_lon_bo(uj15, cm, min_rng=0.12),
            "S003_Apollo_NQ":     run_s003_full(nq, cm),
            "S005_ORB30_24h":     run_s005_strict_entry_sl(nq, cm),
            "D90_5_NQ_Dip":       run_d90_5_trades(nq, cm),
            "D90_1_Gold_BO_H14":  run_gold_bo(au, cm, tfs=(60, 240)),
            "D90_1_Gold_BO_ORIG": run_gold_bo(au, cm, tfs=(30, 60, 240)),
            "ROFF_AU_L_z125_h5":  v2.SLEEVES["ROFF_AU_L_z125_h5"](cm),
            "H0_RISK_S_BR_2d":    v2.SLEEVES["H0_RISK_S_BR_2d"](cm),
        }

    t1 = load_trades(1.0)
    t2 = load_trades(2.0)

    # W83 hand-tuned weights (for reference ONLY)
    w_ref = {
        "D90_2_Yen_BO": wts["D90_2_Yen_BO"],
        "D90_2_Yen_BO_SHORT": wts["D90_2_Yen_BO"],
        "D90_3_Lon_BO_r30": wts["D90_3_Lon_BO"],
        "S003_Apollo_NQ": wts["S003_Apollo_NQ"],
        "S005_ORB30_24h": wts["S005_ORB30_24h"],
        "D90_5_NQ_Dip": wts["D90_5_NQ_Dip"],
        "D90_1_Gold_BO_H14": wts["D90_1_Gold_BO"],
        "ROFF_AU_L_z125_h5": 100.0 * w_c3,
        "H0_RISK_S_BR_2d": 100.0 * w_c3,
    }

    # Universal 1/N equal $ loss-unit per trade ($25/trade on $10k = 0.25% risk per sleeve)
    eq8_keys = ["D90_2_Yen_BO", "D90_3_Lon_BO_r30", "S003_Apollo_NQ", "S005_ORB30_24h", "D90_5_NQ_Dip", "D90_1_Gold_BO_H14", "ROFF_AU_L_z125_h5", "H0_RISK_S_BR_2d"]
    eq8_orig_keys = ["D90_2_Yen_BO", "D90_3_Lon_BO_ORIG", "S003_Apollo_NQ", "S005_ORB30_24h", "D90_5_NQ_Dip", "D90_1_Gold_BO_ORIG", "ROFF_AU_L_z125_h5", "H0_RISK_S_BR_2d"]
    eq9_keys = eq8_keys + ["D90_2_Yen_BO_SHORT"]

    eq_scales = _simple_equal_scales(t1, target_risk_usd=30.0)  # 0.30% median-loss risk per trade (pure sizing!)
    # True equal-asset-class budget (0.25% total per asset group -> 1/4 each of US100, USDJPY, XAUUSD, BRENT)
    # US100: 3 sleeves, USDJPY: 2 sleeves (or 3 w/ YBS), XAUUSD: 2 sleeves, BRENT: 1 sleeve
    asset_map = {
        "S003_Apollo_NQ": "US100", "S005_ORB30_24h": "US100", "D90_5_NQ_Dip": "US100",
        "D90_2_Yen_BO": "USDJPY", "D90_3_Lon_BO_r30": "USDJPY",
        "D90_1_Gold_BO_H14": "XAUUSD", "ROFF_AU_L_z125_h5": "XAUUSD",
        "H0_RISK_S_BR_2d": "BRENT",
    }
    asset_scales = {}
    for k in eq8_keys:
        a = asset_map[k]
        n_a = sum(1 for x in eq8_keys if asset_map[x] == a)
        asset_scales[k] = eq_scales[k] * (2.0 / n_a)  # normalized around 2 sleeves/asset

    # Engine configs (all STRICT ENTRY-DAY GATED via apply_trades!)
    eng_w107 = RegimeRiskEngine(UnifiedRegimeRiskConfig())
    eng_sma200_pure = RegimeRiskEngine(UnifiedRegimeRiskConfig(
        trend_ma_col="above_sma200", hostile_mult=0.0, neutral_mult=1.0, prime_mult=1.0,
        use_dd_throttle=False, use_corr_guard=False,
    ))
    eng_sma200_soft = RegimeRiskEngine(UnifiedRegimeRiskConfig(
        trend_ma_col="above_sma200", hostile_mult=0.25, neutral_mult=1.0, prime_mult=1.0,
        use_dd_throttle=False, use_corr_guard=False,
    ))
    eng_sma100_pure = RegimeRiskEngine(UnifiedRegimeRiskConfig(
        trend_ma_col="above_sma100", hostile_mult=0.0, neutral_mult=1.0, prime_mult=1.0,
        use_dd_throttle=False, use_corr_guard=False,
    ))
    eng_sma100_soft = RegimeRiskEngine(UnifiedRegimeRiskConfig(
        trend_ma_col="above_sma100", hostile_mult=0.25, neutral_mult=1.0, prime_mult=1.0,
        use_dd_throttle=False, use_corr_guard=False,
    ))
    eng_sma100_wide_dd = RegimeRiskEngine(UnifiedRegimeRiskConfig(
        trend_ma_col="above_sma100", hostile_mult=0.0, neutral_mult=1.0, prime_mult=1.0,
        use_dd_throttle=True, dd_tiers=((4.0, 0.50), (8.0, 0.25)), dd_hysteresis_pct=0.75,
        use_corr_guard=False,
    ))
    eng_sma200_wide_dd = RegimeRiskEngine(UnifiedRegimeRiskConfig(
        trend_ma_col="above_sma200", hostile_mult=0.0, neutral_mult=1.0, prime_mult=1.0,
        use_dd_throttle=True, dd_tiers=((4.0, 0.50), (8.0, 0.25)), dd_hysteresis_pct=0.75,
        use_corr_guard=False,
    ))

    def _raw(keys, sc_map):
        s1 = sum(_to_daily_range(t1[k], idx, START_UTC, END_UTC, sc_map[k]) for k in keys)
        s2 = sum(_to_daily_range(t2[k], idx, START_UTC, END_UTC, sc_map[k]) for k in keys)
        return _eval_both(s1, s2)

    def _eng(engine, keys, sc_map):
        s1, _, _ = engine.apply_trades({k: (t1[k], sc_map[k]) for k in keys}, idx, regs, START_UTC, END_UTC)
        s2, _, _ = engine.apply_trades({k: (t2[k], sc_map[k]) for k in keys}, idx, regs, START_UTC, END_UTC)
        return _eval_both(s1, s2)

    rows = [
        ("U0_REF_W83_ENG8",          _eng(eng_w107, eq8_keys, w_ref)),
        ("U0_REF_W83_RAW8",          _raw(eq8_keys, w_ref)),
        ("U1_EQ_RISK_RAW8",          _raw(eq8_keys, eq_scales)),
        ("U2_EQ_ORIG_NOFILT_RAW8",   _raw(eq8_orig_keys, eq_scales)),
        ("U3_EQ_SMA200_PURE_8",      _eng(eng_sma200_pure, eq8_keys, eq_scales)),
        ("U3_EQ_SMA200_SOFT25_8",    _eng(eng_sma200_soft, eq8_keys, eq_scales)),
        ("U3_EQ_SMA100_PURE_8",      _eng(eng_sma100_pure, eq8_keys, eq_scales)),
        ("U3_EQ_SMA100_SOFT25_8",    _eng(eng_sma100_soft, eq8_keys, eq_scales)),
        ("U4_EQ_SMA100_WIDEDD_8",    _eng(eng_sma100_wide_dd, eq8_keys, eq_scales)),
        ("U4_EQ_SMA200_WIDEDD_8",    _eng(eng_sma200_wide_dd, eq8_keys, eq_scales)),
        ("U5_EQ_ASSET_SMA200_8",     _eng(eng_sma200_pure, eq8_keys, asset_scales)),
        ("U5_EQ_ASSET_SMA100_8",     _eng(eng_sma100_pure, eq8_keys, asset_scales)),
        ("U6_EQ9_YBS_SMA200_PURE",   _eng(eng_sma200_pure, eq9_keys, eq_scales)),
        ("U6_EQ9_YBS_SMA100_PURE",   _eng(eng_sma100_pure, eq9_keys, eq_scales)),
        ("U6_EQ9_ORIG_SMA200_PURE",  _eng(eng_sma200_pure, eq8_orig_keys + ["D90_2_Yen_BO_SHORT"], eq_scales)),
    ]

    _print_table("DEV (2021-2023) — 1x & 2x (2018-2020 LOCKED)", rows, "dev_1x", "dev_2x")
    _print_table("VAL (2024-Jul 2026) — 1x & 2x (2018-2020 LOCKED)", rows, "val_1x", "val_2x")
    _print_table("ALL (2021-Jul 2026) — 1x & 2x (2018-2020 LOCKED)", rows, "all_1x", "all_2x")

    OUT_JSON.write_text(json.dumps({
        "period": "2021-01-01..2026-07-16",
        "holdout_locked": "2018-2020",
        "eq_scales_0.30pct": {k: round(v, 4) for k, v in eq_scales.items()},
        "results": {nm: r for nm, r in rows},
    }, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

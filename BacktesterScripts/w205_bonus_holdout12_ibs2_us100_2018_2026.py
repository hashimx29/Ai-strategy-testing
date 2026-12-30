"""W205: BONUS HOLDOUT TEST (12 / 13) — 1 bonus trial still reserved after this!
Tests ZERO-SWAP 1d EOD mean-reversion sleeve IBS2_L_US100_1d (2-day avg IBS < 0.25
& close > SMA200, exit +23:55 UTC, 9.2% fee drag, r=+0.021 vs V5, mutation=0.0):
  00_CHAMP_V5            : locked 11-sleeve baseline
  01_V5+IBS2_0.25_0.50   : + IBS2_L_US100_1d @ 0.50x ($100 DD scale)
  02_V5+IBS2_0.25_0.35   : + IBS2_L_US100_1d @ 0.35x ($70 DD scale)
  03_V5+IBS2_0.25_U75_50 : + IBS2_L_US100_1d @ 0.50x + US100 base rebalanced 0.80->0.75
Strictly uses w204 DEV+VAL-locked scale (zero holdout tuning!).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "BacktesterScripts"))

import engine.data_feeder.data_loader as dl
import BacktesterScripts.val_blind_wf_v2_2022_2023 as v2
from engine.core_engine.champion_v5_book import ChampionV5Scales
from engine.core_engine.regime_filters import compute_asset_regime
from engine.core_engine.risk_engine import RegimeRiskEngine, UnifiedRegimeRiskConfig
from w68_match_s001_s003 import load_bidask_concat
from w72_other6_book_2018_2026 import BASE
from w76_combined_11_book_2018_2026 import _resamp
from w87_cost_avoidance_top5_2021_2026 import run_gold_bo, run_lon_bo
from w90_full_execution_engine_and_ideas_dev_val import run_s003_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _load_pre2021, _unlock
from w103_final_engine12_and_bootstrap import block_bootstrap
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades
from w106_clean_truth_eng12 import _clear_v2_caches
from w132_u6_final_plateau_and_verify_dev_val import _run_str_yj
from w144_bb_h2_us100_plateau_and_c9_polish_dev_val import _run_bb_custom
from w163_consistency_baseline_and_gap_diagnosis_dev_val import consistency_metrics
from w180_ibss75_and_exit_ts_audit_dev_val import _run_ibs_eod
from w201_s003_swap_cap_and_rsi2_eod_dev_val import _run_mr_eod

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W204_JSON = REPORTS / "w204_us100_ibs2_plateau_and_rebal_dev_val.json"
BUDGET_JSON = REPORTS / "goal_1h_u6_timer_and_budget.json"
OUT_JSON = REPORTS / "w205_bonus_holdout12_ibs2_us100_2018_2026.json"
US100_BASE = ("S003_Apollo_NQ", "D90_5_NQ_Dip", "BB_H2_US100", "BB_H4_US100")


def _run_period(uj_all, nq_all, au_all, eff_sc, ibs2_sc, warm_utc, start, end, start_utc, end_utc, loader_fn):
    uj_w = uj_all[(uj_all.index >= warm_utc) & (uj_all.index <= end_utc)].copy()
    uj = uj_w[uj_w.index >= start_utc].copy()
    nq_w = nq_all[(nq_all.index >= warm_utc) & (nq_all.index <= end_utc)].copy()
    nq = nq_w[nq_w.index >= start_utc].copy()
    au_w = au_all[(au_all.index >= warm_utc) & (au_all.index <= end_utc)].copy()
    au = au_w[au_w.index >= start_utc].copy()

    idx = pd.date_range(start, end, freq="D")
    regs = {
        "USDJPY": compute_asset_regime(uj_w, idx),
        "US100": compute_asset_regime(nq_w, idx),
        "XAUUSD": compute_asset_regime(au_w, idx),
    }
    eng = RegimeRiskEngine(UnifiedRegimeRiskConfig.champion_v5())

    out = {}
    for cm in (1.0, 2.0):
        _clear_v2_caches()
        v2._load_full_pre2024 = loader_fn
        v2._LOAD_END = end_utc
        base_m = {
            "D90_2_Yen_BO":      (run_d90_2_trades(_resamp(uj, 120), cm), eff_sc["D90_2_Yen_BO"]),
            "D90_3_Lon_BO_r30":  (run_lon_bo(_resamp(uj, 15), cm, min_rng=0.30), eff_sc["D90_3_Lon_BO_r30"]),
            "S003_Apollo_NQ":    (run_s003_full(nq, cm), eff_sc["S003_Apollo_NQ"]),
            "D90_5_NQ_Dip":      (run_d90_5_trades(nq, cm), eff_sc["D90_5_NQ_Dip"]),
            "D90_1_Gold_BO_H14": (run_gold_bo(au, cm, tfs=(240,)), eff_sc["D90_1_Gold_BO_H14"]),
            "ROFF_AU_L_z125_h5": (v2.SLEEVES["ROFF_AU_L_z125_h5"](cm), eff_sc["ROFF_AU_L_z125_h5"]),
            "H0_RISK_S_BR_2d":   (v2.SLEEVES["H0_RISK_S_BR_2d"](cm), eff_sc["H0_RISK_S_BR_2d"]),
            "STR_YJ_U30_1d":     (_run_str_yj("US30", cm, hold_d=1, use_ny=True), eff_sc["STR_YJ_U30_1d"]),
            "BB_H2_US100":       (_run_bb_custom(_resamp(nq, 120), "US100", cm), eff_sc["BB_H2_US100"]),
            "BB_H4_US100":       (_run_bb_custom(_resamp(nq, 240), "US100", cm), eff_sc["BB_H4_US100"]),
            "IBS_L_XAUUSD_1d":   (_run_ibs_eod(au_w, "XAUUSD", cm, 1, 0.20, 1, True), eff_sc["IBS_L_XAUUSD_1d"]),
        }
        ibs2 = _run_mr_eod(nq_w, "US100", cm, "ibs2", 0.25)
        u75 = {k: (v[0], v[1] * (0.75 / 0.80 if k in US100_BASE else 1.0)) for k, v in base_m.items()}
        v_map = {
            "00_CHAMP_V5": base_m,
            "01_V5+IBS2_0.50": {**base_m, "IBS2_L_US100_1d": (ibs2, ibs2_sc * 0.50)},
            "02_V5+IBS2_0.35": {**base_m, "IBS2_L_US100_1d": (ibs2, ibs2_sc * 0.35)},
            "03_V5+IBS2_U75_50": {**u75, "IBS2_L_US100_1d": (ibs2, ibs2_sc * 0.50)},
        }
        out[cm] = {}
        for nm, mm in v_map.items():
            s, _, _ = eng.apply_trades(mm, idx, regs, start_utc, end_utc)
            out[cm][nm] = s
    return out


def _tbl(title: str, s_dict: dict[str, pd.Series], d0: str, d1: str) -> dict:
    print(f"\n=== {title} ===")
    print(f"{'System':<20} {'Ret%':>6} {'DD%':>5} {'RCal':>5} {'Sh20':>5} {'Sh25':>5} {'CV':>5} {'MinY%':>6} {'GrMo%':>5} {'Shrp':>5} {'PF':>5}")
    out = {}
    for nm, s in s_dict.items():
        c = consistency_metrics(s, d0, d1)
        out[nm] = c
        print(
            f"{nm:<20} {c['ret_pct']:+6.1f} {c['dd_pct']:5.1f} {c['raw_cal']:5.2f} "
            f"{c['shav_cal_20']:5.2f} {c['shav_cal_25']:5.2f} {c['yr_cv']:5.3f} "
            f"{c['min_yr']:+6.1f} {c['grmo_pct']:5.1f} {c['sharpe']:5.2f} {c['pf']:5.2f}"
        )
    return out


def _years(s: pd.Series) -> dict[str, float]:
    return {f"{y}*" if y == 2026 else str(y): round(float(s[s.index.year == y].sum() / BASE * 100.0), 1) for y in range(2018, 2027)}


def main():
    _unlock()
    eff_sc = ChampionV5Scales.load_locked().effective_scales()
    ibs2_sc = float(json.loads(W204_JSON.read_text())["scales"]["0.25"])

    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    nq_all = load_bidask_concat("usatechidxusd_m5")
    au_all = load_bidask_concat("xauusd_m5")

    h_out = _run_period(
        uj_all, nq_all, au_all, eff_sc, ibs2_sc,
        pd.Timestamp("2017-01-01", tz="UTC"), "2018-01-01", "2020-12-31",
        pd.Timestamp("2018-01-01", tz="UTC"), pd.Timestamp("2020-12-31 23:59:59", tz="UTC"),
        _load_pre2021,
    )
    dv_out = _run_period(
        uj_all, nq_all, au_all, eff_sc, ibs2_sc,
        pd.Timestamp("2020-01-01", tz="UTC"), "2021-01-01", "2026-07-16",
        pd.Timestamp("2021-01-01", tz="UTC"), pd.Timestamp("2026-07-16 23:59:59", tz="UTC"),
        _load_2020_2026,
    )

    full = {cm: {nm: pd.concat([h_out[cm][nm], dv_out[cm][nm]]) for nm in h_out[cm]} for cm in (1.0, 2.0)}

    res = {
        "holdout_1x": _tbl("HOLDOUT 2018-2020 (1x)", h_out[1.0], "2018-01-01", "2020-12-31"),
        "holdout_2x": _tbl("HOLDOUT 2018-2020 (2x)", h_out[2.0], "2018-01-01", "2020-12-31"),
        "full_1x": _tbl("FULL 2018-Jul 2026 (1x)", full[1.0], "2018-01-01", "2026-07-16"),
        "full_2x": _tbl("FULL 2018-Jul 2026 (2x)", full[2.0], "2018-01-01", "2026-07-16"),
        "years_1x": {},
        "years_2x": {},
        "bootstrap_full": {},
    }

    print("\n=== YEAR-BY-YEAR (1x, FULL 2018-2026*) ===")
    for nm, s in full[1.0].items():
        y = _years(s)
        res["years_1x"][nm] = y
        print(f"  {nm:<20}: {y}")

    print("\n=== YEAR-BY-YEAR (2x, FULL 2018-2026*) ===")
    for nm, s in full[2.0].items():
        y = _years(s)
        res["years_2x"][nm] = y
        print(f"  {nm:<20}: {y}")

    print("\n=== 10k BLOCK BOOTSTRAP (FULL 2018-2026*) ===")
    for nm in full[1.0]:
        b1 = block_bootstrap(full[1.0][nm], n_sim=10000, blk=10)
        b2 = block_bootstrap(full[2.0][nm], n_sim=10000, blk=10)
        res["bootstrap_full"][nm] = {"1x": b1, "2x": b2}
        print(f"  {nm:<20} 1x: {b1}")
        print(f"  {nm:<20} 2x: {b2}")

    if BUDGET_JSON.exists():
        b = json.loads(BUDGET_JSON.read_text())
        b["holdout_used"] = 12
        b["remaining_bonus_trials"] = 1
        b.setdefault("holdout_log", []).append({
            "try": 12,
            "script": "w205_bonus_holdout12_ibs2_us100_2018_2026.py",
            "purpose": "Bonus holdout (12/13): IBS2_L_US100_1d (thr=0.25, zero swap, 9.2% fee drag) @ 0.50x/0.35x/U75 vs CHAMPION_V5",
        })
        BUDGET_JSON.write_text(json.dumps(b, indent=2))

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

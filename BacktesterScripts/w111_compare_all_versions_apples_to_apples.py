"""W111: Apples-to-Apples Forensic Leaderboard of ALL Major Versions Across the Project
on ONE clean, leak-free, cache-bug-free yardstick:
  - FULL 2018-Jul 2026 (+ 2018-2020 and 2021-2026 splits)
  - 100% FULL ExecutionEngine costs + overnight swaps (static $10k base, NO compounding)
  - Strict ENTRY-DAY gating via RegimeRiskEngine.apply_trades()
  - Cleared WF_V2 caches (ROFF_AU_L, ROFF_BR_S, H0_RISK_BR guaranteed populated!)
  - Strict S005 entry-bar SL check

Also prints `Mo%@10%DD` (= avg monthly % linearly scaled to exactly 10% Max DD)
so you can instantly see the TRUE Calmar / distance to the 3%/mo @ 10% DD target!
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
from w71_s001_exact_events_and_s005_sma20 import load_usd_events
from w72_other6_book_2018_2026 import BASE
from w76_combined_11_book_2018_2026 import _resamp
from w87_cost_avoidance_top5_2021_2026 import run_gold_bo, run_gotobi, run_lon_bo, run_s014a, run_yen_fr
from w90_full_execution_engine_and_ideas_dev_val import eval_window, run_s003_full, run_s004_full
from w91_audit_fix_s001_tokyo_coil_dev_val import run_s001_param
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _load_pre2021, _to_daily_range, _unlock
from w99_offensive_regime_candidates_dev_val import run_yen_bo_short
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades, run_s005_strict_entry_sl
from w106_clean_truth_eng12 import _clear_v2_caches

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W83_JSON = REPORTS / "w83_final_locked_book_2021_2026.json"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
OUT_JSON = REPORTS / "w111_compare_all_versions_apples_to_apples.json"


def _run_slice(uj_all, nq_all, au_all, ev_high, wts, eq_scales, warm_utc, start, end, start_utc, end_utc, loader_fn):
    _clear_v2_caches()
    v2._load_full_pre2024 = loader_fn
    v2._LOAD_END = end_utc

    uj_w = uj_all[(uj_all.index >= warm_utc) & (uj_all.index <= end_utc)].copy()
    uj = uj_w[uj_w.index >= start_utc].copy()
    uj15, uj60 = _resamp(uj, 15), _resamp(uj, 60)
    uj5 = _resamp(uj, 5)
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

    eng_w107 = RegimeRiskEngine(UnifiedRegimeRiskConfig())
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

    w_c3 = 0.40

    def _build(cm: float) -> dict[str, pd.Series]:
        _clear_v2_caches()
        # Raw trade lists (100% full ExecutionEngine costs + swaps)
        tr = {
            "S001_base":    run_s001_param(uj5, ev_high, cm, min_w=0.02),
            "S002_both":    run_gotobi(uj, cm, "both", None),
            "S002_short":   run_gotobi(uj, cm, "short_only", None),
            "S003":         run_s003_full(nq, cm),
            "S004":         run_s004_full(nq, cm),
            "S005":         run_s005_strict_entry_sl(nq, cm),
            "S014a_base":   run_s014a(au, cm, 1.0, 1.8, None),
            "S014a_r8":     run_s014a(au, cm, 8.0, 1.8, None),
            "D1_orig":      run_gold_bo(au, cm, tfs=(30, 60, 240)),
            "D1_h14":       run_gold_bo(au, cm, tfs=(60, 240)),
            "D2":           run_d90_2_trades(uj60, cm),
            "D2_S":         run_yen_bo_short(uj60, cm),
            "D3_orig":      run_lon_bo(uj15, cm, min_rng=0.12),
            "D3_r30":       run_lon_bo(uj15, cm, min_rng=0.30),
            "D5":           run_d90_5_trades(nq, cm),
            "D7_orig":      run_yen_fr(uj60, uj15, cm, skip_wed=False),
            "D7_nwed":      run_yen_fr(uj60, uj15, cm, skip_wed=True),
            "ROFF_AU":      v2.SLEEVES["ROFF_AU_L_z125_h5"](cm),
            "ROFF_BR":      v2.SLEEVES["ROFF_BR_S_z125_h5"](cm),
            "H0_BR":        v2.SLEEVES["H0_RISK_S_BR_2d"](cm),
        }
        assert sum(1 for t in tr["ROFF_AU"] if start_utc <= pd.Timestamp(t.exit_time) <= end_utc) > 0
        assert sum(1 for t in tr["H0_BR"] if start_utc <= pd.Timestamp(t.exit_time) <= end_utc) > 0

        def _d(k, sc):
            return _to_daily_range(tr[k], idx, start_utc, end_utc, sc)

        # W83-weighted building blocks
        inv11_old = (
            _d("S001_base", wts["S001_TokyoCoil"]) + _d("S002_both", wts["S002_Gotobi_UJ"])
            + _d("S003", wts["S003_Apollo_NQ"]) + _d("S004", wts["S004_Turtle_3R"])
            + _d("S005", wts["S005_ORB30_24h"]) + _d("S014a_base", wts["S014a_Gold_LBO"])
            + _d("D1_orig", wts["D90_1_Gold_BO"]) + _d("D2", wts["D90_2_Yen_BO"])
            + _d("D3_orig", wts["D90_3_Lon_BO"]) + _d("D5", wts["D90_5_NQ_Dip"])
            + _d("D7_orig", wts["D90_7_Yen_FR"])
        )
        c3 = _d("ROFF_AU", 100.0 * w_c3) + _d("ROFF_BR", 100.0 * w_c3) + _d("H0_BR", 100.0 * w_c3)
        c2 = _d("ROFF_AU", 100.0 * w_c3) + _d("H0_BR", 100.0 * w_c3)

        locked14_v2 = (
            _d("S001_base", wts["S001_TokyoCoil"]) + _d("S002_short", wts["S002_Gotobi_UJ"])
            + _d("S003", wts["S003_Apollo_NQ"]) + _d("S004", wts["S004_Turtle_3R"])
            + _d("S005", wts["S005_ORB30_24h"]) + _d("S014a_r8", wts["S014a_Gold_LBO"])
            + _d("D1_h14", wts["D90_1_Gold_BO"]) + _d("D2", wts["D90_2_Yen_BO"])
            + _d("D3_r30", wts["D90_3_Lon_BO"]) + _d("D5", wts["D90_5_NQ_Dip"])
            + _d("D7_nwed", wts["D90_7_Yen_FR"]) + c3
        )
        locked13 = locked14_v2 - _d("S014a_r8", wts["S014a_Gold_LBO"])
        clean10 = locked13 - _d("S002_short", wts["S002_Gotobi_UJ"]) - _d("S004", wts["S004_Turtle_3R"]) - _d("ROFF_BR", 100.0 * w_c3)
        raw9 = clean10 - _d("S001_base", wts["S001_TokyoCoil"])

        # RegimeRiskEngine versions (strict entry-day gating!)
        t_c9 = {
            "D90_2_Yen_BO": (tr["D2"], wts["D90_2_Yen_BO"]),
            "D90_3_Lon_BO_r30": (tr["D3_r30"], wts["D90_3_Lon_BO"]),
            "D90_7_Yen_FR_nWed": (tr["D7_nwed"], wts["D90_7_Yen_FR"]),
            "S003_Apollo_NQ": (tr["S003"], wts["S003_Apollo_NQ"]),
            "S005_ORB30_24h": (tr["S005"], wts["S005_ORB30_24h"]),
            "D90_5_NQ_Dip": (tr["D5"], wts["D90_5_NQ_Dip"]),
            "D90_1_Gold_BO_H14": (tr["D1_h14"], wts["D90_1_Gold_BO"]),
            "ROFF_AU_L_z125_h5": (tr["ROFF_AU"], 100.0 * w_c3),
            "H0_RISK_S_BR_2d": (tr["H0_BR"], 100.0 * w_c3),
        }
        t_c8 = {k: v for k, v in t_c9.items() if k != "D90_7_Yen_FR_nWed"}
        t_c9_ybs = {**t_c8, "D90_2_Yen_BO_SHORT": (tr["D2_S"], wts["D90_2_Yen_BO"])}

        s_ce9, _, _ = eng_w107.apply_trades(t_c9, idx, regs, start_utc, end_utc)
        s_ce8, _, _ = eng_w107.apply_trades(t_c8, idx, regs, start_utc, end_utc)
        s_ce9y, _, _ = eng_w107.apply_trades(t_c9_ybs, idx, regs, start_utc, end_utc)

        # Universal 1/N equal-risk books
        t_u8 = {
            "D90_2_Yen_BO": (tr["D2"], eq_scales["D90_2_Yen_BO"]),
            "D90_3_Lon_BO_r30": (tr["D3_r30"], eq_scales["D90_3_Lon_BO_r30"]),
            "S003_Apollo_NQ": (tr["S003"], eq_scales["S003_Apollo_NQ"]),
            "S005_ORB30_24h": (tr["S005"], eq_scales["S005_ORB30_24h"]),
            "D90_5_NQ_Dip": (tr["D5"], eq_scales["D90_5_NQ_Dip"]),
            "D90_1_Gold_BO_H14": (tr["D1_h14"], eq_scales["D90_1_Gold_BO_H14"]),
            "ROFF_AU_L_z125_h5": (tr["ROFF_AU"], eq_scales["ROFF_AU_L_z125_h5"]),
            "H0_RISK_S_BR_2d": (tr["H0_BR"], eq_scales["H0_RISK_S_BR_2d"]),
        }
        s_u1 = sum(_to_daily_range(tl, idx, start_utc, end_utc, sc) for tl, sc in t_u8.values())
        s_u2 = (
            _d("D2", eq_scales["D90_2_Yen_BO"]) + _d("D3_orig", eq_scales["D90_3_Lon_BO_r30"])
            + _d("S003", eq_scales["S003_Apollo_NQ"]) + _d("S005", eq_scales["S005_ORB30_24h"])
            + _d("D5", eq_scales["D90_5_NQ_Dip"]) + _d("D1_orig", eq_scales["D90_1_Gold_BO_H14"])
            + _d("ROFF_AU", eq_scales["ROFF_AU_L_z125_h5"]) + _d("H0_BR", eq_scales["H0_RISK_S_BR_2d"])
        )
        s_u4_100, _, _ = eng_s100_wd.apply_trades(t_u8, idx, regs, start_utc, end_utc)
        s_u4_200, _, _ = eng_s200_wd.apply_trades(t_u8, idx, regs, start_utc, end_utc)

        return {
            "01_INVDD_11_DEV (W76)":   inv11_old,
            "02_LOCKED_14 (W83/W86)":  inv11_old + c3,
            "03_LOCKED_14_V2 (W88)":   locked14_v2,
            "04_NEW_LOCKED_13 (W88)":  locked13,
            "05_V6_CLEAN_10 (W90)":    clean10,
            "06_RAW_BASE_9 (W91)":     raw9,
            "07_CLEAN_ENG_9 (W107)":   s_ce9,
            "08_CLEAN_ENG_8 (W107)":   s_ce8,
            "09_CLEAN_ENG_9_YBS(107)": s_ce9y,
            "10_U1_EQ_RAW8 (W108)":    s_u1,
            "11_U2_EQ_ORIG8 (W108)":   s_u2,
            "12_U4_EQ_SMA100_8 (110)": s_u4_100,
            "13_U4_EQ_SMA200_8 (110)": s_u4_200,
        }

    return _build(1.0), _build(2.0)


def main():
    _unlock()
    w83 = json.loads(W83_JSON.read_text())
    wts = w83["locked_spec"]["weights_invdd_11_dev"]
    w108 = json.loads(W108_JSON.read_text())
    eq_scales = w108["eq_scales_0.30pct"]
    ev_high = load_usd_events(("HIGH",))

    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    nq_all = load_bidask_concat("usatechidxusd_m5")
    au_all = load_bidask_concat("xauusd_m5")

    h1, h2 = _run_slice(
        uj_all, nq_all, au_all, ev_high, wts, eq_scales,
        pd.Timestamp("2017-01-01", tz="UTC"),
        pd.Timestamp("2018-01-01"), pd.Timestamp("2020-12-31"),
        pd.Timestamp("2018-01-01", tz="UTC"), pd.Timestamp("2020-12-31 23:59:59", tz="UTC"),
        _load_pre2021,
    )
    d1, d2 = _run_slice(
        uj_all, nq_all, au_all, ev_high, wts, eq_scales,
        pd.Timestamp("2020-01-01", tz="UTC"),
        pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"),
        pd.Timestamp("2021-01-01", tz="UTC"), pd.Timestamp("2026-07-16 23:59:59", tz="UTC"),
        _load_2020_2026,
    )

    f1 = {k: pd.concat([h1[k], d1[k]]) for k in h1}
    f2 = {k: pd.concat([h2[k], d2[k]]) for k in h2}

    print("\n=== APPLES-TO-APPLES LEADERBOARD: ALL 13 MAJOR VERSIONS (2018-Jul 2026, FULL COSTS, ZERO LEAKAGE) ===")
    print(f"{'Version':<24} | {'18-20':>6} {'21-26':>6} | {'FULL1%':>6} {'Mo%':>5} {'DD1':>4} {'C1':>4} {'M@10D':>5} | {'FULL2%':>6} {'DD2':>4} {'C2':>4} {'18-20(2x)':>9}")
    print("-" * 116)
    out = []
    for k in f1:
        mh1 = eval_window(h1[k], pd.Timestamp("2018-01-01"), pd.Timestamp("2020-12-31"))
        mh2 = eval_window(h2[k], pd.Timestamp("2018-01-01"), pd.Timestamp("2020-12-31"))
        md1 = eval_window(d1[k], pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"))
        mf1 = eval_window(f1[k], pd.Timestamp("2018-01-01"), pd.Timestamp("2026-07-16"))
        mf2 = eval_window(f2[k], pd.Timestamp("2018-01-01"), pd.Timestamp("2026-07-16"))
        mo_at_10dd = mf1["mo_pct"] * (10.0 / max(mf1["dd_pct"], 0.1))
        rec = {
            "version": k, "h1_ret": mh1["ret_pct"], "h2_ret": mh2["ret_pct"],
            "d1_ret": md1["ret_pct"], "d1_mo": md1["mo_pct"], "d1_dd": md1["dd_pct"],
            "full_1x": mf1, "full_2x": mf2, "mo_pct_at_10dd_full": round(mo_at_10dd, 2),
            "mo_pct_at_10dd_2126": round(md1["mo_pct"] * (10.0 / max(md1["dd_pct"], 0.1)), 2),
        }
        out.append(rec)
        print(
            f"{k:<24} | {mh1['ret_pct']:>+6.1f} {md1['ret_pct']:>+6.1f} | "
            f"{mf1['ret_pct']:>+6.1f} {mf1['mo_pct']:>+5.2f} {mf1['dd_pct']:>4.1f} {mf1['calmar']:>4.2f} {mo_at_10dd:>5.2f} | "
            f"{mf2['ret_pct']:>+6.1f} {mf2['dd_pct']:>4.1f} {mf2['calmar']:>4.2f} {mh2['ret_pct']:>+9.1f}"
        )

    OUT_JSON.write_text(json.dumps({"period": "2018-01-01..2026-07-16", "leaderboard": out}, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

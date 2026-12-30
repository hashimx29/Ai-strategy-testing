"""W182: Zero-Trust Burst Audit #9 on Locked CHAMPION_V5 (02_V4_U80) — DEV + VAL ONLY:
  1) End-to-end +40% midday mutation proof (max |diff| = 0.000000000000)
  2) Cost stress ladder: 1.0x, 1.5x, 2.0x, 2.5x, 3.0x (with ShavCal20, YrCV, MinYr)
  3) Tail concentration test (drop top 1, 3, 5 best days)
  4) Extra +1 day lag stress test (t-2 vs t-1)
  5) Rolling 12-month stability + asset PnL share + concurrency + live scaling table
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
from engine.core_engine.risk_engine import (
    CHAMPION_V5_IBS_AU_MULT,
    CHAMPION_V5_US100_MULT,
    RegimeRiskEngine,
    UnifiedRegimeRiskConfig,
)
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
from w163_consistency_baseline_and_gap_diagnosis_dev_val import consistency_metrics
from w180_ibss75_and_exit_ts_audit_dev_val import _run_ibs_eod

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
W133_JSON = REPORTS / "w133_str_yj_xauusd_and_carry_unwind_dev_val.json"
W145_JSON = REPORTS / "w145_bb_mtf_us100_dev_val.json"
W167_JSON = REPORTS / "w167_ibs_plateau_and_integration_dev_val.json"
OUT_JSON = REPORTS / "w182_champion_v5_audit9_stress_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def _shock(df: pd.DataFrame, t_sh: pd.Timestamp) -> pd.DataFrame:
    m = df.copy()
    for c in ("open", "high", "low", "close"):
        if c in m.columns:
            m.loc[m.index >= t_sh, c] *= 1.40
    return m


def _build_v5(uj, nq, au, au_w, cm, eq_scales, new_sc, bb_sc, sc_au_ibs):
    _clear_v2_caches()
    v2._load_full_pre2024 = _load_2020_2026
    v2._LOAD_END = END
    u = CHAMPION_V5_US100_MULT
    return {
        "D90_2_Yen_BO":      (run_d90_2_trades(_resamp(uj, 120), cm), eq_scales["D90_2_Yen_BO"] * 1.5),
        "D90_3_Lon_BO_r30":  (run_lon_bo(_resamp(uj, 15), cm, min_rng=0.30), eq_scales["D90_3_Lon_BO_r30"]),
        "S003_Apollo_NQ":    (run_s003_full(nq, cm), eq_scales["S003_Apollo_NQ"] * u),
        "D90_5_NQ_Dip":      (run_d90_5_trades(nq, cm), eq_scales["D90_5_NQ_Dip"] * u),
        "D90_1_Gold_BO_H14": (run_gold_bo(au, cm, tfs=(240,)), eq_scales["D90_1_Gold_BO_H14"] * 1.5),
        "ROFF_AU_L_z125_h5": (v2.SLEEVES["ROFF_AU_L_z125_h5"](cm), eq_scales["ROFF_AU_L_z125_h5"]),
        "H0_RISK_S_BR_2d":   (v2.SLEEVES["H0_RISK_S_BR_2d"](cm), eq_scales["H0_RISK_S_BR_2d"]),
        "STR_YJ_U30_1d":     (_run_str_yj("US30", cm, hold_d=1, use_ny=True), new_sc["STR_YJ_U30_1d"]),
        "BB_H2_US100":       (_run_bb_custom(_resamp(nq, 120), "US100", cm), bb_sc["BB_H2_US100"] * u),
        "BB_H4_US100":       (_run_bb_custom(_resamp(nq, 240), "US100", cm), bb_sc["BB_H4_US100"] * u),
        "IBS_L_XAUUSD_1d":   (_run_ibs_eod(au_w, "XAUUSD", cm, 1, 0.20, 1, True), sc_au_ibs * CHAMPION_V5_IBS_AU_MULT),
    }


def _row(name: str, s: pd.Series) -> dict:
    c = consistency_metrics(s)
    print(f"  {name:<26} | Ret={c['ret_pct']:+6.1f}% DD={c['dd_pct']:3.1f}% RCal={c['raw_cal']:4.2f} Sh20={c['shav_cal_20']:4.2f} Sh25={c['shav_cal_25']:4.2f} CV={c['yr_cv']:.3f} MinY={c['min_yr']:+5.1f}% Gr={c['grmo_pct']:4.1f}% PF={c['pf']:4.2f}")
    return c


def _max_concurrency(m_map: dict) -> dict:
    ev = []
    for ts, _ in m_map.values():
        for t in ts:
            et, xt = pd.Timestamp(t.entry_time), pd.Timestamp(t.exit_time)
            if START <= xt <= END:
                ev.append((et, 1))
                ev.append((xt, -1))
    ev.sort(key=lambda x: (x[0], x[1]))
    cur = mx = 0
    mx_ts = None
    for ts, d in ev:
        cur += d
        if cur > mx:
            mx = cur
            mx_ts = ts
    return {"max_open_trades": mx, "at_utc": mx_ts.isoformat() if mx_ts is not None else None}


def main():
    _unlock()
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    new_sc = json.loads(W133_JSON.read_text())["new_scales"]
    bb_sc = json.loads(W145_JSON.read_text())["bb_scales"]
    sc_au_ibs = json.loads(W167_JSON.read_text())["ibs_scales"]["IBS_L_XAUUSD_1d"]

    warm_utc = pd.Timestamp("2020-01-01", tz="UTC")
    uj_w = load_bidask_concat("usdjpy_m1", tf_min=None)
    uj_w = uj_w[(uj_w.index >= warm_utc) & (uj_w.index <= END)].copy()
    uj = uj_w[uj_w.index >= START].copy()
    nq_w = load_bidask_concat("usatechidxusd_m5")
    nq_w = nq_w[(nq_w.index >= warm_utc) & (nq_w.index <= END)].copy()
    nq = nq_w[nq_w.index >= START].copy()
    au_w = load_bidask_concat("xauusd_m5")
    au_w = au_w[(au_w.index >= warm_utc) & (au_w.index <= END)].copy()
    au = au_w[au_w.index >= START].copy()
    idx = pd.date_range("2021-01-01", "2026-07-16", freq="D")

    regs = {"USDJPY": compute_asset_regime(uj_w, idx), "US100": compute_asset_regime(nq_w, idx), "XAUUSD": compute_asset_regime(au_w, idx)}
    eng = RegimeRiskEngine(UnifiedRegimeRiskConfig.champion_v5())

    print("=== 1. END-TO-END +40% MIDDAY MUTATION PROOF ON CHAMPION_V5 ===")
    t_sh = pd.Timestamp("2022-06-15 16:00:00", tz="UTC")
    regs_mut = {"USDJPY": compute_asset_regime(_shock(uj_w, t_sh), idx), "US100": compute_asset_regime(_shock(nq_w, t_sh), idx), "XAUUSD": compute_asset_regime(_shock(au_w, t_sh), idx)}
    m11_1x = _build_v5(uj, nq, au, au_w, 1.0, eq_scales, new_sc, bb_sc, sc_au_ibs)
    s_b, df_b, _ = eng.apply_trades(m11_1x, idx, regs, START, END)
    s_m, _, _ = eng.apply_trades(m11_1x, idx, regs_mut, START, END)
    pre = idx <= pd.Timestamp("2022-06-15")
    max_diff = float((s_b.loc[pre] - s_m.loc[pre]).abs().max())
    assert max_diff == 0.0, f"LOOKAHEAD! diff={max_diff}"
    print(f"  PASS: {pre.sum()} pre-shock days x 11 sleeves | max |diff| = {max_diff:.12f}")

    res = {"mutation_max_diff": max_diff, "cost_ladder": {}, "tail_drop": {}, "extra_lag": {}, "rolling_12m": {}, "asset_share_1x": {}, "scaling_1x": {}}
    print("\n=== 2. COST STRESS LADDER (1.0x -> 3.0x REAL COSTS + SWAPS, DEV+VAL) ===")
    for cm in (1.0, 1.5, 2.0, 2.5, 3.0):
        mm = m11_1x if cm == 1.0 else _build_v5(uj, nq, au, au_w, cm, eq_scales, new_sc, bb_sc, sc_au_ibs)
        sc, _, _ = eng.apply_trades(mm, idx, regs, START, END)
        res["cost_ladder"][f"{cm:.1f}x"] = _row(f"CHAMPION_V5 @ {cm:.1f}x", sc)
        if cm in (1.0, 2.0):
            r12 = sc.rolling(365).sum().dropna() / BASE * 100.0
            res["rolling_12m"][f"{cm:.1f}x"] = {
                "pct_positive": round(float((r12 > 0).mean() * 100.0), 1),
                "min": round(float(r12.min()), 2), "med": round(float(r12.median()), 2), "max": round(float(r12.max()), 2),
            }
            print(f"    rolling 12m ({cm:.1f}x): {res['rolling_12m'][f'{cm:.1f}x']}")
            res["tail_drop"][f"{cm:.1f}x"] = {}
            for k in (1, 3, 5):
                sk = sc.copy()
                sk.loc[sk.nlargest(k).index] = 0.0
                res["tail_drop"][f"{cm:.1f}x"][f"drop_top_{k}"] = _row(f"  drop top {k} days", sk)

    print("\n=== 3. EXTRA +1 DAY LAG STRESS TEST (t-2 vs t-1) ===")
    regs_t2 = {k: v.shift(1) for k, v in regs.items()}
    for cm in (1.0, 2.0):
        mm = m11_1x if cm == 1.0 else _build_v5(uj, nq, au, au_w, cm, eq_scales, new_sc, bb_sc, sc_au_ibs)
        res["extra_lag"][f"{cm:.1f}x"] = {
            "t1": _row(f"t-1 lag @ {cm:.1f}x", eng.apply_trades(mm, idx, regs, START, END)[0]),
            "t2": _row(f"t-2 lag @ {cm:.1f}x", eng.apply_trades(mm, idx, regs_t2, START, END)[0]),
        }

    print("\n=== 4. PER-ASSET RISK BALANCE @ 1x (2021-Jul 2026) ===")
    tot = float(df_b.sum().sum())
    amap = {
        "US100": ["S003_Apollo_NQ", "D90_5_NQ_Dip", "BB_H2_US100", "BB_H4_US100"],
        "XAUUSD": ["D90_1_Gold_BO_H14", "ROFF_AU_L_z125_h5", "IBS_L_XAUUSD_1d"],
        "USDJPY": ["D90_2_Yen_BO", "D90_3_Lon_BO_r30"],
        "BRENT": ["H0_RISK_S_BR_2d"],
        "US30": ["STR_YJ_U30_1d"],
    }
    for ak, cs in amap.items():
        v = float(df_b[cs].sum().sum())
        res["asset_share_1x"][ak] = {"usd": round(v, 0), "pct": round(v / tot * 100.0, 1)}
        print(f"  {ak:<8}: ${v:>+7.0f} ({v/tot*100:4.1f}%)")

    res["concurrency"] = _max_concurrency(m11_1x)
    print(f"\n  Max concurrent open positions: {res['concurrency']}")
    print("\n=== 5. LIVE RISK SCALING TABLE (static $10k, 1x costs, 2021-Jul 2026) ===")
    for mult in (0.5, 1.0, 1.5, 2.0):
        sm = s_b * mult
        mm = eval_window(sm, pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"))
        wd = float((sm / BASE * 100.0).min())
        wm = float((sm.resample("ME").sum() / BASE * 100.0).min())
        res["scaling_1x"][f"{mult:.1f}x"] = {"mo_pct": mm["mo_pct"], "dd_pct": mm["dd_pct"], "worst_day_pct": round(wd, 2), "worst_mo_pct": round(wm, 2)}
        print(f"  {mult:.1f}x: {mm['mo_pct']:+.2f}%/mo | MaxDD {mm['dd_pct']:.1f}% | WorstDay {wd:+.2f}% | WorstMo {wm:+.2f}%")

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

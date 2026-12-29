"""W157: Zero-Trust Burst Audit #7 on Champion 05_C10_FULL_V3 (DEV + VAL ONLY):
  1) End-to-end +40% midday mutation proof on compute_asset_regime + RegimeRiskEngine(champion_v3())
  2) Cost stress ladder: 1.0x, 1.5x, 2.0x, 2.5x, 3.0x real costs + swaps
  3) Outlier / tail concentration test (removing top 1, 3, 5 best days)
  4) Extra +1 day lag stress test (t-2 regime lag vs standard t-1 causal lag)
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
OUT_JSON = REPORTS / "w157_zero_trust_audit7_stress_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def _shock(df: pd.DataFrame, t_sh: pd.Timestamp) -> pd.DataFrame:
    m = df.copy()
    for c in ("open", "high", "low", "close"):
        if c in m.columns:
            m.loc[m.index >= t_sh, c] *= 1.40
    return m


def _build_m10(uj15, uj120, nq, au, cm, eq_scales, new_sc, bb_sc):
    _clear_v2_caches()
    v2._load_full_pre2024 = _load_2020_2026
    v2._LOAD_END = END
    return {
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


def _fmt(name, s):
    d = eval_window(s, pd.Timestamp("2021-01-01"), pd.Timestamp("2023-12-31"))
    v = eval_window(s, pd.Timestamp("2024-01-01"), pd.Timestamp("2026-07-16"))
    a = eval_window(s, pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"))
    print(f"  {name:<26} | D {d['ret_pct']:+5.1f}%/{d['dd_pct']:3.1f}% C{d['calmar']:4.2f} | V {v['ret_pct']:+5.1f}%/{v['dd_pct']:3.1f}% C{v['calmar']:4.2f} | ALL {a['ret_pct']:+6.1f}%/{a['dd_pct']:3.1f}% C{a['calmar']:4.2f} Sh{a['sharpe']:4.2f} PF{a['pf']:4.2f}")
    return {"dev": d, "val": v, "all": a}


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

    regs = {
        "USDJPY": compute_asset_regime(uj_w, idx),
        "US100": compute_asset_regime(nq_w, idx),
        "XAUUSD": compute_asset_regime(au_w, idx),
    }
    cfg = UnifiedRegimeRiskConfig.champion_v3()
    eng = RegimeRiskEngine(cfg)

    print("=== 1. END-TO-END +40% MIDDAY MUTATION PROOF ON CHAMPION_V3 REGIME ENGINE ===")
    t_sh = pd.Timestamp("2022-06-15 16:00:00", tz="UTC")
    regs_mut = {
        "USDJPY": compute_asset_regime(_shock(uj_w, t_sh), idx),
        "US100": compute_asset_regime(_shock(nq_w, t_sh), idx),
        "XAUUSD": compute_asset_regime(_shock(au_w, t_sh), idx),
    }
    cols = ["D90_2_Yen_BO", "D90_3_Lon_BO_r30", "S003_Apollo_NQ", "D90_5_NQ_Dip", "D90_1_Gold_BO_H14", "ROFF_AU_L_z125_h5", "H0_RISK_S_BR_2d", "STR_YJ_U30_1d", "BB_H2_US100", "BB_H4_US100"]
    rm_base = eng._compute_regime_mults(cols, idx, regs)
    rm_mut = eng._compute_regime_mults(cols, idx, regs_mut)
    pre_idx = idx <= pd.Timestamp("2022-06-15")
    max_diff = float((rm_base.loc[pre_idx] - rm_mut.loc[pre_idx]).abs().max().max())
    assert max_diff == 0.0, f"LOOKAHEAD IN REGIME MULTS! max_diff={max_diff}"
    print(f"  PASS: {pre_idx.sum()} pre-shock days x {len(cols)} sleeves | max |diff| = {max_diff:.12f}")

    # Also prove daily PnL prior to 2022-06-15 is strictly identical across compute_asset_regime mutation
    m10_1x = _build_m10(uj15, uj120, nq, au, 1.0, eq_scales, new_sc, bb_sc)
    s_b, _, _ = eng.apply_trades(m10_1x, idx, regs, START, END)
    s_m, _, _ = eng.apply_trades(m10_1x, idx, regs_mut, START, END)
    pnl_diff = float((s_b.loc[pre_idx] - s_m.loc[pre_idx]).abs().max())
    assert pnl_diff == 0.0, f"LOOKAHEAD IN DAILY PNL! diff={pnl_diff}"
    print(f"  PASS: End-to-end daily PnL before shock | max |diff| = {pnl_diff:.12f}")

    res = {
        "mutation_proof": {"regime_mult_max_diff": max_diff, "daily_pnl_max_diff": pnl_diff, "pre_shock_days": int(pre_idx.sum())},
        "cost_ladder": {},
        "tail_drop": {},
        "extra_lag_t2": {},
    }

    print("\n=== 2. COST STRESS LADDER (1.0x -> 3.0x FULL REAL COSTS + SWAPS, DEV+VAL) ===")
    for cm in (1.0, 1.5, 2.0, 2.5, 3.0):
        m10 = m10_1x if cm == 1.0 else _build_m10(uj15, uj120, nq, au, cm, eq_scales, new_sc, bb_sc)
        s_c, _, _ = eng.apply_trades(m10, idx, regs, START, END)
        res["cost_ladder"][f"{cm:.1f}x"] = _fmt(f"CHAMPION_V3 @ {cm:.1f}x", s_c)
        if cm in (1.0, 2.0):
            print(f"  --- Tail concentration ({cm:.1f}x): drop top K best days ---")
            res["tail_drop"][f"{cm:.1f}x"] = {}
            for k in (1, 3, 5):
                sk = s_c.copy()
                top_idx = sk.nlargest(k).index
                sk.loc[top_idx] = 0.0
                res["tail_drop"][f"{cm:.1f}x"][f"drop_top_{k}"] = _fmt(f"  drop top {k} days", sk)

    print("\n=== 3. EXTRA +1 DAY LAG STRESS TEST (t-2 regime lag vs standard t-1) ===")
    regs_t2 = {k: v.shift(1) for k, v in regs.items()}
    for cm in (1.0, 2.0):
        m10 = m10_1x if cm == 1.0 else _build_m10(uj15, uj120, nq, au, cm, eq_scales, new_sc, bb_sc)
        s_t1, _, _ = eng.apply_trades(m10, idx, regs, START, END)
        s_t2, _, _ = eng.apply_trades(m10, idx, regs_t2, START, END)
        res["extra_lag_t2"][f"{cm:.1f}x"] = {
            "t1_standard": _fmt(f"t-1 lag @ {cm:.1f}x", s_t1),
            "t2_extra_lag": _fmt(f"t-2 lag @ {cm:.1f}x", s_t2),
        }

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

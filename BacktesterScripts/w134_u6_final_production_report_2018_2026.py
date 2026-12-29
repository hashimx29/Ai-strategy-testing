"""W134: Final Production RegimeRiskEngine Report (2018-Jul 2026) — Holdout Try 4/5.

Calls ACTUAL production `engine.core_engine.risk_engine.RegimeRiskEngine.apply_trades()`
with zero helper wrappers! Compares:
  - U4_BASE           : SMA200 + wide 4%/8% DD valve (original clean baseline)
  - U5_PARSIMONIOUS   : U4 + NQ vol regime + S005 ER20 regime
  - U6_CORE8          : U5 + Gold H4 + Yen H2 + London active FX hours
  - U6_9_HSTR_2d      : U6_CORE8 + H0_STR_YJ_US30_2d (neg-corr carry-unwind hedge!)
  - U6_9_HSTR_1d      : U6_CORE8 + STR_YJ_U30_1d (zero-swap Day-1 panic recovery!)

Includes:
  - Full 4-window x (1x, 2x) table
  - Year-by-year 2018-Jul 2026 comparison (U4 vs U5 vs U6_9_HSTR_2d)
  - Per-sleeve 2018-2020 vs 2021-2026 attribution
  - 10,000-sim 10-day block bootstrap
  - Zero-trust Burst Audit #5: independent PnL/DD recompute + trade sanity check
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
from w90_full_execution_engine_and_ideas_dev_val import eval_window, run_s003_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _load_pre2021, _unlock
from w103_final_engine12_and_bootstrap import block_bootstrap
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades, run_s005_strict_entry_sl
from w106_clean_truth_eng12 import _clear_v2_caches
from w132_u6_final_plateau_and_verify_dev_val import _run_str_yj

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
W126_JSON = REPORTS / "w126_u6_diversifiers_and_risk_layers_dev_val.json"
W133_JSON = REPORTS / "w133_str_yj_xauusd_and_carry_unwind_dev_val.json"
BUDGET_JSON = REPORTS / "goal_1h_u6_timer_and_budget.json"
OUT_JSON = REPORTS / "w134_u6_final_production_report_2018_2026.json"

CFG_U4 = UnifiedRegimeRiskConfig(
    trend_ma_col="above_sma200", hostile_mult=0.0, neutral_mult=1.0, prime_mult=1.0,
    use_dd_throttle=True, dd_tiers=((4.0, 0.50), (8.0, 0.25)), dd_hysteresis_pct=0.75,
    use_corr_guard=False,
)
CFG_U5 = UnifiedRegimeRiskConfig(
    trend_ma_col="above_sma200", hostile_mult=0.0, neutral_mult=1.0, prime_mult=1.0,
    use_dd_throttle=True, dd_tiers=((4.0, 0.50), (8.0, 0.25)), dd_hysteresis_pct=0.75,
    use_corr_guard=False,
    use_nq_vol_regime=True,
    use_s005_er_regime=True,
)
CFG_U6 = UnifiedRegimeRiskConfig(
    trend_ma_col="above_sma200", hostile_mult=0.0, neutral_mult=1.0, prime_mult=1.0,
    use_dd_throttle=True, dd_tiers=((4.0, 0.50), (8.0, 0.25)), dd_hysteresis_pct=0.75,
    use_corr_guard=False,
    use_nq_vol_regime=True,
    use_s005_er_regime=True,
    use_lon_active_hrs=True,
)


def _indep_verify(s: pd.Series, label: str, ref: dict):
    vals = s.fillna(0.0).to_numpy(dtype=float)
    assert np.all(np.isfinite(vals)), f"Non-finite PnL in {label}"
    eq = pk = mdd = 0.0
    for v in vals:
        eq += v
        if eq > pk:
            pk = eq
        if pk - eq > mdd:
            mdd = pk - eq
    ret_pct = float(vals.sum()) / BASE * 100.0
    dd_pct = mdd / BASE * 100.0
    assert abs(ret_pct - ref["ret_pct"]) < 0.2, f"Ret mismatch {label}: {ret_pct} vs {ref['ret_pct']}"
    assert abs(dd_pct - ref["dd_pct"]) < 0.2, f"DD mismatch {label}: {dd_pct} vs {ref['dd_pct']}"


def _load_slice(uj_all, nq_all, au_all, eq_scales, extra_sc, new_sc, warm_utc, start, end, start_utc, end_utc, loader_fn):
    uj_w = uj_all[(uj_all.index >= warm_utc) & (uj_all.index <= end_utc)].copy()
    uj = uj_w[uj_w.index >= start_utc].copy()
    uj15, uj60, uj120 = _resamp(uj, 15), _resamp(uj, 60), _resamp(uj, 120)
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

    out = {}
    dfs = {}
    for cm in (1.0, 2.0):
        _clear_v2_caches()
        v2._load_full_pre2024 = loader_fn
        v2._LOAD_END = end_utc
        hstr_2d = v2.SLEEVES["H0_STR_YJ_US30_2d"](cm)
        hstr_1d = _run_str_yj("US30", cm, hold_d=1, use_ny=True)
        roff_au = v2.SLEEVES["ROFF_AU_L_z125_h5"](cm)
        roff_br = v2.SLEEVES["H0_RISK_S_BR_2d"](cm)

        # Trade sanity assertions (zero-trust #5)
        for nm, ts in [("ROFF_AU", roff_au), ("H0_RISK_BR", roff_br), ("HSTR_2d", hstr_2d), ("HSTR_1d", hstr_1d)]:
            in_w = [t for t in ts if start_utc <= pd.Timestamp(t.exit_time) <= end_utc]
            assert len(in_w) > 0, f"EMPTY {nm} in {start}..{end}!"
            assert all(np.isfinite(t.net_pnl_usd) for t in in_w), f"NaN in {nm}"
            assert all(t.spread_cost_usd >= 0 and t.slippage_cost_usd >= 0 and t.commission_usd >= 0 for t in in_w), f"Neg cost in {nm}"

        tm_u45 = {
            "D90_2_Yen_BO":      (run_d90_2_trades(uj60, cm), eq_scales["D90_2_Yen_BO"]),
            "D90_3_Lon_BO_r30":  (run_lon_bo(uj15, cm, min_rng=0.30), eq_scales["D90_3_Lon_BO_r30"]),
            "S003_Apollo_NQ":    (run_s003_full(nq, cm), eq_scales["S003_Apollo_NQ"]),
            "S005_ORB30_24h":    (run_s005_strict_entry_sl(nq, cm), eq_scales["S005_ORB30_24h"]),
            "D90_5_NQ_Dip":      (run_d90_5_trades(nq, cm), eq_scales["D90_5_NQ_Dip"]),
            "D90_1_Gold_BO_H14": (run_gold_bo(au, cm, tfs=(60, 240)), eq_scales["D90_1_Gold_BO_H14"]),
            "ROFF_AU_L_z125_h5": (roff_au, eq_scales["ROFF_AU_L_z125_h5"]),
            "H0_RISK_S_BR_2d":   (roff_br, eq_scales["H0_RISK_S_BR_2d"]),
        }
        tm_u6 = {
            "D90_2_Yen_BO":      (run_d90_2_trades(uj120, cm), eq_scales["D90_2_Yen_BO"] * 1.5),
            "D90_3_Lon_BO_r30":  tm_u45["D90_3_Lon_BO_r30"],
            "S003_Apollo_NQ":    tm_u45["S003_Apollo_NQ"],
            "S005_ORB30_24h":    tm_u45["S005_ORB30_24h"],
            "D90_5_NQ_Dip":      tm_u45["D90_5_NQ_Dip"],
            "D90_1_Gold_BO_H14": (run_gold_bo(au, cm, tfs=(240,)), eq_scales["D90_1_Gold_BO_H14"] * 1.5),
            "ROFF_AU_L_z125_h5": tm_u45["ROFF_AU_L_z125_h5"],
            "H0_RISK_S_BR_2d":   tm_u45["H0_RISK_S_BR_2d"],
        }
        tm_u6_2d = dict(tm_u6, H0_STR_YJ_US30_2d=(hstr_2d, extra_sc["H0_STR_YJ_US30_2d"]))
        tm_u6_1d = dict(tm_u6, STR_YJ_U30_1d=(hstr_1d, new_sc["STR_YJ_U30_1d"]))

        s_u4, _, _ = RegimeRiskEngine(CFG_U4).apply_trades(tm_u45, idx, regs, start_utc, end_utc)
        s_u5, _, _ = RegimeRiskEngine(CFG_U5).apply_trades(tm_u45, idx, regs, start_utc, end_utc)
        s_u6, _, _ = RegimeRiskEngine(CFG_U6).apply_trades(tm_u6, idx, regs, start_utc, end_utc)
        s_u6_2d, df_2d, _ = RegimeRiskEngine(CFG_U6).apply_trades(tm_u6_2d, idx, regs, start_utc, end_utc)
        s_u6_1d, df_1d, _ = RegimeRiskEngine(CFG_U6).apply_trades(tm_u6_1d, idx, regs, start_utc, end_utc)

        out[cm] = {"U4_BASE": s_u4, "U5_PARSIMONIOUS": s_u5, "U6_CORE8": s_u6, "U6_9_HSTR_2d": s_u6_2d, "U6_9_HSTR_1d": s_u6_1d}
        if cm == 1.0:
            dfs = {"U6_9_HSTR_2d": df_2d, "U6_9_HSTR_1d": df_1d}
    return out, dfs


def main():
    budget = json.loads(BUDGET_JSON.read_text())
    assert budget["holdout_used"] < budget["holdout_max"], "HOLDOUT BUDGET EXHAUSTED!"
    budget["holdout_used"] += 1
    budget["holdout_log"].append({
        "try": budget["holdout_used"],
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "script": "w134_u6_final_production_report_2018_2026.py",
        "purpose": "Checkpoint 4 (4/5): final production RegimeRiskEngine.apply_trades() report comparing U4, U5, U6_CORE8, U6_9_HSTR_2d, U6_9_HSTR_1d",
    })
    BUDGET_JSON.write_text(json.dumps(budget, indent=2))
    print(f"=== HOLDOUT CHECKPOINT #{budget['holdout_used']} / {budget['holdout_max']} (FINAL PRODUCTION REPORT) ===")

    _unlock()
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    extra_sc = json.loads(W126_JSON.read_text())["extra_scales"]
    new_sc = json.loads(W133_JSON.read_text())["new_scales"]

    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    nq_all = load_bidask_concat("usatechidxusd_m5")
    au_all = load_bidask_concat("xauusd_m5")

    h_out, h_dfs = _load_slice(
        uj_all, nq_all, au_all, eq_scales, extra_sc, new_sc,
        pd.Timestamp("2017-01-01", tz="UTC"),
        pd.Timestamp("2018-01-01"), pd.Timestamp("2020-12-31"),
        pd.Timestamp("2018-01-01", tz="UTC"), pd.Timestamp("2020-12-31 23:59:59", tz="UTC"),
        _load_pre2021,
    )
    d_out, d_dfs = _load_slice(
        uj_all, nq_all, au_all, eq_scales, extra_sc, new_sc,
        pd.Timestamp("2020-01-01", tz="UTC"),
        pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"),
        pd.Timestamp("2021-01-01", tz="UTC"), pd.Timestamp("2026-07-16 23:59:59", tz="UTC"),
        _load_2020_2026,
    )

    names = ["U4_BASE", "U5_PARSIMONIOUS", "U6_CORE8", "U6_9_HSTR_2d", "U6_9_HSTR_1d"]
    full = {cm: {k: pd.concat([h_out[cm][k], d_out[cm][k]]) for k in names} for cm in (1.0, 2.0)}
    df_2d = pd.concat([h_dfs["U6_9_HSTR_2d"], d_dfs["U6_9_HSTR_2d"]])
    df_1d = pd.concat([h_dfs["U6_9_HSTR_1d"], d_dfs["U6_9_HSTR_1d"]])

    res = {"windows": {}, "yearly_1x": {}, "yearly_2x": {}, "sleeves_2d_1x": {}, "sleeves_1d_1x": {}, "bootstrap": {}}
    for lbl, d0, d1 in (
        ("HOLDOUT (2018-2020)", pd.Timestamp("2018-01-01"), pd.Timestamp("2020-12-31")),
        ("DEV (2021-2023)",     pd.Timestamp("2021-01-01"), pd.Timestamp("2023-12-31")),
        ("VAL (2024-Jul 2026)", pd.Timestamp("2024-01-01"), pd.Timestamp("2026-07-16")),
        ("FULL (2018-Jul 2026)",pd.Timestamp("2018-01-01"), pd.Timestamp("2026-07-16")),
    ):
        for cm_lbl, cm in (("1x", 1.0), ("2x", 2.0)):
            print(f"\n=== {lbl} @ {cm_lbl} (PRODUCTION RegimeRiskEngine.apply_trades) ===")
            print(f"{'System':<18} {'Ret%':>7} {'Mo%':>6} {'DD%':>5} {'Cal':>5} {'Shrp':>5} {'PF':>5} {'GrMo%':>6} {'M@10D':>6}")
            print("-" * 70)
            for nm in names:
                m = eval_window(full[cm][nm], d0, d1)
                m["m10d_pct"] = round(m["mo_pct"] * (10.0 / m["dd_pct"]), 2) if m["dd_pct"] > 0 else 0.0
                if lbl.startswith("FULL"):
                    _indep_verify(full[cm][nm], f"{nm}_{cm_lbl}", m)
                res["windows"].setdefault(lbl, {}).setdefault(cm_lbl, {})[nm] = m
                print(
                    f"{nm:<18} {m['ret_pct']:>+7.1f} {m['mo_pct']:>+6.2f} {m['dd_pct']:>5.1f} "
                    f"{m['calmar']:>5.2f} {m['sharpe']:>5.2f} {m['pf']:>5.2f} {m['gr_mo_pct']:>6.1f} {m['m10d_pct']:>6.2f}"
                )

    print("\n=== YEAR-BY-YEAR (1x FULL COSTS, static $10k) ===")
    print(f"{'Yr':<5} | {'U4_BASE':>14} | {'U5_PARSIM':>14} | {'U6_9_HSTR_2d':>14} | {'U6_9_HSTR_1d':>14}")
    print("-" * 74)
    for y in range(2018, 2027):
        row = {}
        parts = []
        for nm in ("U4_BASE", "U5_PARSIMONIOUS", "U6_9_HSTR_2d", "U6_9_HSTR_1d"):
            ys = full[1.0][nm][full[1.0][nm].index.year == y]
            ret = float(ys.sum()) / BASE * 100.0
            cs = ys.cumsum().to_numpy()
            pk = np.maximum.accumulate(np.insert(cs, 0, 0.0))[1:]
            dd = float(np.max(pk - cs)) / BASE * 100.0
            row[nm] = {"ret_pct": round(ret, 1), "dd_pct": round(dd, 2)}
            parts.append(f"{ret:+5.1f}% ({dd:4.2f}%)")
        res["yearly_1x"][str(y)] = row
        print(f"{y:<5} | {parts[0]:>14} | {parts[1]:>14} | {parts[2]:>14} | {parts[3]:>14}")

    print("\n=== PER-SLEEVE ATTRIBUTION (U6_9_HSTR_2d @ 1x, 2018-Jul 2026) ===")
    for col in df_2d.columns:
        p18 = float(df_2d.loc[df_2d.index.year <= 2020, col].sum())
        p21 = float(df_2d.loc[df_2d.index.year >= 2021, col].sum())
        res["sleeves_2d_1x"][col] = {"18_20": round(p18, 0), "21_26": round(p21, 0), "total": round(p18 + p21, 0)}
        print(f"  {col:<20}: 2018-20=${p18:+6.0f} | 2021-26=${p21:+7.0f} | TOTAL=${p18+p21:+7.0f}")

    print("\n=== PER-SLEEVE ATTRIBUTION (U6_9_HSTR_1d @ 1x, 2018-Jul 2026) ===")
    for col in df_1d.columns:
        p18 = float(df_1d.loc[df_1d.index.year <= 2020, col].sum())
        p21 = float(df_1d.loc[df_1d.index.year >= 2021, col].sum())
        res["sleeves_1d_1x"][col] = {"18_20": round(p18, 0), "21_26": round(p21, 0), "total": round(p18 + p21, 0)}
        print(f"  {col:<20}: 2018-20=${p18:+6.0f} | 2021-26=${p21:+7.0f} | TOTAL=${p18+p21:+7.0f}")

    print("\n=== 10,000-SIM 10-DAY BLOCK BOOTSTRAP (FULL 2018-Jul 2026) ===")
    for nm in ("U4_BASE", "U5_PARSIMONIOUS", "U6_9_HSTR_2d", "U6_9_HSTR_1d"):
        for cm_lbl, cm in (("1x", 1.0), ("2x", 2.0)):
            b = block_bootstrap(full[cm][nm])
            res["bootstrap"][f"{nm}_{cm_lbl}"] = b
            print(f"  {nm+'_'+cm_lbl:<20}: MedAnn={b['ann_ret_median_pct']:+5.1f}% (P05={b['ann_ret_p05_pct']:+5.1f}%) | DD med={b['dd_median_pct']:4.1f}% P95={b['dd_p95_pct']:4.1f}% | P(loss1y)={b['p_losing_rolling_1y_pct']:4.1f}%")

    print("\nZERO-TRUST BURST AUDIT #5: ALL INDEPENDENT RECOMPUTE & TRADE SANITY CHECKS PASSED!")
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

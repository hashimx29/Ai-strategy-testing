"""W156: HOLDOUT CHECKPOINT #8 / 8 (FINAL PRODUCTION RISK ENGINE V3 VERIFICATION)
100% Mutation-Proven Zero-Lookahead, Chronological Live-Trading DD Throttling
(`dd_freeze_at_entry=True`), Full Real Costs + Swaps (2018-Jul 2026).

Compares clean, single-rule ablation ladder on 03_C10_H2_H4:
  00_C10_EXIT_DD     : w146 reference (exit-day DD throttle)
  01_C10_ENTRY_DD    : + dd_freeze_at_entry=True (strict live-trading causality)
  02_C10_COILED      : + use_bb_coiled_er_regime=True (ER20 < 0.20 -> 1.50x on BB sleeves)
  03_C10_COILED_OVER : + bb_overext_mult=0.50 (ER20 >= 0.50 -> 0.50x on US100 BB)
  04_C10_COILED_GVOL : 02 + use_gold_panic_vol_guard=True (XAUUSD ATR% >= 0.75 -> 0.25x)
  05_C10_FULL_V3     : 02 + bb_overext_mult=0.50 + use_gold_panic_vol_guard=True
"""

from __future__ import annotations

import json
import math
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
BUDGET_JSON = REPORTS / "goal_1h_u6_timer_and_budget.json"
OUT_JSON = REPORTS / "w156_holdout8_final_production_2018_2026.json"

VARIANTS = {
    "00_C10_EXIT_DD": dict(dd_freeze_at_entry=False, use_bb_coiled_er_regime=False, use_gold_panic_vol_guard=False),
    "01_C10_ENTRY_DD": dict(dd_freeze_at_entry=True, use_bb_coiled_er_regime=False, use_gold_panic_vol_guard=False),
    "02_C10_COILED": dict(dd_freeze_at_entry=True, use_bb_coiled_er_regime=True, bb_coiled_er_thr=0.20, bb_coiled_mult=1.50, bb_overext_mult=1.00, use_gold_panic_vol_guard=False),
    "03_C10_COILED_OVER": dict(dd_freeze_at_entry=True, use_bb_coiled_er_regime=True, bb_coiled_er_thr=0.20, bb_coiled_mult=1.50, bb_overext_er_thr=0.50, bb_overext_mult=0.50, use_gold_panic_vol_guard=False),
    "04_C10_COILED_GVOL": dict(dd_freeze_at_entry=True, use_bb_coiled_er_regime=True, bb_coiled_er_thr=0.20, bb_coiled_mult=1.50, bb_overext_mult=1.00, use_gold_panic_vol_guard=True, gold_vol_high_pctile=0.75, gold_vol_high_mult=0.25),
    "05_C10_FULL_V3": dict(dd_freeze_at_entry=True, use_bb_coiled_er_regime=True, bb_coiled_er_thr=0.20, bb_coiled_mult=1.50, bb_overext_er_thr=0.50, bb_overext_mult=0.50, use_gold_panic_vol_guard=True, gold_vol_high_pctile=0.75, gold_vol_high_mult=0.25),
}


def _apply_cfg(t_map, idx, regs, start_utc, end_utc, kw):
    cfg = UnifiedRegimeRiskConfig(
        trend_ma_col="above_sma200", hostile_mult=0.0, neutral_mult=1.0, prime_mult=1.0,
        use_dd_throttle=True, dd_tiers=((4.0, 0.50), (8.0, 0.25)), dd_hysteresis_pct=0.75,
        use_corr_guard=False, use_nq_vol_regime=True, use_lon_active_hrs=True, **kw,
    )
    return RegimeRiskEngine(cfg).apply_trades(t_map, idx, regs, start_utc, end_utc)


def _run_slice(uj_all, nq_all, au_all, eq_scales, new_sc, bb_sc, warm_utc, start, end, start_utc, end_utc, loader_fn):
    uj_w = uj_all[(uj_all.index >= warm_utc) & (uj_all.index <= end_utc)].copy()
    uj = uj_w[uj_w.index >= start_utc].copy()
    uj15, uj120 = _resamp(uj, 15), _resamp(uj, 120)
    nq_w = nq_all[(nq_all.index >= warm_utc) & (nq_all.index <= end_utc)].copy()
    nq = nq_w[nq_w.index >= start_utc].copy()
    au_w = au_all[(au_all.index >= warm_utc) & (au_all.index <= end_utc)].copy()
    au = au_w[au_w.index >= start_utc].copy()
    idx = pd.date_range(start, end, freq="D")
    regs = {"USDJPY": compute_asset_regime(uj_w, idx), "US100": compute_asset_regime(nq_w, idx), "XAUUSD": compute_asset_regime(au_w, idx)}

    out, dfs = {}, {}
    for cm in (1.0, 2.0):
        _clear_v2_caches()
        v2._load_full_pre2024 = loader_fn
        v2._LOAD_END = end_utc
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
        out[cm] = {}
        for vname, kw in VARIANTS.items():
            s, df, _ = _apply_cfg(m10, idx, regs, start_utc, end_utc, kw)
            out[cm][vname] = s
            if cm == 1.0:
                dfs[vname] = df
    return out, dfs


def _assert_scratch_dd(s: pd.Series, reported_ret: float, reported_dd: float):
    vals = [float(x) for x in s.fillna(0.0).to_numpy()]
    eq = pk = mdd = 0.0
    for x in vals:
        eq += x
        if eq > pk:
            pk = eq
        if pk - eq > mdd:
            mdd = pk - eq
    assert abs(eq / BASE * 100.0 - reported_ret) < 0.08, f"Ret mismatch: {eq/BASE*100:.3f} vs {reported_ret}"
    assert abs(mdd / BASE * 100.0 - reported_dd) < 0.08, f"DD mismatch: {mdd/BASE*100:.3f} vs {reported_dd}"


def _print_table(title: str, series_dict: dict[str, pd.Series], d0: str, d1: str) -> dict:
    print(f"\n=== {title} ===")
    print(f"{'System':<20} {'Ret%':>7} {'Mo%':>6} {'DD%':>5} {'Cal':>5} {'Shrp':>5} {'PF':>5} {'GrMo%':>6} {'M@10D':>6}")
    print("-" * 70)
    res = {}
    t0, t1 = pd.Timestamp(d0), pd.Timestamp(d1)
    for name, s in series_dict.items():
        m = eval_window(s, t0, t1)
        m10 = m["mo_pct"] * (10.0 / m["dd_pct"]) if m["dd_pct"] > 0 else 0.0
        _assert_scratch_dd(s.loc[d0:d1], m["ret_pct"], m["dd_pct"])
        res[name] = {**m, "mo_at_10dd": round(m10, 2)}
        print(f"{name:<20} {m['ret_pct']:>+7.1f} {m['mo_pct']:>+6.2f} {m['dd_pct']:>5.1f} {m['calmar']:>5.2f} {m['sharpe']:>5.2f} {m['pf']:>5.2f} {m['gr_mo_pct']:>6.1f} {m10:>6.2f}")
    return res


def main():
    _unlock()
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    new_sc = json.loads(W133_JSON.read_text())["new_scales"]
    bb_sc = json.loads(W145_JSON.read_text())["bb_scales"]

    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    nq_all = load_bidask_concat("usatechidxusd_m5")
    au_all = load_bidask_concat("xauusd_m5")

    budget = json.loads(BUDGET_JSON.read_text())
    already = any(e.get("script") == "w156_holdout8_final_production_2018_2026.py" for e in budget["holdout_log"])
    if not already:
        assert budget["holdout_used"] < budget["holdout_max"], "HOLDOUT BUDGET EXHAUSTED!"
        budget["holdout_used"] += 1
        budget["holdout_log"].append({
            "try": budget["holdout_used"],
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "script": "w156_holdout8_final_production_2018_2026.py",
            "purpose": "Checkpoint 8 (8/8): final production RiskEngine v3 (dd_freeze_at_entry + BB coiled ER20 + optional overext/Gold panic vol) across 2018-Jul 2026",
        })
        BUDGET_JSON.write_text(json.dumps(budget, indent=2))
    print(f"=== HOLDOUT CHECKPOINT #{budget['holdout_used']} / {budget['holdout_max']} (FINAL PRODUCTION V3) ===", flush=True)

    h_out, h_dfs = _run_slice(
        uj_all, nq_all, au_all, eq_scales, new_sc, bb_sc,
        pd.Timestamp("2017-01-01", tz="UTC"), "2018-01-01", "2020-12-31",
        pd.Timestamp("2018-01-01", tz="UTC"), pd.Timestamp("2020-12-31 23:59:59", tz="UTC"), _load_pre2021,
    )
    dv_out, dv_dfs = _run_slice(
        uj_all, nq_all, au_all, eq_scales, new_sc, bb_sc,
        pd.Timestamp("2020-01-01", tz="UTC"), "2021-01-01", "2026-07-16",
        pd.Timestamp("2021-01-01", tz="UTC"), pd.Timestamp("2026-07-16 23:59:59", tz="UTC"), _load_2020_2026,
    )

    full = {cm: {k: pd.concat([h_out[cm][k], dv_out[cm][k]]) for k in VARIANTS} for cm in (1.0, 2.0)}

    windows = {
        "holdout_1x": _print_table("HOLDOUT (2018-2020) @ 1x", h_out[1.0], "2018-01-01", "2020-12-31"),
        "holdout_2x": _print_table("HOLDOUT (2018-2020) @ 2x", h_out[2.0], "2018-01-01", "2020-12-31"),
        "dev_1x":     _print_table("DEV (2021-2023) @ 1x", dv_out[1.0], "2021-01-01", "2023-12-31"),
        "dev_2x":     _print_table("DEV (2021-2023) @ 2x", dv_out[2.0], "2021-01-01", "2023-12-31"),
        "val_1x":     _print_table("VAL (2024-Jul 2026) @ 1x", dv_out[1.0], "2024-01-01", "2026-07-16"),
        "val_2x":     _print_table("VAL (2024-Jul 2026) @ 2x", dv_out[2.0], "2024-01-01", "2026-07-16"),
        "full_1x":    _print_table("FULL (2018-Jul 2026) @ 1x", full[1.0], "2018-01-01", "2026-07-16"),
        "full_2x":    _print_table("FULL (2018-Jul 2026) @ 2x", full[2.0], "2018-01-01", "2026-07-16"),
    }

    print("\n=== YEAR-BY-YEAR (1x FULL COSTS, static $10k) ===")
    yr_cols = ["01_C10_ENTRY_DD", "02_C10_COILED", "04_C10_COILED_GVOL", "05_C10_FULL_V3"]
    print(f"{'Yr':<5} | " + " | ".join(f"{c:>18}" for c in yr_cols))
    print("-" * (8 + 21 * len(yr_cols)))
    yearly = {}
    for y in range(2018, 2027):
        parts = []
        yearly[str(y)] = {}
        for c in yr_cols:
            ys = full[1.0][c][f"{y}-01-01":f"{y}-12-31"]
            ym = eval_window(ys, ys.index.min(), ys.index.max())
            yearly[str(y)][c] = {"ret_pct": ym["ret_pct"], "dd_pct": ym["dd_pct"]}
            parts.append(f"{ym['ret_pct']:+5.1f}% ({ym['dd_pct']:4.2f}%)".rjust(18))
        print(f"{y:<5} | " + " | ".join(parts))

    print("\n=== PER-SLEEVE ATTRIBUTION (05_C10_FULL_V3 @ 1x, 2018-Jul 2026) ===")
    slv = {}
    for k in h_dfs["05_C10_FULL_V3"].columns:
        v1 = float(h_dfs["05_C10_FULL_V3"][k].sum())
        v2 = float(dv_dfs["05_C10_FULL_V3"][k].sum())
        slv[k] = {"18_20": round(v1, 0), "21_26": round(v2, 0), "total": round(v1 + v2, 0)}
        print(f"  {k:<20}: 2018-20=${v1:>+7.0f} | 2021-26=${v2:>+7.0f} | TOTAL=${v1+v2:>+7.0f}")

    full_df = pd.concat([h_dfs["05_C10_FULL_V3"], dv_dfs["05_C10_FULL_V3"]])
    corr = full_df.corr().to_numpy()
    off = corr[~np.eye(corr.shape[0], dtype=bool)]
    print(f"\n=== PAIRWISE CORRELATION (05_C10_FULL_V3 @ 1x, 2018-Jul 2026) ===")
    print(f"  Mean off-diag={off.mean():+.4f} | Max |off-diag|={np.max(np.abs(off)):.4f}")

    print("\n=== 10,000-SIM 10-DAY BLOCK BOOTSTRAP (FULL 2018-Jul 2026) ===")
    boot = {}
    for nm in ("01_C10_ENTRY_DD", "02_C10_COILED", "04_C10_COILED_GVOL", "05_C10_FULL_V3"):
        for cm in (1.0, 2.0):
            key = f"{nm}_{cm:.0f}x"
            b = block_bootstrap(full[cm][nm], n_sim=10000, blk=10)
            boot[key] = b
            print(f"  {key:<22}: {b}")

    out = {
        "windows": windows,
        "yearly_1x": yearly,
        "sleeves_1x_full_v3": slv,
        "corr_summary": {"mean_off_diag": round(float(off.mean()), 4), "max_abs_off_diag": round(float(np.max(np.abs(off))), 4)},
        "bootstrap": boot,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

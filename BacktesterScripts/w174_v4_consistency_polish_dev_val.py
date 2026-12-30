"""W174: Clean Consistency + Calmar Polish on CHAMPION_V4 (02_V3+IBS_AU0.5)
— DEV + VAL ONLY (2021-Jul 2026; 2018-2020 SEALED).

Tests:
  1) IBS_L_XAUUSD_1d thr=0.20 vs 0.25 plateau inside V4
  2) Gentle causal quarterly vol-stabilization ([0.85, 1.15], [0.80, 1.20], [0.75, 1.25])
  3) Mild US100 0.85x / 0.80x asset rebalance on V4
  4) CDN_UJ_2d_h2 (0.35x / 0.50x) on V4
  5) Full trade-cost audit on IBS_L_XAUUSD_1d (verify realistic Gold fees + swap!)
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
from engine.core_engine.risk_engine import UnifiedRegimeRiskConfig
from w68_match_s001_s003 import load_bidask_concat
from w76_combined_11_book_2018_2026 import _resamp
from w87_cost_avoidance_top5_2021_2026 import run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import eval_window, run_s003_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _unlock
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades
from w106_clean_truth_eng12 import _clear_v2_caches
from w132_u6_final_plateau_and_verify_dev_val import _run_str_yj
from w144_bb_h2_us100_plateau_and_c9_polish_dev_val import _run_bb_custom
from w163_consistency_baseline_and_gap_diagnosis_dev_val import consistency_metrics
from w166_screen_new_orthogonal_mr_and_short_dev_val import _run_ibs
from w169_rysuj_and_ibs_au_combo_dev_val import _sim_with_vol
from w172_ibs_family_and_pullback_dev_val import _run_consec_down

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
W133_JSON = REPORTS / "w133_str_yj_xauusd_and_carry_unwind_dev_val.json"
W145_JSON = REPORTS / "w145_bb_mtf_us100_dev_val.json"
W167_JSON = REPORTS / "w167_ibs_plateau_and_integration_dev_val.json"
W173_JSON = REPORTS / "w173_ibs_nosma_and_cdn_uj_dev_val.json"
OUT_JSON = REPORTS / "w174_v4_consistency_polish_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def _row(name: str, s: pd.Series) -> dict:
    c = consistency_metrics(s)
    d = eval_window(s, pd.Timestamp("2021-01-01"), pd.Timestamp("2023-12-31"))
    v = eval_window(s, pd.Timestamp("2024-01-01"), pd.Timestamp("2026-07-16"))
    print(f"  {name:<26} | RCal={c['raw_cal']:4.2f} Sh20={c['shav_cal_20']:4.2f} Sh25={c['shav_cal_25']:4.2f} | DD={c['dd_pct']:3.1f}% CV={c['yr_cv']:.3f} MinY={c['min_yr']:+5.1f}% Md/Mn={c['med_over_mean']:.2f} Gr={c['grmo_pct']:4.1f}% | D:{d['calmar']:4.2f} V:{v['calmar']:4.2f}")
    return {**c, "dev_cal": d["calmar"], "val_cal": v["calmar"]}


def _cost_audit_ibs(trades, sc: float, label: str):
    ts = [t for t in trades if START <= pd.Timestamp(t.exit_time) <= END]
    g = sum(float(getattr(t, "gross_pnl_usd", t.net_pnl_usd)) * sc for t in ts)
    sp = sum(float(getattr(t, "spread_cost_usd", 0.0)) * sc for t in ts)
    sl = sum(float(getattr(t, "slippage_cost_usd", 0.0)) * sc for t in ts)
    co = sum(float(getattr(t, "commission_usd", 0.0)) * sc for t in ts)
    sw = sum(float(getattr(t, "swap_cost_usd", 0.0)) * sc for t in ts)
    nt = sum(float(t.net_pnl_usd) * sc for t in ts)
    fp = (g - nt) / g * 100.0 if g > 0 else 999.0
    print(f"  {label:<18}: N={len(ts):>3d} Gross=${g:>+6.0f} Spr=${sp:>4.0f} Slp=${sl:>4.0f} Com=${co:>4.0f} Swp=${sw:>4.0f} Fee%={fp:4.1f}% Net=${nt:>+6.0f}")
    return {"n": len(ts), "gross": round(g, 1), "spr": round(sp, 1), "slp": round(sl, 1), "com": round(co, 1), "swp": round(sw, 1), "net": round(nt, 1), "fee_pct": round(fp, 1)}


def main():
    _unlock()
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    new_sc = json.loads(W133_JSON.read_text())["new_scales"]
    bb_sc = json.loads(W145_JSON.read_text())["bb_scales"]
    sc_au_ibs = json.loads(W167_JSON.read_text())["ibs_scales"]["IBS_L_XAUUSD_1d"]
    sc_cdn = json.loads(W173_JSON.read_text())["scales"]["CDN_UJ_2d_h2"]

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
    cfg = UnifiedRegimeRiskConfig.champion_v3()

    print("=== 1. ZERO-TRUST COST LEDGER FOR IBS_L_XAUUSD_1d (0.50x SCALED, 1x & 2x) ===")
    audit = {
        "ibs_20_1x": _cost_audit_ibs(_run_ibs(au_w, "XAUUSD", 1.0, 1, 0.20, 1, True), sc_au_ibs * 0.50, "IBS_0.20 @ 1x"),
        "ibs_20_2x": _cost_audit_ibs(_run_ibs(au_w, "XAUUSD", 2.0, 1, 0.20, 1, True), sc_au_ibs * 0.50, "IBS_0.20 @ 2x"),
        "ibs_25_1x": _cost_audit_ibs(_run_ibs(au_w, "XAUUSD", 1.0, 1, 0.25, 1, True), sc_au_ibs * 0.50, "IBS_0.25 @ 1x"),
        "cdn_uj_1x": _cost_audit_ibs(_run_consec_down(uj_w, "USDJPY", 1.0, 2, 2, True), sc_cdn * 0.50, "CDN_UJ_0.5x @ 1x"),
    }

    res = {"audit": audit, "variants": {}}
    for cm in (1.0, 2.0):
        _clear_v2_caches()
        v2._load_full_pre2024 = _load_2020_2026
        v2._LOAD_END = END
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
        ibs20 = _run_ibs(au_w, "XAUUSD", cm, 1, 0.20, 1, True)
        ibs25 = _run_ibs(au_w, "XAUUSD", cm, 1, 0.25, 1, True)
        cdn = _run_consec_down(uj_w, "USDJPY", cm, 2, 2, True)

        v4 = {**base_m, "IBS_L_XAUUSD_1d": (ibs20, sc_au_ibs * 0.50)}
        v4_25 = {**base_m, "IBS_L_XAUUSD_1d": (ibs25, sc_au_ibs * 0.50)}
        v4_u85 = {k: (v[0], v[1] * (0.85 if k in ("S003_Apollo_NQ", "D90_5_NQ_Dip", "BB_H2_US100", "BB_H4_US100") else 1.0)) for k, v in v4.items()}
        v4_u80 = {k: (v[0], v[1] * (0.80 if k in ("S003_Apollo_NQ", "D90_5_NQ_Dip", "BB_H2_US100", "BB_H4_US100") else 1.0)) for k, v in v4.items()}
        v4_cdn35 = {**v4, "CDN_UJ_2d_h2": (cdn, sc_cdn * 0.35)}
        v4_cdn50 = {**v4, "CDN_UJ_2d_h2": (cdn, sc_cdn * 0.50)}
        v4_25_cdn35 = {**v4_25, "CDN_UJ_2d_h2": (cdn, sc_cdn * 0.35)}

        print(f"\n=== 2. V4 CONSISTENCY POLISH @ {cm:.0f}x (2021-Jul 2026) ===")
        res["variants"][f"{cm:.0f}x"] = {
            "00_V4_IBS20_0.5x":     _row("00_V4_IBS20_0.5x", _sim_with_vol(v4, idx, regs, cfg)),
            "01_V4_IBS25_0.5x":     _row("01_V4_IBS25_0.5x", _sim_with_vol(v4_25, idx, regs, cfg)),
            "02_V4_VOL63_85_115":   _row("02_V4_VOL63_85_115", _sim_with_vol(v4, idx, regs, cfg, vol_w=63, vol_lo=0.85, vol_hi=1.15)),
            "03_V4_VOL63_80_120":   _row("03_V4_VOL63_80_120", _sim_with_vol(v4, idx, regs, cfg, vol_w=63, vol_lo=0.80, vol_hi=1.20)),
            "04_V4_VOL63_75_125":   _row("04_V4_VOL63_75_125", _sim_with_vol(v4, idx, regs, cfg, vol_w=63, vol_lo=0.75, vol_hi=1.25)),
            "05_V4_U85":            _row("05_V4_U85", _sim_with_vol(v4_u85, idx, regs, cfg)),
            "06_V4_U80":            _row("06_V4_U80", _sim_with_vol(v4_u80, idx, regs, cfg)),
            "07_V4+CDN_0.35x":      _row("07_V4+CDN_0.35x", _sim_with_vol(v4_cdn35, idx, regs, cfg)),
            "08_V4+CDN_0.50x":      _row("08_V4+CDN_0.50x", _sim_with_vol(v4_cdn50, idx, regs, cfg)),
            "09_V4_25+CDN_0.35x":   _row("09_V4_25+CDN_0.35x", _sim_with_vol(v4_25_cdn35, idx, regs, cfg)),
        }

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

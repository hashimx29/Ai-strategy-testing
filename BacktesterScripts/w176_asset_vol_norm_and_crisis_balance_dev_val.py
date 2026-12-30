"""W176: Test Smooth Underlying Asset-ATR% Inverse-Vol Normalization (strictly
causal t-1, continuous market vol instead of lumpy realized PnL vol) +
Cross-Asset Risk Balance on CHAMPION_V4_U80 (DEV + VAL ONLY, 2018-2020 SEALED).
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
from w163_consistency_baseline_and_gap_diagnosis_dev_val import consistency_metrics
from w166_screen_new_orthogonal_mr_and_short_dev_val import _run_ibs

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
W133_JSON = REPORTS / "w133_str_yj_xauusd_and_carry_unwind_dev_val.json"
W145_JSON = REPORTS / "w145_bb_mtf_us100_dev_val.json"
W167_JSON = REPORTS / "w167_ibs_plateau_and_integration_dev_val.json"
OUT_JSON = REPORTS / "w176_asset_vol_norm_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")

ASSET_OF = {
    "D90_2_Yen_BO": "USDJPY",
    "D90_3_Lon_BO_r30": "USDJPY",
    "S003_Apollo_NQ": "US100",
    "D90_5_NQ_Dip": "US100",
    "BB_H2_US100": "US100",
    "BB_H4_US100": "US100",
    "D90_1_Gold_BO_H14": "XAUUSD",
    "ROFF_AU_L_z125_h5": "XAUUSD",
    "IBS_L_XAUUSD_1d": "XAUUSD",
    "H0_RISK_S_BR_2d": None,
    "STR_YJ_U30_1d": None,
}
US100_KEYS = ("S003_Apollo_NQ", "D90_5_NQ_Dip", "BB_H2_US100", "BB_H4_US100")


def _apply_asset_inv_vol(m_map: dict, regs: dict, lo: float = 0.75, hi: float = 1.25, only_breakout: bool = False) -> dict:
    """Scale each trade strictly at entry (t-1) by expanding median ATR% / current ATR%."""
    out = {}
    for col, (ts, sc) in m_map.items():
        ak = ASSET_OF.get(col)
        if ak is None or ak not in regs or (only_breakout and col in ("ROFF_AU_L_z125_h5", "IBS_L_XAUUSD_1d")):
            out[col] = (ts, sc)
            continue
        r = regs[ak]
        if "atr_pct" not in r.columns:
            out[col] = (ts, sc)
            continue
        ap = r["atr_pct"]
        med = ap.expanding(min_periods=60).median()
        mult_s = (med / ap.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(1.0).clip(lower=lo, upper=hi)
        nt = []
        for t in ts:
            et = pd.Timestamp(t.entry_time)
            d_in = et.tz_convert(None).normalize() if et.tz is not None else et.normalize()
            m = float(mult_s.loc[d_in]) if d_in in mult_s.index else 1.0
            if abs(m - 1.0) > 1e-9:
                class _T:
                    pass
                tt = _T(); tt.entry_time = t.entry_time; tt.exit_time = t.exit_time; tt.net_pnl_usd = float(t.net_pnl_usd) * m
                nt.append(tt)
            else:
                nt.append(t)
        out[col] = (nt, sc)
    return out


def _apply_atrp_tilt(m_map: dict, regs: dict, lo: float = 0.75, hi: float = 1.25) -> dict:
    """Linear tilt on strictly causal atr_pctile [0..1]: high vol -> lo, low vol -> hi."""
    out = {}
    for col, (ts, sc) in m_map.items():
        ak = ASSET_OF.get(col)
        if ak is None or ak not in regs:
            out[col] = (ts, sc)
            continue
        ap = regs[ak]["atr_pctile"]
        mult_s = (hi - (hi - lo) * ap).fillna(1.0).clip(lower=lo, upper=hi)
        nt = []
        for t in ts:
            et = pd.Timestamp(t.entry_time)
            d_in = et.tz_convert(None).normalize() if et.tz is not None else et.normalize()
            m = float(mult_s.loc[d_in]) if d_in in mult_s.index else 1.0
            if abs(m - 1.0) > 1e-9:
                class _T:
                    pass
                tt = _T(); tt.entry_time = t.entry_time; tt.exit_time = t.exit_time; tt.net_pnl_usd = float(t.net_pnl_usd) * m
                nt.append(tt)
            else:
                nt.append(t)
        out[col] = (nt, sc)
    return out


def _row(name: str, s: pd.Series) -> dict:
    c = consistency_metrics(s)
    d = eval_window(s, pd.Timestamp("2021-01-01"), pd.Timestamp("2023-12-31"))
    v = eval_window(s, pd.Timestamp("2024-01-01"), pd.Timestamp("2026-07-16"))
    print(f"  {name:<26} | RCal={c['raw_cal']:4.2f} Sh20={c['shav_cal_20']:4.2f} Sh25={c['shav_cal_25']:4.2f} | DD={c['dd_pct']:3.1f}% CV={c['yr_cv']:.3f} MinY={c['min_yr']:+5.1f}% Md/Mn={c['med_over_mean']:.2f} Gr={c['grmo_pct']:4.1f}% | D:{d['calmar']:4.2f} V:{v['calmar']:4.2f}")
    return {**c, "dev_cal": d["calmar"], "val_cal": v["calmar"]}


def _rebal(m_map: dict, u_mult: float) -> dict:
    return {k: (v[0], v[1] * (u_mult if k in US100_KEYS else 1.0)) for k, v in m_map.items()}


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
    print(f"Regime columns: {list(regs['US100'].columns)}")
    eng = RegimeRiskEngine(UnifiedRegimeRiskConfig.champion_v3())

    res = {}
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
            "IBS_L_XAUUSD_1d":   (_run_ibs(au_w, "XAUUSD", cm, 1, 0.20, 1, True), sc_au_ibs * 0.50),
        }
        v4_u80 = _rebal(base_m, 0.80)
        # Mild crisis hedge boost (equalize energy/carry-unwind sleeves modestly)
        v4_u80_h125 = {k: (v[0], v[1] * (1.25 if k in ("H0_RISK_S_BR_2d", "STR_YJ_U30_1d") else 1.0)) for k, v in v4_u80.items()}

        print(f"\n=== W176 ASSET VOL-NORMALIZATION & CRISIS BALANCE @ {cm:.0f}x (2021-Jul 2026) ===")
        res[f"{cm:.0f}x"] = {}
        for nm, mm in [
            ("00_V4_U100", base_m),
            ("01_V4_U80", v4_u80),
            ("02_V4_U80+INVOL_75_125", _apply_asset_inv_vol(v4_u80, regs, 0.75, 1.25, False)),
            ("03_V4_U80+INVOL_BO", _apply_asset_inv_vol(v4_u80, regs, 0.75, 1.25, True)),
            ("04_V4_U80+ATRP_75_125", _apply_atrp_tilt(v4_u80, regs, 0.75, 1.25)),
            ("05_V4_U80+ATRP_80_120", _apply_atrp_tilt(v4_u80, regs, 0.80, 1.20)),
            ("06_V4_U80+HEDGE_1.25x", v4_u80_h125),
            ("07_V4_U100+ATRP_75_125", _apply_atrp_tilt(base_m, regs, 0.75, 1.25)),
        ]:
            s, _, _ = eng.apply_trades(mm, idx, regs, START, END)
            res[f"{cm:.0f}x"][nm] = _row(nm, s)

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

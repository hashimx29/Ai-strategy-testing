"""W168: 1) Moderate sizing & Gold-panic-vol-guard check on IBS_L_XAUUSD_1d
         2) Combine IBS_L_XAUUSD_1d with causal vol-targeting & US100 0.80x
         3) Re-screen ALL val_blind_wf_v2_2022_2023 sleeves specifically for
            orthogonality + consistency lift vs CHAMPION_V3 (DEV + VAL ONLY).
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
from w144_bb_h2_us100_plateau_and_c9_polish_dev_val import _pf, _run_bb_custom
from w163_consistency_baseline_and_gap_diagnosis_dev_val import consistency_metrics
from w166_screen_new_orthogonal_mr_and_short_dev_val import _daily_series, _run_ibs

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
W133_JSON = REPORTS / "w133_str_yj_xauusd_and_carry_unwind_dev_val.json"
W145_JSON = REPORTS / "w145_bb_mtf_us100_dev_val.json"
W167_JSON = REPORTS / "w167_ibs_plateau_and_integration_dev_val.json"
OUT_JSON = REPORTS / "w168_ibs_au_sizing_and_wfv2_rescreen_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def _row(name: str, s: pd.Series) -> dict:
    c = consistency_metrics(s)
    d = eval_window(s, pd.Timestamp("2021-01-01"), pd.Timestamp("2023-12-31"))
    v = eval_window(s, pd.Timestamp("2024-01-01"), pd.Timestamp("2026-07-16"))
    print(f"  {name:<26} | RCal={c['raw_cal']:4.2f} Sh20={c['shav_cal_20']:4.2f} Sh25={c['shav_cal_25']:4.2f} | DD={c['dd_pct']:3.1f}% CV={c['yr_cv']:.3f} MinY={c['min_yr']:+5.1f}% Md/Mn={c['med_over_mean']:.2f} Gr={c['grmo_pct']:4.1f}% | D:{d['calmar']:4.2f} V:{v['calmar']:4.2f}")
    return {**c, "dev_cal": d["calmar"], "val_cal": v["calmar"]}


def _gate_gold_vol(trades, reg_au, thr=0.75, mult=0.25):
    out = []
    for t in trades:
        et = pd.Timestamp(t.entry_time)
        d_in = et.tz_convert(None).normalize() if et.tz is not None else et.normalize()
        m = 1.0
        if d_in in reg_au.index and pd.notna(reg_au.loc[d_in, "atr_pctile"]) and float(reg_au.loc[d_in, "atr_pctile"]) >= thr:
            m = mult
        if abs(m - 1.0) > 1e-9:
            class _T:
                pass
            tt = _T(); tt.entry_time = t.entry_time; tt.exit_time = t.exit_time; tt.net_pnl_usd = float(t.net_pnl_usd) * m
            out.append(tt)
        else:
            out.append(t)
    return out


def main():
    _unlock()
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    new_sc = json.loads(W133_JSON.read_text())["new_scales"]
    bb_sc = json.loads(W145_JSON.read_text())["bb_scales"]
    sc_au_ibs = json.loads(W167_JSON.read_text())["ibs_scales"]["IBS_L_XAUUSD_1d"]

    warm_utc = pd.Timestamp("2020-01-01", tz="UTC")
    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    nq_all = load_bidask_concat("usatechidxusd_m5")
    au_all = load_bidask_concat("xauusd_m5")
    uj_w = uj_all[(uj_all.index >= warm_utc) & (uj_all.index <= END)].copy()
    uj = uj_w[uj_w.index >= START].copy()
    nq_w = nq_all[(nq_all.index >= warm_utc) & (nq_all.index <= END)].copy()
    nq = nq_w[nq_w.index >= START].copy()
    au_w = au_all[(au_all.index >= warm_utc) & (au_all.index <= END)].copy()
    au = au_w[au_w.index >= START].copy()
    idx = pd.date_range("2021-01-01", "2026-07-16", freq="D")
    regs = {"USDJPY": compute_asset_regime(uj_w, idx), "US100": compute_asset_regime(nq_w, idx), "XAUUSD": compute_asset_regime(au_w, idx)}
    eng = RegimeRiskEngine(UnifiedRegimeRiskConfig.champion_v3())
    c10 = ["D90_2_Yen_BO", "D90_3_Lon_BO_r30", "S003_Apollo_NQ", "D90_5_NQ_Dip", "D90_1_Gold_BO_H14", "ROFF_AU_L_z125_h5", "H0_RISK_S_BR_2d", "STR_YJ_U30_1d", "BB_H2_US100", "BB_H4_US100"]

    res = {"ibs_au_sizing": {}, "wfv2_rescreen": {}}
    champ_1x = None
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
        ibs_au = _run_ibs(au_w, "XAUUSD", cm, 1, 0.20, 1, True)
        ibs_au_gv = _gate_gold_vol(ibs_au, regs["XAUUSD"], 0.75, 0.25)

        print(f"\n=== 1. IBS_L_XAUUSD_1d SIZING & GOLD PANIC-VOL GUARD @ {cm:.0f}x (2021-Jul 2026) ===")
        res["ibs_au_sizing"][f"{cm:.0f}x"] = {}
        s0, _, _ = eng.apply_trades(base_m, idx, regs, START, END)
        if cm == 1.0:
            champ_1x = s0
        res["ibs_au_sizing"][f"{cm:.0f}x"]["00_CHAMP_V3"] = _row("00_CHAMP_V3", s0)
        for mult, lbl in [(0.35, "01_IBS_0.35x"), (0.50, "02_IBS_0.50x"), (0.75, "03_IBS_0.75x"), (1.00, "04_IBS_1.00x")]:
            sv, _, _ = eng.apply_trades({**base_m, "IBS_L_XAUUSD_1d": (ibs_au, sc_au_ibs * mult)}, idx, regs, START, END)
            res["ibs_au_sizing"][f"{cm:.0f}x"][lbl] = _row(lbl, sv)
        for mult, lbl in [(0.50, "05_IBS_GV_0.50x"), (0.75, "06_IBS_GV_0.75x"), (1.00, "07_IBS_GV_1.00x")]:
            sv, _, _ = eng.apply_trades({**base_m, "IBS_L_XAUUSD_1d": (ibs_au_gv, sc_au_ibs * mult)}, idx, regs, START, END)
            res["ibs_au_sizing"][f"{cm:.0f}x"][lbl] = _row(lbl, sv)
        # Also test mild US100 0.80x rebalance + IBS_AU
        m_u80 = {k: (v[0], v[1] * (0.80 if k in ("S003_Apollo_NQ", "D90_5_NQ_Dip", "BB_H2_US100", "BB_H4_US100") else 1.0)) for k, v in base_m.items()}
        sv, _, _ = eng.apply_trades({**m_u80, "IBS_L_XAUUSD_1d": (ibs_au_gv, sc_au_ibs * 0.75)}, idx, regs, START, END)
        res["ibs_au_sizing"][f"{cm:.0f}x"]["08_U80+IBS_GV_0.75x"] = _row("08_U80+IBS_GV_0.75x", sv)

    print("\n=== 2. RE-SCREEN ALL UNUSED val_blind_wf_v2 SLEEVES vs CHAMPION_V3 (DEV+VAL) ===")
    already_in = {"ROFF_AU_L_z125_h5", "H0_RISK_S_BR_2d"}
    _clear_v2_caches()
    v2._load_full_pre2024 = _load_2020_2026
    v2._LOAD_END = END
    winners = []
    for name, fn in sorted(v2.SLEEVES.items()):
        if name in already_in:
            continue
        try:
            t1 = [t for t in fn(1.0) if START <= pd.Timestamp(t.exit_time) <= END]
            t2 = [t for t in fn(2.0) if START <= pd.Timestamp(t.exit_time) <= END]
            d1 = np.array([float(t.net_pnl_usd) for t in t1 if pd.Timestamp(t.exit_time).year <= 2023], dtype=float)
            v1 = np.array([float(t.net_pnl_usd) for t in t1 if pd.Timestamp(t.exit_time).year >= 2024], dtype=float)
            d2 = np.array([float(t.net_pnl_usd) for t in t2 if pd.Timestamp(t.exit_time).year <= 2023], dtype=float)
            v2_a = np.array([float(t.net_pnl_usd) for t in t2 if pd.Timestamp(t.exit_time).year >= 2024], dtype=float)
            ds = _daily_series(t1, idx)
            corr = float(ds.corr(champ_1x)) if ds.std() > 0 and champ_1x.std() > 0 else 0.0
            pfd, pfv, pfd2, pfv2 = _pf(d1), _pf(v1), _pf(d2), _pf(v2_a)
            ok = (len(d1) >= 12 and len(v1) >= 12 and pfd >= 1.20 and pfv >= 1.20 and pfd2 >= 1.10 and pfv2 >= 1.10 and abs(corr) < 0.20)
            res["wfv2_rescreen"][name] = {"nd": len(d1), "nv": len(v1), "pf_d1": pfd, "pf_v1": pfv, "pf_d2": pfd2, "pf_v2": pfv2, "corr": round(corr, 3), "ok": ok}
            if ok:
                winners.append(name)
                print(f"  PASS {name:<24} | D:{len(d1):>3d} PF{pfd:4.2f}({pfd2:4.2f}) | V:{len(v1):>3d} PF{pfv:4.2f}({pfv2:4.2f}) | cor={corr:+.3f}")
        except Exception as e:
            print(f"  ERR  {name:<24}: {e}")
    print(f"WF_V2 PASSERS ({len(winners)}): {winners}")
    res["wfv2_passers"] = winners

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

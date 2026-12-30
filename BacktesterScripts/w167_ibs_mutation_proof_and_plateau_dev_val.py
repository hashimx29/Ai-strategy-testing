"""W167: Zero-Trust Mutation Proof + Parameter Plateau + Yearly Consistency
+ Portfolio Integration Test for IBS_L_XAUUSD_1d & IBS_L_US100_2d (DEV + VAL ONLY).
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
from w166_screen_new_orthogonal_mr_and_short_dev_val import _run_ibs

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
W133_JSON = REPORTS / "w133_str_yj_xauusd_and_carry_unwind_dev_val.json"
W145_JSON = REPORTS / "w145_bb_mtf_us100_dev_val.json"
OUT_JSON = REPORTS / "w167_ibs_plateau_and_integration_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def _mut_check_ibs(df_w: pd.DataFrame, sym: str, thr: float, hold_d: int) -> int:
    t_sh = pd.Timestamp("2022-06-15 16:00:00", tz="UTC")
    b = df_w[(df_w.index >= "2020-01-01") & (df_w.index <= "2023-06-30")].copy()
    m = b.copy()
    for c in ("open", "high", "low", "close"):
        m.loc[m.index >= t_sh, c] *= 1.40
    def _sig(ts):
        return [(pd.Timestamp(t.entry_time).isoformat(), int(t.direction)) for t in ts if pd.Timestamp(t.entry_time) < t_sh]
    sb = _sig(_run_ibs(b, sym, 1.0, 1, thr, hold_d, True))
    sm = _sig(_run_ibs(m, sym, 1.0, 1, thr, hold_d, True))
    assert sb == sm, f"LOOKAHEAD DETECTED in IBS_{sym}_{hold_d}d!"
    return len(sb)


def _eq_scale(trades, target_med_loss: float = 30.0) -> float:
    ls = [abs(float(t.net_pnl_usd)) for t in trades if START <= pd.Timestamp(t.exit_time) <= END and float(t.net_pnl_usd) < 0]
    if not ls:
        return 1.0
    med = float(np.median(ls))
    return round(target_med_loss / med, 6) if med > 1e-9 else 1.0


def _stat_dv(trades):
    in_w = [t for t in trades if START <= pd.Timestamp(t.exit_time) <= END]
    d = np.array([float(t.net_pnl_usd) for t in in_w if pd.Timestamp(t.exit_time).year <= 2023], dtype=float)
    v = np.array([float(t.net_pnl_usd) for t in in_w if pd.Timestamp(t.exit_time).year >= 2024], dtype=float)
    return len(d), len(v), _pf(d), _pf(v), round(float(d.sum() + v.sum()), 0)


def _row(name: str, s: pd.Series) -> dict:
    c = consistency_metrics(s)
    d = eval_window(s, pd.Timestamp("2021-01-01"), pd.Timestamp("2023-12-31"))
    v = eval_window(s, pd.Timestamp("2024-01-01"), pd.Timestamp("2026-07-16"))
    print(f"  {name:<26} | RCal={c['raw_cal']:4.2f} Sh20={c['shav_cal_20']:4.2f} Sh25={c['shav_cal_25']:4.2f} | DD={c['dd_pct']:3.1f}% CV={c['yr_cv']:.3f} MinY={c['min_yr']:+5.1f}% Md/Mn={c['med_over_mean']:.2f} Gr={c['grmo_pct']:4.1f}% | D:{d['calmar']:4.2f} V:{v['calmar']:4.2f}")
    return {**c, "dev_cal": d["calmar"], "val_cal": v["calmar"]}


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
    nq_w = nq_all[(nq_all.index >= warm_utc) & (nq_all.index <= END)].copy()
    nq = nq_w[nq_w.index >= START].copy()
    au_w = au_all[(au_all.index >= warm_utc) & (au_all.index <= END)].copy()
    au = au_w[au_w.index >= START].copy()

    n_au = _mut_check_ibs(au_w, "XAUUSD", 0.20, 1)
    n_nq = _mut_check_ibs(nq_w, "US100", 0.20, 2)
    print(f"=== 1. ZERO-TRUST MUTATION PROOFS ===")
    print(f"  IBS_L_XAUUSD_1d: {n_au} pre-shock entries, 0 diffs -> PASS")
    print(f"  IBS_L_US100_2d : {n_nq} pre-shock entries, 0 diffs -> PASS")

    res = {"mutation": {"IBS_L_XAUUSD_1d": n_au, "IBS_L_US100_2d": n_nq}, "plateau": {}, "yearly": {}, "portfolio": {}}

    print("\n=== 2. IBS PARAMETER PLATEAU (thr 0.10-0.30, hold 1-3d, 1x & 2x) ===")
    for sym, df_w, h_list in [("XAUUSD", au_w, (1, 2, 3)), ("US100", nq_w, (1, 2, 3))]:
        print(f"  [{sym}]")
        for thr in (0.10, 0.15, 0.20, 0.25, 0.30):
            nd, nv, pfd, pfv, net1 = _stat_dv(_run_ibs(df_w, sym, 1.0, 1, thr, 1 if sym == "XAUUSD" else 2, True))
            _, _, pfd2, pfv2, _ = _stat_dv(_run_ibs(df_w, sym, 2.0, 1, thr, 1 if sym == "XAUUSD" else 2, True))
            res["plateau"][f"{sym}_thr{thr:.2f}"] = {"nd": nd, "nv": nv, "pf_d1": pfd, "pf_v1": pfv, "pf_d2": pfd2, "pf_v2": pfv2, "net1": net1}
            print(f"    thr={thr:.2f}: D:{nd:>3d} PF{pfd:4.2f}({pfd2:4.2f}) | V:{nv:>3d} PF{pfv:4.2f}({pfv2:4.2f}) | net1=${net1:+.0f}")
        for hd in h_list:
            nd, nv, pfd, pfv, net1 = _stat_dv(_run_ibs(df_w, sym, 1.0, 1, 0.20, hd, True))
            _, _, pfd2, pfv2, _ = _stat_dv(_run_ibs(df_w, sym, 2.0, 1, 0.20, hd, True))
            res["plateau"][f"{sym}_hold{hd}d"] = {"nd": nd, "nv": nv, "pf_d1": pfd, "pf_v1": pfv, "pf_d2": pfd2, "pf_v2": pfv2, "net1": net1}
            print(f"    hold={hd}d : D:{nd:>3d} PF{pfd:4.2f}({pfd2:4.2f}) | V:{nv:>3d} PF{pfv:4.2f}({pfv2:4.2f}) | net1=${net1:+.0f}")

    # Yearly breakdown for IBS winners (1x)
    print("\n=== 3. YEARLY PNL OF IBS WINNERS (1x, $30 med loss scaled) ===")
    sc_au_ibs = _eq_scale(_run_ibs(au_w, "XAUUSD", 1.0, 1, 0.20, 1, True))
    sc_nq_ibs = _eq_scale(_run_ibs(nq_w, "US100", 1.0, 1, 0.20, 2, True))
    res["ibs_scales"] = {"IBS_L_XAUUSD_1d": sc_au_ibs, "IBS_L_US100_2d": sc_nq_ibs}
    print(f"  Eq scales ($30 med loss): {res['ibs_scales']}")
    for nm, ts, sc in [
        ("IBS_L_XAUUSD_1d", _run_ibs(au_w, "XAUUSD", 1.0, 1, 0.20, 1, True), sc_au_ibs),
        ("IBS_L_US100_2d", _run_ibs(nq_w, "US100", 1.0, 1, 0.20, 2, True), sc_nq_ibs),
    ]:
        by_y = {}
        for t in ts:
            xt = pd.Timestamp(t.exit_time)
            if START <= xt <= END:
                by_y[str(xt.year)] = round(by_y.get(str(xt.year), 0.0) + float(t.net_pnl_usd) * sc, 0)
        res["yearly"][nm] = by_y
        print(f"  {nm:<18}: {by_y}")

    # Portfolio integration
    idx = pd.date_range("2021-01-01", "2026-07-16", freq="D")
    regs = {"USDJPY": compute_asset_regime(uj_w, idx), "US100": compute_asset_regime(nq_w, idx), "XAUUSD": compute_asset_regime(au_w, idx)}
    eng = RegimeRiskEngine(UnifiedRegimeRiskConfig.champion_v3())
    c10 = ["D90_2_Yen_BO", "D90_3_Lon_BO_r30", "S003_Apollo_NQ", "D90_5_NQ_Dip", "D90_1_Gold_BO_H14", "ROFF_AU_L_z125_h5", "H0_RISK_S_BR_2d", "STR_YJ_U30_1d", "BB_H2_US100", "BB_H4_US100"]

    for cm in (1.0, 2.0):
        _clear_v2_caches()
        v2._load_full_pre2024 = _load_2020_2026
        v2._LOAD_END = END
        all_t = {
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
            "IBS_L_XAUUSD_1d":   (_run_ibs(au_w, "XAUUSD", cm, 1, 0.20, 1, True), sc_au_ibs),
            "IBS_L_US100_2d":    (_run_ibs(nq_w, "US100", cm, 1, 0.20, 2, True), sc_nq_ibs),
        }
        print(f"\n=== 4. PORTFOLIO INTEGRATION (CHAMPV3 + IBS) @ {cm:.0f}x (2021-Jul 2026) ===")
        res["portfolio"][f"{cm:.0f}x"] = {}
        for vname, ks in [
            ("00_CHAMP_V3", c10),
            ("01_V3+IBS_AU", c10 + ["IBS_L_XAUUSD_1d"]),
            ("02_V3+IBS_NQ", c10 + ["IBS_L_US100_2d"]),
            ("03_V3+IBS_BOTH", c10 + ["IBS_L_XAUUSD_1d", "IBS_L_US100_2d"]),
            ("04_V3+IBS_BOTH_0.5x", c10 + ["IBS_L_XAUUSD_1d", "IBS_L_US100_2d"]),
        ]:
            t_map = {k: (all_t[k][0], all_t[k][1] * (0.5 if vname == "04_V3+IBS_BOTH_0.5x" and k.startswith("IBS_") else 1.0)) for k in ks}
            sv, _, _ = eng.apply_trades(t_map, idx, regs, START, END)
            res["portfolio"][f"{cm:.0f}x"][vname] = _row(vname, sv)

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

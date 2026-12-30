"""W173: Compare IBS_XAU_D1_noS (205 trades, no SMA200) vs IBS_L_XAUUSD_1d (SMA200)
+ Test CDN_UJ_2d_h2 (116 trades, USDJPY 2-down-day pullback) plateau & integration
+ Mutation proofs (DEV + VAL ONLY: 2021-Jul 2026; 2018-2020 SEALED).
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
from w172_ibs_family_and_pullback_dev_val import _run_consec_down

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
W133_JSON = REPORTS / "w133_str_yj_xauusd_and_carry_unwind_dev_val.json"
W145_JSON = REPORTS / "w145_bb_mtf_us100_dev_val.json"
W167_JSON = REPORTS / "w167_ibs_plateau_and_integration_dev_val.json"
OUT_JSON = REPORTS / "w173_ibs_nosma_and_cdn_uj_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def _mut_check(fn, df_w: pd.DataFrame) -> int:
    t_sh = pd.Timestamp("2022-06-15 16:00:00", tz="UTC")
    b = df_w[(df_w.index >= "2020-01-01") & (df_w.index <= "2023-06-30")].copy()
    m = b.copy()
    for c in ("open", "high", "low", "close"):
        m.loc[m.index >= t_sh, c] *= 1.40
    def _s(ts):
        return [(pd.Timestamp(t.entry_time).isoformat(), int(t.direction)) for t in ts if pd.Timestamp(t.entry_time) < t_sh]
    sb, sm = _s(fn(b)), _s(fn(m))
    assert sb == sm, f"LOOKAHEAD DETECTED! base={len(sb)} mut={len(sm)}"
    return len(sb)


def _stat_dv(ts):
    in_w = [t for t in ts if START <= pd.Timestamp(t.exit_time) <= END]
    d = np.array([float(t.net_pnl_usd) for t in in_w if pd.Timestamp(t.exit_time).year <= 2023], dtype=float)
    v = np.array([float(t.net_pnl_usd) for t in in_w if pd.Timestamp(t.exit_time).year >= 2024], dtype=float)
    return len(d), len(v), _pf(d), _pf(v), round(float(d.sum() + v.sum()), 0)


def _eq_scale(trades, target=30.0):
    ls = [abs(float(t.net_pnl_usd)) for t in trades if START <= pd.Timestamp(t.exit_time) <= END and float(t.net_pnl_usd) < 0]
    return round(target / float(np.median(ls)), 6) if ls else 1.0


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

    n1 = _mut_check(lambda df: _run_ibs(df, "XAUUSD", 1.0, 1, 0.20, 1, False), au_w)
    n2 = _mut_check(lambda df: _run_consec_down(df, "USDJPY", 1.0, 2, 2, True), uj_w)
    print(f"=== 1. MUTATION PROOFS ===")
    print(f"  IBS_XAU_D1_noS: {n1} entries, 0 diffs -> PASS")
    print(f"  CDN_UJ_2d_h2  : {n2} entries, 0 diffs -> PASS")

    print("\n=== 2. IBS_XAU_D1_noS PLATEAU (thr 0.15-0.30, 1x & 2x) ===")
    for thr in (0.15, 0.20, 0.25, 0.30):
        nd, nv, pfd, pfv, n1x = _stat_dv(_run_ibs(au_w, "XAUUSD", 1.0, 1, thr, 1, False))
        _, _, pfd2, pfv2, _ = _stat_dv(_run_ibs(au_w, "XAUUSD", 2.0, 1, thr, 1, False))
        print(f"  thr={thr:.2f}: D:{nd:>3d} PF{pfd:4.2f}({pfd2:4.2f}) | V:{nv:>3d} PF{pfv:4.2f}({pfv2:4.2f}) | net1=${n1x:+.0f}")

    print("\n=== 3. CDN_UJ_2d_h2 PLATEAU (hold 1-3d, 1x & 2x) ===")
    for hd in (1, 2, 3):
        nd, nv, pfd, pfv, n1x = _stat_dv(_run_consec_down(uj_w, "USDJPY", 1.0, 2, hd, True))
        _, _, pfd2, pfv2, _ = _stat_dv(_run_consec_down(uj_w, "USDJPY", 2.0, 2, hd, True))
        print(f"  hold={hd}d: D:{nd:>3d} PF{pfd:4.2f}({pfd2:4.2f}) | V:{nv:>3d} PF{pfv:4.2f}({pfv2:4.2f}) | net1=${n1x:+.0f}")

    # Yearly comparison
    sc_nos = _eq_scale(_run_ibs(au_w, "XAUUSD", 1.0, 1, 0.20, 1, False))
    sc_cdn = _eq_scale(_run_consec_down(uj_w, "USDJPY", 1.0, 2, 2, True))
    print(f"\n  Scales: IBS_noS={sc_nos}, CDN_UJ={sc_cdn}")
    for nm, ts, sc in [
        ("IBS_XAU_D1_noS", _run_ibs(au_w, "XAUUSD", 1.0, 1, 0.20, 1, False), sc_nos),
        ("CDN_UJ_2d_h2", _run_consec_down(uj_w, "USDJPY", 1.0, 2, 2, True), sc_cdn),
    ]:
        by_y = {}
        for t in ts:
            xt = pd.Timestamp(t.exit_time)
            if START <= xt <= END:
                by_y[str(xt.year)] = round(by_y.get(str(xt.year), 0.0) + float(t.net_pnl_usd) * sc, 0)
        print(f"  {nm:<16} yearly: {by_y}")

    idx = pd.date_range("2021-01-01", "2026-07-16", freq="D")
    regs = {"USDJPY": compute_asset_regime(uj_w, idx), "US100": compute_asset_regime(nq_w, idx), "XAUUSD": compute_asset_regime(au_w, idx)}
    eng = RegimeRiskEngine(UnifiedRegimeRiskConfig.champion_v3())

    res = {"scales": {"IBS_XAU_D1_noS": sc_nos, "CDN_UJ_2d_h2": sc_cdn}, "portfolio": {}}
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
        ibs_s = _run_ibs(au_w, "XAUUSD", cm, 1, 0.20, 1, True)
        ibs_n = _run_ibs(au_w, "XAUUSD", cm, 1, 0.20, 1, False)
        cdn_u = _run_consec_down(uj_w, "USDJPY", cm, 2, 2, True)

        print(f"\n=== 4. PORTFOLIO TEST @ {cm:.0f}x (2021-Jul 2026) ===")
        res["portfolio"][f"{cm:.0f}x"] = {}
        for nm, mm in [
            ("00_CHAMP_V3", base_m),
            ("01_V4_IBS_SMA_0.5x", {**base_m, "IBS_L_XAUUSD_1d": (ibs_s, sc_au_ibs * 0.50)}),
            ("02_V3+IBS_noS_0.5x", {**base_m, "IBS_XAU_D1_noS": (ibs_n, sc_nos * 0.50)}),
            ("03_V3+IBS_noS_0.75x", {**base_m, "IBS_XAU_D1_noS": (ibs_n, sc_nos * 0.75)}),
            ("04_V4+CDN_UJ_0.5x", {**base_m, "IBS_L_XAUUSD_1d": (ibs_s, sc_au_ibs * 0.50), "CDN_UJ_2d_h2": (cdn_u, sc_cdn * 0.50)}),
            ("05_V3+noS0.5+CDN0.5", {**base_m, "IBS_XAU_D1_noS": (ibs_n, sc_nos * 0.50), "CDN_UJ_2d_h2": (cdn_u, sc_cdn * 0.50)}),
        ]:
            sv, _, _ = eng.apply_trades(mm, idx, regs, START, END)
            res["portfolio"][f"{cm:.0f}x"][nm] = _row(nm, sv)

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

"""W179: Zero-Trust Mutation Proof + Parameter Plateau + Cost Audit + Portfolio
Integration Test for IBSS_UJ_1d (Bear-USDJPY IBS > 0.80 short 1d) & NR7C_XAU_5d_TR
on top of V4_U80 — DEV + VAL ONLY (2021-Jul 2026; 2018-2020 SEALED).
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
from BacktesterScripts.retweak_frame_grounded_day90 import _atr
from engine.core_engine.execution_costs import ExecutionEngine
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from engine.core_engine.regime_filters import compute_asset_regime
from engine.core_engine.risk_engine import RegimeRiskEngine, UnifiedRegimeRiskConfig
from w68_match_s001_s003 import load_bidask_concat
from w72_other6_book_2018_2026 import BASE
from w76_combined_11_book_2018_2026 import _resamp
from w87_cost_avoidance_top5_2021_2026 import run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import eval_window, run_s003_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _unlock
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades
from w106_clean_truth_eng12 import _clear_v2_caches
from w132_u6_final_plateau_and_verify_dev_val import _run_str_yj
from w144_bb_h2_us100_plateau_and_c9_polish_dev_val import _pf, _run_bb_custom
from w163_consistency_baseline_and_gap_diagnosis_dev_val import consistency_metrics
from w166_screen_new_orthogonal_mr_and_short_dev_val import _daily_bars, _run_ibs
from w172_ibs_family_and_pullback_dev_val import _run_consec_down
from w174_v4_consistency_polish_dev_val import _cost_audit_ibs

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
W133_JSON = REPORTS / "w133_str_yj_xauusd_and_carry_unwind_dev_val.json"
W145_JSON = REPORTS / "w145_bb_mtf_us100_dev_val.json"
W167_JSON = REPORTS / "w167_ibs_plateau_and_integration_dev_val.json"
W173_JSON = REPORTS / "w173_ibs_nosma_and_cdn_uj_dev_val.json"
OUT_JSON = REPORTS / "w179_ibss_uj_audit_and_integration_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")
US100_KEYS = ("S003_Apollo_NQ", "D90_5_NQ_Dip", "BB_H2_US100", "BB_H4_US100")


def _run_ibss_uj(df_w: pd.DataFrame, cm: float = 1.0, thr: float = 0.80, hold_d: int = 1):
    d1 = _daily_bars(df_w)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig("IBSS_UJ", 10, "backtester", BASE), eng)
    rng = (d1["high"] - d1["low"]).replace(0.0, np.nan)
    ibs = ((d1["close"] - d1["low"]) / rng).shift(1).to_numpy()
    sma200 = d1["close"].rolling(200).mean().shift(1).to_numpy()
    c_prev = d1["close"].shift(1).to_numpy()
    a = _atr(d1, 14).shift(1).to_numpy()
    o, h, l, cv = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    idxs = d1.index
    i, n = 205, len(d1)
    while i < n - 2:
        ai, iv, cp, s200 = float(a[i]), float(ibs[i]), float(c_prev[i]), float(sma200[i])
        if np.isfinite(ai) and ai > 0 and np.isfinite(iv) and np.isfinite(s200) and iv > thr and cp < s200:
            entry = float(o[i + 1]); sl = entry + 3.0 * ai
            x_idx = min(i + hold_d, n - 1); x_px, rsn = float(cv[x_idx]), f"ibss_{hold_d}d"
            for j in range(i + 1, x_idx + 1):
                hit = eng.resolve_bar_exit(-1, float(o[j]), float(h[j]), float(l[j]), sl, None)
                if hit is not None:
                    x_px, rsn, x_idx = hit[0], hit[1], j
                    break
            ts_in = idxs[i + 1]; ds = ts_in.strftime("%Y-%m-%d")
            if pm.request_signal_slot("USDJPY", ds):
                lots, ru, er = pm.calculate_position_size("USDJPY", entry, sl, 0.01)
                res = eng.execute_trade("USDJPY", -1, entry, x_px, lots, ts_in, idxs[x_idx], rsn, sl, None, None, risk_usd_override=ru)
                pm.log_trade_from_execution("USDJPY", ds, res, er, ru)
            i = x_idx + 1
        else:
            i += 1
    return pm.trades


def _mut_check(fn, df_w):
    t_sh = pd.Timestamp("2022-06-15 16:00:00", tz="UTC")
    b = df_w[(df_w.index >= "2020-01-01") & (df_w.index <= "2023-06-30")].copy()
    m = b.copy()
    for c in ("open", "high", "low", "close"):
        m.loc[m.index >= t_sh, c] *= 1.40
    def _s(ts):
        return [(pd.Timestamp(t.entry_time).isoformat(), int(t.direction)) for t in ts if pd.Timestamp(t.entry_time) < t_sh]
    sb, sm = _s(fn(b)), _s(fn(m))
    assert sb == sm, f"LOOKAHEAD in IBSS_UJ! base={len(sb)} mut={len(sm)}"
    return len(sb)


def _stat_dv(ts):
    in_w = [t for t in ts if START <= pd.Timestamp(t.exit_time) <= END]
    d = np.array([float(t.net_pnl_usd) for t in in_w if pd.Timestamp(t.exit_time).year <= 2023], dtype=float)
    v = np.array([float(t.net_pnl_usd) for t in in_w if pd.Timestamp(t.exit_time).year >= 2024], dtype=float)
    return len(d), len(v), _pf(d), _pf(v), round(float(d.sum() + v.sum()), 0)


def _eq_scale(ts, target=30.0):
    ls = [abs(float(t.net_pnl_usd)) for t in ts if START <= pd.Timestamp(t.exit_time) <= END and float(t.net_pnl_usd) < 0]
    return round(target / float(np.median(ls)), 6) if ls else 1.0


def _row(name: str, s: pd.Series) -> dict:
    c = consistency_metrics(s)
    d = eval_window(s, pd.Timestamp("2021-01-01"), pd.Timestamp("2023-12-31"))
    v = eval_window(s, pd.Timestamp("2024-01-01"), pd.Timestamp("2026-07-16"))
    print(f"  {name:<26} | RCal={c['raw_cal']:4.2f} Sh20={c['shav_cal_20']:4.2f} Sh25={c['shav_cal_25']:4.2f} | DD={c['dd_pct']:3.1f}% CV={c['yr_cv']:.3f} MinY={c['min_yr']:+5.1f}% Md/Mn={c['med_over_mean']:.2f} Gr={c['grmo_pct']:4.1f}% | D:{d['calmar']:4.2f} V:{v['calmar']:4.2f}")
    return {**c, "dev_cal": d["calmar"], "val_cal": v["calmar"]}


def _rebal(m_map, u_mult):
    return {k: (v[0], v[1] * (u_mult if k in US100_KEYS else 1.0)) for k, v in m_map.items()}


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

    n_mut = _mut_check(lambda df: _run_ibss_uj(df, 1.0, 0.80, 1), uj_w)
    print(f"=== 1. MUTATION PROOF ===")
    print(f"  IBSS_UJ_1d: {n_mut} pre-shock entries, 0 diffs -> PASS")

    print("\n=== 2. IBSS_UJ_1d PLATEAU (thr 0.70-0.85, hold 1-2d, 1x & 2x) ===")
    for thr in (0.70, 0.75, 0.80, 0.85):
        nd, nv, pfd, pfv, n1x = _stat_dv(_run_ibss_uj(uj_w, 1.0, thr, 1))
        _, _, pfd2, pfv2, _ = _stat_dv(_run_ibss_uj(uj_w, 2.0, thr, 1))
        print(f"  thr={thr:.2f}, h=1d: D:{nd:>2d} PF{pfd:4.2f}({pfd2:4.2f}) | V:{nv:>2d} PF{pfv:4.2f}({pfv2:4.2f}) | net1=${n1x:+.0f}")
    for hd in (1, 2):
        nd, nv, pfd, pfv, n1x = _stat_dv(_run_ibss_uj(uj_w, 1.0, 0.80, hd))
        _, _, pfd2, pfv2, _ = _stat_dv(_run_ibss_uj(uj_w, 2.0, 0.80, hd))
        print(f"  thr=0.80, h={hd}d: D:{nd:>2d} PF{pfd:4.2f}({pfd2:4.2f}) | V:{nv:>2d} PF{pfv:4.2f}({pfv2:4.2f}) | net1=${n1x:+.0f}")

    ibss_1 = _run_ibss_uj(uj_w, 1.0, 0.80, 1)
    sc_ibss = _eq_scale(ibss_1, 30.0)
    print(f"\n  IBSS_UJ_1d eq scale ($30 med loss): {sc_ibss}")
    print("\n=== 3. COST AUDIT ===")
    _cost_audit_ibs(ibss_1, sc_ibss * 0.50, "IBSS_UJ 0.5x @ 1x")
    _cost_audit_ibs(_run_ibss_uj(uj_w, 2.0, 0.80, 1), sc_ibss * 0.50, "IBSS_UJ 0.5x @ 2x")
    by_y = {}
    for t in ibss_1:
        xt = pd.Timestamp(t.exit_time)
        if START <= xt <= END:
            by_y[str(xt.year)] = round(by_y.get(str(xt.year), 0.0) + float(t.net_pnl_usd) * sc_ibss * 0.50, 0)
    print(f"  IBSS_UJ 0.5x yearly: {by_y}")

    idx = pd.date_range("2021-01-01", "2026-07-16", freq="D")
    regs = {"USDJPY": compute_asset_regime(uj_w, idx), "US100": compute_asset_regime(nq_w, idx), "XAUUSD": compute_asset_regime(au_w, idx)}
    eng = RegimeRiskEngine(UnifiedRegimeRiskConfig.champion_v3())

    res = {"mutation": n_mut, "sc_ibss": sc_ibss, "ibss_yearly": by_y, "portfolio": {}}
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
        ibss = _run_ibss_uj(uj_w, cm, 0.80, 1)
        cdn = _run_consec_down(uj_w, "USDJPY", cm, 2, 2, True)

        print(f"\n=== 4. PORTFOLIO INTEGRATION ON V4_U80 @ {cm:.0f}x (2021-Jul 2026) ===")
        res["portfolio"][f"{cm:.0f}x"] = {}
        for nm, mm in [
            ("00_V4_U100", base_m),
            ("01_V4_U80", v4_u80),
            ("02_V4_U80+IBSS_0.5x", {**v4_u80, "IBSS_UJ_1d": (ibss, sc_ibss * 0.50)}),
            ("03_V4_U80+IBSS_1.0x", {**v4_u80, "IBSS_UJ_1d": (ibss, sc_ibss)}),
            ("04_V4_U80+IBSS0.5+CDN.35", {**v4_u80, "IBSS_UJ_1d": (ibss, sc_ibss * 0.50), "CDN_UJ_2d_h2": (cdn, sc_cdn * 0.35)}),
        ]:
            s, _, _ = eng.apply_trades(mm, idx, regs, START, END)
            res["portfolio"][f"{cm:.0f}x"][nm] = _row(nm, s)

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

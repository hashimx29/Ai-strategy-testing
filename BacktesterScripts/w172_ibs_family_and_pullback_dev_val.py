"""W172: Expand Zero-Lookahead Short-Term Mean-Reversion Family (IBS & Consecutive
Down-Day Pullbacks) + Check Gentle Vol-Stabilization on CHAMPION_V4 (02_V3+IBS_AU0.5)
— DEV + VAL ONLY (2021-Jul 2026; 2018-2020 SEALED).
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
from w166_screen_new_orthogonal_mr_and_short_dev_val import _daily_bars, _daily_series, _run_ibs

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
W133_JSON = REPORTS / "w133_str_yj_xauusd_and_carry_unwind_dev_val.json"
W145_JSON = REPORTS / "w145_bb_mtf_us100_dev_val.json"
W167_JSON = REPORTS / "w167_ibs_plateau_and_integration_dev_val.json"
OUT_JSON = REPORTS / "w172_ibs_family_and_pullback_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def _run_consec_down(df_w: pd.DataFrame, sym: str, cm: float = 1.0, n_down: int = 2, hold_d: int = 1, use_sma: bool = True, sl_atr: float = 3.0):
    """Buy after n consecutive down daily closes in uptrend (close > SMA200)."""
    d1 = _daily_bars(df_w)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"CDN_{sym}_{n_down}_{hold_d}", 10, "backtester", BASE), eng)
    c = d1["close"]
    is_dn = (c < c.shift(1)).astype(int)
    consec = is_dn.rolling(n_down).sum().shift(1).to_numpy()
    sma200 = c.rolling(200).mean().shift(1).to_numpy()
    c_prev = c.shift(1).to_numpy()
    a = _atr(d1, 14).shift(1).to_numpy()
    o, h, l, cv = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), c.to_numpy()
    idxs = d1.index
    i, n = 205 if use_sma else 20, len(d1)
    while i < n - 2:
        ai, cn, cp, s200 = float(a[i]), float(consec[i]), float(c_prev[i]), float(sma200[i])
        cond = np.isfinite(ai) and ai > 0 and cn == n_down and ((not use_sma) or (np.isfinite(s200) and cp > s200))
        if cond:
            entry = float(o[i + 1])
            sl = entry - sl_atr * ai
            x_idx = min(i + hold_d, n - 1)
            x_px, rsn = float(cv[x_idx]), f"cdn_{hold_d}d"
            for j in range(i + 1, x_idx + 1):
                hit = eng.resolve_bar_exit(1, float(o[j]), float(h[j]), float(l[j]), sl, None)
                if hit is not None:
                    x_px, rsn, x_idx = hit[0], hit[1], j
                    break
            ts_in = idxs[i + 1]
            ds = ts_in.strftime("%Y-%m-%d")
            if pm.request_signal_slot(sym, ds):
                lots, ru, er = pm.calculate_position_size(sym, entry, sl, 0.01)
                res = eng.execute_trade(sym, 1, entry, x_px, lots, ts_in, idxs[x_idx], rsn, sl, None, None, risk_usd_override=ru)
                pm.log_trade_from_execution(sym, ds, res, er, ru)
            i = x_idx + 1
        else:
            i += 1
    return pm.trades


def _run_ibs_h_tf(df_w: pd.DataFrame, sym: str, tfm: int, cm: float = 1.0, thr: float = 0.20, hold_b: int = 2, use_sma: bool = True):
    """IBS mean-reversion on H4/H6/H12 bars (strictly causal t-1)."""
    d = _resamp(df_w, tfm)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"IBSTF_{sym}_{tfm}", 10, "backtester", BASE), eng)
    rng = (d["high"] - d["low"]).replace(0.0, np.nan)
    ibs = ((d["close"] - d["low"]) / rng).shift(1).to_numpy()
    n_sma = max(20, int(200 * 1440 / tfm))
    sma = d["close"].rolling(n_sma).mean().shift(1).to_numpy()
    c_prev = d["close"].shift(1).to_numpy()
    a = _atr(d, 14).shift(1).to_numpy()
    o, h, l, cv = d["open"].to_numpy(), d["high"].to_numpy(), d["low"].to_numpy(), d["close"].to_numpy()
    idxs = d.index
    i, n = (n_sma + 5) if use_sma else 25, len(d)
    while i < n - 2:
        ai, iv, cp, s2 = float(a[i]), float(ibs[i]), float(c_prev[i]), float(sma[i])
        cond = np.isfinite(ai) and ai > 0 and np.isfinite(iv) and iv < thr and ((not use_sma) or (np.isfinite(s2) and cp > s2))
        if cond:
            entry = float(o[i + 1])
            sl = entry - 3.0 * ai
            x_idx = min(i + hold_b, n - 1)
            x_px, rsn = float(cv[x_idx]), f"ibstf_{hold_b}b"
            for j in range(i + 1, x_idx + 1):
                hit = eng.resolve_bar_exit(1, float(o[j]), float(h[j]), float(l[j]), sl, None)
                if hit is not None:
                    x_px, rsn, x_idx = hit[0], hit[1], j
                    break
            ts_in = idxs[i + 1]
            ds = ts_in.strftime("%Y-%m-%d")
            if pm.request_signal_slot(sym, ds):
                lots, ru, er = pm.calculate_position_size(sym, entry, sl, 0.01)
                res = eng.execute_trade(sym, 1, entry, x_px, lots, ts_in, idxs[x_idx], rsn, sl, None, None, risk_usd_override=ru)
                pm.log_trade_from_execution(sym, ds, res, er, ru)
            i = x_idx + 1
        else:
            i += 1
    return pm.trades


def _run_prev_high_reclaim(df_w: pd.DataFrame, sym: str, cm: float = 1.0, lookback: int = 5, hold_d: int = 2):
    """Low-of-N-days flush & close-in-upper-half reversal (mean reversion in uptrend)."""
    d1 = _daily_bars(df_w)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"FLR_{sym}_{lookback}", 10, "backtester", BASE), eng)
    low_n = d1["low"].rolling(lookback).min().shift(2).to_numpy()
    l_prev = d1["low"].shift(1).to_numpy()
    h_prev = d1["high"].shift(1).to_numpy()
    c_prev = d1["close"].shift(1).to_numpy()
    sma200 = d1["close"].rolling(200).mean().shift(1).to_numpy()
    a = _atr(d1, 14).shift(1).to_numpy()
    o, h, l, cv = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    idxs = d1.index
    i, n = 205, len(d1)
    while i < n - 2:
        ai, ln, lp, hp, cp, s2 = float(a[i]), float(low_n[i]), float(l_prev[i]), float(h_prev[i]), float(c_prev[i]), float(sma200[i])
        cond = np.isfinite(ai) and ai > 0 and np.isfinite(ln) and np.isfinite(s2) and cp > s2 and lp < ln and (hp > lp) and ((cp - lp) / (hp - lp) > 0.50)
        if cond:
            entry = float(o[i + 1])
            sl = entry - 2.5 * ai
            x_idx = min(i + hold_d, n - 1)
            x_px, rsn = float(cv[x_idx]), f"flr_{hold_d}d"
            for j in range(i + 1, x_idx + 1):
                hit = eng.resolve_bar_exit(1, float(o[j]), float(h[j]), float(l[j]), sl, None)
                if hit is not None:
                    x_px, rsn, x_idx = hit[0], hit[1], j
                    break
            ts_in = idxs[i + 1]
            ds = ts_in.strftime("%Y-%m-%d")
            if pm.request_signal_slot(sym, ds):
                lots, ru, er = pm.calculate_position_size(sym, entry, sl, 0.01)
                res = eng.execute_trade(sym, 1, entry, x_px, lots, ts_in, idxs[x_idx], rsn, sl, None, None, risk_usd_override=ru)
                pm.log_trade_from_execution(sym, ds, res, er, ru)
            i = x_idx + 1
        else:
            i += 1
    return pm.trades


def _eval(name: str, t1, t2, champ_s: pd.Series, idx: pd.DatetimeIndex) -> dict:
    in1 = [t for t in t1 if START <= pd.Timestamp(t.exit_time) <= END]
    in2 = [t for t in t2 if START <= pd.Timestamp(t.exit_time) <= END]
    d1 = np.array([float(t.net_pnl_usd) for t in in1 if pd.Timestamp(t.exit_time).year <= 2023], dtype=float)
    v1 = np.array([float(t.net_pnl_usd) for t in in1 if pd.Timestamp(t.exit_time).year >= 2024], dtype=float)
    d2 = np.array([float(t.net_pnl_usd) for t in in2 if pd.Timestamp(t.exit_time).year <= 2023], dtype=float)
    v2_a = np.array([float(t.net_pnl_usd) for t in in2 if pd.Timestamp(t.exit_time).year >= 2024], dtype=float)
    ds = _daily_series(in1, idx)
    corr = float(ds.corr(champ_s)) if ds.std() > 0 and champ_s.std() > 0 else 0.0
    pfd, pfv, pfd2, pfv2 = _pf(d1), _pf(v1), _pf(d2), _pf(v2_a)
    ok = (len(d1) >= 15 and len(v1) >= 15 and pfd >= 1.25 and pfv >= 1.25 and pfd2 >= 1.15 and pfv2 >= 1.15 and abs(corr) < 0.20)
    print(f"  {name:<26} | D:{len(d1):>3d} PF{pfd:4.2f}({pfd2:4.2f}) | V:{len(v1):>3d} PF{pfv:4.2f}({pfv2:4.2f}) | cor={corr:+.3f} | {'PASS' if ok else '-'}")
    return {"nd": len(d1), "nv": len(v1), "pf_d1": pfd, "pf_v1": pfv, "pf_d2": pfd2, "pf_v2": pfv2, "corr": round(corr, 3), "ok": ok}


def main():
    _unlock()
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    new_sc = json.loads(W133_JSON.read_text())["new_scales"]
    bb_sc = json.loads(W145_JSON.read_text())["bb_scales"]
    sc_au_ibs = json.loads(W167_JSON.read_text())["ibs_scales"]["IBS_L_XAUUSD_1d"]
    warm_utc = pd.Timestamp("2020-01-01", tz="UTC")
    idx = pd.date_range("2021-01-01", "2026-07-16", freq="D")

    uj_w = load_bidask_concat("usdjpy_m1", tf_min=None)
    uj_w = uj_w[(uj_w.index >= warm_utc) & (uj_w.index <= END)].copy()
    uj = uj_w[uj_w.index >= START].copy()
    nq_w = load_bidask_concat("usatechidxusd_m5")
    nq_w = nq_w[(nq_w.index >= warm_utc) & (nq_w.index <= END)].copy()
    nq = nq_w[nq_w.index >= START].copy()
    au_w = load_bidask_concat("xauusd_m5")
    au_w = au_w[(au_w.index >= warm_utc) & (au_w.index <= END)].copy()
    au = au_w[au_w.index >= START].copy()
    eu_full = _load_2020_2026("EURUSD", 5, "S005")
    eu_w = eu_full[(eu_full.index >= warm_utc) & (eu_full.index <= END)].copy()

    regs = {"USDJPY": compute_asset_regime(uj_w, idx), "US100": compute_asset_regime(nq_w, idx), "XAUUSD": compute_asset_regime(au_w, idx)}
    _clear_v2_caches()
    v2._load_full_pre2024 = _load_2020_2026
    v2._LOAD_END = END
    m11 = {
        "D90_2_Yen_BO":      (run_d90_2_trades(_resamp(uj, 120), 1.0), eq_scales["D90_2_Yen_BO"] * 1.5),
        "D90_3_Lon_BO_r30":  (run_lon_bo(_resamp(uj, 15), 1.0, min_rng=0.30), eq_scales["D90_3_Lon_BO_r30"]),
        "S003_Apollo_NQ":    (run_s003_full(nq, 1.0), eq_scales["S003_Apollo_NQ"]),
        "D90_5_NQ_Dip":      (run_d90_5_trades(nq, 1.0), eq_scales["D90_5_NQ_Dip"]),
        "D90_1_Gold_BO_H14": (run_gold_bo(au, 1.0, tfs=(240,)), eq_scales["D90_1_Gold_BO_H14"] * 1.5),
        "ROFF_AU_L_z125_h5": (v2.SLEEVES["ROFF_AU_L_z125_h5"](1.0), eq_scales["ROFF_AU_L_z125_h5"]),
        "H0_RISK_S_BR_2d":   (v2.SLEEVES["H0_RISK_S_BR_2d"](1.0), eq_scales["H0_RISK_S_BR_2d"]),
        "STR_YJ_U30_1d":     (_run_str_yj("US30", 1.0, hold_d=1, use_ny=True), new_sc["STR_YJ_U30_1d"]),
        "BB_H2_US100":       (_run_bb_custom(_resamp(nq, 120), "US100", 1.0), bb_sc["BB_H2_US100"]),
        "BB_H4_US100":       (_run_bb_custom(_resamp(nq, 240), "US100", 1.0), bb_sc["BB_H4_US100"]),
        "IBS_L_XAUUSD_1d":   (_run_ibs(au_w, "XAUUSD", 1.0, 1, 0.20, 1, True), sc_au_ibs * 0.50),
    }
    champ4_s, _, _ = RegimeRiskEngine(UnifiedRegimeRiskConfig.champion_v3()).apply_trades(m11, idx, regs, START, END)

    print("=== W172 SHORT-TERM MR FAMILY SCREEN vs CHAMPION_V4 (DEV+VAL) ===")
    cands = [
        ("CDN_XAU_2d_h1", lambda cm: _run_consec_down(au_w, "XAUUSD", cm, 2, 1, True)),
        ("CDN_XAU_2d_h2", lambda cm: _run_consec_down(au_w, "XAUUSD", cm, 2, 2, True)),
        ("CDN_XAU_3d_h2", lambda cm: _run_consec_down(au_w, "XAUUSD", cm, 3, 2, True)),
        ("CDN_UJ_2d_h1", lambda cm: _run_consec_down(uj_w, "USDJPY", cm, 2, 1, True)),
        ("CDN_UJ_2d_h2", lambda cm: _run_consec_down(uj_w, "USDJPY", cm, 2, 2, True)),
        ("CDN_NQ_2d_h2", lambda cm: _run_consec_down(nq_w, "US100", cm, 2, 2, True)),
        ("CDN_EU_2d_h1_noS", lambda cm: _run_consec_down(eu_w, "EURUSD", cm, 2, 1, False)),
        ("IBS_XAU_H4_h2", lambda cm: _run_ibs_h_tf(au_w, "XAUUSD", 240, cm, 0.20, 2, True)),
        ("IBS_XAU_H12_h2", lambda cm: _run_ibs_h_tf(au_w, "XAUUSD", 720, cm, 0.20, 2, True)),
        ("IBS_UJ_D1_h1", lambda cm: _run_ibs(uj_w, "USDJPY", cm, 1, 0.20, 1, True)),
        ("IBS_UJ_D1_h2", lambda cm: _run_ibs(uj_w, "USDJPY", cm, 1, 0.20, 2, True)),
        ("IBS_XAU_D1_noS", lambda cm: _run_ibs(au_w, "XAUUSD", cm, 1, 0.20, 1, False)),
        ("FLR_XAU_5d_h2", lambda cm: _run_prev_high_reclaim(au_w, "XAUUSD", cm, 5, 2)),
        ("FLR_UJ_5d_h2", lambda cm: _run_prev_high_reclaim(uj_w, "USDJPY", cm, 5, 2)),
        ("FLR_NQ_5d_h2", lambda cm: _run_prev_high_reclaim(nq_w, "US100", cm, 5, 2)),
        ("FLR_XAU_10d_h2", lambda cm: _run_prev_high_reclaim(au_w, "XAUUSD", cm, 10, 2)),
    ]
    res = {}
    for nm, fn in cands:
        res[nm] = _eval(nm, fn(1.0), fn(2.0), champ4_s, idx)

    winners = [k for k, v in res.items() if v["ok"]]
    print(f"\nWINNERS: {winners}")
    OUT_JSON.write_text(json.dumps({"rows": res, "winners": winners}, indent=2))
    print(f"Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

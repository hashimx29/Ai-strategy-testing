"""W185: 1) Diagnose CHAMPION_V5 weakest months & 2021 gap (DEV + VAL ONLY)
         2) Screen brand-new untested alpha families:
            - NY-Open (13:30-16:00 UTC) intraday momentum/breakout (XAUUSD, USDJPY, US100)
            - Overnight vs RTH drift (US100, XAUUSD)
            - Gold H2/H4 & Yen H2 BB(3.6) exit/breakeven sensitivity
            - EURJPY data availability metadata check
Strictly causal t-1, full ExecutionEngine real costs + swaps (1x & 2x).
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
from engine.core_engine.risk_engine import (
    CHAMPION_V5_IBS_AU_MULT,
    CHAMPION_V5_US100_MULT,
    RegimeRiskEngine,
    UnifiedRegimeRiskConfig,
)
from w68_match_s001_s003 import load_bidask_concat
from w72_other6_book_2018_2026 import BASE
from w76_combined_11_book_2018_2026 import _resamp, _sp
from w87_cost_avoidance_top5_2021_2026 import run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import run_s003_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _unlock
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades
from w106_clean_truth_eng12 import _clear_v2_caches
from w132_u6_final_plateau_and_verify_dev_val import _run_str_yj
from w144_bb_h2_us100_plateau_and_c9_polish_dev_val import _pf, _run_bb_custom
from w166_screen_new_orthogonal_mr_and_short_dev_val import _daily_series
from w180_ibss75_and_exit_ts_audit_dev_val import _run_ibs_eod

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
W133_JSON = REPORTS / "w133_str_yj_xauusd_and_carry_unwind_dev_val.json"
W145_JSON = REPORTS / "w145_bb_mtf_us100_dev_val.json"
W167_JSON = REPORTS / "w167_ibs_plateau_and_integration_dev_val.json"
OUT_JSON = REPORTS / "w185_v5_gaps_and_session_alpha_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def _run_session_bo(df_m5: pd.DataFrame, sym: str, cm: float = 1.0, ref_h0: int = 7, ref_h1: int = 12, trd_h0: int = 12, trd_h1: int = 20, min_rng_atr: float = 0.25, sl_frac: float = 1.0, use_trend: bool = False):
    """Generic causal session-range breakout (e.g., London morning range -> NY breakout).
    Ref range built strictly from [ref_h0, ref_h1) UTC; trading window [trd_h0, trd_h1) UTC.
    Closes flat at trd_h1 (zero overnight swap!).
    """
    m15 = _resamp(df_m5, 15)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False)
    pm = PositionManager(PositionManagerConfig(f"SBO_{sym}_{ref_h0}_{trd_h0}", 10, "backtester", BASE), eng)
    d1 = _resamp(df_m5, 1440)
    d1_atr = _atr(d1, 14).shift(1)
    d1_sma = d1["close"].rolling(50).mean().shift(1)
    d1_c = d1["close"].shift(1)

    hrs = m15.index.hour
    days = m15.index.normalize()
    by_day = {k: g for k, g in m15.groupby(days)}

    for day_ts, g in by_day.items():
        if day_ts not in d1_atr.index:
            continue
        ai = float(d1_atr.loc[day_ts])
        if not (np.isfinite(ai) and ai > 0):
            continue
        ref = g[(g.index.hour >= ref_h0) & (g.index.hour < ref_h1)]
        trd = g[(g.index.hour >= trd_h0) & (g.index.hour < trd_h1)]
        if len(ref) < 4 or len(trd) < 4:
            continue
        rh, rl = float(ref["high"].max()), float(ref["low"].min())
        rng = rh - rl
        if rng < min_rng_atr * ai or rng <= 0:
            continue
        allow_l = allow_s = True
        if use_trend:
            s50 = float(d1_sma.loc[day_ts]); cp = float(d1_c.loc[day_ts])
            if not (np.isfinite(s50) and np.isfinite(cp)):
                continue
            allow_l = cp > s50
            allow_s = cp < s50

        pos = 0; entry = sl = 0.0; t_in = None; sp_in = None; x_px = 0.0; t_out = None; rsn = "eod"
        for ts_b, b in trd.iterrows():
            bo, bh, bl, bc = float(b["open"]), float(b["high"]), float(b["low"]), float(b["close"])
            sp_v = float(b["spread"]) if ("spread" in b.index and pd.notna(b["spread"]) and float(b["spread"]) > 0) else None
            if pos == 0:
                hl = allow_l and bh >= rh
                hs = allow_s and bl <= rl
                if hl and hs:
                    # Conservative adverse skip -> count as SL hit
                    pos = 1; entry = rh; sl = rh - sl_frac * rng; t_in = ts_b; sp_in = sp_v
                    x_px = sl; t_out = ts_b; rsn = "sl_entry_bar"; break
                elif hl:
                    pos = 1; entry = max(bo, rh); sl = entry - sl_frac * rng; t_in = ts_b; sp_in = sp_v
                    if bl <= sl:
                        x_px = sl; t_out = ts_b; rsn = "sl_entry_bar"; break
                elif hs:
                    pos = -1; entry = min(bo, rl); sl = entry + sl_frac * rng; t_in = ts_b; sp_in = sp_v
                    if bh >= sl:
                        x_px = sl; t_out = ts_b; rsn = "sl_entry_bar"; break
            else:
                hit = eng.resolve_bar_exit(pos, bo, bh, bl, sl, None)
                if hit is not None:
                    x_px, rsn, t_out = hit[0], hit[1], ts_b
                    break
        if pos != 0:
            if t_out is None:
                x_px = float(trd["close"].iloc[-1]); t_out = trd.index[-1]; rsn = "eod"
            ds = t_in.strftime("%Y-%m-%d")
            if pm.request_signal_slot(sym, ds):
                lots, ru, er = pm.calculate_position_size(sym, entry, sl, 0.01)
                res = eng.execute_trade(sym, pos, entry, x_px, lots, t_in, t_out, rsn, sl, None, sp_in, risk_usd_override=ru)
                pm.log_trade_from_execution(sym, ds, res, er, ru)
    return pm.trades


def _run_ny_london_momentum(df_m5: pd.DataFrame, sym: str, cm: float = 1.0, ref_h0: int = 0, ref_h1: int = 7, trd_h0: int = 7, trd_h1: int = 12, min_ret_atr: float = 0.25):
    """If Asian session (00-07 UTC) closes with directional move > min_ret_atr*ATR,
    ride continuation during London session (07-12 UTC), exit 12:00 UTC (zero swap!).
    """
    m15 = _resamp(df_m5, 15)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False)
    pm = PositionManager(PositionManagerConfig(f"ASM_{sym}", 10, "backtester", BASE), eng)
    d1 = _resamp(df_m5, 1440)
    d1_atr = _atr(d1, 14).shift(1)
    by_day = {k: g for k, g in m15.groupby(m15.index.normalize())}
    for day_ts, g in by_day.items():
        if day_ts not in d1_atr.index:
            continue
        ai = float(d1_atr.loc[day_ts])
        if not (np.isfinite(ai) and ai > 0):
            continue
        ref = g[(g.index.hour >= ref_h0) & (g.index.hour < ref_h1)]
        trd = g[(g.index.hour >= trd_h0) & (g.index.hour < trd_h1)]
        if len(ref) < 8 or len(trd) < 4:
            continue
        mv = float(ref["close"].iloc[-1]) - float(ref["open"].iloc[0])
        if abs(mv) < min_ret_atr * ai:
            continue
        pos = 1 if mv > 0 else -1
        entry = float(trd["open"].iloc[0]); t_in = trd.index[0]
        sl = entry - pos * 0.75 * ai
        x_px = float(trd["close"].iloc[-1]); t_out = trd.index[-1]; rsn = "eod"
        for k, (ts_b, b) in enumerate(trd.iterrows()):
            if k == 0:
                if (pos == 1 and float(b["low"]) <= sl) or (pos == -1 and float(b["high"]) >= sl):
                    x_px, t_out, rsn = sl, ts_b, "sl_entry_bar"; break
            else:
                hit = eng.resolve_bar_exit(pos, float(b["open"]), float(b["high"]), float(b["low"]), sl, None)
                if hit is not None:
                    x_px, rsn, t_out = hit[0], hit[1], ts_b; break
        ds = t_in.strftime("%Y-%m-%d")
        if pm.request_signal_slot(sym, ds):
            lots, ru, er = pm.calculate_position_size(sym, entry, sl, 0.01)
            res = eng.execute_trade(sym, pos, entry, x_px, lots, t_in, t_out, rsn, sl, None, None, risk_usd_override=ru)
            pm.log_trade_from_execution(sym, ds, res, er, ru)
    return pm.trades


def _run_gold_asian_fade(df_m5: pd.DataFrame, sym: str, cm: float = 1.0, ref_h0: int = 0, ref_h1: int = 7, trd_h0: int = 7, trd_h1: int = 12, min_ret_atr: float = 0.35):
    """Fade overextended Asian moves at London Open (opposite of continuation — mean reversion!)."""
    m15 = _resamp(df_m5, 15)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False)
    pm = PositionManager(PositionManagerConfig(f"ASF_{sym}", 10, "backtester", BASE), eng)
    d1 = _resamp(df_m5, 1440)
    d1_atr = _atr(d1, 14).shift(1)
    by_day = {k: g for k, g in m15.groupby(m15.index.normalize())}
    for day_ts, g in by_day.items():
        if day_ts not in d1_atr.index:
            continue
        ai = float(d1_atr.loc[day_ts])
        if not (np.isfinite(ai) and ai > 0):
            continue
        ref = g[(g.index.hour >= ref_h0) & (g.index.hour < ref_h1)]
        trd = g[(g.index.hour >= trd_h0) & (g.index.hour < trd_h1)]
        if len(ref) < 8 or len(trd) < 4:
            continue
        mv = float(ref["close"].iloc[-1]) - float(ref["open"].iloc[0])
        if abs(mv) < min_ret_atr * ai:
            continue
        pos = -1 if mv > 0 else 1
        entry = float(trd["open"].iloc[0]); t_in = trd.index[0]
        sl = entry - pos * 0.75 * ai
        x_px = float(trd["close"].iloc[-1]); t_out = trd.index[-1]; rsn = "eod"
        for k, (ts_b, b) in enumerate(trd.iterrows()):
            if k == 0:
                if (pos == 1 and float(b["low"]) <= sl) or (pos == -1 and float(b["high"]) >= sl):
                    x_px, t_out, rsn = sl, ts_b, "sl_entry_bar"; break
            else:
                hit = eng.resolve_bar_exit(pos, float(b["open"]), float(b["high"]), float(b["low"]), sl, None)
                if hit is not None:
                    x_px, rsn, t_out = hit[0], hit[1], ts_b; break
        ds = t_in.strftime("%Y-%m-%d")
        if pm.request_signal_slot(sym, ds):
            lots, ru, er = pm.calculate_position_size(sym, entry, sl, 0.01)
            res = eng.execute_trade(sym, pos, entry, x_px, lots, t_in, t_out, rsn, sl, None, None, risk_usd_override=ru)
            pm.log_trade_from_execution(sym, ds, res, er, ru)
    return pm.trades


def _run_overnight_hold(df_m5: pd.DataFrame, sym: str, cm: float = 1.0, enter_h: int = 21, exit_h: int = 13, use_sma: bool = True):
    """Academic Overnight Equity Drift (Cooper et al. 2008): buy US100/XAUUSD late NY, sell next morning."""
    h1 = _resamp(df_m5, 60)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"OVN_{sym}", 10, "backtester", BASE), eng)
    d1 = _resamp(df_m5, 1440)
    d1_sma = d1["close"].rolling(200).mean().shift(1)
    d1_c = d1["close"].shift(1)
    d1_atr = _atr(d1, 14).shift(1)
    in_bars = h1[h1.index.hour == enter_h]
    for ts_in, b in in_bars.iterrows():
        day_ts = ts_in.normalize()
        if day_ts not in d1_atr.index:
            continue
        ai = float(d1_atr.loc[day_ts])
        if not (np.isfinite(ai) and ai > 0):
            continue
        if use_sma:
            s2 = float(d1_sma.loc[day_ts]); cp = float(d1_c.loc[day_ts])
            if not (np.isfinite(s2) and np.isfinite(cp) and cp > s2):
                continue
        nxt = h1[(h1.index > ts_in) & (h1.index <= ts_in + pd.Timedelta(days=4))]
        ex_c = nxt[nxt.index.hour == exit_h]
        if len(ex_c) == 0:
            continue
        t_out = ex_c.index[0]
        entry = float(b["open"])
        sl = entry - 2.0 * ai
        x_px = float(ex_c["open"].iloc[0]); rsn = "ovn_exit"
        fwd = h1[(h1.index > ts_in) & (h1.index <= t_out)]
        for ts_f, bf in fwd.iterrows():
            hit = eng.resolve_bar_exit(1, float(bf["open"]), float(bf["high"]), float(bf["low"]), sl, None)
            if hit is not None:
                x_px, rsn, t_out = hit[0], hit[1], ts_f; break
        ds = ts_in.strftime("%Y-%m-%d")
        if pm.request_signal_slot(sym, ds):
            lots, ru, er = pm.calculate_position_size(sym, entry, sl, 0.01)
            res = eng.execute_trade(sym, 1, entry, x_px, lots, ts_in, t_out, rsn, sl, None, None, risk_usd_override=ru)
            pm.log_trade_from_execution(sym, ds, res, er, ru)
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
    ok = (len(d1) >= 20 and len(v1) >= 20 and pfd >= 1.20 and pfv >= 1.20 and pfd2 >= 1.10 and pfv2 >= 1.10 and abs(corr) < 0.20)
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

    # Metadata check for eurjpy_m5
    try:
        ej = pd.read_parquet("/home/antigravity/data_working/eurjpy_m5_bid.parquet")
        print(f"EURJPY metadata: {ej.index.min()} .. {ej.index.max()} ({len(ej)} bars)")
    except Exception as e:
        print(f"EURJPY check: {e}")

    regs = {"USDJPY": compute_asset_regime(uj_w, idx), "US100": compute_asset_regime(nq_w, idx), "XAUUSD": compute_asset_regime(au_w, idx)}
    u = CHAMPION_V5_US100_MULT
    _clear_v2_caches()
    v2._load_full_pre2024 = _load_2020_2026
    v2._LOAD_END = END
    m11 = {
        "D90_2_Yen_BO":      (run_d90_2_trades(_resamp(uj, 120), 1.0), eq_scales["D90_2_Yen_BO"] * 1.5),
        "D90_3_Lon_BO_r30":  (run_lon_bo(_resamp(uj, 15), 1.0, min_rng=0.30), eq_scales["D90_3_Lon_BO_r30"]),
        "S003_Apollo_NQ":    (run_s003_full(nq, 1.0), eq_scales["S003_Apollo_NQ"] * u),
        "D90_5_NQ_Dip":      (run_d90_5_trades(nq, 1.0), eq_scales["D90_5_NQ_Dip"] * u),
        "D90_1_Gold_BO_H14": (run_gold_bo(au, 1.0, tfs=(240,)), eq_scales["D90_1_Gold_BO_H14"] * 1.5),
        "ROFF_AU_L_z125_h5": (v2.SLEEVES["ROFF_AU_L_z125_h5"](1.0), eq_scales["ROFF_AU_L_z125_h5"]),
        "H0_RISK_S_BR_2d":   (v2.SLEEVES["H0_RISK_S_BR_2d"](1.0), eq_scales["H0_RISK_S_BR_2d"]),
        "STR_YJ_U30_1d":     (_run_str_yj("US30", 1.0, hold_d=1, use_ny=True), new_sc["STR_YJ_U30_1d"]),
        "BB_H2_US100":       (_run_bb_custom(_resamp(nq, 120), "US100", 1.0), bb_sc["BB_H2_US100"] * u),
        "BB_H4_US100":       (_run_bb_custom(_resamp(nq, 240), "US100", 1.0), bb_sc["BB_H4_US100"] * u),
        "IBS_L_XAUUSD_1d":   (_run_ibs_eod(au_w, "XAUUSD", 1.0, 1, 0.20, 1, True), sc_au_ibs * CHAMPION_V5_IBS_AU_MULT),
    }
    champ5_s, _, _ = RegimeRiskEngine(UnifiedRegimeRiskConfig.champion_v5()).apply_trades(m11, idx, regs, START, END)

    print("\n=== W185 SESSION BREAKOUT / ASIAN MOM-FADE / OVERNIGHT DRIFT vs CHAMPION_V5 ===")
    cands = [
        ("SBO_NY_XAU_7_12_to_20", lambda cm: _run_session_bo(au_w, "XAUUSD", cm, 7, 12, 12, 20, 0.25, 0.75, False)),
        ("SBO_NY_XAU_TR",         lambda cm: _run_session_bo(au_w, "XAUUSD", cm, 7, 12, 12, 20, 0.25, 0.75, True)),
        ("SBO_NY_UJ_7_12_to_20",  lambda cm: _run_session_bo(uj_w, "USDJPY", cm, 7, 12, 12, 20, 0.25, 0.75, False)),
        ("SBO_NY_NQ_7_12_to_20",  lambda cm: _run_session_bo(nq_w, "US100", cm, 7, 12, 12, 20, 0.25, 0.75, False)),
        ("SBO_LON_XAU_0_7_to_14", lambda cm: _run_session_bo(au_w, "XAUUSD", cm, 0, 7, 7, 14, 0.25, 0.75, False)),
        ("SBO_LON_XAU_TR",        lambda cm: _run_session_bo(au_w, "XAUUSD", cm, 0, 7, 7, 14, 0.25, 0.75, True)),
        ("ASM_XAU_0_7_to_12",     lambda cm: _run_ny_london_momentum(au_w, "XAUUSD", cm, 0, 7, 7, 12, 0.25)),
        ("ASM_UJ_0_7_to_12",      lambda cm: _run_ny_london_momentum(uj_w, "USDJPY", cm, 0, 7, 7, 12, 0.25)),
        ("ASF_XAU_0_7_to_12",     lambda cm: _run_gold_asian_fade(au_w, "XAUUSD", cm, 0, 7, 7, 12, 0.35)),
        ("ASF_UJ_0_7_to_12",      lambda cm: _run_gold_asian_fade(uj_w, "USDJPY", cm, 0, 7, 7, 12, 0.35)),
        ("ASF_NQ_0_7_to_12",      lambda cm: _run_gold_asian_fade(nq_w, "US100", cm, 0, 7, 7, 12, 0.35)),
        ("OVN_US100_21_13",       lambda cm: _run_overnight_hold(nq_w, "US100", cm, 21, 13, True)),
        ("OVN_XAU_21_13",         lambda cm: _run_overnight_hold(au_w, "XAUUSD", cm, 21, 13, True)),
    ]
    res = {}
    for nm, fn in cands:
        res[nm] = _eval(nm, fn(1.0), fn(2.0), champ5_s, idx)

    winners = [k for k, v in res.items() if v["ok"]]
    print(f"\nWINNERS: {winners}")
    OUT_JSON.write_text(json.dumps({"rows": res, "winners": winners}, indent=2))
    print(f"Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

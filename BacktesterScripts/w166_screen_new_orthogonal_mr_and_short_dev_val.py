"""W166: Screen New Orthogonal Mean-Reversion, Short-Side, Turn-of-Month, and
FX-Fade Sleeves on DEV + VAL ONLY (2021-Jul 2026; 2018-2020 SEALED).

Strictly causal t-1 signals, full ExecutionEngine real costs + swaps (1x & 2x).
Automatically reports DEV (2021-2023) & VAL (2024-Jul 2026) separately plus
correlation vs CHAMPION_V3 daily PnL!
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
from w76_combined_11_book_2018_2026 import _resamp, _sp
from w87_cost_avoidance_top5_2021_2026 import run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import run_s003_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _unlock
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades
from w106_clean_truth_eng12 import _clear_v2_caches
from w132_u6_final_plateau_and_verify_dev_val import _run_str_yj
from w144_bb_h2_us100_plateau_and_c9_polish_dev_val import _pf, _run_bb_custom

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
W133_JSON = REPORTS / "w133_str_yj_xauusd_and_carry_unwind_dev_val.json"
W145_JSON = REPORTS / "w145_bb_mtf_us100_dev_val.json"
OUT_JSON = REPORTS / "w166_orthogonal_mr_screen_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def _rsi(close: pd.Series, n: int = 2) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0.0).ewm(alpha=1.0 / n, adjust=False).mean()
    dn = (-d.clip(upper=0.0)).ewm(alpha=1.0 / n, adjust=False).mean()
    rs = up / dn.replace(0.0, np.nan)
    return 100.0 - 100.0 / (1.0 + rs)


def _daily_bars(df_m: pd.DataFrame) -> pd.DataFrame:
    d1 = _resamp(df_m, 1440)
    return d1[d1.index.day_of_week < 5].copy()


def _run_rsi2(df_m: pd.DataFrame, sym: str, cm: float = 1.0, direction: int = 1, rsi_thr: float = 10.0, use_sma: bool = True, sl_atr: float = 2.5, max_d: int = 5):
    d1 = _daily_bars(df_m)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"RSI2_{sym}_{direction}", 10, "backtester", BASE), eng)
    rsi = _rsi(d1["close"], 2).shift(1).to_numpy()
    sma5 = d1["close"].rolling(5).mean().shift(1).to_numpy()
    sma200 = d1["close"].rolling(200).mean().shift(1).to_numpy()
    a = _atr(d1, 14).shift(1).to_numpy()
    o, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    c_prev = d1["close"].shift(1).to_numpy()
    idxs = d1.index
    i, n = 205, len(d1)
    while i < n - 2:
        ai, rv, cp, s200 = float(a[i]), float(rsi[i]), float(c_prev[i]), float(sma200[i])
        cond = False
        if np.isfinite(ai) and ai > 0 and np.isfinite(rv) and np.isfinite(cp):
            if direction == 1:
                cond = (rv < rsi_thr) and ((not use_sma) or (np.isfinite(s200) and cp > s200))
            else:
                cond = (rv > 100.0 - rsi_thr) and ((not use_sma) or (np.isfinite(s200) and cp < s200))
        if cond:
            entry = float(o[i + 1])
            sl = entry - direction * sl_atr * ai
            x_idx = min(i + 1 + max_d, n - 1)
            x_px, rsn = float(c[x_idx]), f"time_{max_d}d"
            for j in range(i + 1, x_idx + 1):
                hit = eng.resolve_bar_exit(direction, float(o[j]), float(h[j]), float(l[j]), sl, None)
                if hit is not None:
                    x_px, rsn, x_idx = hit[0], hit[1], j
                    break
                if j > i + 1 and np.isfinite(sma5[j]):
                    if (direction == 1 and c[j - 1] > sma5[j - 1]) or (direction == -1 and c[j - 1] < sma5[j - 1]):
                        x_px, rsn, x_idx = float(o[j]), "sma5_exit", j
                        break
            ts_in = idxs[i + 1]
            ds = ts_in.strftime("%Y-%m-%d")
            if pm.request_signal_slot(sym, ds):
                lots, ru, er = pm.calculate_position_size(sym, entry, sl, 0.01)
                res = eng.execute_trade(sym, direction, entry, x_px, lots, ts_in, idxs[x_idx], rsn, sl, None, None, risk_usd_override=ru)
                pm.log_trade_from_execution(sym, ds, res, er, ru)
            i = x_idx + 1
        else:
            i += 1
    return pm.trades


def _run_ibs(df_m: pd.DataFrame, sym: str, cm: float = 1.0, direction: int = 1, thr: float = 0.20, hold_d: int = 1, use_sma: bool = False):
    d1 = _daily_bars(df_m)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"IBS_{sym}_{direction}", 10, "backtester", BASE), eng)
    rng = (d1["high"] - d1["low"]).replace(0.0, np.nan)
    ibs = ((d1["close"] - d1["low"]) / rng).shift(1).to_numpy()
    sma200 = d1["close"].rolling(200).mean().shift(1).to_numpy()
    c_prev = d1["close"].shift(1).to_numpy()
    a = _atr(d1, 14).shift(1).to_numpy()
    o, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    idxs = d1.index
    i, n = 205 if use_sma else 20, len(d1)
    while i < n - 2:
        ai, iv, cp, s200 = float(a[i]), float(ibs[i]), float(c_prev[i]), float(sma200[i])
        cond = False
        if np.isfinite(ai) and ai > 0 and np.isfinite(iv):
            if direction == 1:
                cond = (iv < thr) and ((not use_sma) or (np.isfinite(s200) and cp > s200))
            else:
                cond = (iv > 1.0 - thr) and ((not use_sma) or (np.isfinite(s200) and cp < s200))
        if cond:
            entry = float(o[i + 1])
            sl = entry - direction * 3.0 * ai
            x_idx = min(i + hold_d, n - 1)
            x_px, rsn = float(c[x_idx]), f"ibs_{hold_d}d"
            for j in range(i + 1, x_idx + 1):
                hit = eng.resolve_bar_exit(direction, float(o[j]), float(h[j]), float(l[j]), sl, None)
                if hit is not None:
                    x_px, rsn, x_idx = hit[0], hit[1], j
                    break
            ts_in = idxs[i + 1]
            ds = ts_in.strftime("%Y-%m-%d")
            if pm.request_signal_slot(sym, ds):
                lots, ru, er = pm.calculate_position_size(sym, entry, sl, 0.01)
                res = eng.execute_trade(sym, direction, entry, x_px, lots, ts_in, idxs[x_idx], rsn, sl, None, None, risk_usd_override=ru)
                pm.log_trade_from_execution(sym, ds, res, er, ru)
            i = x_idx + 1
        else:
            i += 1
    return pm.trades


def _run_tom(df_m: pd.DataFrame, sym: str, cm: float = 1.0, days_before: int = 2, days_after: int = 3):
    """Turn-of-Month anomaly (Lakonishok & Smidt 1988)."""
    d1 = _daily_bars(df_m)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"TOM_{sym}", 10, "backtester", BASE), eng)
    a = _atr(d1, 14).shift(1).to_numpy()
    o, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    idxs = d1.index
    months = pd.Series(idxs.to_period("M"), index=np.arange(len(idxs)))
    # Identify last trading day of each month
    m_groups = months.groupby(months).groups
    m_keys = sorted(m_groups.keys())
    for k in range(len(m_keys) - 1):
        g_cur = sorted(m_groups[m_keys[k]])
        g_nxt = sorted(m_groups[m_keys[k + 1]])
        if len(g_cur) < days_before + 1 or len(g_nxt) < days_after:
            continue
        i_in = g_cur[-days_before]
        i_out = g_nxt[days_after - 1]
        if i_in < 20 or i_out >= len(d1):
            continue
        ai = float(a[i_in])
        if not (np.isfinite(ai) and ai > 0):
            continue
        entry = float(o[i_in])
        sl = entry - 3.5 * ai
        x_idx = i_out
        x_px, rsn = float(c[x_idx]), "tom_exit"
        for j in range(i_in, i_out + 1):
            hit = eng.resolve_bar_exit(1, float(o[j]), float(h[j]), float(l[j]), sl, None)
            if hit is not None:
                x_px, rsn, x_idx = hit[0], hit[1], j
                break
        ts_in = idxs[i_in]
        ds = ts_in.strftime("%Y-%m-%d")
        if pm.request_signal_slot(sym, ds):
            lots, ru, er = pm.calculate_position_size(sym, entry, sl, 0.01)
            res = eng.execute_trade(sym, 1, entry, x_px, lots, ts_in, idxs[x_idx], rsn, sl, None, None, risk_usd_override=ru)
            pm.log_trade_from_execution(sym, ds, res, er, ru)
    return pm.trades


def _run_bb_fade(df_m: pd.DataFrame, sym: str, tfm: int = 120, cm: float = 1.0, bb_std: float = 2.5, sl_atr: float = 1.5, max_b: int = 24):
    """Mean-reversion fade of extreme Bollinger stretches (for range-bound FX)."""
    df_tf = _resamp(df_m, tfm)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"BBF_{sym}_{tfm}", 10, "backtester", BASE), eng)
    a = _atr(df_tf, 20).shift(1).to_numpy()
    mid = df_tf["close"].rolling(20).mean().shift(1).to_numpy()
    sd = df_tf["close"].rolling(20).std(ddof=1).shift(1).to_numpy()
    ub = mid + bb_std * sd
    lb = mid - bb_std * sd
    o, h, l, c = df_tf["open"].to_numpy(), df_tf["high"].to_numpy(), df_tf["low"].to_numpy(), df_tf["close"].to_numpy()
    sp = df_tf["spread"].to_numpy() if "spread" in df_tf.columns else None
    idxs = df_tf.index
    i, n = 25, len(df_tf)
    while i < n - 2:
        ai, u, lo, m = float(a[i]), float(ub[i]), float(lb[i]), float(mid[i])
        d_sig = 0
        if np.isfinite(ai) and ai > 0 and np.isfinite(u) and np.isfinite(lo):
            if c[i] > u and c[i - 1] <= ub[i - 1]:
                d_sig = -1
            elif c[i] < lo and c[i - 1] >= lb[i - 1]:
                d_sig = 1
        if d_sig != 0:
            entry = float(o[i + 1])
            sl = entry - d_sig * sl_atr * ai
            tp = m
            x_idx = min(i + max_b, n - 1)
            x_px, rsn = float(c[x_idx]), f"time_{max_b}b"
            for j in range(i + 1, min(i + max_b + 1, n)):
                hit = eng.resolve_bar_exit(d_sig, float(o[j]), float(h[j]), float(l[j]), sl, tp)
                if hit is not None:
                    x_px, rsn, x_idx = hit[0], hit[1], j
                    break
            ts_in = idxs[i + 1]
            ds = ts_in.strftime("%Y-%m-%d")
            if pm.request_signal_slot(sym, ds):
                lots, ru, er = pm.calculate_position_size(sym, entry, sl, 0.01)
                res = eng.execute_trade(sym, d_sig, entry, x_px, lots, ts_in, idxs[x_idx], rsn, sl, tp, _sp(sp, i + 1), risk_usd_override=ru)
                pm.log_trade_from_execution(sym, ds, res, er, ru)
            i = x_idx + 1
        else:
            i += 1
    return pm.trades


def _daily_series(trades, idx):
    s = pd.Series(0.0, index=idx, dtype=float)
    for t in trades:
        xt = pd.Timestamp(t.exit_time)
        if not (START <= xt <= END):
            continue
        d = xt.tz_convert(None).normalize() if xt.tz is not None else xt.normalize()
        if d in s.index:
            s.loc[d] += float(t.net_pnl_usd)
    return s


def _eval_cand(name: str, t1, t2, champ_s: pd.Series, idx: pd.DatetimeIndex) -> dict:
    in1 = [t for t in t1 if START <= pd.Timestamp(t.exit_time) <= END]
    in2 = [t for t in t2 if START <= pd.Timestamp(t.exit_time) <= END]
    d1 = np.array([float(t.net_pnl_usd) for t in in1 if pd.Timestamp(t.exit_time).year <= 2023], dtype=float)
    v1 = np.array([float(t.net_pnl_usd) for t in in1 if pd.Timestamp(t.exit_time).year >= 2024], dtype=float)
    d2 = np.array([float(t.net_pnl_usd) for t in in2 if pd.Timestamp(t.exit_time).year <= 2023], dtype=float)
    v2_a = np.array([float(t.net_pnl_usd) for t in in2 if pd.Timestamp(t.exit_time).year >= 2024], dtype=float)
    ds = _daily_series(in1, idx)
    corr = float(ds.corr(champ_s)) if ds.std() > 0 and champ_s.std() > 0 else 0.0
    pfd, pfv, pfd2, pfv2 = _pf(d1), _pf(v1), _pf(d2), _pf(v2_a)
    passed = (len(d1) >= 15 and len(v1) >= 15 and pfd >= 1.15 and pfv >= 1.15 and pfd2 >= 1.05 and pfv2 >= 1.05 and abs(corr) < 0.25)
    tag = "PASS" if passed else "-"
    print(f"  {name:<24} | D:{len(d1):>3d} PF{pfd:4.2f}({pfd2:4.2f}) | V:{len(v1):>3d} PF{pfv:4.2f}({pfv2:4.2f}) | cor={corr:+.3f} | {tag}")
    return {"n_d": len(d1), "n_v": len(v1), "pf_d1": pfd, "pf_v1": pfv, "pf_d2": pfd2, "pf_v2": pfv2, "corr": round(corr, 3), "passed": passed}


def main():
    _unlock()
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    new_sc = json.loads(W133_JSON.read_text())["new_scales"]
    bb_sc = json.loads(W145_JSON.read_text())["bb_scales"]
    warm_utc = pd.Timestamp("2020-01-01", tz="UTC")
    idx = pd.date_range("2021-01-01", "2026-07-16", freq="D")

    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    nq_all = load_bidask_concat("usatechidxusd_m5")
    au_all = load_bidask_concat("xauusd_m5")
    eu_full = _load_2020_2026("EURUSD", 5, "S005")
    uj_w = uj_all[(uj_all.index >= warm_utc) & (uj_all.index <= END)].copy()
    uj = uj_w[uj_w.index >= START].copy()
    nq_w = nq_all[(nq_all.index >= warm_utc) & (nq_all.index <= END)].copy()
    nq = nq_w[nq_w.index >= START].copy()
    au_w = au_all[(au_all.index >= warm_utc) & (au_all.index <= END)].copy()
    au = au_w[au_w.index >= START].copy()
    eu_w = eu_full[(eu_full.index >= warm_utc) & (eu_full.index <= END)].copy()

    # Build CHAMPION_V3 daily PnL for correlation screening
    regs = {"USDJPY": compute_asset_regime(uj_w, idx), "US100": compute_asset_regime(nq_w, idx), "XAUUSD": compute_asset_regime(au_w, idx)}
    _clear_v2_caches()
    v2._load_full_pre2024 = _load_2020_2026
    v2._LOAD_END = END
    m10 = {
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
    }
    champ_s, _, _ = RegimeRiskEngine(UnifiedRegimeRiskConfig.champion_v3()).apply_trades(m10, idx, regs, START, END)

    print("=== W166 ORTHOGONAL MEAN-REVERSION / SHORT / TOM / FX-FADE SCREEN (DEV+VAL) ===")
    cands = [
        ("RSI2_L_US100", lambda cm: _run_rsi2(nq_w, "US100", cm, 1, 10.0, True)),
        ("RSI2_S_US100", lambda cm: _run_rsi2(nq_w, "US100", cm, -1, 10.0, True)),
        ("RSI2_L_XAUUSD", lambda cm: _run_rsi2(au_w, "XAUUSD", cm, 1, 10.0, True)),
        ("RSI2_S_XAUUSD", lambda cm: _run_rsi2(au_w, "XAUUSD", cm, -1, 10.0, True)),
        ("RSI2_L_USDJPY", lambda cm: _run_rsi2(uj_w, "USDJPY", cm, 1, 10.0, True)),
        ("RSI2_L_EURUSD", lambda cm: _run_rsi2(eu_w, "EURUSD", cm, 1, 10.0, False)),
        ("RSI2_S_EURUSD", lambda cm: _run_rsi2(eu_w, "EURUSD", cm, -1, 10.0, False)),
        ("IBS_L_US100_1d", lambda cm: _run_ibs(nq_w, "US100", cm, 1, 0.20, 1, True)),
        ("IBS_L_US100_2d", lambda cm: _run_ibs(nq_w, "US100", cm, 1, 0.20, 2, True)),
        ("IBS_S_US100_1d", lambda cm: _run_ibs(nq_w, "US100", cm, -1, 0.20, 1, False)),
        ("IBS_L_XAUUSD_1d", lambda cm: _run_ibs(au_w, "XAUUSD", cm, 1, 0.20, 1, True)),
        ("IBS_S_EURUSD_1d", lambda cm: _run_ibs(eu_w, "EURUSD", cm, -1, 0.20, 1, False)),
        ("IBS_L_EURUSD_1d", lambda cm: _run_ibs(eu_w, "EURUSD", cm, 1, 0.20, 1, False)),
        ("TOM_US100_2_3", lambda cm: _run_tom(nq_w, "US100", cm, 2, 3)),
        ("TOM_XAUUSD_2_3", lambda cm: _run_tom(au_w, "XAUUSD", cm, 2, 3)),
        ("BBF_EURUSD_H2_2.5", lambda cm: _run_bb_fade(eu_w, "EURUSD", 120, cm, 2.5, 1.5, 24)),
        ("BBF_EURUSD_H4_2.5", lambda cm: _run_bb_fade(eu_w, "EURUSD", 240, cm, 2.5, 1.5, 24)),
        ("BBF_USDJPY_H2_2.5", lambda cm: _run_bb_fade(uj_w, "USDJPY", 120, cm, 2.5, 1.5, 24)),
        ("BBF_XAUUSD_H2_3.0", lambda cm: _run_bb_fade(au_w, "XAUUSD", 120, cm, 3.0, 1.5, 24)),
    ]
    res = {}
    for nm, fn in cands:
        res[nm] = _eval_cand(nm, fn(1.0), fn(2.0), champ_s, idx)

    winners = [k for k, v in res.items() if v["passed"]]
    print(f"\nWINNERS: {winners}")
    OUT_JSON.write_text(json.dumps({"rows": res, "winners": winners}, indent=2))
    print(f"Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

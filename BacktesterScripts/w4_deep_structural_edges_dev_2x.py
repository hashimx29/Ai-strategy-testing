"""WAVE 4: Deep Structural High-Displacement & Zero-Swap Hybrid DEV Lab (2018-2021 ONLY).

Synthesizes the first-principles law discovered in Waves 1-2:
  Under 2x real Dukascopy CFD costs (spread + $14/lot comm + 4x slip + 2x swap), edges survive ONLY via:
    (A) ZERO-SWAP intraday/multi-day-flat execution (swap = $0.00!), OR
    (B) High-displacement shock/regime-expansion swings (expected move >> spread + swap -> Fr1 < 25%!).

Tests:
  1. FRBSF WP 2026-20 Common Risk-Appetite Shock Plateau (shock_th x hold_d across AU_L, BR_S, EU_S, UJ_L, US1/3_S)
     + Multi-asset Risk-Off Basket (equal 0.25R/leg) + Zero-Swap Hybrid version!
  2. Global Volatility-Expansion Breakout (ATR5/ATR20 >= th, IDENTICAL rule across ALL 7 mkts, L+S!)
  3. Zero-Swap Hybrid Multi-Day-Flat (09:30-16:00 ET for Eq, 07-20 UTC for FX/Cmd) on proven D1 signals (2d/3d/4d!)
  4. Causal S10-Family Plateau (US100/US30/XAU/BRENT, NY 30m/60m + LDN 30m, bm x z_min)
  5. Connors Cumulative 2-Day RSI(2) (L+S trend-filtered, ALL 7 mkts) & W1 Prior-Week Reversal/Momentum (ALL 7 mkts)
  6. Causal M15 Inside-Day & NR4 Breakout (EOD flat, ZERO SWAP, ALL 7 mkts — extending CCR_ID_1d_UJ!)

STRICTLY 2018-01-01 .. 2021-12-31 UTC DEV ONLY! Zero peeking at 2022-2023! Vault >=2024 sealed!
All runs use ExecutionEngine(include_swap=True) at 1x and 2x REAL Dukascopy costs!
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))

from engine.auditor.audit import audit_script
from engine.core_engine.execution_costs import ExecutionEngine
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from engine.data_feeder.data_loader import load_bars
from engine.research.walk_forward import (
    compute_normalized_return,
    cost_decomposition,
    true_daily_drawdown_pct,
)
from BacktesterScripts.goal_holdout_2022_2023 import STARTING_EQ, _clip, _sp
from BacktesterScripts.promax_holdout_2022_2023 import NORM_SYMS, REAL_SPREAD_FLOOR, _trade_metrics

DEV_START = pd.Timestamp("2018-01-01 00:00:00", tz="UTC")
DEV_END = pd.Timestamp("2022-01-01 00:00:00", tz="UTC")
DAYS_DEV = pd.date_range("2018-01-01", "2021-12-31", freq="D", tz="UTC")
OUT_JSON = REPO_ROOT / "reports" / "w4_deep_structural_edges_dev_2x.json"

MKTS = ["US100", "US30", "XAUUSD", "BRENTCMDUSD", "USDJPY", "EURUSD", "EURGBP"]
_BC: dict[tuple[str, int], pd.DataFrame] = {}
_DC: dict[str, pd.DataFrame] = {}


def _bars(sym: str, tf: int = 60) -> pd.DataFrame:
    k = (sym, tf)
    if k not in _BC:
        df, _ = load_bars(sym, tf, "pre2023")
        df = df[(df.index >= pd.Timestamp("2017-01-01", tz="UTC")) & (df.index < DEV_END)].copy()
        _BC[k] = df
    return _BC[k]


def _rsi2(close: pd.Series) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0.0).rolling(2).mean()
    dn = (-delta.clip(upper=0.0)).rolling(2).mean()
    rs = up / dn.replace(0, np.nan)
    return 100.0 - 100.0 / (1.0 + rs)


def _d1(sym: str) -> pd.DataFrame:
    if sym in _DC:
        return _DC[sym]
    df = _bars(sym, 60)
    d1 = df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    bc = df["close"].resample("1D").count().reindex(d1.index).fillna(0)
    d1["sp"] = df["spread"].resample("1D").median().reindex(d1.index) if "spread" in df.columns else np.nan
    d1 = d1[bc >= 4].copy()
    tr = pd.concat(
        [d1["high"] - d1["low"], (d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    d1["tr"] = tr
    d1["atr5"] = tr.rolling(5).mean()
    d1["atr14"] = tr.rolling(14).mean()
    d1["atr20"] = tr.rolling(20).mean()
    d1["ret1"] = d1["close"].pct_change(1)
    d1["ret3"] = d1["close"].pct_change(3)
    d1["ret5"] = d1["close"].pct_change(5)
    d1["ret20"] = d1["close"].pct_change(20)
    d1["ret60"] = d1["close"].pct_change(60)
    d1["rv10"] = d1["ret1"].rolling(10).std(ddof=1)
    d1["rv60"] = d1["ret1"].rolling(60).std(ddof=1)
    d1["sma5"] = d1["close"].rolling(5).mean()
    d1["sma50"] = d1["close"].rolling(50).mean()
    d1["sma100"] = d1["close"].rolling(100).mean()
    d1["sma200"] = d1["close"].rolling(200).mean()
    rng = (d1["high"] - d1["low"]).replace(0, np.nan)
    d1["rng"] = d1["high"] - d1["low"]
    d1["ibs"] = (d1["close"] - d1["low"]) / rng
    d1["rsi2"] = _rsi2(d1["close"])
    d1["cum_rsi2"] = d1["rsi2"] + d1["rsi2"].shift(1)
    d1["chg_atr"] = (d1["close"] - d1["close"].shift(1)) / d1["atr14"].replace(0, np.nan)
    d1["hi_prev"] = d1["high"].shift(1)
    d1["lo_prev"] = d1["low"].shift(1)
    d1["is_id"] = (d1["high"] < d1["high"].shift(1)) & (d1["low"] > d1["low"].shift(1))
    d1["is_nr4"] = d1["rng"] <= d1["rng"].rolling(4).min()
    _DC[sym] = d1
    return d1


def _bar_sp(arr_sp: np.ndarray, idx: int, sym: str) -> float | None:
    if idx < len(arr_sp) and np.isfinite(arr_sp[idx]) and arr_sp[idx] > 0:
        return float(arr_sp[idx])
    return REAL_SPREAD_FLOOR.get(sym)


def _daily(trades: list) -> pd.Series:
    p = np.zeros(len(DAYS_DEV), dtype=float)
    imap = {d: i for i, d in enumerate(DAYS_DEV)}
    for t in trades:
        ts = pd.Timestamp(t.exit_time)
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
        i = imap.get(ts.normalize())
        if i is not None:
            p[i] += float(t.net_pnl_usd)
    return pd.Series(p, index=DAYS_DEV)


def _eval(name: str, fam: str, sym: str, fn, min_n: int = 16) -> dict | None:
    t1 = _clip(fn(1.0), DEV_START, DEV_END, True)
    if len(t1) < min_n:
        return None
    t2 = _clip(fn(2.0), DEV_START, DEV_END, True)
    m1 = _trade_metrics(t1, 1.0, 4.0)
    m2 = _trade_metrics(t2, 1.0, 4.0)
    c1 = cost_decomposition(t1)
    c2 = cost_decomposition(t2)
    d2 = _daily(t2)
    nr2 = compute_normalized_return(d2, goal_monthly_pct=3.0, starting_eq=STARTING_EQ, shave_frac=0.70)
    dd2 = true_daily_drawdown_pct(d2, STARTING_EQ)
    ms2 = d2.resample("ME").sum().to_numpy(dtype=float)
    sd2 = float(np.std(ms2, ddof=1)) if len(ms2) > 1 else 0.0
    sh2 = (float(np.mean(ms2)) / sd2 * np.sqrt(12.0)) if sd2 > 0 else 0.0
    h1 = float(d2.loc[d2.index < pd.Timestamp("2020-01-01", tz="UTC")].sum())
    h2 = float(d2.loc[d2.index >= pd.Timestamp("2020-01-01", tz="UTC")].sum())
    cal2 = (nr2.shaved_above_median_mo_pct * 12.0) / max(dd2, 0.5)
    return {
        "name": name, "fam": fam, "sym": sym,
        "n": len(t1),
        "nl": sum(1 for t in t1 if t.direction == 1),
        "ns": sum(1 for t in t1 if t.direction == -1),
        "pf1": round(m1["pf"], 3), "pf2": round(m2["pf"], 3),
        "net1": round(m1["net"], 2), "net2": round(m2["net"], 2),
        "raw_m2": nr2.raw_monthly_pct,
        "sh_med_m2": nr2.shaved_above_median_mo_pct,
        "sh_g36_m2": nr2.shaved_above_goal_mo_pct,
        "yr2": nr2.annual_pnl,
        "yp2": nr2.years_positive,
        "h1": round(h1, 2), "h2": round(h2, 2),
        "dd2": dd2, "sh2": round(sh2, 2), "cal2": round(cal2, 2),
        "fr1": c1["fric_pct_of_gross"], "fr2": c2["fric_pct_of_gross"],
        "swp1": c1["swap_usd"], "swp2": c2["swap_usd"],
        "swp_pct": c1["swap_pct_of_fric"],
    }


def _sess_map(sym: str, use_ny_cash: bool = False) -> dict:
    """UTC day -> (ts, op, hi, lo, cl, sp) strictly inside daytime window before 17:00 NY rollover."""
    df = _bars(sym, 15)
    if use_ny_cash:
        tz_i = df.index.tz_convert("America/New_York")
        mods = tz_i.hour * 60 + tz_i.minute
        sub = df[(mods >= 570) & (mods <= 960)]
        keys = sub.index.tz_convert("America/New_York").normalize().tz_localize(None).tz_localize("UTC")
    else:
        hrs = df.index.hour
        sub = df[(hrs >= 7) & (hrs < 20)]
        keys = sub.index.normalize()
    out = {}
    sp_col = "spread" in sub.columns
    for d, g in sub.groupby(keys, sort=True):
        if len(g) < 6:
            continue
        out[d] = (
            g.index,
            g["open"].to_numpy(float),
            g["high"].to_numpy(float),
            g["low"].to_numpy(float),
            g["close"].to_numpy(float),
            g["spread"].to_numpy(float) if sp_col else np.full(len(g), np.nan),
        )
    return out


# ---------------------------------------------------------------------------
# 1. FRBSF WP 2026-20 Common Risk-Appetite Shock Plateau & Global Crisis
# ---------------------------------------------------------------------------
def _global_risk_z(idx: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    us1, us3, br = _d1("US100"), _d1("US30"), _d1("BRENTCMDUSD")
    def _z5(d1):
        return (d1["ret5"] / (d1["rv60"] * np.sqrt(5.0)).replace(0, np.nan)).reindex(idx)
    def _rvr(d1):
        return (d1["rv10"] / d1["rv60"].replace(0, np.nan)).reindex(idx)
    z5 = pd.concat([_z5(us1), _z5(us3), _z5(br)], axis=1).mean(axis=1).to_numpy()
    rvr = pd.concat([_rvr(us1), _rvr(us3), _rvr(br)], axis=1).mean(axis=1).to_numpy()
    return z5, rvr


def run_risk_plateau(sym: str, dr: int, cm: float, shock_th: float = -1.25, hold_d: int = 5, mode: str = "z5") -> list:
    tgt = _d1(sym)
    z5, rvr = _global_risk_z(tgt.index)
    us1_c = _d1("US100")["close"].reindex(tgt.index).to_numpy()
    us1_s50 = _d1("US100")["sma50"].reindex(tgt.index).to_numpy()
    op, hi, lo, cl = tgt["open"].to_numpy(), tgt["high"].to_numpy(), tgt["low"].to_numpy(), tgt["close"].to_numpy()
    atr, sp, days = tgt["atr14"].to_numpy(), tgt["sp"].to_numpy(), tgt.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"RP_{sym}_{mode}_{shock_th}_{hold_d}", 1001, "backtester", STARTING_EQ), eng)
    i, n = 65, len(tgt)
    while i < n - 3:
        if DEV_START <= days[i] < DEV_END and np.isfinite(atr[i]) and atr[i] > 0:
            if mode == "z5":
                fire = np.isfinite(z5[i]) and (z5[i] <= shock_th)
            elif mode == "z5_up":
                fire = np.isfinite(z5[i]) and (z5[i] >= abs(shock_th))
            else:  # global_rvr_crisis
                fire = np.isfinite(rvr[i]) and np.isfinite(us1_s50[i]) and (rvr[i] >= shock_th) and (us1_c[i] < us1_s50[i])
            if fire:
                ei = i + 1
                entry = float(op[ei])
                sl_px = entry - dr * 2.5 * float(atr[i])
                xi_max = min(n - 1, ei + hold_d)
                xi, xp, rsn = xi_max, float(cl[xi_max]), f"t{hold_d}d"
                for k in range(ei, xi_max + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(hi[k]), float(lo[k]), sl_px, None)
                    if hit is not None:
                        xp, xi, rsn = hit[0], k, hit[1]
                        break
                ds = days[ei].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(
                        sym, ds,
                        eng.execute_trade(sym, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru),
                        er_r, ru,
                    )
                    i = xi + 1
                    continue
        i += 1
    return pm.trades


def run_risk_basket(cm: float, shock_th: float = -1.25, hold_d: int = 5) -> list:
    """Simultaneous 4-market crisis-alpha basket: AU L + BR S + EU S + UJ L (0.25R each = 1R total)."""
    legs = [("XAUUSD", 1), ("BRENTCMDUSD", -1), ("EURUSD", -1), ("USDJPY", 1)]
    d1s = {s: _d1(s) for s, _ in legs}
    common = sorted(set.intersection(*(set(d1s[s].index) for s, _ in legs)))
    c_idx = pd.DatetimeIndex(common)
    z5, _ = _global_risk_z(c_idx)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"RBKT_{shock_th}_{hold_d}", 1002, "backtester", STARTING_EQ), eng)
    i, n = 65, len(common)
    while i < n - 3:
        sig_d = common[i]
        if DEV_START <= sig_d < DEV_END and np.isfinite(z5[i]) and z5[i] <= shock_th:
            ent_d = common[i + 1]
            for s, dr in legs:
                df = d1s[s]
                si = df.index.get_loc(sig_d)
                ei = df.index.get_loc(ent_d)
                atr = float(df["atr14"].iloc[si])
                if not np.isfinite(atr) or atr <= 0:
                    continue
                entry = float(df["open"].iloc[ei])
                sl_px = entry - dr * 2.5 * atr
                xi_max = min(len(df) - 1, ei + hold_d)
                xi, xp, rsn = xi_max, float(df["close"].iloc[xi_max]), f"t{hold_d}d"
                op_a, hi_a, lo_a, sp_a = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["sp"].to_numpy()
                for k in range(ei, xi_max + 1):
                    hit = eng.resolve_bar_exit(dr, float(op_a[k]), float(hi_a[k]), float(lo_a[k]), sl_px, None)
                    if hit is not None:
                        xp, xi, rsn = hit[0], k, hit[1]
                        break
                lots, ru, er_r = pm.calculate_position_size(s, entry, sl_px, 0.0025)
                pm.log_trade_from_execution(
                    s, f"{ent_d.strftime('%Y-%m-%d')}_{s}",
                    eng.execute_trade(s, dr, entry, xp, lots, df.index[ei], df.index[xi], rsn, sl_px, None, _sp(sp_a, ei, s), _sp(sp_a, xi, s), risk_usd_override=ru),
                    er_r, ru,
                )
            i += hold_d + 1
            continue
        i += 1
    return pm.trades


# ---------------------------------------------------------------------------
# 2. Volatility-Expansion Directional Breakout (ATR5/ATR20 >= th, L+S!)
# ---------------------------------------------------------------------------
def run_volexp(sym: str, cm: float, ratio_th: float = 1.25, hold_d: int = 7) -> list:
    d1 = _d1(sym)
    op, hi, lo, cl = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    a5, a14, a20 = d1["atr5"].to_numpy(), d1["atr14"].to_numpy(), d1["atr20"].to_numpy()
    r3, sp, days = d1["ret3"].to_numpy(), d1["sp"].to_numpy(), d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"VOLEXP_{ratio_th}_{sym}", 1003, "backtester", STARTING_EQ), eng)
    i, n = 25, len(d1)
    while i < n - 3:
        if DEV_START <= days[i] < DEV_END and np.isfinite(a14[i]) and a14[i] > 0 and np.isfinite(a20[i]) and a20[i] > 0 and np.isfinite(r3[i]) and r3[i] != 0:
            if (a5[i] / a20[i]) >= ratio_th and abs(cl[i] - cl[i - 1]) >= 0.75 * a14[i]:
                dr = 1 if r3[i] > 0 else -1
                ei = i + 1
                entry = float(op[ei])
                sl_px = entry - dr * 2.0 * float(a14[i])
                xi_max = min(n - 1, ei + hold_d)
                xi, xp, rsn = xi_max, float(cl[xi_max]), f"t{hold_d}d"
                for k in range(ei, xi_max + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(hi[k]), float(lo[k]), sl_px, None)
                    if hit is not None:
                        xp, xi, rsn = hit[0], k, hit[1]
                        break
                ds = days[ei].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(
                        sym, ds,
                        eng.execute_trade(sym, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru),
                        er_r, ru,
                    )
                    i = xi + 1
                    continue
        i += 1
    return pm.trades


# ---------------------------------------------------------------------------
# 3. Zero-Swap Hybrid Multi-Day-Flat (Swap == $0.00!)
# ---------------------------------------------------------------------------
def run_hyb_0sw(sig_name: str, sym: str, cm: float, sess_map: dict, hold_d: int = 2) -> list:
    d1 = _d1(sym)
    us1 = _d1("US100").reindex(d1.index)
    yj = _d1("USDJPY").reindex(d1.index)
    br = _d1("BRENTCMDUSD").reindex(d1.index)
    z5, _ = _global_risk_z(d1.index)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"H0_{sig_name}_{sym}_{hold_d}", 1004, "backtester", STARTING_EQ), eng)
    days = d1.index
    for i in range(205, len(days) - hold_d):
        if not (DEV_START <= days[i + 1] < DEV_END):
            continue
        atr = float(d1["atr14"].iloc[i])
        if not np.isfinite(atr) or atr <= 0:
            continue
        dr = 0
        if sig_name == "S11_L":
            if np.isfinite(d1["sma200"].iloc[i]) and d1["close"].iloc[i] > d1["sma200"].iloc[i] and d1["ibs"].iloc[i] < 0.20:
                dr = 1
        elif sig_name == "S03_L":
            if np.isfinite(d1["sma200"].iloc[i]) and d1["close"].iloc[i] > d1["sma200"].iloc[i] and d1["close"].iloc[i] < d1["open"].iloc[i]:
                dr = 1
        elif sig_name == "STR_YJ":
            zu, zy = float(us1["chg_atr"].iloc[i]), float(yj["chg_atr"].iloc[i])
            if np.isfinite(zu) and np.isfinite(zy) and zu <= -0.75 and zy <= -0.50:
                dr = 1
        elif sig_name == "STR_BR":
            zu, zb = float(us1["chg_atr"].iloc[i]), float(br["chg_atr"].iloc[i])
            if np.isfinite(zu) and np.isfinite(zb) and zu <= -0.75 and zb <= -0.50:
                dr = 1
        elif sig_name == "RISK_L" and np.isfinite(z5[i]) and z5[i] <= -1.25:
            dr = 1
        elif sig_name == "RISK_S" and np.isfinite(z5[i]) and z5[i] <= -1.25:
            dr = -1
        elif sig_name == "SRB_LS":
            r60 = float(d1["ret60"].iloc[i])
            mv5 = float(d1["close"].iloc[i] - d1["close"].iloc[i - 5])
            if np.isfinite(r60):
                if r60 > 0.01 and mv5 <= -0.8 * atr:
                    dr = 1
                elif r60 < -0.01 and mv5 >= 0.8 * atr:
                    dr = -1
        if dr == 0:
            continue
        for hd in range(1, hold_d + 1):
            td = days[i + hd]
            if td >= DEV_END:
                break
            sess = sess_map.get(td)
            if sess is None:
                continue
            ts_a, op_a, hi_a, lo_a, cl_a, sp_a = sess
            entry = float(op_a[0])
            sl_px = entry - dr * 1.25 * atr
            xp, tout, rsn, xi = float(cl_a[-1]), ts_a[-1], "eod", len(cl_a) - 1
            for k in range(len(op_a)):
                hit = eng.resolve_bar_exit(dr, float(op_a[k]), float(hi_a[k]), float(lo_a[k]), sl_px, None)
                if hit is not None:
                    xp, rsn, tout, xi = hit[0], hit[1], ts_a[k], k
                    break
            ds = f"{td.strftime('%Y-%m-%d')}_{hd}"
            if pm.request_signal_slot(sym, ds):
                lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                pm.log_trade_from_execution(
                    sym, ds,
                    eng.execute_trade(sym, dr, entry, xp, lots, ts_a[0], tout, rsn, sl_px, None, _bar_sp(sp_a, 0, sym), _bar_sp(sp_a, xi, sym), risk_usd_override=ru),
                    er_r, ru,
                )
    return pm.trades


# ---------------------------------------------------------------------------
# 4. Connors Cumulative 2-Day RSI(2) (L+S Trend-Filtered, ALL 7 mkts)
# ---------------------------------------------------------------------------
def run_cum_rsi2(sym: str, cm: float, lo_th: float = 20.0) -> list:
    d1 = _d1(sym)
    op, hi, lo, cl = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    cr, s5, s100, a, sp, days = d1["cum_rsi2"].to_numpy(), d1["sma5"].to_numpy(), d1["sma100"].to_numpy(), d1["atr14"].to_numpy(), d1["sp"].to_numpy(), d1.index
    hi_th = 200.0 - lo_th
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"CRSI2_{sym}_{lo_th}", 1005, "backtester", STARTING_EQ), eng)
    i, n = 105, len(d1)
    while i < n - 3:
        if DEV_START <= days[i] < DEV_END and np.isfinite(cr[i]) and np.isfinite(s100[i]) and np.isfinite(a[i]) and a[i] > 0:
            dr = 1 if (cl[i] > s100[i] and cr[i] < lo_th) else (-1 if (cl[i] < s100[i] and cr[i] > hi_th) else 0)
            if dr != 0:
                ei = i + 1
                entry = float(op[ei])
                sl_px = entry - dr * 3.0 * float(a[i])
                xi_max = min(n - 1, ei + 10)
                xi, xp, rsn = xi_max, float(cl[xi_max]), "t10d"
                for k in range(ei, xi_max + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(hi[k]), float(lo[k]), sl_px, None)
                    if hit is not None:
                        xp, xi, rsn = hit[0], k, hit[1]
                        break
                    if ((dr == 1 and cl[k] > s5[k]) or (dr == -1 and cl[k] < s5[k])) and k + 1 < n:
                        xi, xp, rsn = k + 1, float(op[k + 1]), "sma5"
                        break
                ds = days[ei].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(
                        sym, ds,
                        eng.execute_trade(sym, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru),
                        er_r, ru,
                    )
                    i = xi + 1
                    continue
        i += 1
    return pm.trades


# ---------------------------------------------------------------------------
# 5. Weekly Bar (W1) Momentum vs Reversal (ALL 7 mkts)
# ---------------------------------------------------------------------------
def run_weekly(sym: str, cm: float, rev: bool = True, th_mult: float = 1.0) -> list:
    df = _bars(sym, 60)
    w = df.resample("W-FRI").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    w["sp"] = df["spread"].resample("W-FRI").median().reindex(w.index) if "spread" in df.columns else np.nan
    tr = pd.concat([w["high"] - w["low"], (w["high"] - w["close"].shift(1)).abs(), (w["low"] - w["close"].shift(1)).abs()], axis=1).max(axis=1)
    w["atr"] = tr.rolling(8).mean()
    w["sma26"] = w["close"].rolling(26).mean()
    op, hi, lo, cl, a, s26, sp, days = w["open"].to_numpy(), w["high"].to_numpy(), w["low"].to_numpy(), w["close"].to_numpy(), w["atr"].to_numpy(), w["sma26"].to_numpy(), w["sp"].to_numpy(), w.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"W1_{int(rev)}_{sym}", 1006, "backtester", STARTING_EQ), eng)
    for i in range(28, len(w) - 2):
        if not (DEV_START <= days[i] < DEV_END):
            continue
        if not (np.isfinite(a[i]) and a[i] > 0 and np.isfinite(s26[i])):
            continue
        mv = cl[i] - cl[i - 1]
        if abs(mv) < th_mult * a[i]:
            continue
        dr = (-1 if mv > 0 else 1) if rev else (1 if mv > 0 else -1)
        ei = i + 1
        entry = float(op[ei])
        sl_px = entry - dr * 1.5 * float(a[i])
        xp, rsn = float(cl[ei]), "w1_e"
        hit = eng.resolve_bar_exit(dr, float(op[ei]), float(hi[ei]), float(lo[ei]), sl_px, None)
        if hit is not None:
            xp, rsn = hit[0], hit[1]
        ds = days[ei].strftime("%Y-%m-%d")
        if pm.request_signal_slot(sym, ds):
            lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
            pm.log_trade_from_execution(
                sym, ds,
                eng.execute_trade(sym, dr, entry, xp, lots, days[ei] - pd.Timedelta(days=4), days[ei], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, ei, sym), risk_usd_override=ru),
                er_r, ru,
            )
    return pm.trades


# ---------------------------------------------------------------------------
# 6. Causal M15 Inside-Day & NR4 Breakout (EOD Flat, ZERO SWAP, ALL 7 mkts!)
# ---------------------------------------------------------------------------
def run_causal_crabel_pattern(sym: str, cm: float, pattern: str = "id") -> list:
    d1 = _d1(sym)
    sess_m = _sess_map(sym, use_ny_cash=False)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"CCR_{pattern}_{sym}", 1007, "backtester", STARTING_EQ), eng)
    days = d1.index
    for i in range(10, len(days) - 1):
        td = days[i + 1]
        if not (DEV_START <= td < DEV_END):
            continue
        ok = bool(d1["is_id"].iloc[i]) if pattern == "id" else bool(d1["is_nr4"].iloc[i])
        if not ok:
            continue
        p_h, p_l = float(d1["high"].iloc[i]), float(d1["low"].iloc[i])
        if p_h <= p_l:
            continue
        sess = sess_m.get(td)
        if sess is None:
            continue
        ts_a, op_a, hi_a, lo_a, cl_a, sp_a = sess
        # First M15 bar breaking prev-day H/L (if both touched in same bar -> skip ambiguously!)
        for k in range(len(op_a) - 2):
            hit_u = hi_a[k] >= p_h
            hit_d = lo_a[k] <= p_l
            if hit_u and hit_d:
                break
            if not (hit_u or hit_d):
                continue
            dr = 1 if hit_u else -1
            entry = max(float(op_a[k]), p_h) if dr == 1 else min(float(op_a[k]), p_l)
            sl_px = p_l if dr == 1 else p_h
            xp, tout, rsn, xi = float(cl_a[-1]), ts_a[-1], "eod", len(cl_a) - 1
            # Same-bar SL check first (strictly pessimistic!)
            if (dr == 1 and lo_a[k] <= sl_px) or (dr == -1 and hi_a[k] >= sl_px):
                xp, rsn, tout, xi = sl_px, "stop_ambig", ts_a[k], k
            else:
                for j in range(k + 1, len(op_a)):
                    hres = eng.resolve_bar_exit(dr, float(op_a[j]), float(hi_a[j]), float(lo_a[j]), sl_px, None)
                    if hres is not None:
                        xp, rsn, tout, xi = hres[0], hres[1], ts_a[j], j
                        break
            ds = td.strftime("%Y-%m-%d")
            if pm.request_signal_slot(sym, ds):
                lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                pm.log_trade_from_execution(
                    sym, ds,
                    eng.execute_trade(sym, dr, entry, xp, lots, ts_a[k], tout, rsn, sl_px, None, _bar_sp(sp_a, k, sym), _bar_sp(sp_a, xi, sym), risk_usd_override=ru),
                    er_r, ru,
                )
            break
    return pm.trades


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    results: list[dict] = []

    def add(name: str, fam: str, sym: str, fn, min_n: int = 16) -> None:
        r = _eval(name, fam, sym, fn, min_n=min_n)
        if r is not None:
            results.append(r)

    # 1. FRBSF Risk-Off Shock Plateau (3x3 across AU_L, BR_S, EU_S, UJ_L, US1_S, US3_S)
    for th in [-1.0, -1.25, -1.50]:
        for hd in [3, 5, 7]:
            for sym, dr, lbl in [("XAUUSD", 1, "AU_L"), ("BRENTCMDUSD", -1, "BR_S"), ("EURUSD", -1, "EU_S"), ("USDJPY", 1, "UJ_L")]:
                add(f"ROFF_{lbl}_z{th}_h{hd}", f"ROFF_{lbl}", sym,
                    lambda cm, s=sym, dr=dr, th=th, hd=hd: run_risk_plateau(s, dr, cm, th, hd, "z5"), min_n=12)
    for sym, dr, lbl in [("US100", -1, "US1_S"), ("US30", -1, "US3_S"), ("US100", 1, "US1_L")]:
        add(f"ROFF_{lbl}_z-1.25_h5", f"ROFF_EQ", sym,
            lambda cm, s=sym, dr=dr: run_risk_plateau(s, dr, cm, -1.25, 5, "z5"), min_n=14)
    # Global RV-Ratio crisis hedge (smoother than US100-only RV10/RV60!)
    for sym, dr, lbl in [("BRENTCMDUSD", -1, "BR_S"), ("EURUSD", -1, "EU_S"), ("USDJPY", 1, "UJ_L"), ("XAUUSD", 1, "AU_L")]:
        add(f"GRVR_{lbl}_1.20_h5", "GRVR", sym,
            lambda cm, s=sym, dr=dr: run_risk_plateau(s, dr, cm, 1.20, 5, "global_rvr"), min_n=14)
    # Diversified 4-market basket!
    for th in [-1.0, -1.25, -1.50]:
        for hd in [5, 7]:
            add(f"RBKT_z{th}_h{hd}", "RBKT", "4MKT",
                lambda cm, th=th, hd=hd: run_risk_basket(cm, th, hd), min_n=25)

    # 2. Volatility-Expansion Directional Breakout (IDENTICAL rule across ALL 7 mkts, L+S!)
    for rth in [1.20, 1.35]:
        for s in MKTS:
            add(f"VOLEXP_{rth}_{s}", f"VOLEXP_{rth}", s,
                lambda cm, s=s, rth=rth: run_volexp(s, cm, rth, 7), min_n=16)

    # 3. Zero-Swap Hybrid Multi-Day-Flat (NY cash for Eq, 07-20 UTC for FX/Cmd!)
    sm_utc = {s: _sess_map(s, False) for s in MKTS}
    sm_ny = {s: _sess_map(s, True) for s in ["US100", "US30"]}
    for hd in [2, 3, 4]:
        for s in ["US100", "US30"]:
            add(f"H0_NY_S11_L_{s}_{hd}d", "H0_S11_NY", s, lambda cm, s=s, hd=hd: run_hyb_0sw("S11_L", s, cm, sm_ny[s], hd))
            add(f"H0_NY_S03_L_{s}_{hd}d", "H0_S03_NY", s, lambda cm, s=s, hd=hd: run_hyb_0sw("S03_L", s, cm, sm_ny[s], hd))
            add(f"H0_NY_STR_YJ_{s}_{hd}d", "H0_STR_NY", s, lambda cm, s=s, hd=hd: run_hyb_0sw("STR_YJ", s, cm, sm_ny[s], hd))
            add(f"H0_NY_STR_BR_{s}_{hd}d", "H0_STR_NY", s, lambda cm, s=s, hd=hd: run_hyb_0sw("STR_BR", s, cm, sm_ny[s], hd))
        add(f"H0_RISK_L_AU_{hd}d", "H0_RISK", "XAUUSD", lambda cm, hd=hd: run_hyb_0sw("RISK_L", "XAUUSD", cm, sm_utc["XAUUSD"], hd))
        add(f"H0_RISK_S_BR_{hd}d", "H0_RISK", "BRENTCMDUSD", lambda cm, hd=hd: run_hyb_0sw("RISK_S", "BRENTCMDUSD", cm, sm_utc["BRENTCMDUSD"], hd))
        add(f"H0_RISK_S_EU_{hd}d", "H0_RISK", "EURUSD", lambda cm, hd=hd: run_hyb_0sw("RISK_S", "EURUSD", cm, sm_utc["EURUSD"], hd))
        add(f"H0_RISK_L_UJ_{hd}d", "H0_RISK", "USDJPY", lambda cm, hd=hd: run_hyb_0sw("RISK_L", "USDJPY", cm, sm_utc["USDJPY"], hd))
        add(f"H0_SRB_LS_AU_{hd}d", "H0_SRB", "XAUUSD", lambda cm, hd=hd: run_hyb_0sw("SRB_LS", "XAUUSD", cm, sm_utc["XAUUSD"], hd))

    # 4. Connors Cumulative 2-Day RSI(2) (L+S trend-filtered, ALL 7 mkts)
    for s in MKTS:
        add(f"CRSI2_{s}", "CRSI2", s, lambda cm, s=s: run_cum_rsi2(s, cm, 25.0))

    # 5. Weekly Bar (W1) Reversal vs Momentum (ALL 7 mkts)
    for rev in [True, False]:
        tag = "REV" if rev else "MOM"
        for s in MKTS:
            add(f"W1_{tag}_{s}", f"W1_{tag}", s, lambda cm, s=s, rev=rev: run_weekly(s, cm, rev, 1.0))

    # 6. Causal M15 Inside-Day & NR4 Breakout (EOD flat, ZERO SWAP, ALL 7 mkts!)
    for pat in ["id", "nr4"]:
        for s in MKTS:
            add(f"CCR_{pat}_{s}", f"CCR_{pat}", s, lambda cm, s=s, pat=pat: run_causal_crabel_pattern(s, cm, pat))

    by_fam: dict[str, list[dict]] = {}
    for r in results:
        by_fam.setdefault(r["fam"], []).append(r)
    fam_sum = []
    for fam, rows in by_fam.items():
        fam_sum.append({
            "fam": fam, "vars": len(rows),
            "pos2": sum(1 for r in rows if r["pf2"] > 1.0 and r["net2"] > 0),
            "avg_pf1": round(float(np.mean([r["pf1"] for r in rows])), 3),
            "avg_pf2": round(float(np.mean([r["pf2"] for r in rows])), 3),
            "avg_shM2": round(float(np.mean([r["sh_med_m2"] for r in rows])), 3),
            "avg_swp_pct": round(float(np.mean([r["swp_pct"] for r in rows])), 1),
        })
    fam_sum.sort(key=lambda x: (x["avg_pf2"], x["pos2"]), reverse=True)

    wins = sorted(
        [r for r in results if r["pf2"] >= 1.15 and r["h1"] > 0 and r["h2"] > 0],
        key=lambda x: (x["yp2"], x["sh_med_m2"], x["pf2"]),
        reverse=True,
    )

    OUT_JSON.write_text(json.dumps({
        "period": "DEV_ONLY_2018_2021",
        "n_tests": len(results),
        "family_summary": fam_sum,
        "winners": wins,
        "all_results": results,
    }, indent=2))

    print(f"\n=== WAVE 4 DEEP STRUCTURAL & ZERO-SWAP HYBRIDS DEV (2018-2021) | N={len(results)} ===")
    print(f"{'Family':<18} {'Vars':>4} {'+2x':>4} {'AvgPF1':>7} {'AvgPF2':>7} {'AvgShM2':>8} {'Swp%F':>6}")
    for f in fam_sum:
        print(f"{f['fam']:<18} {f['vars']:>4} {f['pos2']:>4} {f['avg_pf1']:>7.3f} {f['avg_pf2']:>7.3f} {f['avg_shM2']:>8.3f} {f['avg_swp_pct']:>6.1f}")

    print(f"\n--- WINNERS (PF2>=1.15, H1>0 & H2>0): {len(wins)} / {len(results)} ---")
    print(f"{'Name':<28} {'N':>4} {'PF1':>5} {'PF2':>5} {'Net2':>6} {'ShM2%':>6} {'YP':>2} {'H1/H2':>13} {'DD2':>5} {'Fr1%':>5} {'Swp%':>5}")
    for r in wins[:40]:
        print(f"{r['name']:<28} {r['n']:>4} {r['pf1']:>5.2f} {r['pf2']:>5.2f} {r['net2']:>6.1f} {r['sh_med_m2']:>6.2f} {r['yp2']:>2} {r['h1']:>+6.1f}/{r['h2']:>+5.1f} {r['dd2']:>5.1f} {r['fr1']:>5.1f} {r['swp_pct']:>5.1f}")


if __name__ == "__main__":
    main()

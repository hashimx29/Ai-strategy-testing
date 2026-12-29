"""Step 4: Upgrade & Screen ALL Non-Included Positive / Near-Video Strategies on 2018-2021 ONLY.

STRICTLY 2018-01-01 .. 2021-12-31 UTC! ZERO >= 2022 data loaded or consulted!
REAL observed spreads (with REAL_SPREAD_FLOOR fallback = 3.07 pts US100, etc.) + 2x stress + H1/H2 stability!
Goal: give every non-included video strategy a fair, rigorous upgrade attempt before deciding whether
      ANY of them genuinely improve #1 Core 4 or #2 Top 6 on 2018-2021.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))

from engine.auditor.audit import audit_script
from engine.core_engine.execution_costs import ExecutionEngine
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from BacktesterScripts.promax_ablate_top6_2018_2021 import (
    END_UTC,
    FX_SYMS,
    HOLDOUT_SYMS,
    MID_UTC,
    NORM_SYMS,
    REAL_SPREAD_FLOOR,
    STARTING_EQ,
    START_UTC,
    _adx,
    _atr,
    _eval_full,
    _in_win,
    _load,
    _sp,
    s12_run,
)
from BacktesterScripts.run_exact_s001_to_s005 import gotobi_dates_for_range

REPORT_PATH = REPO_ROOT / "reports" / "promax_non_included_2018_2021.json"


# 1. S02 Gotobi USDJPY M1 (fixed 0.001 lot, real spreads + upgrades)
def s02_run(cm: float = 1.0, mode: str = "base") -> list:
    df = _load("USDJPY", 1)
    if df is None: return []
    df = df[df.index >= pd.Timestamp("2017-10-01", tz="UTC")].copy()
    g_dates = gotobi_dates_for_range(2018, 2021)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig("S02_Gotobi", 2, "backtester", STARTING_EQ, max_trades_per_day_per_pair=2), eng)
    jst = df.copy()
    jst.index = jst.index.tz_convert("Asia/Tokyo")
    jst["d"] = jst.index.date
    jst["hm"] = jst.index.hour * 100 + jst.index.minute
    d_c = jst.groupby("d")["close"].last()
    ema50 = d_c.ewm(span=50, adjust=False).mean().shift(1)
    prev_c = d_c.shift(1)
    for d, g in jst.groupby("d", sort=True):
        if d not in g_dates or pd.Timestamp(d) < pd.Timestamp("2018-01-01"): continue
        if mode == "no_fri" and d.weekday() == 4: continue
        if mode == "only_long_trend" and (d in ema50.index and np.isfinite(ema50.loc[d]) and prev_c.loc[d] < ema50.loc[d]): continue
        if mode == "skip_dec" and d.month == 12: continue
        legs = []
        if mode in ("base", "no_fri", "only_long_trend", "skip_dec"):
            legs = [(1, 0, 955), (-1, 955, 1455)]
        elif mode == "long_only":
            legs = [(1, 0, 955)]
        elif mode == "short_only":
            legs = [(-1, 955, 1455)]
        elif mode == "short_1000_1200":
            legs = [(-1, 1000, 1200)]
        for dr, hm_in, hm_out in legs:
            b_in = g[g["hm"] >= hm_in]
            b_out = g[g["hm"] >= hm_out]
            if len(b_in) == 0 or len(b_out) == 0: continue
            e_row, x_row = b_in.iloc[0], b_out.iloc[0]
            e_ts, x_ts = b_in.index[0].tz_convert("UTC"), b_out.index[0].tz_convert("UTC")
            if x_ts <= e_ts: continue
            sp0 = float(e_row["spread"]) if ("spread" in e_row and pd.notna(e_row["spread"]) and e_row["spread"] > 0) else REAL_SPREAD_FLOOR["USDJPY"]
            spx = float(x_row["spread"]) if ("spread" in x_row and pd.notna(x_row["spread"]) and x_row["spread"] > 0) else REAL_SPREAD_FLOOR["USDJPY"]
            ds = d.strftime("%Y-%m-%d")
            if pm.request_signal_slot("USDJPY", ds):
                res = eng.execute_trade("USDJPY", dr, float(e_row["open"]), float(x_row["open"]), 0.001, e_ts, x_ts, "gotobi_time", None, None, sp0, spx, risk_usd_override=0.05)
                pm.log_trade_from_execution("USDJPY", ds, res, 0.0005, 0.05)
    return _in_win(pm.trades)


# 2. S04c 5d Low Mean Reversion above SMA50 (multi-market!)
def s04c_run(sym: str, cm: float = 1.0, mode: str = "base") -> list:
    df = _load(sym, 60)
    if df is None: return []
    d1 = df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    d1["bc"] = df["close"].resample("1D").count().reindex(d1.index).fillna(0)
    d1["sp"] = df["spread"].resample("1D").median().reindex(d1.index) if "spread" in df.columns else np.nan
    d1 = d1[d1["bc"] >= 4].copy()
    if len(d1) < 80: return []
    tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()], axis=1).max(axis=1)
    d1["atr"] = tr.rolling(14).mean().shift(1)
    d1["sma50"] = d1["close"].rolling(50, min_periods=50).mean()
    d1["sma200"] = d1["close"].rolling(200, min_periods=80).mean()
    d1["lo5"] = d1["low"].rolling(5).min().shift(1)
    d1["lo3"] = d1["low"].rolling(3).min().shift(1)
    d1["sma5"] = d1["close"].rolling(5).mean()
    sp_arr = d1["sp"].to_numpy()
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"S04c_{sym}", 4, "backtester", STARTING_EQ), eng)
    days = list(d1.index)
    i = 55
    while i < len(days) - 10:
        a = float(d1["atr"].iloc[i])
        sm = float(d1["sma200" if mode == "sma200" else "sma50"].iloc[i])
        lv = float(d1["lo3" if mode == "lo3_sma50" else "lo5"].iloc[i])
        if days[i] >= START_UTC and np.isfinite(a) and a > 0 and np.isfinite(sm) and np.isfinite(lv):
            if float(d1["close"].iloc[i]) > sm and float(d1["close"].iloc[i]) < lv:
                entry = float(d1["open"].iloc[i + 1])
                sl_px = entry - (2.5 if mode != "sl30" else 3.0) * a
                x_i, x_px, rsn = min(len(days) - 1, i + 1 + 8), float(d1["close"].iloc[min(len(days) - 1, i + 1 + 8)]), "time_8d"
                for k in range(i + 1, x_i + 1):
                    hit = eng.resolve_bar_exit(1, float(d1["open"].iloc[k]), float(d1["high"].iloc[k]), float(d1["low"].iloc[k]), sl_px, None)
                    if hit is not None: x_px, x_i, rsn = hit[0], k, hit[1]; break
                    if k > i + 1:
                        ck = float(d1["close"].iloc[k])
                        if mode == "exit_prevhi" and ck > float(d1["high"].iloc[k - 1]): x_px, x_i, rsn = ck, k, "prev_hi"; break
                        if mode != "exit_prevhi" and ck > float(d1["sma5"].iloc[k]): x_px, x_i, rsn = ck, k, "sma5"; break
                ds = days[i + 1].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    res = eng.execute_trade(sym, 1, entry, x_px, lots, days[i + 1], days[x_i], rsn, sl_px, None, _sp(sp_arr, i + 1, sym), _sp(sp_arr, x_i, sym), risk_usd_override=ru)
                    pm.log_trade_from_execution(sym, ds, res, er, ru)
                    i = x_i + 1; continue
        i += 1
    return _in_win(pm.trades)


# 3. S05 30m ORB + SMA20 (user's inline prompt spec!)
def s05_run(sym: str, cm: float = 1.0, mode: str = "long_eod") -> list:
    df = _load(sym, 15)
    if df is None: return []
    tz = "Europe/London" if sym in FX_SYMS else ("Europe/Berlin" if sym == "DAX" else "America/New_York")
    sh, sm = (8, 0) if sym in FX_SYMS else ((8, 20) if sym == "XAUUSD" else ((9, 0) if sym == "DAX" else (9, 30)))
    loc = df.copy()
    loc.index = loc.index.tz_convert(tz)
    loc["day"] = loc.index.normalize().tz_localize(None)
    loc["mod"] = loc.index.hour * 60 + loc.index.minute
    s_m, e_m, f_m = sh * 60 + sm, sh * 60 + sm + 30, 16 * 60
    sess = loc[(loc["mod"] >= s_m) & (loc["mod"] <= f_m)]
    d_c = sess.groupby("day")["close"].last()
    sma20 = d_c.rolling(20).mean().shift(1)
    sma50 = d_c.rolling(50, min_periods=20).mean().shift(1)
    pc = d_c.shift(1)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"S05_{sym}", 5, "backtester", STARTING_EQ), eng)
    hist_r: list[float] = []
    for d, g in loc.groupby("day", sort=True):
        mo = g[(g["mod"] >= s_m) & (g["mod"] < e_m)]
        af = g[(g["mod"] >= e_m) & (g["mod"] <= f_m)]
        if len(mo) < 2 or len(af) < 4: continue
        hi, lo = float(mo["high"].max()), float(mo["low"].min())
        rng = hi - lo
        med = float(np.median(hist_r[-20:])) if len(hist_r) >= 10 else np.nan
        hist_r.append(rng)
        if d < pd.Timestamp("2018-01-01") or rng <= 0 or (np.isfinite(med) and rng > 1.3 * med): continue
        if mode == "no_fri" and d.weekday() == 4: continue
        if mode == "skip_mon" and d.weekday() == 0: continue
        if d not in sma20.index or not np.isfinite(sma20.loc[d]): continue
        sm_ref = sma50.loc[d] if mode == "sma50_long_eod" else sma20.loc[d]
        if not np.isfinite(sm_ref): continue
        allow_dr = 1 if pc.loc[d] > sm_ref else -1
        if mode in ("long_eod", "long_4R", "long_2R", "long_be1R", "sma50_long_eod", "no_fri", "skip_mon") and allow_dr != 1: continue
        op, h, l, c = af["open"].to_numpy(), af["high"].to_numpy(), af["low"].to_numpy(), af["close"].to_numpy()
        sp = af["spread"].to_numpy() if "spread" in af.columns else None
        idxs = af.index
        for k in range(len(af) - 1):
            dr = 1 if (allow_dr == 1 and c[k] > hi) else (-1 if (allow_dr == -1 and c[k] < lo) else 0)
            if dr != 0:
                entry = float(op[k + 1])
                sl_px = lo if dr == 1 else hi
                rdist = dr * (entry - sl_px)
                if rdist <= 0: break
                tp_px = (entry + dr * 4.0 * rdist) if mode in ("ls_4R", "long_4R") else ((entry + dr * 2.0 * rdist) if mode == "long_2R" else None)
                st_cur, be_done = sl_px, False
                x_i, x_px, rsn = len(af) - 1, float(c[-1]), "eod"
                for m in range(k + 1, len(af)):
                    hit = eng.resolve_bar_exit(dr, float(op[m]), float(h[m]), float(l[m]), st_cur, tp_px)
                    if hit is not None: x_px, rsn, x_i = hit[0], ("be" if be_done and hit[1] == "sl" else hit[1]), m; break
                    if mode == "long_be1R" and not be_done:
                        fav = float(h[m]) if dr == 1 else float(l[m])
                        if dr * (fav - entry) >= 1.0 * rdist: st_cur, be_done = entry, True
                ds = d.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    res = eng.execute_trade(sym, dr, entry, x_px, lots, idxs[k + 1].tz_convert("UTC"), idxs[x_i].tz_convert("UTC"), rsn, sl_px, tp_px, _sp(sp, k + 1, sym), _sp(sp, x_i, sym), risk_usd_override=ru)
                    pm.log_trade_from_execution(sym, ds, res, er, ru)
                break
    return _in_win(pm.trades)


# 4. S06 Regime-Switching Trend (Donchian12 + ADX>25 + ER>0.35, H1)
def s06_run(sym: str, cm: float = 1.0, mode: str = "base") -> list:
    df = _load(sym, 60)
    if df is None: return []
    a = _atr(df, 14).shift(1).to_numpy()
    ad = _adx(df, 14).shift(1).to_numpy()
    er = ((df["close"] - df["close"].shift(24)).abs() / df["close"].diff().abs().rolling(24).sum().replace(0, np.nan)).shift(1).to_numpy()
    dch = df["high"].rolling(12).max().shift(1).to_numpy()
    dcl = df["low"].rolling(12).min().shift(1).to_numpy()
    em200 = df["close"].ewm(span=200, adjust=False).mean().shift(1).to_numpy()
    lhr = df.index.tz_convert("Europe/London").hour.to_numpy()
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"S06_{sym}", 6, "backtester", STARTING_EQ), eng)
    i, n = 50, len(df)
    while i < n - 3:
        ts_n = idxs[i + 1]
        if ts_n >= START_UTC and ts_n <= END_UTC and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(ad[i]) and np.isfinite(er[i]) and ad[i] > 25 and er[i] > 0.35:
            if mode == "lon_ny" and not (7 <= lhr[i] <= 19): i += 1; continue
            dr = 1 if c[i] > dch[i] else (-1 if c[i] < dcl[i] else 0)
            if mode == "long_only" and dr != 1: dr = 0
            if mode == "ema200" and np.isfinite(em200[i]) and dr * (c[i] - em200[i]) < 0: dr = 0
            if dr != 0:
                entry = float(op[i + 1])
                sl_px = entry - dr * (2.0 if mode == "wide_sl" else 1.5) * float(a[i])
                tp_px = (entry + dr * 4.0 * float(a[i])) if mode == "wide_tp" else (entry + dr * 3.0 * float(a[i]))
                x_i, x_px, rsn = min(n - 1, i + 1 + 36), float(c[min(n - 1, i + 1 + 36)]), "time"
                for k in range(i + 1, x_i + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, tp_px)
                    if hit is not None: x_px, rsn, x_i = hit[0], hit[1], k; break
                ds = ts_n.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_p = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    res = eng.execute_trade(sym, dr, entry, x_px, lots, ts_n, idxs[x_i], rsn, sl_px, tp_px, _sp(sp, i + 1, sym), _sp(sp, x_i, sym), risk_usd_override=ru)
                    pm.log_trade_from_execution(sym, ds, res, er_p, ru)
                    i = x_i + 1; continue
        i += 1
    return _in_win(pm.trades)


# 5. S07 BB-inside-Keltner Squeeze Release (H1)
def s07_run(sym: str, cm: float = 1.0, mode: str = "lon_ny") -> list:
    df = _load(sym, 60)
    if df is None: return []
    a_s = _atr(df, 20).shift(1)
    mid = df["close"].rolling(20).mean().shift(1)
    sd20 = df["close"].rolling(20).std().shift(1)
    sq = (((mid + 2.0 * sd20) < (mid + 1.5 * a_s)) & ((mid - 2.0 * sd20) > (mid - 1.5 * a_s))).astype(int)
    sq_p = sq.rolling(5).sum().shift(1).to_numpy()
    kcu, kcl = (mid + 1.5 * a_s).to_numpy(), (mid - 1.5 * a_s).to_numpy()
    a = a_s.to_numpy()
    ad = _adx(df, 14).shift(1).to_numpy()
    em200 = df["close"].ewm(span=200, adjust=False).mean().shift(1).to_numpy()
    lhr = df.index.tz_convert("Europe/London").hour.to_numpy()
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"S07_{sym}", 7, "backtester", STARTING_EQ), eng)
    i, n = 45, len(df)
    while i < n - 3:
        ts_n = idxs[i + 1]
        if ts_n >= START_UTC and ts_n <= END_UTC and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(sq_p[i]) and sq_p[i] >= 3:
            if mode in ("lon_ny", "lon_ny_adx20", "lon_ny_ema200", "lon_ny_long", "lon_ny_tp3", "lon_ny_be15") and not (7 <= lhr[i] <= 19): i += 1; continue
            if mode == "lon_ny_adx20" and (not np.isfinite(ad[i]) or ad[i] < 20): i += 1; continue
            dr = 1 if c[i] > kcu[i] else (-1 if c[i] < kcl[i] else 0)
            if mode == "lon_ny_long" and dr != 1: dr = 0
            if mode == "lon_ny_ema200" and np.isfinite(em200[i]) and dr * (c[i] - em200[i]) < 0: dr = 0
            if dr != 0:
                entry = float(op[i + 1])
                rdist = 2.5 * float(a[i])
                sl_px = entry - dr * rdist
                tp_px = (entry + dr * 3.0 * rdist) if mode == "lon_ny_tp3" else None
                st_cur, be_done = sl_px, False
                x_i, x_px, rsn = min(n - 1, i + 1 + 48), float(c[min(n - 1, i + 1 + 48)]), "time"
                for k in range(i + 1, x_i + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), st_cur, tp_px)
                    if hit is not None: x_px, rsn, x_i = hit[0], hit[1], k; break
                    if mode == "lon_ny_be15" and not be_done:
                        fav = float(h[k]) if dr == 1 else float(l[k])
                        if dr * (fav - entry) >= 1.5 * rdist: st_cur, be_done = entry, True
                ds = ts_n.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_p = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    res = eng.execute_trade(sym, dr, entry, x_px, lots, ts_n, idxs[x_i], rsn, sl_px, tp_px, _sp(sp, i + 1, sym), _sp(sp, x_i, sym), risk_usd_override=ru)
                    pm.log_trade_from_execution(sym, ds, res, er_p, ru)
                    i = x_i + 1; continue
        i += 1
    return _in_win(pm.trades)


# 6. S14a Gold London BO (STRICTLY CAUSAL next-bar open!)
def s14a_run(cm: float = 1.0, mode: str = "base") -> list:
    df = _load("XAUUSD", 60)
    if df is None: return []
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig("S14a_XAU", 14, "backtester", STARTING_EQ), eng)
    loc = df.copy()
    loc["ema100"] = loc["close"].ewm(span=100, adjust=False).mean().shift(1)
    loc["atr"] = _atr(loc, 14).shift(1)
    loc.index = loc.index.tz_convert("Europe/London")
    loc["sess"] = (loc.index + pd.Timedelta(hours=4)).normalize().tz_localize(None)
    loc["hr"] = loc.index.hour
    for d, g in loc.groupby("sess", sort=True):
        if d < pd.Timestamp("2018-01-01"): continue
        rb = g[(g["hr"] >= 20) | (g["hr"] < 5)]
        tb = g[(g["hr"] >= 5) & (g["hr"] < 18)]
        if len(rb) < 5 or len(tb) < 5: continue
        hi, lo = float(rb["high"].max()), float(rb["low"].min())
        rng = hi - lo
        if rng < (6.0 if mode != "rng8" else 8.0): continue
        for pk in range(len(tb) - 1):
            cl = float(tb["close"].iloc[pk])
            if cl > hi or cl < lo:
                dr = 1 if cl > hi else -1
                if mode == "long_only" and dr != 1: break
                if mode == "ema100" and np.isfinite(tb["ema100"].iloc[pk]) and dr * (cl - float(tb["ema100"].iloc[pk])) < 0: break
                ei = pk + 1
                entry = float(tb["open"].iloc[ei])
                sl_px = (0.5 * (hi + lo)) if mode == "mid_sl" else (lo if dr == 1 else hi)
                risk = dr * (entry - sl_px)
                if risk <= 0: break
                tp_px = entry + dr * (3.0 if mode == "tp3" else 2.0) * rng
                x_px, t_out, rsn, x_i = float(tb["close"].iloc[-1]), tb.index[-1].tz_convert("UTC"), "eod", len(tb) - 1
                for m in range(ei, len(tb)):
                    r2 = tb.iloc[m]
                    hit = eng.resolve_bar_exit(dr, float(r2["open"]), float(r2["high"]), float(r2["low"]), sl_px, tp_px)
                    if hit is not None: x_px, rsn, t_out, x_i = hit[0], hit[1], tb.index[m].tz_convert("UTC"), m; break
                ds = d.strftime("%Y-%m-%d")
                if pm.request_signal_slot("XAUUSD", ds):
                    sp0 = float(tb["spread"].iloc[ei]) if ("spread" in tb.columns and pd.notna(tb["spread"].iloc[ei]) and tb["spread"].iloc[ei] > 0) else REAL_SPREAD_FLOOR["XAUUSD"]
                    spx = float(tb["spread"].iloc[x_i]) if ("spread" in tb.columns and pd.notna(tb["spread"].iloc[x_i]) and tb["spread"].iloc[x_i] > 0) else REAL_SPREAD_FLOOR["XAUUSD"]
                    lots, ru, er = pm.calculate_position_size("XAUUSD", entry, sl_px, 0.01)
                    res = eng.execute_trade("XAUUSD", dr, entry, x_px, lots, tb.index[ei].tz_convert("UTC"), t_out, rsn, sl_px, tp_px, sp0, spx, risk_usd_override=ru)
                    pm.log_trade_from_execution("XAUUSD", ds, res, er, ru)
                break
    return _in_win(pm.trades)


# 7. S15 H4 ADX>20 EMA 10/50 (across all 8 holdout-capable markets!)
def s15_run(sym: str, cm: float = 1.0, mode: str = "base") -> list:
    df = _load(sym, 240)
    if df is None: return []
    a = _atr(df, 14).shift(1).to_numpy()
    ad = _adx(df, 14).shift(1).to_numpy()
    ef = df["close"].ewm(span=(20 if mode == "ema20_50" else 10), adjust=False).mean().shift(1).to_numpy()
    es = df["close"].ewm(span=50, adjust=False).mean().shift(1).to_numpy()
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"S15_{sym}", 15, "backtester", STARTING_EQ), eng)
    adx_thr = 25 if mode == "adx25" else 20
    i, n = 55, len(df)
    while i < n - 3:
        ts_n = idxs[i + 1]
        if ts_n >= START_UTC and ts_n <= END_UTC and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(ad[i]) and ad[i] > adx_thr:
            dr = 1 if (ef[i - 1] <= es[i - 1] and ef[i] > es[i]) else (-1 if (ef[i - 1] >= es[i - 1] and ef[i] < es[i]) else 0)
            if mode == "long_only" and dr != 1: dr = 0
            if dr != 0:
                entry = float(op[i + 1])
                sl_px = entry - dr * (2.5 if mode == "sl25" else 3.0) * float(a[i])
                x_i, x_px, rsn = min(n - 1, i + 1 + 42), float(c[min(n - 1, i + 1 + 42)]), "time"
                for k in range(i + 1, x_i + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None: x_px, rsn, x_i = hit[0], hit[1], k; break
                    if (dr == 1 and ef[k] < es[k]) or (dr == -1 and ef[k] > es[k]): x_px, rsn, x_i = float(c[k]), "ma_x", k; break
                ds = ts_n.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_p = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    res = eng.execute_trade(sym, dr, entry, x_px, lots, ts_n, idxs[x_i], rsn, sl_px, None, _sp(sp, i + 1, sym), _sp(sp, x_i, sym), risk_usd_override=ru)
                    pm.log_trade_from_execution(sym, ds, res, er_p, ru)
                    i = x_i + 1; continue
        i += 1
    return _in_win(pm.trades)


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    tests = [
        ("S02_Gotobi_UJ", [(m, lambda cm, m=m: s02_run(cm, m)) for m in ["base", "no_fri", "only_long_trend", "skip_dec", "long_only", "short_only", "short_1000_1200"]]),
        ("S04c_5dLow", [(f"{s}_{m}", lambda cm, s=s, m=m: s04c_run(s, cm, m)) for s in ["US100", "US30", "XAUUSD", "BRENTCMDUSD", "EURGBP"] for m in ["base", "sma200", "exit_prevhi"]]),
        ("S05_ORB30", [(f"{s}_{m}", lambda cm, s=s, m=m: s05_run(s, cm, m)) for s in ["US100", "US30", "XAUUSD", "DAX"] for m in ["ls_4R", "long_eod", "long_4R", "long_be1R", "sma50_long_eod"]]),
        ("S06_RegimeTrend", [(f"{s}_{m}", lambda cm, s=s, m=m: s06_run(s, cm, m)) for s in ["US100", "US30", "XAUUSD", "USDJPY", "EURUSD", "BRENTCMDUSD"] for m in ["base", "lon_ny", "ema200", "long_only"]]),
        ("S07_Squeeze", [(f"{s}_{m}", lambda cm, s=s, m=m: s07_run(s, cm, m)) for s in ["XAUUSD", "US100", "US30", "USDJPY", "BRENTCMDUSD"] for m in ["lon_ny", "lon_ny_adx20", "lon_ny_ema200", "lon_ny_long", "lon_ny_be15"]]),
        ("S12_13_FR_H4", [
            ("FR_Gold_H1_p84", lambda cm: s12_run("XAUUSD", cm, tf=60, piv=(8, 4))),
            ("FR_Gold_H4_p53", lambda cm: s12_run("XAUUSD", cm, tf=240, piv=(5, 3), sess="all")),
            ("FR_Gold_H4_p84", lambda cm: s12_run("XAUUSD", cm, tf=240, piv=(8, 4), sess="all")),
            ("FR_Gold_H1_ema100", lambda cm: s12_run("XAUUSD", cm, tf=60, piv=(8, 4), trend="ema100")),
            ("FR_Yen_H1_p126", lambda cm: s12_run("USDJPY", cm, tf=60, piv=(12, 6))),
            ("FR_Yen_H4_p53", lambda cm: s12_run("USDJPY", cm, tf=240, piv=(5, 3), sess="all")),
            ("FR_Yen_H4_p84", lambda cm: s12_run("USDJPY", cm, tf=240, piv=(8, 4), sess="all")),
            ("FR_Yen_H1_ema100", lambda cm: s12_run("USDJPY", cm, tf=60, piv=(12, 6), trend="ema100")),
            ("FR_Yen_H1_be035", lambda cm: s12_run("USDJPY", cm, tf=60, piv=(12, 6), be_buf=0.35)),
            ("FR_US30_H4_p53", lambda cm: s12_run("US30", cm, tf=240, piv=(5, 3), sess="all")),
        ]),
        ("S14a_Gold_LonBO", [(m, lambda cm, m=m: s14a_run(cm, m)) for m in ["base", "long_only", "ema100", "rng8", "mid_sl", "tp3"]]),
        ("S15_H4_ADX", [(f"{s}_{m}", lambda cm, s=s, m=m: s15_run(s, cm, m)) for s in HOLDOUT_SYMS for m in ["base", "adx25", "long_only", "ema20_50"]]),
    ]

    all_out = {}
    for fam, items in tests:
        rows = []
        for lbl, fn in items:
            m = _eval_full(fn)
            rows.append({"variant": lbl, **m})
        rows_sorted = sorted(rows, key=lambda r: (r["both_halves_pos"], r["pf2x"] >= 1.0, r["calmar"]), reverse=True)
        print(f"\n=== {fam} (Top 6 by Calmar & Stability, 2018–2021 RealSp) ===", flush=True)
        for r in rows_sorted[:6]:
            tag = "★" if (r["calmar"] >= 0.60 and r["pf"] >= 1.20 and r["pf2x"] >= 1.05 and r["both_halves_pos"] and r["n"] >= 20) else " "
            print(f" {tag} {r['variant']:26s} | n={r['n']:3d} | WR={r['wr']:4.1f}% | PF={r['pf']:.3f} (2x={r['pf2x']:.3f}) | Net=${r['net']:+6.2f} | DD={r['dd']:5.2f}% | Cal={r['calmar']:+5.2f} | H1/H2=${r['h1_net']:+5.1f}/{r['h2_net']:+5.1f}", flush=True)
        all_out[fam] = rows_sorted

    REPORT_PATH.write_text(json.dumps(all_out, indent=2))
    print(f"\nSAVED: {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()

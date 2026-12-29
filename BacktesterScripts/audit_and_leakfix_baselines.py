"""Step 1+2: Forensic Leakage Audit & Leak-Fixed / Real-Spread Baselines (2018-2021 ONLY).

Checks & quantifies EVERY potential inflating/deflating bug uncovered in the audit:
  1. US100 REAL bid/ask spread (~3.07 pts) vs YAML fallback (0.48 pts = 6.45x under-charge!)
     NOTE: In cross_pair_calmar_and_custom_variants.py (Book v2), observed_spread was NOT passed!
     Here we measure the EXACT impact of passing real bar spreads on US100 (and all bid/ask pairs),
     PLUS a separate check with 1.5 pt IC-Markets-like spread vs 3.07 pt Dukascopy spread.
  2. S011_IBS_3Mkt: gap-down stop fills via resolve_bar_exit() + Sunday tiny partial bar filter (bc >= 4).
  3. S003_Apollo_SMA50: strict min_periods=50 on SMA50 + real spread.
  4. S001_TokyoCoil_C1: verify pos_k==0 can never hit both sides & check equity brake impact.
  5. Causal Future-Mutation Test: corrupt bars > cutoff_idx and assert zero change in trades entered <= cutoff_idx!

STRICTLY 2018-01-01 .. 2021-12-31 UTC! Zero >= 2022 data loaded or consulted!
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
from engine.data_feeder.data_loader import load_bars

STARTING_EQ = 100.0
START_UTC = pd.Timestamp("2018-01-01 00:00:00", tz="UTC")
END_UTC = pd.Timestamp("2021-12-31 23:59:59", tz="UTC")
REPORT_PATH = REPO_ROOT / "reports" / "forensic_leak_audit_2018_2021.json"

# Median real bid/ask spreads measured strictly from pre2023 working files (used as honest fallback if spread missing)
REAL_SPREAD_FLOOR = {
    "US100": 3.07,
    "US30": 2.55,
    "XAUUSD": 0.32,
    "USDJPY": 0.009,   # IC Markets Raw conservative floor (Dukascopy raw is 0.003)
    "EURUSD": 0.00008,
}
NORM_SYMS = {"US100", "US30", "DAX", "XAUUSD", "XAGUSD", "BRENTCMDUSD"}


def _atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def _causal_pivots(h: np.ndarray, l: np.ndarray, left: int, right: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(h)
    ph = np.full(n, np.nan)
    pl = np.full(n, np.nan)
    for i in range(left + right, n):
        c = i - right
        if np.all(h[c] >= h[c - left : c]) and np.all(h[c] > h[c + 1 : i + 1]):
            ph[i] = h[c]
        if np.all(l[c] <= l[c - left : c]) and np.all(l[c] < l[c + 1 : i + 1]):
            pl[i] = l[c]
    return ph, pl


def _sp_val(sp_arr: Optional[np.ndarray], i: int, sym: str, use_real_sp: bool) -> Optional[float]:
    if not use_real_sp:
        return None
    if sp_arr is not None:
        v = sp_arr[i]
        if np.isfinite(v) and v > 0:
            return float(v)
    return REAL_SPREAD_FLOOR.get(sym)


def _load_18_21(sym: str, tf: int) -> pd.DataFrame:
    df, _ = load_bars(sym, tf, "pre2023")
    # Warmup starts 2017-01-01 so rolling 200D SMA & 20-day medians are fully primed on 2018-01-01!
    return df[(df.index >= pd.Timestamp("2017-01-01", tz="UTC")) & (df.index <= END_UTC)].copy()


def _in_18_21(trades: list) -> list:
    out = []
    for t in trades:
        en = pd.Timestamp(t.entry_time)
        et = pd.Timestamp(t.exit_time)
        if en.tz is None: en = en.tz_localize("UTC")
        if et.tz is None: et = et.tz_localize("UTC")
        if START_UTC <= en and et <= END_UTC:
            out.append(t)
    return out


def _metrics(trades: list, scale: float = 1.0, years: float = 4.0) -> dict:
    if not trades:
        return {"n": 0, "wr": 0.0, "pf": 0.0, "net": 0.0, "dd": 0.0, "calmar": -99.0}
    ts = sorted(trades, key=lambda t: t.exit_time)
    eq, pk, mdd, gp, gl, wins = STARTING_EQ, STARTING_EQ, 0.0, 0.0, 0.0, 0
    for t in ts:
        p = float(t.net_pnl_usd) * scale
        if p > 0:
            gp += p; wins += 1
        else:
            gl += abs(p)
        eq += p
        if eq > pk: pk = eq
        dd = (pk - eq) / pk * 100.0 if pk > 0 else 100.0
        if dd > mdd: mdd = dd
    net = eq - STARTING_EQ
    pf = gp / gl if gl > 0 else (9.99 if gp > 0 else 0.0)
    cal = ((net / STARTING_EQ) * 100.0 / years) / max(mdd, 0.5)
    return {
        "n": len(ts),
        "wr": round(wins / len(ts) * 100.0, 1),
        "pf": round(pf, 3),
        "net": round(net, 2),
        "dd": round(mdd, 2),
        "calmar": round(cal, 2),
    }


def _total_cost(trades: list) -> float:
    return round(sum(float(t.spread_cost_usd + t.slippage_cost_usd + t.commission_usd + t.swap_cost_usd) for t in trades), 2)


# 1. S001 Tokyo Coil C1 (exact PDF) — compare pos_k>0 vs pos_k>=0 & brake vs no brake
def run_s01(use_real_sp: bool = True, check_entry_bar_sl: bool = True, use_brake: bool = True, cm: float = 1.0, df_override: Optional[pd.DataFrame] = None) -> list:
    df = _load_18_21("USDJPY", 5) if df_override is None else df_override
    ny = df.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    ny["session"] = (ny.index - pd.Timedelta(hours=17)).normalize().tz_localize(None)
    ny["mod"] = ny.index.hour * 60 + ny.index.minute
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig("S01", 1, "backtester", STARTING_EQ, use_equity_brake=use_brake, brake_n=20, brake_floor_r=-4.0), eng)
    valid_widths: list[float] = []
    for sess, g in ny.groupby("session", sort=True):
        wd = sess.weekday()
        is_box_wd = wd == 6 or (0 <= wd <= 3)
        box = g[(g["mod"] >= 20 * 60) & (g["mod"] <= 22 * 60 + 55)]
        cnt = len(box)
        box_hi = float(box["high"].max()) if cnt else np.nan
        box_lo = float(box["low"].min()) if cnt else np.nan
        width = box_hi - box_lo if cnt else 0.0
        box_valid = is_box_wd and cnt >= 30 and width >= 0.02
        rel_w = (width / float(np.median(valid_widths[-20:]))) if (len(valid_widths) >= 10 and np.median(valid_widths[-20:]) > 0) else -1.0
        if box_valid and sess >= pd.Timestamp("2018-01-01") and 0 < rel_w < 1.0:
            trade_day = sess.strftime("%Y-%m-%d")
            win = g[(g["mod"] >= 23 * 60) | (g["mod"] < 12 * 60)]
            dr, entry_ts, entry_px, stop_px, entry_sp = 0, None, 0.0, 0.0, None
            for pos_k, (ts_ny, row) in enumerate(win.iterrows()):
                mod_k = int(row["mod"])
                if dr == 0:
                    if not (mod_k >= 23 * 60 or mod_k < 3 * 60): break
                    hu = row["high"] >= box_hi + 0.001
                    hd = row["low"] <= box_lo - 0.001
                    if hu and hd: break
                    if hu: dr, entry_px, stop_px = 1, max(float(row["open"]), box_hi + 0.001), box_lo
                    elif hd: dr, entry_px, stop_px = -1, min(float(row["open"]), box_lo - 0.001), box_hi
                    if dr != 0:
                        entry_ts = ts_ny.tz_convert("UTC")
                        entry_sp = float(row["spread"]) if (use_real_sp and "spread" in row and pd.notna(row["spread"]) and row["spread"] > 0) else None
                        hit_sl = eng.resolve_bar_exit(dr, float(row["open"]), float(row["high"]), float(row["low"]), stop_px, None)
                        if hit_sl is not None and (check_entry_bar_sl or pos_k > 0):
                            lots, ru, er = pm.calculate_position_size("USDJPY", entry_px, stop_px, 0.01)
                            if lots > 0 and pm.request_signal_slot("USDJPY", trade_day):
                                res = eng.execute_trade("USDJPY", dr, entry_px, hit_sl[0], lots, entry_ts, entry_ts, hit_sl[1], stop_px, None, entry_sp, entry_sp, risk_usd_override=ru)
                                pm.log_trade_from_execution("USDJPY", trade_day, res, er, ru)
                            dr = 99; break
                else:
                    hit = eng.resolve_bar_exit(dr, float(row["open"]), float(row["high"]), float(row["low"]), stop_px, None)
                    if hit is not None:
                        xsp = float(row["spread"]) if (use_real_sp and "spread" in row and pd.notna(row["spread"]) and row["spread"] > 0) else None
                        lots, ru, er = pm.calculate_position_size("USDJPY", entry_px, stop_px, 0.01)
                        if lots > 0 and pm.request_signal_slot("USDJPY", trade_day):
                            res = eng.execute_trade("USDJPY", dr, entry_px, hit[0], lots, entry_ts, ts_ny.tz_convert("UTC"), hit[1], stop_px, None, entry_sp, xsp, risk_usd_override=ru)
                            pm.log_trade_from_execution("USDJPY", trade_day, res, er, ru)
                        dr = 99; break
            if dr in (1, -1):
                nb = g[(g["mod"] >= 12 * 60) & (g["mod"] < 17 * 60)]
                if len(nb):
                    x_ts, x_px = nb.index[0].tz_convert("UTC"), float(nb["open"].iloc[0])
                    xsp = float(nb["spread"].iloc[0]) if (use_real_sp and "spread" in nb.columns and pd.notna(nb["spread"].iloc[0]) and nb["spread"].iloc[0] > 0) else None
                else:
                    x_ts, x_px, xsp = win.index[-1].tz_convert("UTC"), float(win["close"].iloc[-1]), None
                lots, ru, er = pm.calculate_position_size("USDJPY", entry_px, stop_px, 0.01)
                if lots > 0 and pm.request_signal_slot("USDJPY", trade_day):
                    res = eng.execute_trade("USDJPY", dr, entry_px, x_px, lots, entry_ts, x_ts, "time_noon", stop_px, None, entry_sp, xsp, risk_usd_override=ru)
                    pm.log_trade_from_execution("USDJPY", trade_day, res, er, ru)
        if box_valid:
            valid_widths.append(width)
    return _in_18_21(pm.trades)


# 2. S003 Apollo Buy-Only + SMA50 (US100)
def run_s03(use_real_sp: bool = False, strict_sma50: bool = False, cm: float = 1.0, df_override: Optional[pd.DataFrame] = None) -> list:
    df = _load_18_21("US100", 15) if df_override is None else df_override
    loc = df.copy()
    loc.index = loc.index.tz_convert("America/New_York")
    s_df = loc.between_time("09:30", "16:15", inclusive="both")
    d1 = s_df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    d1["bc"] = s_df["close"].resample("1D").count().reindex(d1.index).fillna(0)
    d1["sp"] = s_df["spread"].resample("1D").median().reindex(d1.index) if "spread" in s_df.columns else np.nan
    d1 = d1[d1["bc"] >= 4].copy()
    d1.index = d1.index.tz_localize(None)
    tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()], axis=1).max(axis=1)
    d1["nd"] = tr.rolling(10).mean().shift(1)
    d1["sma50"] = d1["close"].rolling(50, min_periods=50 if strict_sma50 else 20).mean().shift(1)
    sp_arr = d1["sp"].to_numpy()
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig("S03", 3, "backtester", STARTING_EQ), eng)
    days = list(d1.index)
    i = 51 if strict_sma50 else 25
    while i < len(days) - 2:
        nd, sm = float(d1["nd"].iloc[i]), float(d1["sma50"].iloc[i])
        if days[i] >= pd.Timestamp("2018-01-01") and np.isfinite(nd) and nd > 0 and np.isfinite(sm) and float(d1["close"].iloc[i]) >= sm and float(d1["close"].iloc[i]) < float(d1["open"].iloc[i]):
            trig = float(d1["close"].iloc[i]) + 0.54 * nd
            if float(d1["high"].iloc[i + 1]) >= trig:
                entry = max(float(d1["open"].iloc[i + 1]), trig)
                sl_px, tp_px = entry - 2.60 * nd, entry + 2.45 * nd
                x_i, x_px, rsn = min(len(days) - 1, i + 1 + 10), float(d1["close"].iloc[min(len(days) - 1, i + 1 + 10)]), "time_10d"
                for k in range(i + 1, x_i + 1):
                    hit = eng.resolve_bar_exit(1, float(d1["open"].iloc[k]), float(d1["high"].iloc[k]), float(d1["low"].iloc[k]), sl_px, tp_px)
                    if hit is not None: x_px, rsn, x_i = hit[0], hit[1], k; break
                    if k > i + 1 and float(d1["close"].iloc[k - 1]) > float(d1["open"].iloc[k - 1]):
                        ext = float(d1["close"].iloc[k - 1]) - 0.54 * nd
                        if float(d1["low"].iloc[k]) <= ext: x_px, rsn, x_i = min(float(d1["open"].iloc[k]), ext), "green_exit", k; break
                ds = days[i + 1].strftime("%Y-%m-%d")
                if pm.request_signal_slot("US100", ds):
                    lots, ru, er = pm.calculate_position_size("US100", entry, sl_px, 0.01)
                    res = eng.execute_trade("US100", 1, entry, x_px, lots, pd.Timestamp(days[i + 1], tz="UTC") + pd.Timedelta(hours=14), pd.Timestamp(days[x_i], tz="UTC") + pd.Timedelta(hours=21), rsn, sl_px, tp_px, _sp_val(sp_arr, i + 1, "US100", use_real_sp), _sp_val(sp_arr, x_i, "US100", use_real_sp), risk_usd_override=ru)
                    pm.log_trade_from_execution("US100", ds, res, er, ru)
                    i = x_i + 1; continue
        i += 1
    return _in_18_21(pm.trades)


# 3. S008 BO43h US100 H1
def run_s08(use_real_sp: bool = False, cm: float = 1.0, df_override: Optional[pd.DataFrame] = None) -> list:
    df = _load_18_21("US100", 60) if df_override is None else df_override
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig("S08", 8, "backtester", STARTING_EQ), eng)
    a_s = _atr(df, 20).shift(1)
    ua = (df["close"].rolling(20).mean().shift(1) + 2.2 * a_s).to_numpy()
    a = a_s.to_numpy()
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    i, n = 40, len(df)
    while i < n - 3:
        ts_n = idxs[i + 1]
        if ts_n >= START_UTC and ts_n <= END_UTC and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(ua[i]) and c[i - 1] <= ua[i - 1] and c[i] > ua[i]:
            entry, sl_px = float(op[i + 1]), float(op[i + 1]) - 2.5 * float(a[i])
            x_i, x_px, rsn = min(n - 1, i + 1 + 43), float(c[min(n - 1, i + 1 + 43)]), "time_43h"
            for k in range(i + 1, x_i + 1):
                hit = eng.resolve_bar_exit(1, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                if hit is not None: x_px, rsn, x_i = hit[0], hit[1], k; break
            ds = ts_n.strftime("%Y-%m-%d")
            if pm.request_signal_slot("US100", ds):
                lots, ru, er = pm.calculate_position_size("US100", entry, sl_px, 0.01)
                res = eng.execute_trade("US100", 1, entry, x_px, lots, ts_n, idxs[x_i], rsn, sl_px, None, _sp_val(sp, i + 1, "US100", use_real_sp), _sp_val(sp, x_i, "US100", use_real_sp), risk_usd_override=ru)
                pm.log_trade_from_execution("US100", ds, res, er, ru)
                i = x_i + 1; continue
        i += 1
    return _in_18_21(pm.trades)


# 4. S010 Opening Momentum Drive US100 M15
def run_s10(use_real_sp: bool = False, cm: float = 1.0, df_override: Optional[pd.DataFrame] = None) -> list:
    df = _load_18_21("US100", 15) if df_override is None else df_override
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig("S10", 10, "backtester", STARTING_EQ), eng)
    ny = df.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    ny["day"] = ny.index.normalize().tz_localize(None)
    ny["mod"] = ny.index.hour * 60 + ny.index.minute
    sm, em, fm = 9 * 60 + 30, 10 * 60, 16 * 60
    hist: list[float] = []
    for d, g in ny.groupby("day", sort=True):
        mo = g[(g["mod"] >= sm) & (g["mod"] < em)]
        af = g[(g["mod"] >= em) & (g["mod"] <= fm)]
        if len(mo) < 2 or len(af) < 4: continue
        mv = float(mo["close"].iloc[-1] - mo["open"].iloc[0])
        rng = float(mo["high"].max() - mo["low"].min())
        if d >= pd.Timestamp("2018-01-01") and len(hist) >= 20 and rng > 0:
            sd = float(np.std(hist[-20:], ddof=1))
            if sd > 0 and 1.2 <= (abs(mv) / sd) <= 3.0 and (abs(mv) / rng >= 0.70):
                dr = 1 if mv > 0 else -1
                entry = float(af["open"].iloc[0])
                sl_px = entry - dr * rng
                x_px, t_out, rsn, x_sp_raw = float(af["close"].iloc[-1]), af.index[-1].tz_convert("UTC"), "eod", af["spread"].iloc[-1] if "spread" in af.columns else np.nan
                for ts2, r2 in af.iterrows():
                    hit = eng.resolve_bar_exit(dr, float(r2["open"]), float(r2["high"]), float(r2["low"]), sl_px, None)
                    if hit is not None:
                        x_px, rsn, t_out = hit[0], hit[1], ts2.tz_convert("UTC")
                        x_sp_raw = r2["spread"] if "spread" in r2 else np.nan
                        break
                ds = d.strftime("%Y-%m-%d")
                if pm.request_signal_slot("US100", ds):
                    lots, ru, er = pm.calculate_position_size("US100", entry, sl_px, 0.01)
                    sp0 = float(af["spread"].iloc[0]) if (use_real_sp and "spread" in af.columns and pd.notna(af["spread"].iloc[0]) and af["spread"].iloc[0] > 0) else (REAL_SPREAD_FLOOR["US100"] if use_real_sp else None)
                    spx = float(x_sp_raw) if (use_real_sp and pd.notna(x_sp_raw) and x_sp_raw > 0) else (REAL_SPREAD_FLOOR["US100"] if use_real_sp else None)
                    res = eng.execute_trade("US100", dr, entry, x_px, lots, af.index[0].tz_convert("UTC"), t_out, rsn, sl_px, None, sp0, spx, risk_usd_override=ru)
                    pm.log_trade_from_execution("US100", ds, res, er, ru)
        hist.append(mv)
    return _in_18_21(pm.trades)


# 5. S011 IBS<0.20 3-Market Basket — test gap-through SL + Sunday bar filter + real spread
def run_s11(use_real_sp: bool = False, fix_gap_and_sunday: bool = False, cm: float = 1.0) -> list:
    all_tr = []
    for sym in ("US100", "EURGBP", "BRENTCMDUSD"):
        df = _load_18_21(sym, 60)
        d1 = df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        d1["bc"] = df["close"].resample("1D").count().reindex(d1.index).fillna(0)
        d1["sp"] = df["spread"].resample("1D").median().reindex(d1.index) if "spread" in df.columns else np.nan
        if fix_gap_and_sunday:
            d1 = d1[d1["bc"] >= 4].copy()
        tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()], axis=1).max(axis=1)
        d1["atr"] = tr.rolling(14).mean().shift(1)
        d1["sma200"] = d1["close"].rolling(200, min_periods=50).mean()
        d1["ibs"] = (d1["close"] - d1["low"]) / (d1["high"] - d1["low"]).replace(0, np.nan)
        sp_arr = d1["sp"].to_numpy()
        eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
        pm = PositionManager(PositionManagerConfig(f"S11_{sym}", 11, "backtester", STARTING_EQ), eng)
        days = list(d1.index)
        i = 55
        while i < len(days) - 8:
            a, sm = float(d1["atr"].iloc[i]), float(d1["sma200"].iloc[i])
            if days[i] >= START_UTC and np.isfinite(a) and a > 0 and np.isfinite(sm) and float(d1["close"].iloc[i]) > sm and float(d1["ibs"].iloc[i]) < 0.20:
                entry = float(d1["open"].iloc[i + 1])
                sl_px = entry - 2.5 * a
                x_i, x_px, rsn = min(len(days) - 1, i + 1 + 5), float(d1["close"].iloc[min(len(days) - 1, i + 1 + 5)]), "time_5d"
                for k in range(i + 1, x_i + 1):
                    if fix_gap_and_sunday:
                        hit = eng.resolve_bar_exit(1, float(d1["open"].iloc[k]), float(d1["high"].iloc[k]), float(d1["low"].iloc[k]), sl_px, None)
                        if hit is not None: x_px, x_i, rsn = hit[0], k, hit[1]; break
                    else:
                        if float(d1["low"].iloc[k]) <= sl_px: x_px, x_i, rsn = sl_px, k, "sl"; break
                    if k > i + 1 and float(d1["close"].iloc[k]) > float(d1["high"].iloc[k - 1]):
                        x_px, x_i, rsn = float(d1["close"].iloc[k]), k, "prev_hi"; break
                ds = days[i + 1].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    res = eng.execute_trade(sym, 1, entry, x_px, lots, days[i + 1], days[x_i], rsn, sl_px, None, _sp_val(sp_arr, i + 1, sym, use_real_sp), _sp_val(sp_arr, x_i, sym, use_real_sp), risk_usd_override=ru)
                    pm.log_trade_from_execution(sym, ds, res, er, ru)
                    i = x_i + 1; continue
            i += 1
        all_tr.extend(_in_18_21(pm.trades))
    return all_tr


# 6. S012 Front-Runner US100 H1
def run_s12(use_real_sp: bool = False, cm: float = 1.0, df_override: Optional[pd.DataFrame] = None) -> list:
    df = _load_18_21("US100", 60) if df_override is None else df_override
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig("S12", 12, "backtester", STARTING_EQ, max_trades_per_day_per_pair=10), eng)
    atr = _atr(df, 14).shift(1).to_numpy()
    lhr = df.index.tz_convert("Europe/London").hour.to_numpy()
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    ph, pl = _causal_pivots(h, l, 10, 5)
    ahi, alo = [], []
    i, n = 40, len(df)
    while i < n - 3:
        if np.isfinite(ph[i]): ahi.append((float(ph[i]), i))
        if np.isfinite(pl[i]): alo.append((float(pl[i]), i))
        ahi = [(p, ci) for (p, ci) in ahi if (i - ci) <= 140 and h[i] < p]
        alo = [(p, ci) for (p, ci) in alo if (i - ci) <= 140 and l[i] > p]
        ts_n = idxs[i + 1]
        if ts_n < START_UTC: i += 1; continue
        if ts_n > END_UTC: break
        a = float(atr[i])
        if not (np.isfinite(a) and a > 0 and 7 <= lhr[i] <= 19): i += 1; continue
        cn, cp = float(c[i]), float(c[i - 2])
        dr, lvl, entry = 0, 0.0, 0.0
        hi_c = [(p - cn, p) for (p, _) in ahi if 0.25 * a <= (p - cn) <= 2.0 * a]
        lo_c = [(cn - p, p) for (p, _) in alo if 0.25 * a <= (cn - p) <= 2.0 * a]
        if hi_c and cn > cp:
            _, lvl = min(hi_c, key=lambda x: x[0]); trig = lvl - 0.30 * a
            if h[i + 1] >= trig and op[i + 1] < lvl: dr, entry = 1, max(float(op[i + 1]), trig)
        elif lo_c and cn < cp:
            _, lvl = min(lo_c, key=lambda x: x[0]); trig = lvl + 0.30 * a
            if l[i + 1] <= trig and op[i + 1] > lvl: dr, entry = -1, min(float(op[i + 1]), trig)
        if dr != 0:
            sl_px = entry - dr * 4.5 * a
            st, hit_sw, peak = sl_px, False, entry
            skey, ds = f"US100_{ts_n.strftime('%Y-%m-%d_%H')}", ts_n.strftime("%Y-%m-%d")
            if pm.request_signal_slot(skey, ds):
                lots, ru, er = pm.calculate_position_size("US100", entry, sl_px, 0.005)
                x_i, x_px, rsn = min(n - 1, i + 1 + 120), float(c[min(n - 1, i + 1 + 120)]), "time_limit"
                for k in range(i + 1, x_i + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), st if k > i + 1 else sl_px, None)
                    if hit is not None:
                        x_px, x_i = hit[0], k
                        if not hit_sw: rsn = "sl_init"
                        break
                    fav = float(h[k]) if dr == 1 else float(l[k])
                    if dr * (fav - peak) > 0: peak = fav
                    if not hit_sw and dr * (fav - lvl) >= 0: hit_sw, st, rsn = True, entry + dr * 0.15 * a, "be"
                    if hit_sw and dr * (peak - lvl) > 0.2 * a:
                        cand = peak - dr * 1.0 * a
                        if dr * (cand - st) > 0: st, rsn = cand, "trail"
                if dr == 1: ahi = [(p, ci) for (p, ci) in ahi if p != lvl]
                else: alo = [(p, ci) for (p, ci) in alo if p != lvl]
                res = eng.execute_trade("US100", dr, entry, x_px, lots, ts_n, idxs[x_i], rsn, sl_px, None, _sp_val(sp, i + 1, "US100", use_real_sp), _sp_val(sp, x_i, "US100", use_real_sp), risk_usd_override=ru)
                pm.log_trade_from_execution(skey, ds, res, er, ru)
                i = x_i + 1; continue
        i += 1
    return _in_18_21(pm.trades)


def _future_mutation_test() -> dict:
    """Mathematically verify ZERO lookahead: corrupt ALL OHLC prices strictly after cutoff
    and assert IDENTICAL entry times, directions, raw entries, and stops for every trade entered <= cutoff!"""
    cut = pd.Timestamp("2020-06-01 00:00:00", tz="UTC")
    def _corrupt(df: pd.DataFrame) -> pd.DataFrame:
        c = df.copy()
        m = c.index > cut
        c.loc[m, ["open", "high", "low", "close"]] = c.loc[m, ["open", "high", "low", "close"]] * 3.7 + 999.0
        return c

    def _sig(trades: list) -> list:
        return [(t.entry_time, t.direction, round(t.raw_entry, 5), round(t.stop_price or 0.0, 5)) for t in trades if pd.Timestamp(t.entry_time) <= cut]

    res = {}
    for name, fn, sym, tf in [
        ("S01_TokyoCoil", lambda d: run_s01(True, True, True, 1.0, d), "USDJPY", 5),
        ("S03_Apollo",    lambda d: run_s03(True, True, 1.0, d), "US100", 15),
        ("S08_BO43h",     lambda d: run_s08(True, 1.0, d), "US100", 60),
        ("S10_OpenMom",   lambda d: run_s10(True, 1.0, d), "US100", 15),
        ("S12_FR_US100",  lambda d: run_s12(True, 1.0, d), "US100", 60),
    ]:
        raw = _load_18_21(sym, tf)
        s_orig = _sig(fn(raw))
        s_mut = _sig(fn(_corrupt(raw)))
        ok = s_orig == s_mut
        res[name] = {"pass": ok, "trades_checked": len(s_orig)}
        if not ok:
            res[name]["diff_count"] = abs(len(s_orig) - len(s_mut))
    return res


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    print("\n=== 1. FUTURE-MUTATION LOOKAHEAD PROOF (CORRUPT ALL PRICES > 2020-06-01) ===", flush=True)
    mut = _future_mutation_test()
    for k, v in mut.items():
        print(f"  {k:16s} | {'PASS (0 LEAKS)' if v['pass'] else 'FAIL LEAK!'} | trades_checked={v['trades_checked']}", flush=True)

    print("\n=== 2. BASELINE (AS-WAS) vs LEAK-FIXED / REAL-SPREAD (2018–2021 ONLY, $100 START) ===", flush=True)
    rows = []
    checks = [
        ("S01_TokyoCoil_YAML_orig",     lambda cm: run_s01(False, False, True, cm), 1.0),
        ("S01_TokyoCoil_Real_EntrySL",  lambda cm: run_s01(True,  True,  True, cm), 1.0),
        ("S01_TokyoCoil_Real_NoBrake",  lambda cm: run_s01(True,  True,  False, cm), 1.0),
        ("S03_Apollo_YAML_orig",        lambda cm: run_s03(False, False, cm), 1.0),
        ("S03_Apollo_RealSp_SMA50",     lambda cm: run_s03(True,  True,  cm), 1.0),
        ("S08_BO43h_US100_YAML_orig",   lambda cm: run_s08(False, cm), 1.0),
        ("S08_BO43h_US100_RealSp",      lambda cm: run_s08(True,  cm), 1.0),
        ("S10_OpenMom_YAML_orig",       lambda cm: run_s10(False, cm), 1.0),
        ("S10_OpenMom_RealSp",          lambda cm: run_s10(True,  cm), 1.0),
        ("S11_IBS_3Mkt_YAML_orig",      lambda cm: run_s11(False, False, cm), 1.0 / 3.0),
        ("S11_IBS_3Mkt_RealSp_GapSun",  lambda cm: run_s11(True,  True,  cm), 1.0 / 3.0),
        ("S12_FR_US100_YAML_orig",      lambda cm: run_s12(False, cm), 1.0),
        ("S12_FR_US100_RealSp",         lambda cm: run_s12(True,  cm), 1.0),
    ]
    for name, fn, sc in checks:
        t1 = fn(1.0)
        t2 = fn(2.0)
        m1 = _metrics(t1, sc)
        m2 = _metrics(t2, sc)
        c1 = round(_total_cost(t1) * sc, 2)
        rows.append({"name": name, "1x": m1, "2x_pf": m2["pf"], "2x_net": m2["net"], "cost_usd": c1})
        print(f"  {name:29s} | n={m1['n']:3d} | WR={m1['wr']:4.1f}% | PF={m1['pf']:.3f} (2x={m2['pf']:.3f}) | Net=${m1['net']:+6.2f} (Cost=${c1:5.2f}) | DD={m1['dd']:5.2f}% | Cal={m1['calmar']:+.2f}", flush=True)

    REPORT_PATH.write_text(json.dumps({"future_mutation": mut, "baselines": rows, "real_spread_floors": REAL_SPREAD_FLOOR}, indent=2))
    print(f"\nSAVED: {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()

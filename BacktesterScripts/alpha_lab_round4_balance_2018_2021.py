"""Round 4 Alpha Lab: Non-Equity, FX, Commodity, H4-Trend & Bear-Hedge Canonical Rules (2018-2021 ONLY!).

Goal: balance our heavily US100-tilted portfolio with orthogonal FX, Gold, Oil, H4-Trend, and
London-Fix microstructure anomalies — strictly ZERO curve-fitting, canonical defaults only,
real Dukascopy spreads, 2x cost stress, H1/H2 stability, and ZERO >= 2022 data!

Families:
  1. H4 Donchian(20/10) Breakout (L+S, Long, Short) across ALL 8 markets
  2. H4 BB-inside-Keltner Squeeze Release (L+S, Long) across ALL 8 markets (lower cost/ATR than H1!)
  3. Classic Bear-Hedge Short-Only Below SMA200: RSI(2)>90 -> exit close < SMA5 (L+S & Short!)
  4. D1 Williams %R(14) Trend Pullback: >SMA200 & %R<-80 (exit >-20), symmetric short <SMA200 & %R>-20
  5. London 16:00 Fix Microstructure (Melvin & Prins 2015): pre-fix momentum vs post-fix reversal (FX/XAU M15)
  6. D1 3-Day Breakout / Momentum Continuation (close > max(high, 3d), L+S)
  7. H4 Range-Expansion Bar (range > 1.5*ATR & close near high/low -> next bar follow, 12h hold)

Saves: reports/alpha_lab_round4_2018_2021.json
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
MID_UTC = pd.Timestamp("2020-01-01 00:00:00", tz="UTC")
END_UTC = pd.Timestamp("2021-12-31 23:59:59", tz="UTC")
REPORT_PATH = REPO_ROOT / "reports" / "alpha_lab_round4_2018_2021.json"

SYMS = ["US100", "US30", "XAUUSD", "USDJPY", "EURUSD", "EURGBP", "BRENTCMDUSD", "DAX"]
REAL_SP = {"US100": 3.07, "US30": 2.55, "XAUUSD": 0.32, "USDJPY": 0.009, "EURUSD": 0.00008}
NORM_SYMS = {"US100", "US30", "DAX", "XAUUSD", "XAGUSD", "BRENTCMDUSD"}
_CACHE: dict[tuple[str, int], pd.DataFrame] = {}


def _load(sym: str, tf: int) -> Optional[pd.DataFrame]:
    k = (sym, tf)
    if k not in _CACHE:
        try:
            df, _ = load_bars(sym, tf, "pre2023")
            df = df[(df.index >= pd.Timestamp("2017-01-01", tz="UTC")) & (df.index <= END_UTC)].copy()
            _CACHE[k] = df
        except Exception:
            return None
    d = _CACHE[k]
    return d if len(d) >= 200 else None


def _sp(arr: Optional[np.ndarray], i: int, sym: str) -> Optional[float]:
    if arr is not None:
        v = arr[i]
        if np.isfinite(v) and v > 0:
            return float(v)
    return REAL_SP.get(sym)


def _atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def _rsi(s: pd.Series, n: int = 2) -> pd.Series:
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    return 100.0 - 100.0 / (1.0 + up / dn.replace(0, np.nan))


def _in_win(trades: list) -> list:
    out = []
    for t in trades:
        en, et = pd.Timestamp(t.entry_time), pd.Timestamp(t.exit_time)
        if en.tz is None: en = en.tz_localize("UTC")
        if et.tz is None: et = et.tz_localize("UTC")
        if START_UTC <= en and et <= END_UTC:
            out.append(t)
    return out


def _eval_pair(fn) -> dict:
    def _m(ts: list, yrs: float) -> dict:
        if not ts: return {"n": 0, "wr": 0.0, "pf": 0.0, "net": 0.0, "dd": 0.0, "calmar": -99.0, "sharpe": 0.0}
        ts = sorted(ts, key=lambda t: t.exit_time)
        eq, pk, mdd, gp, gl, w = STARTING_EQ, STARTING_EQ, 0.0, 0.0, 0.0, 0
        for t in ts:
            p = float(t.net_pnl_usd)
            if p > 0: gp += p; w += 1
            else: gl += abs(p)
            eq += p
            if eq > pk: pk = eq
            dd = (pk - eq) / pk * 100.0 if pk > 0 else 100.0
            if dd > mdd: mdd = dd
        net = eq - STARTING_EQ
        pf = gp / gl if gl > 0 else (9.99 if gp > 0 else 0.0)
        cal = ((net / STARTING_EQ) * 100.0 / yrs) / max(mdd, 0.5)
        rs = np.array([float(t.net_pnl_usd) for t in ts])
        sh = (float(rs.mean()) / float(rs.std(ddof=1)) * np.sqrt(len(ts) / yrs)) if (len(rs) > 2 and rs.std(ddof=1) > 0) else 0.0
        return {"n": len(ts), "wr": round(w / len(ts) * 100.0, 1), "pf": round(pf, 3), "net": round(net, 2), "dd": round(mdd, 2), "calmar": round(cal, 2), "sharpe": round(sh, 2)}
    t1 = fn(1.0); t2 = fn(2.0)
    m = _m(t1, 4.0); m2 = _m(t2, 4.0)
    h1 = _m([t for t in t1 if pd.Timestamp(t.entry_time) < MID_UTC], 2.0)
    h2 = _m([t for t in t1 if pd.Timestamp(t.entry_time) >= MID_UTC], 2.0)
    return {**m, "pf2x": m2["pf"], "h1_net": h1["net"], "h2_net": h2["net"], "both_pos": bool(h1["net"] > 0 and h2["net"] > 0)}


def _d1(sym: str) -> Optional[pd.DataFrame]:
    df = _load(sym, 60)
    if df is None: return None
    d1 = df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    d1["bc"] = df["close"].resample("1D").count().reindex(d1.index).fillna(0)
    d1["sp"] = df["spread"].resample("1D").median().reindex(d1.index) if "spread" in df.columns else np.nan
    d1 = d1[d1["bc"] >= 4].copy()
    if len(d1) < 100: return None
    tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()], axis=1).max(axis=1)
    d1["atr"] = tr.rolling(14).mean().shift(1)
    d1["sma200"] = d1["close"].rolling(200, min_periods=60).mean()
    d1["sma5"] = d1["close"].rolling(5).mean()
    d1["rsi2"] = _rsi(d1["close"], 2)
    hh14 = d1["high"].rolling(14).max(); ll14 = d1["low"].rolling(14).min()
    d1["wr14"] = -100.0 * (hh14 - d1["close"]) / (hh14 - ll14).replace(0, np.nan)
    return d1


# 1. H4 Donchian(20/10) Breakout
def run_h4_dc(sym: str, cm: float, side: str = "both") -> list:
    df = _load(sym, 240)
    if df is None: return []
    hi20 = df["high"].rolling(20).max().shift(1).to_numpy(); lo20 = df["low"].rolling(20).min().shift(1).to_numpy()
    hi10 = df["high"].rolling(10).max().shift(1).to_numpy(); lo10 = df["low"].rolling(10).min().shift(1).to_numpy()
    a = _atr(df, 14).shift(1).to_numpy()
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None; idxs = df.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"DC4_{sym}", 51, "backtester", STARTING_EQ), eng)
    i, n = 25, len(df)
    while i < n - 3:
        ts_n = idxs[i + 1]
        if ts_n >= START_UTC and ts_n <= END_UTC and np.isfinite(a[i]) and a[i] > 0:
            dr = 1 if (side != "short" and c[i] > hi20[i]) else (-1 if (side != "long" and c[i] < lo20[i]) else 0)
            if dr != 0:
                entry = float(op[i + 1]); sl_px = entry - dr * 2.5 * float(a[i])
                xi, xp, rsn = n - 1, float(c[-1]), "end"
                for k in range(i + 1, n - 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
                    if (dr == 1 and c[k] < lo10[k]) or (dr == -1 and c[k] > hi10[k]): xp, xi, rsn = float(op[k + 1]), k + 1, "dc10_x"; break
                ds = ts_n.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, ts_n, idxs[xi], rsn, sl_px, None, _sp(sp, i + 1, sym), _sp(sp, xi, sym), risk_usd_override=ru), er, ru)
                    i = xi + 1; continue
        i += 1
    return _in_win(pm.trades)


# 2. H4 BB-in-Keltner Squeeze Release
def run_h4_sq(sym: str, cm: float, side: str = "both") -> list:
    df = _load(sym, 240)
    if df is None: return []
    a_s = _atr(df, 20).shift(1); mid = df["close"].rolling(20).mean().shift(1); sd = df["close"].rolling(20).std().shift(1)
    sq = (((mid + 2.0 * sd) < (mid + 1.5 * a_s)) & ((mid - 2.0 * sd) > (mid - 1.5 * a_s))).astype(int)
    sq_p = sq.rolling(5).sum().shift(1).to_numpy()
    kcu, kcl = (mid + 1.5 * a_s).to_numpy(), (mid - 1.5 * a_s).to_numpy(); a = a_s.to_numpy()
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None; idxs = df.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"SQ4_{sym}", 52, "backtester", STARTING_EQ), eng)
    i, n = 35, len(df)
    while i < n - 3:
        ts_n = idxs[i + 1]
        if ts_n >= START_UTC and ts_n <= END_UTC and np.isfinite(a[i]) and a[i] > 0 and sq_p[i] >= 3:
            dr = 1 if (side != "short" and c[i] > kcu[i]) else (-1 if (side != "long" and c[i] < kcl[i]) else 0)
            if dr != 0:
                entry = float(op[i + 1]); sl_px = entry - dr * 2.5 * float(a[i])
                xi, xp, rsn = min(n - 1, i + 1 + 24), float(c[min(n - 1, i + 1 + 24)]), "time_24b"
                for k in range(i + 1, xi + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
                ds = ts_n.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, ts_n, idxs[xi], rsn, sl_px, None, _sp(sp, i + 1, sym), _sp(sp, xi, sym), risk_usd_override=ru), er, ru)
                    i = xi + 1; continue
        i += 1
    return _in_win(pm.trades)


# 3. D1 Williams %R(14) Trend Pullback (L+S, Long, Short)
def run_wr14(sym: str, cm: float, side: str = "both") -> list:
    d1 = _d1(sym)
    if d1 is None: return []
    a = d1["atr"].to_numpy(); s2 = d1["sma200"].to_numpy(); wr = d1["wr14"].to_numpy(); sp = d1["sp"].to_numpy()
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    days = d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"WR_{sym}", 53, "backtester", STARTING_EQ), eng)
    i, n = 65, len(d1)
    while i < n - 8:
        if days[i] >= START_UTC and days[i] <= END_UTC and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(s2[i]) and np.isfinite(wr[i]):
            dr = 1 if (side != "short" and c[i] > s2[i] and wr[i] < -80.0) else (-1 if (side != "long" and c[i] < s2[i] and wr[i] > -20.0) else 0)
            if dr != 0:
                entry = float(op[i + 1]); sl_px = entry - dr * 2.5 * float(a[i])
                xi, xp, rsn = min(n - 1, i + 1 + 10), float(c[min(n - 1, i + 1 + 10)]), "time_10d"
                for k in range(i + 1, xi + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
                    if k > i + 1 and ((dr == 1 and wr[k] > -20.0) or (dr == -1 and wr[k] < -80.0)):
                        xi = min(n - 1, k + 1); xp = float(op[xi]); rsn = "wr_x"; break
                ds = days[i + 1].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, days[i + 1], days[xi], rsn, sl_px, None, _sp(sp, i + 1, sym), _sp(sp, xi, sym), risk_usd_override=ru), er, ru)
                    i = xi + 1; continue
        i += 1
    return _in_win(pm.trades)


# 4. London 16:00 Fix Reversal (Melvin & Prins 2015: fade 14:00-16:00 move from 16:00-18:00 UK!)
def run_lon_fix_rev(sym: str, cm: float, rev: bool = True) -> list:
    df = _load(sym, 15)
    if df is None: return []
    loc = df.copy(); loc.index = loc.index.tz_convert("Europe/London")
    loc["day"] = loc.index.normalize().tz_localize(None)
    loc["mod"] = loc.index.hour * 60 + loc.index.minute
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"LFX_{sym}", 54, "backtester", STARTING_EQ), eng)
    for d, g in loc.groupby("day", sort=True):
        if d < pd.Timestamp("2018-01-01") or d > pd.Timestamp("2021-12-31"): continue
        pre = g[(g["mod"] >= 14 * 60) & (g["mod"] < 16 * 60)]
        post = g[(g["mod"] >= 16 * 60) & (g["mod"] <= 18 * 60)]
        if len(pre) < 4 or len(post) < 4: continue
        mv = float(pre["close"].iloc[-1] - pre["open"].iloc[0])
        rng = float(pre["high"].max() - pre["low"].min())
        if rng <= 0 or abs(mv) / rng < 0.60: continue
        dr = (-1 if mv > 0 else 1) if rev else (1 if mv > 0 else -1)
        entry = float(post["open"].iloc[0]); sl_px = entry - dr * rng
        xp, t_out, rsn, xi = float(post["close"].iloc[-1]), post.index[-1].tz_convert("UTC"), "fix_eod", len(post) - 1
        for k, (ts2, r2) in enumerate(post.iterrows()):
            hit = eng.resolve_bar_exit(dr, float(r2["open"]), float(r2["high"]), float(r2["low"]), sl_px, None)
            if hit is not None: xp, rsn, t_out, xi = hit[0], hit[1], ts2.tz_convert("UTC"), k; break
        ds = d.strftime("%Y-%m-%d")
        if pm.request_signal_slot(sym, ds):
            sp0 = float(post["spread"].iloc[0]) if ("spread" in post.columns and pd.notna(post["spread"].iloc[0]) and post["spread"].iloc[0] > 0) else REAL_SP.get(sym)
            spx = float(post["spread"].iloc[xi]) if ("spread" in post.columns and pd.notna(post["spread"].iloc[xi]) and post["spread"].iloc[xi] > 0) else REAL_SP.get(sym)
            lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
            pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, post.index[0].tz_convert("UTC"), t_out, rsn, sl_px, None, sp0, spx, risk_usd_override=ru), er, ru)
    return _in_win(pm.trades)


# 5. D1 3-Day Range Breakout (Momentum continuation, 3d hold)
def run_d1_3d_bo(sym: str, cm: float, side: str = "both") -> list:
    d1 = _d1(sym)
    if d1 is None: return []
    hi3 = d1["high"].rolling(3).max().shift(1).to_numpy(); lo3 = d1["low"].rolling(3).min().shift(1).to_numpy()
    a = d1["atr"].to_numpy(); sp = d1["sp"].to_numpy()
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    days = d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"D3_{sym}", 55, "backtester", STARTING_EQ), eng)
    i, n = 20, len(d1)
    while i < n - 5:
        if days[i] >= START_UTC and days[i] <= END_UTC and np.isfinite(a[i]) and a[i] > 0:
            dr = 1 if (side != "short" and c[i] > hi3[i]) else (-1 if (side != "long" and c[i] < lo3[i]) else 0)
            if dr != 0:
                entry = float(op[i + 1]); sl_px = entry - dr * 2.0 * float(a[i])
                xi, xp, rsn = min(n - 1, i + 1 + 3), float(c[min(n - 1, i + 1 + 3)]), "time_3d"
                for k in range(i + 1, xi + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
                ds = days[i + 1].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, days[i + 1], days[xi], rsn, sl_px, None, _sp(sp, i + 1, sym), _sp(sp, xi, sym), risk_usd_override=ru), er, ru)
                    i = xi + 1; continue
        i += 1
    return _in_win(pm.trades)


# 6. H4 Range-Expansion Ignition Bar (range > 1.8*ATR, body >= 0.65 -> hold 6 bars / 24h)
def run_h4_ignition(sym: str, cm: float, side: str = "both") -> list:
    df = _load(sym, 240)
    if df is None: return []
    a = _atr(df, 14).shift(1).to_numpy()
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None; idxs = df.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"IG_{sym}", 56, "backtester", STARTING_EQ), eng)
    i, n = 25, len(df)
    while i < n - 8:
        ts_n = idxs[i + 1]
        if ts_n >= START_UTC and ts_n <= END_UTC and np.isfinite(a[i]) and a[i] > 0:
            rng = h[i] - l[i]
            if rng >= 1.8 * a[i] and abs(c[i] - op[i]) / rng >= 0.65:
                dr = 1 if c[i] > op[i] else -1
                if side == "both" or (side == "long" and dr == 1) or (side == "short" and dr == -1):
                    entry = float(op[i + 1]); sl_px = entry - dr * rng
                    xi, xp, rsn = min(n - 1, i + 1 + 6), float(c[min(n - 1, i + 1 + 6)]), "time_24h"
                    for k in range(i + 1, xi + 1):
                        hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                        if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
                    ds = ts_n.strftime("%Y-%m-%d")
                    if pm.request_signal_slot(sym, ds):
                        lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                        pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, ts_n, idxs[xi], rsn, sl_px, None, _sp(sp, i + 1, sym), _sp(sp, xi, sym), risk_usd_override=ru), er, ru)
                        i = xi + 1; continue
        i += 1
    return _in_win(pm.trades)


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    fams = [
        ("H4_Donchian20_LS",    [(s, lambda cm, s=s: run_h4_dc(s, cm, "both")) for s in SYMS]),
        ("H4_Donchian20_Long",  [(s, lambda cm, s=s: run_h4_dc(s, cm, "long")) for s in SYMS]),
        ("H4_Squeeze_LS",       [(s, lambda cm, s=s: run_h4_sq(s, cm, "both")) for s in SYMS]),
        ("H4_Squeeze_Long",     [(s, lambda cm, s=s: run_h4_sq(s, cm, "long")) for s in SYMS]),
        ("D1_WilliamsR14_LS",   [(s, lambda cm, s=s: run_wr14(s, cm, "both")) for s in SYMS]),
        ("D1_WilliamsR14_Long", [(s, lambda cm, s=s: run_wr14(s, cm, "long")) for s in SYMS]),
        ("LonFix16_Rev_M15",    [(s, lambda cm, s=s: run_lon_fix_rev(s, cm, True)) for s in ["EURUSD", "EURGBP", "USDJPY", "XAUUSD", "BRENTCMDUSD"]]),
        ("LonFix16_Mom_M15",    [(s, lambda cm, s=s: run_lon_fix_rev(s, cm, False)) for s in ["EURUSD", "EURGBP", "USDJPY", "XAUUSD", "BRENTCMDUSD"]]),
        ("D1_3Day_BO_LS",       [(s, lambda cm, s=s: run_d1_3d_bo(s, cm, "both")) for s in SYMS]),
        ("H4_Ignition_LS",      [(s, lambda cm, s=s: run_h4_ignition(s, cm, "both")) for s in SYMS]),
        ("H4_Ignition_Long",    [(s, lambda cm, s=s: run_h4_ignition(s, cm, "long")) for s in SYMS]),
    ]

    all_res, winners = {}, []
    for fname, items in fams:
        rows = [{"sym": lbl, **_eval_pair(fn)} for lbl, fn in items]
        rows.sort(key=lambda r: (r["both_pos"], r["pf2x"] >= 1.05, r["calmar"]), reverse=True)
        all_res[fname] = rows
        top = [r for r in rows if r["pf"] >= 1.15 and r["pf2x"] >= 1.02 and r["both_pos"] and r["n"] >= 20]
        if top:
            print(f"\n=== {fname} — QUALIFYING WINNERS (2018–2021 RealSp) ===", flush=True)
            for r in top[:6]:
                print(f" ★ {r['sym']:14s} | n={r['n']:3d} | WR={r['wr']:4.1f}% | PF={r['pf']:.3f} (2x={r['pf2x']:.3f}) | Net=${r['net']:+6.2f} | DD={r['dd']:5.2f}% | Cal={r['calmar']:+5.2f} | Sh={r['sharpe']:+4.2f} | H1/H2=${r['h1_net']:+5.1f}/{r['h2_net']:+5.1f}", flush=True)
                winners.append({"family": fname, **r})
        else:
            b = rows[0]
            print(f"  ({fname:20s}: best {b['sym']:12s} n={b['n']:3d} PF={b['pf']:.3f} 2x={b['pf2x']:.3f} Cal={b['calmar']:+.2f})", flush=True)

    REPORT_PATH.write_text(json.dumps({"winners": winners, "families": all_res}, indent=2))
    print(f"\nTOTAL ROUND 4 WINNERS: {len(winners)} -> SAVED: {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()

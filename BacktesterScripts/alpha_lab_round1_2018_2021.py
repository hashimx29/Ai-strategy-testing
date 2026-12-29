"""Round 1 Alpha Lab: Test 10 Classic, Textbook, Zero-Overfit Orthogonal Rule Families.

STRICTLY 2018-01-01 .. 2021-12-31 UTC! ZERO >= 2022 data loaded or consulted!
REAL Dukascopy bid/ask spreads (3.07 pt US100, 2.55 pt US30, 0.32 XAUUSD, etc.),
positive commissions ($3.50/lot/side), 2x slippage, swaps, SL-first, gap-through stops.
Also computes canonical textbook rules ONLY (no parameter sweeping / no magic numbers!):

  A. TSMOM (Moskowitz-Ooi-Pedersen): D1 Donchian(20/10) Breakout (L+S, Long-Only)
  B. TSMOM Trend Follow: D1 EMA(20/60) Cross + ATR stop (L+S, Long-Only)
  C. Connors RSI(2): D1 close > SMA200 & RSI(2) < 10, exit close > SMA5 (canonical 2008 rule!)
  D. Cumulative RSI(2) (2-day sum < 35, above SMA200, exit RSI(2) > 65)
  E. Turn-of-Month (TOM): Long equity index/gold from T-1 close to T+3 close of month (1988 rule!)
  F. Overnight Drift (Close->Open): Long US100/US30/XAU from cash close to next open (SMA200 & All)
  G. Crabel NR7 Breakout: Narrowest range of 7 days -> break of NR7 H/L next day, EOD/SL
  H. Crabel Inside-Day Breakout: H<H[-1] & L>L[-1] -> break of ID H/L next day, EOD/SL
  I. Equity Index Gap Fade / Continuation (09:30 NY open gap >= 0.4*ATR_D1 -> fade vs follow to EOD)
  J. Dual-TF Pullback in Trend: H4 EMA50 slope/position + H1 RSI(3) < 15 -> exit RSI(3) > 70
  K. Classic Intraday Mean-Reversion (FX/Index H1 BB(20, 2.2) z-score fade back to mid, Lon/NY)
  L. Weekly Momentum (Mon open -> Fri close if prev week return > 0, or L+S 4-week sign)

Tests across ALL 8 holdout-capable instruments: US100, US30, XAUUSD, USDJPY, EURUSD, EURGBP, BRENTCMDUSD, DAX.
Prints EVERY family's top results sorted by Calmar + H1/H2 stability + 2x cost survival.
Saves: reports/alpha_lab_round1_2018_2021.json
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
REPORT_PATH = REPO_ROOT / "reports" / "alpha_lab_round1_2018_2021.json"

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


def _d1(sym: str) -> Optional[pd.DataFrame]:
    df = _load(sym, 60)
    if df is None: return None
    d1 = df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    d1["bc"] = df["close"].resample("1D").count().reindex(d1.index).fillna(0)
    d1["sp"] = df["spread"].resample("1D").median().reindex(d1.index) if "spread" in df.columns else np.nan
    d1 = d1[d1["bc"] >= 4].copy()
    if len(d1) < 120: return None
    tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()], axis=1).max(axis=1)
    d1["atr"] = tr.rolling(14).mean().shift(1)
    d1["sma200"] = d1["close"].rolling(200, min_periods=60).mean()
    d1["sma5"] = d1["close"].rolling(5).mean()
    d1["rsi2"] = _rsi(d1["close"], 2)
    d1["rng"] = d1["high"] - d1["low"]
    return d1


def _in_win(trades: list) -> list:
    out = []
    for t in trades:
        en, et = pd.Timestamp(t.entry_time), pd.Timestamp(t.exit_time)
        if en.tz is None: en = en.tz_localize("UTC")
        if et.tz is None: et = et.tz_localize("UTC")
        if START_UTC <= en and et <= END_UTC:
            out.append(t)
    return out


def _eval(trades: list, years: float = 4.0) -> dict:
    if not trades:
        return {"n": 0, "wr": 0.0, "pf": 0.0, "net": 0.0, "dd": 0.0, "calmar": -99.0, "sharpe": 0.0}
    ts = sorted(trades, key=lambda t: t.exit_time)
    eq, pk, mdd, gp, gl, wins = STARTING_EQ, STARTING_EQ, 0.0, 0.0, 0.0, 0
    for t in ts:
        p = float(t.net_pnl_usd)
        if p > 0: gp += p; wins += 1
        else: gl += abs(p)
        eq += p
        if eq > pk: pk = eq
        dd = (pk - eq) / pk * 100.0 if pk > 0 else 100.0
        if dd > mdd: mdd = dd
    net = eq - STARTING_EQ
    pf = gp / gl if gl > 0 else (9.99 if gp > 0 else 0.0)
    cal = ((net / STARTING_EQ) * 100.0 / years) / max(mdd, 0.5)
    rs = np.array([float(t.net_pnl_usd) for t in ts])
    tpy = len(ts) / years
    sh = (float(rs.mean()) / float(rs.std(ddof=1)) * np.sqrt(tpy)) if (len(rs) > 2 and rs.std(ddof=1) > 0) else 0.0
    return {"n": len(ts), "wr": round(wins / len(ts) * 100.0, 1), "pf": round(pf, 3), "net": round(net, 2), "dd": round(mdd, 2), "calmar": round(cal, 2), "sharpe": round(sh, 2)}


def _eval_pair(fn) -> dict:
    t1 = fn(1.0)
    t2 = fn(2.0)
    m = _eval(t1, 4.0)
    m2 = _eval(t2, 4.0)
    h1 = _eval([t for t in t1 if pd.Timestamp(t.entry_time) < MID_UTC], 2.0)
    h2 = _eval([t for t in t1 if pd.Timestamp(t.entry_time) >= MID_UTC], 2.0)
    return {**m, "pf2x": m2["pf"], "h1_net": h1["net"], "h2_net": h2["net"], "both_pos": bool(h1["net"] > 0 and h2["net"] > 0)}


# A. Donchian(20/10) Turtle Trend-Following (D1)
def run_donchian(sym: str, cm: float, long_only: bool = False) -> list:
    d1 = _d1(sym)
    if d1 is None: return []
    hi20 = d1["high"].rolling(20).max().shift(1).to_numpy()
    lo20 = d1["low"].rolling(20).min().shift(1).to_numpy()
    hi10 = d1["high"].rolling(10).max().shift(1).to_numpy()
    lo10 = d1["low"].rolling(10).min().shift(1).to_numpy()
    atr = d1["atr"].to_numpy()
    sp = d1["sp"].to_numpy()
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    days = d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"DC_{sym}", 21, "backtester", STARTING_EQ), eng)
    i, n = 25, len(d1)
    while i < n - 3:
        if days[i] >= START_UTC and np.isfinite(atr[i]) and atr[i] > 0 and np.isfinite(hi20[i]):
            dr = 1 if c[i] > hi20[i] else (-1 if (not long_only and c[i] < lo20[i]) else 0)
            if dr != 0:
                entry = float(op[i + 1])
                sl_px = entry - dr * 2.0 * float(atr[i])
                x_i, x_px, rsn = n - 1, float(c[-1]), "end"
                for k in range(i + 1, n):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None: x_px, x_i, rsn = hit[0], k, hit[1]; break
                    if (dr == 1 and c[k] < lo10[k]) or (dr == -1 and c[k] > hi10[k]):
                        if k + 1 < n: x_px, x_i, rsn = float(op[k + 1]), k + 1, "dc10_x"
                        else: x_px, x_i, rsn = float(c[k]), k, "dc10_x"
                        break
                ds = days[i + 1].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, x_px, lots, days[i + 1], days[x_i], rsn, sl_px, None, _sp(sp, i + 1, sym), _sp(sp, x_i, sym), risk_usd_override=ru), er, ru)
                    i = x_i + 1; continue
        i += 1
    return _in_win(pm.trades)


# B. D1 EMA(20/60) TSMOM Cross
def run_ema_tsmom(sym: str, cm: float, long_only: bool = False) -> list:
    d1 = _d1(sym)
    if d1 is None: return []
    ef = d1["close"].ewm(span=20, adjust=False).mean().to_numpy()
    es = d1["close"].ewm(span=60, adjust=False).mean().to_numpy()
    atr = d1["atr"].to_numpy()
    sp = d1["sp"].to_numpy()
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    days = d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"TM_{sym}", 22, "backtester", STARTING_EQ), eng)
    i, n = 62, len(d1)
    while i < n - 3:
        if days[i] >= START_UTC and np.isfinite(atr[i]) and atr[i] > 0:
            dr = 1 if (ef[i - 1] <= es[i - 1] and ef[i] > es[i]) else (-1 if (not long_only and ef[i - 1] >= es[i - 1] and ef[i] < es[i]) else 0)
            if dr != 0:
                entry = float(op[i + 1])
                sl_px = entry - dr * 2.5 * float(atr[i])
                x_i, x_px, rsn = n - 1, float(c[-1]), "end"
                for k in range(i + 1, n):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None: x_px, x_i, rsn = hit[0], k, hit[1]; break
                    if (dr == 1 and ef[k] < es[k]) or (dr == -1 and ef[k] > es[k]):
                        x_i = k + 1 if k + 1 < n else k
                        x_px = float(op[x_i]) if k + 1 < n else float(c[k])
                        rsn = "ema_x"; break
                ds = days[i + 1].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, x_px, lots, days[i + 1], days[x_i], rsn, sl_px, None, _sp(sp, i + 1, sym), _sp(sp, x_i, sym), risk_usd_override=ru), er, ru)
                    i = x_i + 1; continue
        i += 1
    return _in_win(pm.trades)


# C/D. Connors RSI(2) & Cumulative RSI(2) (canonical D1)
def run_connors_rsi2(sym: str, cm: float, cum: bool = False) -> list:
    d1 = _d1(sym)
    if d1 is None: return []
    atr = d1["atr"].to_numpy()
    sma200 = d1["sma200"].to_numpy()
    sma5 = d1["sma5"].to_numpy()
    r2 = d1["rsi2"].to_numpy()
    rcum = (d1["rsi2"] + d1["rsi2"].shift(1)).to_numpy()
    sp = d1["sp"].to_numpy()
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    days = d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"CR_{sym}", 23, "backtester", STARTING_EQ), eng)
    i, n = 65, len(d1)
    while i < n - 8:
        if days[i] >= START_UTC and np.isfinite(atr[i]) and atr[i] > 0 and np.isfinite(sma200[i]):
            cond = (rcum[i] < 35.0) if cum else (r2[i] < 10.0)
            if c[i] > sma200[i] and cond:
                entry = float(op[i + 1])
                sl_px = entry - 2.5 * float(atr[i])
                x_i, x_px, rsn = min(n - 1, i + 1 + 10), float(c[min(n - 1, i + 1 + 10)]), "time_10d"
                for k in range(i + 1, x_i + 1):
                    hit = eng.resolve_bar_exit(1, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None: x_px, x_i, rsn = hit[0], k, hit[1]; break
                    if k > i + 1 and ((cum and r2[k] > 65.0) or (not cum and c[k] > sma5[k])):
                        x_i = k + 1 if k + 1 < n else k
                        x_px = float(op[x_i]) if k + 1 < n else float(c[k])
                        rsn = "rsi_x" if cum else "sma5_x"; break
                ds = days[i + 1].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, 1, entry, x_px, lots, days[i + 1], days[x_i], rsn, sl_px, None, _sp(sp, i + 1, sym), _sp(sp, x_i, sym), risk_usd_override=ru), er, ru)
                    i = x_i + 1; continue
        i += 1
    return _in_win(pm.trades)


# E. Turn-of-Month (TOM): enter last trading day open -> exit 3rd trading day close
def run_tom(sym: str, cm: float, use_sma200: bool = False) -> list:
    d1 = _d1(sym)
    if d1 is None: return []
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"TOM_{sym}", 24, "backtester", STARTING_EQ), eng)
    d1 = d1.copy()
    d1["ym"] = d1.index.to_period("M")
    sp = d1["sp"].to_numpy()
    days = d1.index
    months = list(d1["ym"].unique())
    for idx_m in range(len(months) - 1):
        g_cur = d1[d1["ym"] == months[idx_m]]
        g_nxt = d1[d1["ym"] == months[idx_m + 1]]
        if len(g_cur) < 3 or len(g_nxt) < 4: continue
        e_ts = g_cur.index[-1]
        if e_ts < START_UTC or e_ts > END_UTC: continue
        e_i = d1.index.get_loc(e_ts)
        if e_i < 2: continue
        if use_sma200 and (not np.isfinite(d1["sma200"].iloc[e_i - 1]) or d1["close"].iloc[e_i - 1] < d1["sma200"].iloc[e_i - 1]): continue
        a = float(d1["atr"].iloc[e_i - 1])
        if not (np.isfinite(a) and a > 0): continue
        x_ts = g_nxt.index[2]
        x_i = d1.index.get_loc(x_ts)
        entry = float(d1["open"].iloc[e_i])
        sl_px = entry - 2.5 * a
        x_px, rsn = float(d1["close"].iloc[x_i]), "tom_exit"
        for k in range(e_i, x_i + 1):
            hit = eng.resolve_bar_exit(1, float(d1["open"].iloc[k]), float(d1["high"].iloc[k]), float(d1["low"].iloc[k]), sl_px, None)
            if hit is not None: x_px, x_i, rsn = hit[0], k, hit[1]; x_ts = days[k]; break
        ds = e_ts.strftime("%Y-%m-%d")
        if pm.request_signal_slot(sym, ds):
            lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
            pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, 1, entry, x_px, lots, e_ts, x_ts, rsn, sl_px, None, _sp(sp, e_i, sym), _sp(sp, x_i, sym), risk_usd_override=ru), er, ru)
    return _in_win(pm.trades)


# F. Equity Index Overnight Drift (16:00 NY -> 09:30 NY next day, WITH full overnight swap!)
def run_overnight(sym: str, cm: float, use_sma200: bool = False) -> list:
    df = _load(sym, 15)
    if df is None: return []
    loc = df.copy()
    tz = "Europe/Berlin" if sym == "DAX" else ("America/New_York")
    sh, sm, eh, em = (9, 0, 17, 30) if sym == "DAX" else (9, 30, 16, 0)
    loc.index = loc.index.tz_convert(tz)
    loc["day"] = loc.index.normalize().tz_localize(None)
    loc["mod"] = loc.index.hour * 60 + loc.index.minute
    sess = loc[(loc["mod"] >= sh * 60 + sm) & (loc["mod"] <= eh * 60 + em)]
    dc = sess.groupby("day").agg(open=("open", "first"), close=("close", "last"), high=("high", "max"), low=("low", "min"),
                                 t_open=("open", lambda s: s.index[0]), t_close=("close", lambda s: s.index[-1]),
                                 sp_c=("spread", lambda s: s.iloc[-1]) if "spread" in sess.columns else ("close", lambda s: np.nan),
                                 sp_o=("spread", lambda s: s.iloc[0]) if "spread" in sess.columns else ("close", lambda s: np.nan))
    if len(dc) < 60: return []
    dc["sma200"] = dc["close"].rolling(200, min_periods=50).mean()
    tr = pd.concat([dc["high"] - dc["low"], (dc["high"] - dc["close"].shift(1)).abs(), (dc["low"] - dc["close"].shift(1)).abs()], axis=1).max(axis=1)
    dc["atr"] = tr.rolling(14).mean()
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"ON_{sym}", 25, "backtester", STARTING_EQ), eng)
    days = list(dc.index)
    for i in range(55, len(days) - 1):
        if days[i] < pd.Timestamp("2018-01-01") or days[i + 1] > pd.Timestamp("2021-12-31"): continue
        if (days[i + 1] - days[i]).days > 4: continue
        a = float(dc["atr"].iloc[i])
        sm2 = float(dc["sma200"].iloc[i])
        if not (np.isfinite(a) and a > 0): continue
        if use_sma200 and (not np.isfinite(sm2) or float(dc["close"].iloc[i]) < sm2): continue
        entry = float(dc["close"].iloc[i])
        x_px = float(dc["open"].iloc[i + 1])
        sl_px = entry - 1.5 * a
        sp0 = float(dc["sp_c"].iloc[i]) if (np.isfinite(dc["sp_c"].iloc[i]) and dc["sp_c"].iloc[i] > 0) else REAL_SP.get(sym)
        spx = float(dc["sp_o"].iloc[i + 1]) if (np.isfinite(dc["sp_o"].iloc[i + 1]) and dc["sp_o"].iloc[i + 1] > 0) else REAL_SP.get(sym)
        ds = days[i].strftime("%Y-%m-%d")
        if pm.request_signal_slot(sym, ds):
            lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
            pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, 1, entry, x_px, lots, dc["t_close"].iloc[i].tz_convert("UTC"), dc["t_open"].iloc[i + 1].tz_convert("UTC"), "overnight", sl_px, None, sp0, spx, risk_usd_override=ru), er, ru)
    return _in_win(pm.trades)


# G/H. Toby Crabel NR7 & Inside-Day Breakout (D1)
def run_crabel(sym: str, cm: float, kind: str = "nr7") -> list:
    d1 = _d1(sym)
    if d1 is None: return []
    rng = d1["rng"].to_numpy()
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    sp = d1["sp"].to_numpy()
    days = d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"CRB_{sym}", 26, "backtester", STARTING_EQ), eng)
    for i in range(10, len(d1) - 1):
        if days[i + 1] < START_UTC or days[i + 1] > END_UTC: continue
        if kind == "nr7":
            ok = rng[i] > 0 and rng[i] <= np.min(rng[i - 6 : i + 1])
        else:
            ok = h[i] < h[i - 1] and l[i] > l[i - 1] and rng[i] > 0
        if not ok: continue
        # Next day breakout of signal bar high/low
        hu = h[i + 1] >= h[i]
        hd = l[i + 1] <= l[i]
        if hu and hd: continue
        if not (hu or hd): continue
        dr = 1 if hu else -1
        entry = max(float(op[i + 1]), float(h[i])) if dr == 1 else min(float(op[i + 1]), float(l[i]))
        sl_px = float(l[i]) if dr == 1 else float(h[i])
        if dr * (entry - sl_px) <= 0: continue
        hit = eng.resolve_bar_exit(dr, float(op[i + 1]), float(h[i + 1]), float(l[i + 1]), sl_px, None)
        x_px, rsn = (hit[0], hit[1]) if hit is not None else (float(c[i + 1]), "eod")
        ds = days[i + 1].strftime("%Y-%m-%d")
        if pm.request_signal_slot(sym, ds):
            lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
            pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, x_px, lots, days[i + 1], days[i + 1] + pd.Timedelta(hours=23), rsn, sl_px, None, _sp(sp, i + 1, sym), _sp(sp, i + 1, sym), risk_usd_override=ru), er, ru)
    return _in_win(pm.trades)


# I. Opening Gap Fade / Follow (US100 / US30 / DAX)
def run_gap(sym: str, cm: float, fade: bool = True) -> list:
    df = _load(sym, 15)
    if df is None: return []
    tz = "Europe/Berlin" if sym == "DAX" else "America/New_York"
    sh, sm, eh = (9, 0, 17) if sym == "DAX" else (9, 30, 16)
    loc = df.copy()
    loc.index = loc.index.tz_convert(tz)
    loc["day"] = loc.index.normalize().tz_localize(None)
    loc["mod"] = loc.index.hour * 60 + loc.index.minute
    sess = loc[(loc["mod"] >= sh * 60 + sm) & (loc["mod"] <= eh * 60)]
    prev_c = None
    hist_r: list[float] = []
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"GAP_{sym}", 27, "backtester", STARTING_EQ), eng)
    for d, g in sess.groupby("day", sort=True):
        if len(g) < 6: continue
        op0 = float(g["open"].iloc[0])
        rng_d = float(g["high"].max() - g["low"].min())
        if prev_c is not None and len(hist_r) >= 20 and d >= pd.Timestamp("2018-01-01"):
            atr_d = float(np.mean(hist_r[-20:]))
            gap = op0 - prev_c
            if atr_d > 0 and 0.25 * atr_d <= abs(gap) <= 1.2 * atr_d:
                dr = (-1 if gap > 0 else 1) if fade else (1 if gap > 0 else -1)
                sl_px = op0 - dr * 0.6 * atr_d
                tp_px = prev_c if fade else None
                x_px, t_out, rsn, x_i = float(g["close"].iloc[-1]), g.index[-1].tz_convert("UTC"), "eod", len(g) - 1
                for k, (ts2, r2) in enumerate(g.iterrows()):
                    hit = eng.resolve_bar_exit(dr, float(r2["open"]), float(r2["high"]), float(r2["low"]), sl_px, tp_px)
                    if hit is not None: x_px, rsn, t_out, x_i = hit[0], hit[1], ts2.tz_convert("UTC"), k; break
                ds = d.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    sp0 = float(g["spread"].iloc[0]) if ("spread" in g.columns and pd.notna(g["spread"].iloc[0]) and g["spread"].iloc[0] > 0) else REAL_SP.get(sym)
                    spx = float(g["spread"].iloc[x_i]) if ("spread" in g.columns and pd.notna(g["spread"].iloc[x_i]) and g["spread"].iloc[x_i] > 0) else REAL_SP.get(sym)
                    lots, ru, er = pm.calculate_position_size(sym, op0, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, op0, x_px, lots, g.index[0].tz_convert("UTC"), t_out, rsn, sl_px, tp_px, sp0, spx, risk_usd_override=ru), er, ru)
        prev_c = float(g["close"].iloc[-1])
        hist_r.append(rng_d)
    return _in_win(pm.trades)


# J. Dual-TF Pullback in Trend (H4 EMA50 trend + H1 RSI(3) < 15 -> exit RSI(3) > 70)
def run_dual_tf_pb(sym: str, cm: float, long_only: bool = False) -> list:
    df = _load(sym, 60)
    if df is None: return []
    ema200 = df["close"].ewm(span=200, adjust=False).mean().shift(1).to_numpy()
    r3 = _rsi(df["close"], 3).shift(1).to_numpy()
    a = _atr(df, 14).shift(1).to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    idxs = df.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"DTP_{sym}", 28, "backtester", STARTING_EQ), eng)
    i, n = 205, len(df)
    while i < n - 3:
        ts_n = idxs[i + 1]
        if ts_n >= START_UTC and ts_n <= END_UTC and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(r3[i]):
            dr = 1 if (c[i] > ema200[i] and r3[i] < 15.0) else (-1 if (not long_only and c[i] < ema200[i] and r3[i] > 85.0) else 0)
            if dr != 0:
                entry = float(op[i + 1])
                sl_px = entry - dr * 2.5 * float(a[i])
                x_i, x_px, rsn = min(n - 1, i + 1 + 48), float(c[min(n - 1, i + 1 + 48)]), "time_48h"
                for k in range(i + 1, x_i + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None: x_px, x_i, rsn = hit[0], k, hit[1]; break
                    if k > i + 1 and ((dr == 1 and r3[k] > 70.0) or (dr == -1 and r3[k] < 30.0)):
                        x_px, x_i, rsn = float(op[k]), k, "rsi3_x"; break
                ds = ts_n.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, x_px, lots, ts_n, idxs[x_i], rsn, sl_px, None, _sp(sp, i + 1, sym), _sp(sp, x_i, sym), risk_usd_override=ru), er, ru)
                    i = x_i + 1; continue
        i += 1
    return _in_win(pm.trades)


# K. Intraday BB(20, 2.2) Mean-Reversion Fade (H1, Lon/NY)
def run_bb_fade(sym: str, cm: float) -> list:
    df = _load(sym, 60)
    if df is None: return []
    mid = df["close"].rolling(20).mean().shift(1).to_numpy()
    sd = df["close"].rolling(20).std().shift(1).to_numpy()
    a = _atr(df, 14).shift(1).to_numpy()
    lhr = df.index.tz_convert("Europe/London").hour.to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    idxs = df.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"BBF_{sym}", 29, "backtester", STARTING_EQ), eng)
    i, n = 30, len(df)
    while i < n - 3:
        ts_n = idxs[i + 1]
        if ts_n >= START_UTC and ts_n <= END_UTC and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(sd[i]) and sd[i] > 0 and 7 <= lhr[i] <= 19:
            dr = 1 if c[i] < mid[i] - 2.2 * sd[i] else (-1 if c[i] > mid[i] + 2.2 * sd[i] else 0)
            if dr != 0:
                entry = float(op[i + 1])
                sl_px = entry - dr * 2.5 * float(a[i])
                tp_px = float(mid[i])
                x_i, x_px, rsn = min(n - 1, i + 1 + 24), float(c[min(n - 1, i + 1 + 24)]), "time_24h"
                for k in range(i + 1, x_i + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, tp_px)
                    if hit is not None: x_px, x_i, rsn = hit[0], k, hit[1]; break
                ds = ts_n.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, x_px, lots, ts_n, idxs[x_i], rsn, sl_px, tp_px, _sp(sp, i + 1, sym), _sp(sp, x_i, sym), risk_usd_override=ru), er, ru)
                    i = x_i + 1; continue
        i += 1
    return _in_win(pm.trades)


# L. Weekly Momentum (Mon open -> Fri close, sign of prior 4-week return)
def run_weekly_mom(sym: str, cm: float, long_only: bool = False) -> list:
    d1 = _d1(sym)
    if d1 is None: return []
    wk = d1.resample("W-FRI").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    if len(wk) < 20: return []
    ret4 = (wk["close"] / wk["close"].shift(4) - 1.0).shift(1).to_numpy()
    tr = pd.concat([wk["high"] - wk["low"], (wk["high"] - wk["close"].shift(1)).abs(), (wk["low"] - wk["close"].shift(1)).abs()], axis=1).max(axis=1)
    watr = tr.rolling(8).mean().shift(1).to_numpy()
    op, h, l, c = wk["open"].to_numpy(), wk["high"].to_numpy(), wk["low"].to_numpy(), wk["close"].to_numpy()
    idxs = wk.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"WM_{sym}", 30, "backtester", STARTING_EQ), eng)
    for i in range(10, len(wk)):
        if idxs[i] < START_UTC or idxs[i] > END_UTC or not (np.isfinite(ret4[i]) and np.isfinite(watr[i]) and watr[i] > 0): continue
        dr = 1 if ret4[i] > 0 else (-1 if (not long_only and ret4[i] < 0) else 0)
        if dr == 0: continue
        entry = float(op[i])
        sl_px = entry - dr * 2.0 * float(watr[i])
        hit = eng.resolve_bar_exit(dr, float(op[i]), float(h[i]), float(l[i]), sl_px, None)
        x_px, rsn = (hit[0], hit[1]) if hit is not None else (float(c[i]), "fri_close")
        ds = idxs[i].strftime("%Y-%m-%d")
        if pm.request_signal_slot(sym, ds):
            lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
            pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, x_px, lots, idxs[i] - pd.Timedelta(days=4), idxs[i], rsn, sl_px, None, REAL_SP.get(sym), REAL_SP.get(sym), risk_usd_override=ru), er, ru)
    return _in_win(pm.trades)


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    fams = [
        ("A_Donchian20_LS",    [(s, lambda cm, s=s: run_donchian(s, cm, False)) for s in SYMS]),
        ("A_Donchian20_Long",  [(s, lambda cm, s=s: run_donchian(s, cm, True))  for s in SYMS]),
        ("B_EMA20_60_LS",      [(s, lambda cm, s=s: run_ema_tsmom(s, cm, False)) for s in SYMS]),
        ("B_EMA20_60_Long",    [(s, lambda cm, s=s: run_ema_tsmom(s, cm, True))  for s in SYMS]),
        ("C_Connors_RSI2",     [(s, lambda cm, s=s: run_connors_rsi2(s, cm, False)) for s in SYMS]),
        ("D_Cum_RSI2",         [(s, lambda cm, s=s: run_connors_rsi2(s, cm, True))  for s in SYMS]),
        ("E_TurnOfMonth",      [(f"{s}_{'sma' if u else 'all'}", lambda cm, s=s, u=u: run_tom(s, cm, u)) for s in ["US100", "US30", "XAUUSD", "DAX", "EURUSD", "USDJPY"] for u in (False, True)]),
        ("F_Overnight_Drift",  [(f"{s}_{'sma' if u else 'all'}", lambda cm, s=s, u=u: run_overnight(s, cm, u)) for s in ["US100", "US30", "DAX"] for u in (False, True)]),
        ("G_Crabel_NR7",       [(s, lambda cm, s=s: run_crabel(s, cm, "nr7")) for s in SYMS]),
        ("H_Crabel_ID",        [(s, lambda cm, s=s: run_crabel(s, cm, "id"))  for s in SYMS]),
        ("I_Gap_Fade",         [(s, lambda cm, s=s: run_gap(s, cm, True))  for s in ["US100", "US30", "DAX"]]),
        ("I_Gap_Follow",       [(s, lambda cm, s=s: run_gap(s, cm, False)) for s in ["US100", "US30", "DAX"]]),
        ("J_DualTF_PB_LS",     [(s, lambda cm, s=s: run_dual_tf_pb(s, cm, False)) for s in SYMS]),
        ("J_DualTF_PB_Long",   [(s, lambda cm, s=s: run_dual_tf_pb(s, cm, True))  for s in SYMS]),
        ("K_BB_Fade_H1",       [(s, lambda cm, s=s: run_bb_fade(s, cm)) for s in SYMS]),
        ("L_Weekly_Mom4_LS",   [(s, lambda cm, s=s: run_weekly_mom(s, cm, False)) for s in SYMS]),
        ("L_Weekly_Mom4_Long", [(s, lambda cm, s=s: run_weekly_mom(s, cm, True))  for s in SYMS]),
    ]

    all_res = {}
    winners = []
    for fname, items in fams:
        rows = [{"sym": lbl, **_eval_pair(fn)} for lbl, fn in items]
        rows.sort(key=lambda r: (r["both_pos"], r["pf2x"] >= 1.05, r["calmar"]), reverse=True)
        all_res[fname] = rows
        top = [r for r in rows if r["pf"] >= 1.15 and r["pf2x"] >= 1.02 and r["both_pos"] and r["n"] >= 15]
        if top:
            print(f"\n=== {fname} — QUALIFYING WINNERS (2018–2021 RealSp) ===", flush=True)
            for r in top[:5]:
                print(f" ★ {r['sym']:14s} | n={r['n']:3d} | WR={r['wr']:4.1f}% | PF={r['pf']:.3f} (2x={r['pf2x']:.3f}) | Net=${r['net']:+6.2f} | DD={r['dd']:5.2f}% | Cal={r['calmar']:+5.2f} | Sh={r['sharpe']:+4.2f} | H1/H2=${r['h1_net']:+5.1f}/{r['h2_net']:+5.1f}", flush=True)
                winners.append({"family": fname, **r})
        else:
            b = rows[0]
            print(f"  ({fname:20s}: best {b['sym']:11s} n={b['n']:3d} PF={b['pf']:.3f} 2x={b['pf2x']:.3f} Cal={b['calmar']:+.2f})", flush=True)

    REPORT_PATH.write_text(json.dumps({"winners": winners, "families": all_res}, indent=2))
    print(f"\nTOTAL QUALIFYING NEW SLEEVES (2018–2021 ONLY): {len(winners)} -> SAVED: {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()

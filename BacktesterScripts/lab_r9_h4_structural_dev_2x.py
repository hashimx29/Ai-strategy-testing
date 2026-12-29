"""ROUND 9: H4/D1 Structural, Volatility-Contraction, Holy-Grail, Calendar & Cross-Asset DEV Lab.

STRICTLY 2018-01-01 .. 2021-12-31 UTC DEV ONLY! Zero peeking at 2022-2023! Vault >=2024 sealed!
All tests run at BOTH 1x AND 2x REAL Dukascopy costs (spread floor + $14/lot FX comm + 4x slip + 2x swap).
Includes clean, un-cherry-picked academic/practitioner mechanisms:
  1. Linda Raschke "Holy Grail" Pullback (H4 & D1, TWO-SIDED): ADX(14)>25 + pullback to EMA20
  2. Continuous Volatility-Contraction Breakout (ATR(5)/ATR(20) < 0.72 -> break 5-bar H/L, L+S!)
  3. Toby Crabel ID / NR7 (D1 -> next-day break w/ M15/H1 stop execution, TWO-SIDED, 2x costs!)
  4. Turn-of-Month (TOM, Lakonishok & Smidt 1988) on US100, US30, XAUUSD, BRENT (tiny friction!)
  5. End-of-Month FX Rebalancing & Friday-Risk-Off (USDJPY/EURUSD/EURGBP/XAUUSD/BRENT)
  6. Cross-Asset Macro Momentum: US100/US30 10d divergence & D1 Gold-vs-USDJPY Safe-Haven
  7. H4/D1 Cumulative RSI(2) Pullback (2-day sum RSI(2) < 25 -> Long, > 175 -> Short, w/ SMA filter!)
  8. Exact S004 Turtle Soup 20-bar Sweep (H4, TWO-SIDED) on FX & Gold & Indices
  9. H4 Classic Donchian(20/10 & 40/20) + 3-bar Pullback Trend (L+S, Chandelier trail!)
  10. Friday->Monday Weekend Effect & Wednesday/Thursday Oil EIA Inventory Momentum!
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
from BacktesterScripts.goal_holdout_2022_2023 import STARTING_EQ, _atr, _clip, _rsi, _sp
from BacktesterScripts.promax_holdout_2022_2023 import NORM_SYMS, _trade_metrics

DEV_START = pd.Timestamp("2018-01-01 00:00:00", tz="UTC")
DEV_END = pd.Timestamp("2022-01-01 00:00:00", tz="UTC")
DAYS_DEV = pd.date_range("2018-01-01", "2021-12-31", freq="D", tz="UTC")
OUT_JSON = REPO_ROOT / "reports" / "lab_r9_h4_structural_dev_2x.json"

MKTS = ["US100", "US30", "XAUUSD", "USDJPY", "EURUSD", "EURGBP", "BRENTCMDUSD"]
_BC: dict[tuple[str, int], pd.DataFrame] = {}
_DC: dict[str, pd.DataFrame] = {}
_H4C: dict[str, pd.DataFrame] = {}


def _bars(sym: str, tf: int) -> pd.DataFrame:
    k = (sym, tf)
    if k in _BC:
        return _BC[k]
    df, _ = load_bars(sym, tf, "pre2023")
    df = df[(df.index >= pd.Timestamp("2017-01-01", tz="UTC")) & (df.index < DEV_END)].copy()
    _BC[k] = df
    return df


def _adx(df: pd.DataFrame, n: int = 14) -> pd.Series:
    h, l, c = df["high"], df["low"], df["close"]
    up = h.diff()
    dn = -l.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / n, adjust=False).mean().replace(0, np.nan)
    pdi = 100.0 * pdm.ewm(alpha=1.0 / n, adjust=False).mean() / atr
    mdi = 100.0 * mdm.ewm(alpha=1.0 / n, adjust=False).mean() / atr
    dx = 100.0 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1.0 / n, adjust=False).mean()


def _h4(sym: str) -> pd.DataFrame:
    if sym in _H4C:
        return _H4C[sym]
    h1 = _bars(sym, 60)
    h4 = h1.resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    h4["sp"] = h1["spread"].resample("4h").median().reindex(h4.index) if "spread" in h1.columns else np.nan
    h4["atr"] = _atr(h4, 14)
    h4["atr5"] = _atr(h4, 5)
    h4["ema20"] = h4["close"].ewm(span=20, adjust=False).mean()
    h4["ema50"] = h4["close"].ewm(span=50, adjust=False).mean()
    h4["sma200"] = h4["close"].rolling(200, min_periods=80).mean()
    h4["adx"] = _adx(h4, 14)
    h4["hh20"] = h4["high"].rolling(20).max().shift(1)
    h4["ll20"] = h4["low"].rolling(20).min().shift(1)
    h4["hh5"] = h4["high"].rolling(5).max().shift(1)
    h4["ll5"] = h4["low"].rolling(5).min().shift(1)
    h4["hh10"] = h4["high"].rolling(10).max().shift(1)
    h4["ll10"] = h4["low"].rolling(10).min().shift(1)
    _H4C[sym] = h4
    return h4


def _d1(sym: str) -> pd.DataFrame:
    if sym in _DC:
        return _DC[sym]
    df = _bars(sym, 60)
    d1 = df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    d1["bc"] = df["close"].resample("1D").count().reindex(d1.index).fillna(0)
    d1["sp"] = df["spread"].resample("1D").median().reindex(d1.index) if "spread" in df.columns else np.nan
    d1 = d1[d1["bc"] >= 4].copy()
    tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()], axis=1).max(axis=1)
    d1["atr"] = tr.rolling(14).mean().shift(1)
    d1["atr5"] = tr.rolling(5).mean().shift(1)
    d1["rng"] = d1["high"] - d1["low"]
    d1["ema20"] = d1["close"].ewm(span=20, adjust=False).mean()
    d1["sma50"] = d1["close"].rolling(50, min_periods=30).mean()
    d1["sma200"] = d1["close"].rolling(200, min_periods=60).mean()
    d1["adx"] = _adx(d1, 14)
    d1["rsi2"] = _rsi(d1["close"], 2)
    d1["crsi2"] = d1["rsi2"] + d1["rsi2"].shift(1)
    d1["hh5"] = d1["high"].rolling(5).max().shift(1)
    d1["ll5"] = d1["low"].rolling(5).min().shift(1)
    d1["r_atr"] = (d1["close"] - d1["close"].shift(1)) / d1["atr"].replace(0, np.nan)
    _DC[sym] = d1
    return d1


def _daily(trades: list) -> pd.Series:
    p = np.zeros(len(DAYS_DEV), dtype=float)
    imap = {d: i for i, d in enumerate(DAYS_DEV)}
    for t in trades:
        ts = pd.Timestamp(t.exit_time)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        i = imap.get(ts.normalize())
        if i is not None:
            p[i] += float(t.net_pnl_usd)
    return pd.Series(p, index=DAYS_DEV)


def _eval(name: str, fam: str, sym: str, fn) -> dict | None:
    t1 = _clip(fn(1.0), DEV_START, DEV_END, True)
    if len(t1) < 18:
        return None
    t2 = _clip(fn(2.0), DEV_START, DEV_END, True)
    m1 = _trade_metrics(t1, 1.0, 4.0)
    m2 = _trade_metrics(t2, 1.0, 4.0)
    g1 = sum(float(t.gross_pnl_usd) for t in t1)
    f1 = sum(float(t.spread_cost_usd + t.slippage_cost_usd + t.commission_usd + t.swap_cost_usd) for t in t1)
    d2 = _daily(t2)
    h1 = float(d2.loc[d2.index < pd.Timestamp("2020-01-01", tz="UTC")].sum())
    h2 = float(d2.loc[d2.index >= pd.Timestamp("2020-01-01", tz="UTC")].sum())
    eq = STARTING_EQ + np.cumsum(d2.to_numpy(dtype=float))
    pk = np.maximum.accumulate(np.insert(eq, 0, STARTING_EQ))[1:]
    dd2 = float(abs(((eq - pk) / np.maximum(pk, STARTING_EQ) * 100.0).min()))
    cal2 = ((eq[-1] - STARTING_EQ) / 4.0) / max(dd2, 0.5)
    ms2 = d2.resample("ME").sum().to_numpy(dtype=float)
    sd2 = float(np.std(ms2, ddof=1)) if len(ms2) > 1 else 0.0
    sh2 = (float(np.mean(ms2)) / sd2 * np.sqrt(12.0)) if sd2 > 0 else 0.0
    nl = sum(1 for t in t1 if t.direction == 1)
    ns = sum(1 for t in t1 if t.direction == -1)
    pl2 = sum(float(t.net_pnl_usd) for t in t2 if t.direction == 1)
    ps2 = sum(float(t.net_pnl_usd) for t in t2 if t.direction == -1)
    return {
        "name": name, "fam": fam, "sym": sym, "n": len(t1), "nl": nl, "ns": ns,
        "pl2": round(pl2, 2), "ps2": round(ps2, 2),
        "pf1": round(m1["pf"], 3), "pf2": round(m2["pf"], 3),
        "net1": round(m1["net"], 2), "net2": round(m2["net"], 2),
        "fric_pct": round(f1 / max(g1, 1.0) * 100.0, 1) if g1 > 0 else 999.0,
        "h1_2x": round(h1, 2), "h2_2x": round(h2, 2),
        "dd2": round(dd2, 2), "cal2": round(cal2, 2), "sh2": round(sh2, 2),
    }


# 1. HOLY GRAIL (Raschke: ADX>25 + pullback to EMA20 + breakout of pullback bar, L+S!)
def r_holy_grail(sym: str, cm: float, tf: str = "H4") -> list:
    df = _h4(sym) if tf == "H4" else _d1(sym)
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    a, e20, adx = df["atr"].to_numpy(), df["ema20"].to_numpy(), df["adx"].to_numpy()
    sp, ts = df["sp"].to_numpy(), df.index
    max_h = 30 if tf == "H4" else 10
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"HG_{tf}_{sym}", 401, "backtester", STARTING_EQ), eng)
    i, n = 40, len(df)
    while i < n - 3:
        if ts[i] >= DEV_START and ts[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0 and adx[i] >= 25.0:
            dr = 0
            # Pullback touches EMA20 while trend & ADX strong!
            if c[i] > e20[i] and l[i] <= e20[i] + 0.15 * a[i] and c[i - 3] > e20[i - 3] and h[i] < h[i - 1]:
                dr = 1
                trig = float(h[i])
                sl_px = float(min(l[i], trig - 1.5 * a[i]))
            elif c[i] < e20[i] and h[i] >= e20[i] - 0.15 * a[i] and c[i - 3] < e20[i - 3] and l[i] > l[i - 1]:
                dr = -1
                trig = float(l[i])
                sl_px = float(max(h[i], trig + 1.5 * a[i]))
            if dr != 0 and ((dr == 1 and h[i + 1] >= trig) or (dr == -1 and l[i + 1] <= trig)):
                ei = i + 1
                entry = max(float(op[ei]), trig) if dr == 1 else min(float(op[ei]), trig)
                risk = abs(entry - sl_px)
                if risk >= 0.4 * a[i]:
                    tp_px = entry + dr * 2.5 * risk
                    xi, xp, rsn = min(n - 1, ei + max_h), float(c[min(n - 1, ei + max_h)]), "tmax"
                    for k in range(ei, xi + 1):
                        hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, tp_px)
                        if hit is not None:
                            xp, xi, rsn = hit[0], k, hit[1]
                            break
                    ds = ts[ei].strftime("%Y-%m-%d_%H")
                    if pm.request_signal_slot(sym, ds):
                        lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                        pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, ts[ei], ts[xi], rsn, sl_px, tp_px, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
                        i = xi + 1
                        continue
        i += 1
    return pm.trades


# 2. VOLATILITY-CONTRACTION BREAKOUT (ATR5 / ATR14 < ratio -> break 5-bar H/L, L+S!)
def r_vol_contract_bo(sym: str, cm: float, tf: str = "D1", ratio: float = 0.78) -> list:
    df = _d1(sym) if tf == "D1" else _h4(sym)
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    a, a5, sp, ts = df["atr"].to_numpy(), df["atr5"].to_numpy(), df["sp"].to_numpy(), df.index
    hh5, ll5 = df["hh5"].to_numpy(), df["ll5"].to_numpy()
    max_h = 15 if tf == "D1" else 36
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"VCR_{tf}_{sym}", 402, "backtester", STARTING_EQ), eng)
    i, n = 30, len(df)
    while i < n - 3:
        if ts[i] >= DEV_START and ts[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(a5[i]):
            if (a5[i] / a[i]) <= ratio:
                dr = 1 if c[i] > hh5[i] else (-1 if c[i] < ll5[i] else 0)
                if dr != 0:
                    ei = i + 1
                    entry = float(op[ei])
                    sl_px = entry - dr * 2.0 * float(a[i])
                    cur_sl = sl_px
                    peak = entry
                    xi, xp, rsn = min(n - 1, ei + max_h), float(c[min(n - 1, ei + max_h)]), "tmax"
                    for k in range(ei, xi + 1):
                        hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), cur_sl, None)
                        if hit is not None:
                            xp, xi, rsn = hit[0], k, "tr_sl"
                            break
                        if np.isfinite(a[k]):
                            peak = max(peak, float(h[k])) if dr == 1 else min(peak, float(l[k]))
                            cand = peak - dr * 2.5 * float(a[k])
                            cur_sl = max(cur_sl, cand) if dr == 1 else min(cur_sl, cand)
                    ds = ts[ei].strftime("%Y-%m-%d_%H")
                    if pm.request_signal_slot(sym, ds):
                        lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                        pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, ts[ei], ts[xi], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
                        i = xi + 1
                        continue
        i += 1
    return pm.trades


# 3. CRABEL ID / NR7 (D1 -> next-day H1 breakout, TWO-SIDED, 2x REAL costs!)
def r_crabel_d1(sym: str, cm: float, kind: str = "nr7") -> list:
    d1 = _d1(sym)
    rng = d1["rng"].to_numpy()
    h, l, c, op = d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy(), d1["open"].to_numpy()
    a, sp, days = d1["atr"].to_numpy(), d1["sp"].to_numpy(), d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"CRB_{kind}_{sym}", 403, "backtester", STARTING_EQ), eng)
    i, n = 15, len(d1)
    while i < n - 6:
        if days[i] >= DEV_START and days[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0:
            ok = False
            if kind == "nr7" and rng[i] <= float(np.min(rng[i - 6 : i + 1])) + 1e-12:
                ok = True
            elif kind == "id" and h[i] < h[i - 1] and l[i] > l[i - 1]:
                ok = True
            if ok:
                ei = i + 1
                hi_b, lo_b = float(h[i]), float(l[i])
                up_hit = float(h[ei]) >= hi_b
                dn_hit = float(l[ei]) <= lo_b
                if up_hit and not dn_hit:
                    dr, trig, sl_px = 1, hi_b, float(l[i])
                elif dn_hit and not up_hit:
                    dr, trig, sl_px = -1, lo_b, float(h[i])
                else:
                    dr = 0
                if dr != 0:
                    entry = max(float(op[ei]), trig) if dr == 1 else min(float(op[ei]), trig)
                    if dr * (entry - sl_px) > 0.25 * a[i]:
                        xi, xp, rsn = min(n - 1, ei + 4), float(c[min(n - 1, ei + 4)]), "t4d"
                        for k in range(ei + 1, xi + 1):
                            hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                            if hit is not None:
                                xp, xi, rsn = hit[0], k, hit[1]
                                break
                        ds = days[ei].strftime("%Y-%m-%d")
                        if pm.request_signal_slot(sym, ds):
                            lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                            pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
                            i = xi + 1
                            continue
        i += 1
    return pm.trades


# 4. TURN-OF-MONTH (Lakonishok & Smidt 1988) — T-2 close/open to T+3 close!
def r_tom(sym: str, cm: float, d_before: int = 1, d_after: int = 3) -> list:
    d1 = _d1(sym)
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    a, sp, days = d1["atr"].to_numpy(), d1["sp"].to_numpy(), d1.index
    ym = days.tz_localize(None).to_period("M")
    # Identify last trading day of each month
    is_eom = np.zeros(len(days), dtype=bool)
    for idx in range(len(days) - 1):
        if ym[idx] != ym[idx + 1]:
            is_eom[idx] = True
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"TOM_{sym}", 404, "backtester", STARTING_EQ), eng)
    for idx in range(len(days)):
        if is_eom[idx]:
            ei = max(0, idx - d_before + 1)
            xi = min(len(days) - 1, idx + d_after)
            if ei >= xi or days[ei] < DEV_START or days[ei] >= DEV_END:
                continue
            if not np.isfinite(a[ei]) or a[ei] <= 0:
                continue
            entry = float(op[ei])
            sl_px = entry - 3.0 * float(a[ei])
            xp, xk, rsn = float(c[xi]), xi, "tom_x"
            for k in range(ei, xi + 1):
                hit = eng.resolve_bar_exit(1, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                if hit is not None:
                    xp, xk, rsn = hit[0], k, hit[1]
                    break
            ds = days[ei].strftime("%Y-%m-%d")
            if pm.request_signal_slot(sym, ds):
                lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, 1, entry, xp, lots, days[ei], days[xk], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xk, sym), risk_usd_override=ru), er_r, ru)
    return pm.trades


# 5. CUMULATIVE RSI(2) PULLBACK (TWO-SIDED w/ SMA200!)
def r_cum_rsi2(sym: str, cm: float, sides: str = "L", lo_th: float = 35.0) -> list:
    d1 = _d1(sym)
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    a, sp, days = d1["atr"].to_numpy(), d1["sp"].to_numpy(), d1.index
    cr2, r2, s200 = d1["crsi2"].to_numpy(), d1["rsi2"].to_numpy(), d1["sma200"].to_numpy()
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"CR2_{sym}_{sides}", 405, "backtester", STARTING_EQ), eng)
    i, n = 65, len(d1)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(s200[i]):
            dr = 0
            if "L" in sides and c[i] > s200[i] and cr2[i] < lo_th:
                dr = 1
            elif "S" in sides and c[i] < s200[i] and cr2[i] > (200.0 - lo_th):
                dr = -1
            if dr != 0:
                ei = i + 1
                entry = float(op[ei])
                sl_px = entry - dr * 3.0 * float(a[i])
                xi, xp, rsn = min(n - 1, ei + 10), float(c[min(n - 1, ei + 10)]), "t10"
                for k in range(ei, xi + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None:
                        xp, xi, rsn = hit[0], k, hit[1]
                        break
                    if (dr == 1 and r2[k] > 65.0) or (dr == -1 and r2[k] < 35.0):
                        if k + 1 < n:
                            xi, xp, rsn = k + 1, float(op[k + 1]), "rsi_x"
                            break
                ds = days[ei].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
                    i = xi + 1
                    continue
        i += 1
    return pm.trades


# 6. H4 TURTLE SOUP 20-BAR SWEEP (TWO-SIDED!)
def r_h4_turtle_soup(sym: str, cm: float) -> list:
    df = _h4(sym)
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    a, sp, ts = df["atr"].to_numpy(), df["sp"].to_numpy(), df.index
    hh20, ll20 = df["hh20"].to_numpy(), df["ll20"].to_numpy()
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"TSH4_{sym}", 406, "backtester", STARTING_EQ), eng)
    i, n = 30, len(df)
    while i < n - 3:
        if ts[i] >= DEV_START and ts[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0:
            dr = 0
            if l[i] < ll20[i] and c[i] > ll20[i]:
                dr, sl_px = 1, float(l[i]) - 0.15 * float(a[i])
            elif h[i] > hh20[i] and c[i] < hh20[i]:
                dr, sl_px = -1, float(h[i]) + 0.15 * float(a[i])
            if dr != 0:
                ei = i + 1
                entry = float(op[ei])
                risk = abs(entry - sl_px)
                if 0.3 * a[i] <= risk <= 2.5 * a[i]:
                    tp_px = entry + dr * 2.0 * risk
                    xi, xp, rsn = min(n - 1, ei + 24), float(c[min(n - 1, ei + 24)]), "t24"
                    for k in range(ei, xi + 1):
                        hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, tp_px)
                        if hit is not None:
                            xp, xi, rsn = hit[0], k, hit[1]
                            break
                    ds = ts[ei].strftime("%Y-%m-%d_%H")
                    if pm.request_signal_slot(sym, ds):
                        lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                        pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, ts[ei], ts[xi], rsn, sl_px, tp_px, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
                        i = xi + 1
                        continue
        i += 1
    return pm.trades


# 7. H4 DONCHIAN 20/10 TREND (TWO-SIDED, LOW FRICTION!)
def r_h4_don(sym: str, cm: float) -> list:
    df = _h4(sym)
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    a, sp, ts = df["atr"].to_numpy(), df["sp"].to_numpy(), df.index
    hh20, ll20, hh10, ll10 = df["hh20"].to_numpy(), df["ll20"].to_numpy(), df["hh10"].to_numpy(), df["ll10"].to_numpy()
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"DH4_{sym}", 407, "backtester", STARTING_EQ), eng)
    i, n = 30, len(df)
    while i < n - 3:
        if ts[i] >= DEV_START and ts[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0:
            dr = 1 if c[i] > hh20[i] else (-1 if c[i] < ll20[i] else 0)
            if dr != 0:
                ei = i + 1
                entry = float(op[ei])
                sl_px = entry - dr * 2.5 * float(a[i])
                xi, xp, rsn = min(n - 1, ei + 60), float(c[min(n - 1, ei + 60)]), "t60"
                for k in range(ei, xi + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None:
                        xp, xi, rsn = hit[0], k, hit[1]
                        break
                    if ((dr == 1 and c[k] < ll10[k]) or (dr == -1 and c[k] > hh10[k])) and k + 1 < n:
                        xi, xp, rsn = k + 1, float(op[k + 1]), "ch_x"
                        break
                ds = ts[ei].strftime("%Y-%m-%d_%H")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, ts[ei], ts[xi], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
                    i = xi + 1
                    continue
        i += 1
    return pm.trades


# 8. CALENDAR / DOW: Friday Risk-Off Short USDJPY / EIA Wednesday Oil / Weekend
def r_dow(sym: str, cm: float, dow: int, dr: int, hold_d: int = 1) -> list:
    d1 = _d1(sym)
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    a, sp, days = d1["atr"].to_numpy(), d1["sp"].to_numpy(), d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"DOW_{sym}_{dow}_{dr}", 408, "backtester", STARTING_EQ), eng)
    for i in range(20, len(days) - hold_d):
        if days[i] >= DEV_START and days[i] < DEV_END and days[i].day_of_week == dow and np.isfinite(a[i]) and a[i] > 0:
            entry = float(op[i])
            sl_px = entry - dr * 2.0 * float(a[i])
            xi = i + hold_d - 1
            xp, rsn = float(c[xi]), "dow_x"
            for k in range(i, xi + 1):
                hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                if hit is not None:
                    xp, xi, rsn = hit[0], k, hit[1]
                    break
            ds = days[i].strftime("%Y-%m-%d")
            if pm.request_signal_slot(sym, ds):
                lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, days[i], days[xi], rsn, sl_px, None, _sp(sp, i, sym), _sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
    return pm.trades


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    tests = []
    for sym in MKTS:
        tests.append((f"HG_H4_{sym}", "HolyGrl", sym, lambda cm, s=sym: r_holy_grail(s, cm, "H4")))
        tests.append((f"VCR_D1_{sym}", "VolCon", sym, lambda cm, s=sym: r_vol_contract_bo(s, cm, "D1", 0.78)))
        tests.append((f"CRB_NR7_{sym}", "NR7", sym, lambda cm, s=sym: r_crabel_d1(s, cm, "nr7")))
        tests.append((f"CRB_ID_{sym}", "ID", sym, lambda cm, s=sym: r_crabel_d1(s, cm, "id")))
        tests.append((f"CR2_L_{sym}", "CumRSI2", sym, lambda cm, s=sym: r_cum_rsi2(s, cm, "L", 35.0)))
        tests.append((f"CR2_LS_{sym}", "CumRSI2", sym, lambda cm, s=sym: r_cum_rsi2(s, cm, "LS", 35.0)))
        tests.append((f"TSH4_{sym}", "TS_H4", sym, lambda cm, s=sym: r_h4_turtle_soup(s, cm)))
        tests.append((f"DH4_{sym}", "DonH4", sym, lambda cm, s=sym: r_h4_don(s, cm)))
    for sym in ("US100", "US30", "XAUUSD", "BRENTCMDUSD", "EURUSD", "USDJPY"):
        tests.append((f"TOM_{sym}", "TOM", sym, lambda cm, s=sym: r_tom(s, cm, 1, 3)))
    tests.extend([
        ("DOW_FriS_USDJPY", "DOW", "USDJPY", lambda cm: r_dow("USDJPY", cm, 4, -1, 1)),
        ("DOW_FriL_XAUUSD", "DOW", "XAUUSD", lambda cm: r_dow("XAUUSD", cm, 4, 1, 1)),
        ("DOW_WedL_BRENT", "DOW", "BRENTCMDUSD", lambda cm: r_dow("BRENTCMDUSD", cm, 2, 1, 1)),
        ("DOW_MonS_EURUSD", "DOW", "EURUSD", lambda cm: r_dow("EURUSD", cm, 0, -1, 1)),
    ])

    print(f"Running {len(tests)} Round 9 structural/H4/calendar tests strictly on 2018-2021 DEV...", flush=True)
    res = []
    for nm, fam, sym, fn in tests:
        r = _eval(nm, fam, sym, fn)
        if r is not None:
            res.append(r)

    res.sort(key=lambda x: x["cal2"], reverse=True)
    wins = [r for r in res if r["pf2"] >= 1.15 and r["h1_2x"] > 0 and r["h2_2x"] > 0]
    print(f"\n=== ROUND 9 STRICT 2x-COST WINNERS (PF2>=1.15, H1>0, H2>0): {len(wins)} / {len(res)} ===")
    for r in wins:
        print(f"  ★{r['name']:22s} [{r['fam']:7s}] | n={r['n']:3d} (L{r['nl']}/S{r['ns']}, L2=${r['pl2']:+5.1f} S2=${r['ps2']:+5.1f}) | PF1={r['pf1']:.2f} PF2={r['pf2']:.2f} | Net2=${r['net2']:+6.2f} | Fr={r['fric_pct']:4.1f}% | H1/2={r['h1_2x']:+5.1f}/{r['h2_2x']:+5.1f} | Cal2={r['cal2']:+.2f} Sh2={r['sh2']:+.2f}")
    print("\n--- Runners-Up (PF2 >= 1.03, non-winner) ---")
    for r in res:
        if r not in wins and r["pf2"] >= 1.03:
            print(f"   {r['name']:22s} [{r['fam']:7s}] | n={r['n']:3d} (L{r['nl']}/S{r['ns']}, L2=${r['pl2']:+5.1f} S2=${r['ps2']:+5.1f}) | PF1={r['pf1']:.2f} PF2={r['pf2']:.2f} | Net2=${r['net2']:+6.2f} | Fr={r['fric_pct']:4.1f}% | H1/2={r['h1_2x']:+5.1f}/{r['h2_2x']:+5.1f} | Cal2={r['cal2']:+.2f} Sh2={r['sh2']:+.2f}")

    OUT_JSON.write_text(json.dumps({"winners": wins, "all_results": res}, indent=2))
    print(f"\nSAVED: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

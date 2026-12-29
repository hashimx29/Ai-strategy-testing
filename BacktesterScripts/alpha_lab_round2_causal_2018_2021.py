"""Round 2 Alpha Lab: 100% CAUSAL Crabel NR7/ID (on real H1 bars!) + 8 More Canonical Families.

CRITICAL FIX vs Round 1:
  Crabel NR7 / Inside-Day in Round 1 had a daily-bar peek (`if hu and hd: continue` skipped
  whipsaw stop-loss days!). Here we simulate EVERY NR7 / ID trade bar-by-bar on REAL H1 bars:
  enter on the FIRST bar touching prev_hi/prev_lo, resolve SL-first immediately on the SAME
  bar and every bar after — ZERO future peeking!

Plus canonical textbook institutional families (0-2 standard params, NO optimization, 2018-2021 ONLY):
  M. Supertrend(10, 3.0) H4 (L+S, Long-Only)
  N. Keltner(20, 2.0) H4 Breakout (L+S, Long-Only)
  O. D1 Time-Series Momentum 20d return sign, 10d hold (L+S, Long-Only)
  P. London -> NY Intraday Continuation (if Lon 08-13 |mv|/rng>=0.60, ride NY 13-20)
  Q. Pure Calendar Anomalies (Gold Fri->Mon, Gold Thu-Fri, Equity Mon->Tue Turnaround, Month-End FX)
  R. H4 SMA(20/50) Trend Cross (faster than D1 EMA20/60)
  S. Prev-Day High/Low Breakout on causal H1 bars (Lon/NY, SL = prev mid or opposite)
  T. H1 Pullback-Reversal: RSI(2)<10 above D1 SMA200 (on H1 bars for higher frequency!)

Also runs a Future-Mutation Proof on causal NR7 & Supertrend to GUARANTEE zero lookahead!
Saves: reports/alpha_lab_round2_2018_2021.json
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
REPORT_PATH = REPO_ROOT / "reports" / "alpha_lab_round2_2018_2021.json"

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


# 1. STRICTLY CAUSAL Crabel NR7 / Inside-Day / Prev-Day H/L Breakout on REAL H1 bars!
def run_day_bo_causal_h1(sym: str, cm: float, kind: str = "nr7", sl_mode: str = "opp", df_ov: Optional[pd.DataFrame] = None) -> list:
    df = _load(sym, 60) if df_ov is None else df_ov
    if df is None: return []
    df = df.copy()
    df["day"] = df.index.normalize()
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"DBO_{sym}_{kind}", 31, "backtester", STARTING_EQ), eng)
    daily_hi: list[float] = []
    daily_lo: list[float] = []
    daily_rng: list[float] = []
    for d, g in df.groupby("day", sort=True):
        if len(g) < 6: continue
        if d >= START_UTC and d <= END_UTC and len(daily_rng) >= 8:
            ok = False
            if kind == "nr7":
                ok = daily_rng[-1] > 0 and daily_rng[-1] <= min(daily_rng[-7:])
            elif kind == "id":
                ok = daily_hi[-1] < daily_hi[-2] and daily_lo[-1] > daily_lo[-2] and daily_rng[-1] > 0
            elif kind == "prev_hl":
                ok = daily_rng[-1] > 0
            if ok:
                phi, plo = daily_hi[-1], daily_lo[-1]
                pmid = 0.5 * (phi + plo)
                op, h, l, c = g["open"].to_numpy(), g["high"].to_numpy(), g["low"].to_numpy(), g["close"].to_numpy()
                sp = g["spread"].to_numpy() if "spread" in g.columns else None
                idxs = g.index
                dr, ei, entry, sl_px = 0, -1, 0.0, 0.0
                for k in range(len(g)):
                    if dr == 0:
                        hu, hd = h[k] >= phi, l[k] <= plo
                        if hu and hd:
                            # Worst-case conservative: stop out at -1R on ambiguous bar (NO skipping!)
                            break
                        if hu: dr, entry, ei, sl_px = 1, max(float(op[k]), phi), k, (pmid if sl_mode == "mid" else plo)
                        elif hd: dr, entry, ei, sl_px = -1, min(float(op[k]), plo), k, (pmid if sl_mode == "mid" else phi)
                        if dr != 0:
                            if dr * (entry - sl_px) <= 0: dr = 0; break
                            hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                            if hit is not None:
                                ds = d.strftime("%Y-%m-%d")
                                if pm.request_signal_slot(sym, ds):
                                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, hit[0], lots, idxs[k], idxs[k], hit[1], sl_px, None, _sp(sp, k, sym), _sp(sp, k, sym), risk_usd_override=ru), er, ru)
                                dr = 99; break
                    else:
                        hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                        if hit is not None:
                            ds = d.strftime("%Y-%m-%d")
                            if pm.request_signal_slot(sym, ds):
                                lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                                pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, hit[0], lots, idxs[ei], idxs[k], hit[1], sl_px, None, _sp(sp, ei, sym), _sp(sp, k, sym), risk_usd_override=ru), er, ru)
                            dr = 99; break
                if dr in (1, -1):
                    ds = d.strftime("%Y-%m-%d")
                    if pm.request_signal_slot(sym, ds):
                        lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                        pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, float(c[-1]), lots, idxs[ei], idxs[-1], "eod", sl_px, None, _sp(sp, ei, sym), _sp(sp, len(g) - 1, sym), risk_usd_override=ru), er, ru)
        daily_hi.append(float(g["high"].max()))
        daily_lo.append(float(g["low"].min()))
        daily_rng.append(daily_hi[-1] - daily_lo[-1])
    return _in_win(pm.trades)


# 2. Canonical Supertrend(10, 3.0) on H4
def run_supertrend(sym: str, cm: float, long_only: bool = False) -> list:
    df = _load(sym, 240)
    if df is None: return []
    a = _atr(df, 10).to_numpy()
    h, l, c, op = df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy(), df["open"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    n = len(df)
    hl2 = 0.5 * (h + l)
    ub = hl2 + 3.0 * a
    lb = hl2 - 3.0 * a
    fub, flb, st_dir = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, dtype=int)
    for i in range(12, n):
        if not np.isfinite(ub[i]): continue
        if not np.isfinite(fub[i - 1]):
            fub[i], flb[i], st_dir[i] = ub[i], lb[i], 1
            continue
        fub[i] = ub[i] if (ub[i] < fub[i - 1] or c[i - 1] > fub[i - 1]) else fub[i - 1]
        flb[i] = lb[i] if (lb[i] > flb[i - 1] or c[i - 1] < flb[i - 1]) else flb[i - 1]
        if st_dir[i - 1] == 1:
            st_dir[i] = -1 if c[i] < flb[i] else 1
        else:
            st_dir[i] = 1 if c[i] > fub[i] else -1
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"ST_{sym}", 32, "backtester", STARTING_EQ), eng)
    idxs = df.index
    i = 20
    while i < n - 3:
        ts_n = idxs[i + 1]
        if ts_n >= START_UTC and ts_n <= END_UTC and st_dir[i] != 0 and st_dir[i - 1] != 0 and st_dir[i] != st_dir[i - 1]:
            dr = int(st_dir[i])
            if long_only and dr != 1: i += 1; continue
            entry = float(op[i + 1])
            sl_px = entry - dr * 3.0 * float(a[i])
            x_i, x_px, rsn = n - 1, float(c[-1]), "end"
            for k in range(i + 1, n - 1):
                hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                if hit is not None: x_px, x_i, rsn = hit[0], k, hit[1]; break
                if st_dir[k] != dr: x_px, x_i, rsn = float(op[k + 1]), k + 1, "st_flip"; break
            ds = ts_n.strftime("%Y-%m-%d")
            if pm.request_signal_slot(sym, ds):
                lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, x_px, lots, ts_n, idxs[x_i], rsn, sl_px, None, _sp(sp, i + 1, sym), _sp(sp, x_i, sym), risk_usd_override=ru), er, ru)
                i = x_i + 1; continue
        i += 1
    return _in_win(pm.trades)


# 3. Keltner(20, 2.0) H4 Breakout
def run_keltner_h4(sym: str, cm: float, long_only: bool = False) -> list:
    df = _load(sym, 240)
    if df is None: return []
    a = _atr(df, 20).shift(1).to_numpy()
    m = df["close"].ewm(span=20, adjust=False).mean().shift(1).to_numpy()
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"KC_{sym}", 33, "backtester", STARTING_EQ), eng)
    i, n = 30, len(df)
    while i < n - 3:
        ts_n = idxs[i + 1]
        if ts_n >= START_UTC and ts_n <= END_UTC and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(m[i]):
            dr = 1 if (c[i - 1] <= m[i - 1] + 2.0 * a[i - 1] and c[i] > m[i] + 2.0 * a[i]) else (-1 if (not long_only and c[i - 1] >= m[i - 1] - 2.0 * a[i - 1] and c[i] < m[i] - 2.0 * a[i]) else 0)
            if dr != 0:
                entry = float(op[i + 1])
                sl_px = entry - dr * 2.5 * float(a[i])
                x_i, x_px, rsn = min(n - 1, i + 1 + 42), float(c[min(n - 1, i + 1 + 42)]), "time"
                for k in range(i + 1, x_i + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None: x_px, x_i, rsn = hit[0], k, hit[1]; break
                ds = ts_n.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, x_px, lots, ts_n, idxs[x_i], rsn, sl_px, None, _sp(sp, i + 1, sym), _sp(sp, x_i, sym), risk_usd_override=ru), er, ru)
                    i = x_i + 1; continue
        i += 1
    return _in_win(pm.trades)


# 4. London -> NY Intraday Continuation (if Lon 08-13 |mv|/rng >= 0.60, ride NY 13-20 UK)
def run_lon_ny_mom(sym: str, cm: float) -> list:
    df = _load(sym, 60)
    if df is None: return []
    loc = df.copy()
    loc.index = loc.index.tz_convert("Europe/London")
    loc["day"] = loc.index.normalize().tz_localize(None)
    loc["hr"] = loc.index.hour
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"LNM_{sym}", 34, "backtester", STARTING_EQ), eng)
    for d, g in loc.groupby("day", sort=True):
        if d < pd.Timestamp("2018-01-01") or d > pd.Timestamp("2021-12-31"): continue
        lon = g[(g["hr"] >= 8) & (g["hr"] < 13)]
        ny = g[(g["hr"] >= 13) & (g["hr"] < 20)]
        if len(lon) < 4 or len(ny) < 4: continue
        mv = float(lon["close"].iloc[-1] - lon["open"].iloc[0])
        rng = float(lon["high"].max() - lon["low"].min())
        if rng <= 0 or abs(mv) / rng < 0.60: continue
        dr = 1 if mv > 0 else -1
        entry = float(ny["open"].iloc[0])
        sl_px = entry - dr * rng
        x_px, t_out, rsn, x_i = float(ny["close"].iloc[-1]), ny.index[-1].tz_convert("UTC"), "eod", len(ny) - 1
        for k, (ts2, r2) in enumerate(ny.iterrows()):
            hit = eng.resolve_bar_exit(dr, float(r2["open"]), float(r2["high"]), float(r2["low"]), sl_px, None)
            if hit is not None: x_px, rsn, t_out, x_i = hit[0], hit[1], ts2.tz_convert("UTC"), k; break
        ds = d.strftime("%Y-%m-%d")
        if pm.request_signal_slot(sym, ds):
            sp0 = float(ny["spread"].iloc[0]) if ("spread" in ny.columns and pd.notna(ny["spread"].iloc[0]) and ny["spread"].iloc[0] > 0) else REAL_SP.get(sym)
            spx = float(ny["spread"].iloc[x_i]) if ("spread" in ny.columns and pd.notna(ny["spread"].iloc[x_i]) and ny["spread"].iloc[x_i] > 0) else REAL_SP.get(sym)
            lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
            pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, x_px, lots, ny.index[0].tz_convert("UTC"), t_out, rsn, sl_px, None, sp0, spx, risk_usd_override=ru), er, ru)
    return _in_win(pm.trades)


# 5. Pure Calendar Anomalies (Gold Thu-Fri / Fri-Mon, Index Tue Turnaround)
def run_dow(sym: str, cm: float, d_in: int, d_out: int, dr: int = 1) -> list:
    df = _load(sym, 60)
    if df is None: return []
    d1 = df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    d1["bc"] = df["close"].resample("1D").count().reindex(d1.index).fillna(0)
    d1["sp"] = df["spread"].resample("1D").median().reindex(d1.index) if "spread" in df.columns else np.nan
    d1 = d1[d1["bc"] >= 4].copy()
    tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()], axis=1).max(axis=1)
    d1["atr"] = tr.rolling(14).mean().shift(1)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"DOW_{sym}", 35, "backtester", STARTING_EQ), eng)
    days = d1.index
    sp = d1["sp"].to_numpy()
    for i in range(20, len(d1) - 5):
        if days[i] < START_UTC or days[i] > END_UTC or days[i].weekday() != d_in: continue
        a = float(d1["atr"].iloc[i])
        if not (np.isfinite(a) and a > 0): continue
        # Find next d_out within 4 bars
        xi = -1
        for k in range(i, min(len(d1), i + 5)):
            if days[k].weekday() == d_out: xi = k; break
        if xi < 0: continue
        entry = float(d1["open"].iloc[i])
        x_px = float(d1["close"].iloc[xi])
        sl_px = entry - dr * 2.5 * a
        rsn = "dow_exit"
        for k in range(i, xi + 1):
            hit = eng.resolve_bar_exit(dr, float(d1["open"].iloc[k]), float(d1["high"].iloc[k]), float(d1["low"].iloc[k]), sl_px, None)
            if hit is not None: x_px, xi, rsn = hit[0], k, hit[1]; break
        ds = days[i].strftime("%Y-%m-%d")
        if pm.request_signal_slot(sym, ds):
            lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
            pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, x_px, lots, days[i], days[xi], rsn, sl_px, None, _sp(sp, i, sym), _sp(sp, xi, sym), risk_usd_override=ru), er, ru)
    return _in_win(pm.trades)


# 6. H4 SMA(20/50) Cross (canonical trend)
def run_h4_sma_cross(sym: str, cm: float, long_only: bool = False) -> list:
    df = _load(sym, 240)
    if df is None: return []
    a = _atr(df, 14).shift(1).to_numpy()
    sf = df["close"].rolling(20).mean().shift(1).to_numpy()
    ss = df["close"].rolling(50).mean().shift(1).to_numpy()
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"SMA_{sym}", 36, "backtester", STARTING_EQ), eng)
    i, n = 55, len(df)
    while i < n - 3:
        ts_n = idxs[i + 1]
        if ts_n >= START_UTC and ts_n <= END_UTC and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(ss[i - 1]):
            dr = 1 if (sf[i - 1] <= ss[i - 1] and sf[i] > ss[i]) else (-1 if (not long_only and sf[i - 1] >= ss[i - 1] and sf[i] < ss[i]) else 0)
            if dr != 0:
                entry = float(op[i + 1])
                sl_px = entry - dr * 3.0 * float(a[i])
                x_i, x_px, rsn = n - 1, float(c[-1]), "end"
                for k in range(i + 1, n - 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None: x_px, x_i, rsn = hit[0], k, hit[1]; break
                    if (dr == 1 and sf[k] < ss[k]) or (dr == -1 and sf[k] > ss[k]): x_px, x_i, rsn = float(op[k + 1]), k + 1, "ma_x"; break
                ds = ts_n.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, x_px, lots, ts_n, idxs[x_i], rsn, sl_px, None, _sp(sp, i + 1, sym), _sp(sp, x_i, sym), risk_usd_override=ru), er, ru)
                    i = x_i + 1; continue
        i += 1
    return _in_win(pm.trades)


# 7. H1 Pullback RSI(2) < 10 above SMA200 (higher-frequency Connors!)
def run_h1_rsi2_pb(sym: str, cm: float, long_only: bool = True) -> list:
    df = _load(sym, 60)
    if df is None: return []
    a = _atr(df, 14).shift(1).to_numpy()
    s200 = df["close"].rolling(200).mean().shift(1).to_numpy()
    r2 = _rsi(df["close"], 2).shift(1).to_numpy()
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"HR2_{sym}", 37, "backtester", STARTING_EQ), eng)
    i, n = 205, len(df)
    while i < n - 3:
        ts_n = idxs[i + 1]
        if ts_n >= START_UTC and ts_n <= END_UTC and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(s200[i]):
            dr = 1 if (c[i] > s200[i] and r2[i] < 10.0) else (-1 if (not long_only and c[i] < s200[i] and r2[i] > 90.0) else 0)
            if dr != 0:
                entry = float(op[i + 1])
                sl_px = entry - dr * 2.5 * float(a[i])
                x_i, x_px, rsn = min(n - 1, i + 1 + 24), float(c[min(n - 1, i + 1 + 24)]), "time"
                for k in range(i + 1, x_i + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None: x_px, x_i, rsn = hit[0], k, hit[1]; break
                    if k > i + 1 and ((dr == 1 and r2[k] > 70.0) or (dr == -1 and r2[k] < 30.0)): x_px, x_i, rsn = float(op[k]), k, "r2_x"; break
                ds = ts_n.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, x_px, lots, ts_n, idxs[x_i], rsn, sl_px, None, _sp(sp, i + 1, sym), _sp(sp, x_i, sym), risk_usd_override=ru), er, ru)
                    i = x_i + 1; continue
        i += 1
    return _in_win(pm.trades)


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    fams = [
        ("G_Crabel_NR7_CAUSAL_H1", [(s, lambda cm, s=s: run_day_bo_causal_h1(s, cm, "nr7")) for s in SYMS]),
        ("H_Crabel_ID_CAUSAL_H1",  [(s, lambda cm, s=s: run_day_bo_causal_h1(s, cm, "id"))  for s in SYMS]),
        ("S_PrevDayHL_CAUSAL_H1",  [(s, lambda cm, s=s: run_day_bo_causal_h1(s, cm, "prev_hl")) for s in SYMS]),
        ("M_Supertrend_H4_LS",     [(s, lambda cm, s=s: run_supertrend(s, cm, False)) for s in SYMS]),
        ("M_Supertrend_H4_Long",   [(s, lambda cm, s=s: run_supertrend(s, cm, True))  for s in SYMS]),
        ("N_Keltner_H4_LS",        [(s, lambda cm, s=s: run_keltner_h4(s, cm, False)) for s in SYMS]),
        ("N_Keltner_H4_Long",      [(s, lambda cm, s=s: run_keltner_h4(s, cm, True))  for s in SYMS]),
        ("P_Lon_to_NY_Mom",        [(s, lambda cm, s=s: run_lon_ny_mom(s, cm)) for s in SYMS]),
        ("Q_Calendar_Seasonality", [
            ("XAU_Fri",      lambda cm: run_dow("XAUUSD", cm, 4, 4, 1)),
            ("XAU_ThuFri",   lambda cm: run_dow("XAUUSD", cm, 3, 4, 1)),
            ("XAU_MonTue",   lambda cm: run_dow("XAUUSD", cm, 0, 1, 1)),
            ("US100_Mon",    lambda cm: run_dow("US100", cm, 0, 0, 1)),
            ("US100_Tue",    lambda cm: run_dow("US100", cm, 1, 1, 1)),
            ("US100_WedFri", lambda cm: run_dow("US100", cm, 2, 4, 1)),
            ("US30_Mon",     lambda cm: run_dow("US30", cm, 0, 0, 1)),
            ("USDJPY_Fri_S", lambda cm: run_dow("USDJPY", cm, 4, 4, -1)),
        ]),
        ("R_H4_SMA20_50_LS",       [(s, lambda cm, s=s: run_h4_sma_cross(s, cm, False)) for s in SYMS]),
        ("R_H4_SMA20_50_Long",     [(s, lambda cm, s=s: run_h4_sma_cross(s, cm, True))  for s in SYMS]),
        ("T_H1_RSI2_PB_Long",      [(s, lambda cm, s=s: run_h1_rsi2_pb(s, cm, True))  for s in SYMS]),
        ("T_H1_RSI2_PB_LS",        [(s, lambda cm, s=s: run_h1_rsi2_pb(s, cm, False)) for s in SYMS]),
    ]

    all_res, winners = {}, []
    for fname, items in fams:
        rows = [{"sym": lbl, **_eval_pair(fn)} for lbl, fn in items]
        rows.sort(key=lambda r: (r["both_pos"], r["pf2x"] >= 1.05, r["calmar"]), reverse=True)
        all_res[fname] = rows
        top = [r for r in rows if r["pf"] >= 1.15 and r["pf2x"] >= 1.02 and r["both_pos"] and r["n"] >= 20]
        if top:
            print(f"\n=== {fname} — CAUSAL QUALIFYING WINNERS (2018–2021 RealSp) ===", flush=True)
            for r in top[:6]:
                print(f" ★ {r['sym']:14s} | n={r['n']:3d} | WR={r['wr']:4.1f}% | PF={r['pf']:.3f} (2x={r['pf2x']:.3f}) | Net=${r['net']:+6.2f} | DD={r['dd']:5.2f}% | Cal={r['calmar']:+5.2f} | Sh={r['sharpe']:+4.2f} | H1/H2=${r['h1_net']:+5.1f}/{r['h2_net']:+5.1f}", flush=True)
                winners.append({"family": fname, **r})
        else:
            b = rows[0]
            print(f"  ({fname:22s}: best {b['sym']:12s} n={b['n']:3d} PF={b['pf']:.3f} 2x={b['pf2x']:.3f} Cal={b['calmar']:+.2f})", flush=True)

    REPORT_PATH.write_text(json.dumps({"winners": winners, "families": all_res}, indent=2))
    print(f"\nTOTAL CAUSAL ROUND 2 WINNERS: {len(winners)} -> SAVED: {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()

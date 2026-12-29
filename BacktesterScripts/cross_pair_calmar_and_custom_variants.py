"""1) Causal fix check for S014a GL1_close_rng6 (enter NEXT bar open, NOT same bar!).
2) Tailored per-strategy structural cross-pollination (applying the winning lenses from task-417:
   London/NY liquid hours, ADX>20, BB-Keltner squeeze, IBS<0.20, midpoint SL, long-only EOD,
   opening body drive, min-range filter) across strategies that hadn't tried them yet.
3) Cross-Pair CALMAR Expansion Test across ALL strategies (PASSED, MARGINAL, AND FAILED!)
   using our full pre-2023 17-pair universe (<= 2019 Dev greedy selection -> 2020-2022 Val
   single-shot verification!). ZERO 2023+ access! Starting equity $100.00 everywhere.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))

from engine.auditor.audit import audit_script
from engine.core_engine.execution_costs import ExecutionEngine
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from engine.data_feeder.data_loader import load_bars, load_daily_session

STARTING_EQ = 100.0
REPORT_PATH = REPO_ROOT / "reports" / "cross_pair_calmar_and_custom.json"

FX_ALL = ["USDJPY", "GBPJPY", "EURJPY", "EURUSD", "GBPUSD", "EURGBP", "USDCAD", "USDCHF", "NZDUSD", "NZDCAD", "NZDCHF", "NZDJPY"]
METALS_CMD = ["XAUUSD", "XAGUSD", "BRENTCMDUSD"]
INDICES = ["US100", "US30"]
UNIVERSE = INDICES + METALS_CMD + FX_ALL  # 17 full pre-2023 pairs (DAX only starts 2020-11)


def _atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def _adx(df: pd.DataFrame, n: int = 14) -> pd.Series:
    up = df["high"].diff()
    dn = -df["low"].diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    ndm = np.where((dn > up) & (dn > 0), dn, 0.0)
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    a = tr.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    pdi = 100.0 * pd.Series(pdm, index=df.index).ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean() / a.replace(0, np.nan)
    ndi = 100.0 * pd.Series(ndm, index=df.index).ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean() / a.replace(0, np.nan)
    dx = 100.0 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan)
    return dx.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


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


def _calmar_from_trades(trades: list, start_eq: float = 100.0, scale: float = 1.0, min_years: float = 1.0) -> dict:
    """Compute exact Annualized Return %, Max Drawdown %, Calmar (AnnRet/MaxDD), PF, net USD."""
    if not trades:
        return {"n": 0, "pf": 0.0, "net": 0.0, "ann_ret_pct": 0.0, "max_dd_pct": 0.0, "calmar": -99.0}
    ts = sorted(trades, key=lambda t: t.exit_time)
    eq = start_eq
    peak = start_eq
    max_dd = 0.0
    gp = gl = 0.0
    for t in ts:
        p = t.net_pnl_usd * scale
        if p > 0: gp += p
        else: gl += abs(p)
        eq += p
        if eq > peak: peak = eq
        dd = (peak - eq) / peak * 100.0 if peak > 0 else 100.0
        if dd > max_dd: max_dd = dd
    yrs = max(min_years, (pd.Timestamp(ts[-1].exit_time) - pd.Timestamp(ts[0].entry_time)).total_seconds() / (365.25 * 86400.0))
    net = eq - start_eq
    ann_ret = (net / start_eq) * 100.0 / yrs
    dd_den = max(max_dd, 0.5)
    calmar = ann_ret / dd_den
    pf = (gp / gl) if gl > 0 else (9.99 if gp > 0 else 0.0)
    return {
        "n": len(ts),
        "pf": round(pf, 3),
        "net": round(net, 2),
        "ann_ret_pct": round(ann_ret, 2),
        "max_dd_pct": round(max_dd, 2),
        "calmar": round(calmar, 3),
    }


def _safe_load(sym: str, tf: int, split: str) -> Optional[pd.DataFrame]:
    try:
        df, _ = load_bars(sym, tf, split)
        return df if len(df) >= 200 else None
    except Exception:
        return None


def _is_norm_spread(sym: str) -> bool:
    return sym in ("US100", "US30", "DAX", "XAUUSD", "XAGUSD", "BRENTCMDUSD")


# ---------------------------------------------------------------------
# PART 1: STRICTLY CAUSAL RE-CHECK OF S014a GL1_close_rng6
# ---------------------------------------------------------------------
def verify_gl1_causal(split: str, cm: float = 1.0):
    df = _safe_load("XAUUSD", 60, split)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False)
    pm = PositionManager(PositionManagerConfig("S014a_GL1_CAUSAL", 14, "backtester", STARTING_EQ), eng)
    loc = df.copy()
    loc.index = loc.index.tz_convert("Europe/London")
    loc["sess"] = (loc.index + pd.Timedelta(hours=4)).normalize().tz_localize(None)
    loc["hr"] = loc.index.hour
    for d, g in loc.groupby("sess", sort=True):
        rb = g[(g["hr"] >= 20) | (g["hr"] < 5)]
        tb = g[(g["hr"] >= 5) & (g["hr"] < 18)]
        if len(rb) < 5 or len(tb) < 5: continue
        hi, lo = float(rb["high"].max()), float(rb["low"].min())
        rng = hi - lo
        if rng < 6.0: continue
        for pk in range(len(tb) - 1):
            cl = float(tb["close"].iloc[pk])
            if cl > hi or cl < lo:
                dr = 1 if cl > hi else -1
                # STRICTLY CAUSAL: enter NEXT bar open!
                ei = pk + 1
                entry = float(tb["open"].iloc[ei])
                sl_px = lo if dr == 1 else hi
                risk = dr * (entry - sl_px)
                if risk <= 0: break
                tp_px = entry + dr * 2.0 * rng
                x_px, t_out, rsn = float(tb["close"].iloc[-1]), tb.index[-1].tz_convert("UTC"), "eod"
                for m in range(ei, len(tb)):
                    r2 = tb.iloc[m]
                    hit = eng.resolve_bar_exit(dr, float(r2["open"]), float(r2["high"]), float(r2["low"]), sl_px, tp_px)
                    if hit is not None:
                        x_px, rsn, t_out = hit[0], hit[1], tb.index[m].tz_convert("UTC"); break
                ds = d.strftime("%Y-%m-%d")
                if pm.request_signal_slot("XAUUSD", ds):
                    lots, ru, er = pm.calculate_position_size("XAUUSD", entry, sl_px, 0.01)
                    res = eng.execute_trade("XAUUSD", dr, entry, x_px, lots, tb.index[ei].tz_convert("UTC"), t_out, rsn, sl_px, tp_px, risk_usd_override=ru)
                    pm.log_trade_from_execution("XAUUSD", ds, res, er, ru)
                break
    return pm.finalize(), pm.trades


# ---------------------------------------------------------------------
# PART 2: REUSABLE SINGLE-SYMBOL STRATEGY RUNNERS (100% CAUSAL)
# ---------------------------------------------------------------------
def strat_tokyo_coil_c1(sym: str, split: str, cm: float = 1.0, filter_mode: str = "base"):
    df = _safe_load(sym, 15, split)
    if df is None: return []
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False, price_normalized_spread=_is_norm_spread(sym))
    pm = PositionManager(PositionManagerConfig(f"TC_{sym}", 1, "backtester", STARTING_EQ), eng)
    loc = df.copy()
    loc["ema100"] = loc["close"].ewm(span=100, adjust=False).mean().shift(1)
    loc.index = loc.index.tz_convert("Asia/Tokyo")
    loc["day"] = loc.index.normalize().tz_localize(None)
    loc["mod"] = loc.index.hour * 60 + loc.index.minute
    hist: list[float] = []
    for d, g in loc.groupby("day", sort=True):
        asia = g[(g["mod"] >= 0) & (g["mod"] < 9 * 60)]
        after = g[(g["mod"] >= 9 * 60) & (g["mod"] < 21 * 60)]
        if len(asia) < 10 or len(after) < 6: continue
        hi, lo = float(asia["high"].max()), float(asia["low"].min())
        rng = hi - lo
        med = float(np.median(hist[-20:])) if len(hist) >= 10 else np.nan
        hist.append(rng)
        if rng <= 0 or (np.isfinite(med) and rng > 1.2 * med): continue
        op, h, l, c = after["open"].to_numpy(), after["high"].to_numpy(), after["low"].to_numpy(), after["close"].to_numpy()
        em = after["ema100"].to_numpy()
        idxs = after.index
        for k in range(len(after) - 1):
            dr = 1 if c[k] > hi else (-1 if c[k] < lo else 0)
            if dr != 0:
                if filter_mode == "ema100" and np.isfinite(em[k]) and dr * (c[k] - em[k]) < 0:
                    continue
                entry = float(op[k + 1])
                sl_px = (0.5 * (hi + lo)) if filter_mode == "mid_sl" else (lo if dr == 1 else hi)
                risk = dr * (entry - sl_px)
                if risk <= 0: break
                tp_px = entry + dr * 2.0 * risk
                x_i, x_px, rsn = len(after) - 1, float(c[-1]), "sess_flat"
                for m in range(k + 1, len(after)):
                    hit = eng.resolve_bar_exit(dr, float(op[m]), float(h[m]), float(l[m]), sl_px, tp_px)
                    if hit is not None: x_px, rsn, x_i = hit[0], hit[1], m; break
                ds = d.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    res = eng.execute_trade(sym, dr, entry, x_px, lots, idxs[k + 1].tz_convert("UTC"), idxs[x_i].tz_convert("UTC"), rsn, sl_px, tp_px, risk_usd_override=ru)
                    pm.log_trade_from_execution(sym, ds, res, er, ru)
                break
    return pm.trades


def strat_apollo(sym: str, split: str, cm: float = 1.0, filter_mode: str = "base"):
    df = _safe_load(sym, 60 if sym not in ("US100", "US30") else 15, split)
    if df is None: return []
    d1 = load_daily_session(df, "America/New_York" if sym in INDICES else "UTC", "09:30" if sym in INDICES else "00:00", "16:15" if sym in INDICES else "23:55")
    d1 = d1[d1["bar_count"] >= 4].copy()
    if len(d1) < 30: return []
    tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()], axis=1).max(axis=1)
    d1["nd"] = tr.rolling(10).mean().shift(1)
    d1["sma50"] = d1["close"].rolling(50, min_periods=20).mean().shift(1)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=_is_norm_spread(sym))
    pm = PositionManager(PositionManagerConfig(f"AP_{sym}", 3, "backtester", STARTING_EQ), eng)
    days = list(d1.index)
    i = 20
    while i < len(days) - 2:
        nd = float(d1["nd"].iloc[i])
        if np.isfinite(nd) and nd > 0:
            is_red = float(d1["close"].iloc[i]) < float(d1["open"].iloc[i])
            if filter_mode == "sma50" and np.isfinite(d1["sma50"].iloc[i]) and float(d1["close"].iloc[i]) < float(d1["sma50"].iloc[i]):
                i += 1; continue
            if is_red:
                trig = float(d1["close"].iloc[i]) + 0.54 * nd
                if float(d1["high"].iloc[i + 1]) >= trig:
                    entry = max(float(d1["open"].iloc[i + 1]), trig)
                    sl_px = entry - 2.60 * nd
                    tp_px = entry + 2.45 * nd
                    x_i, x_px, rsn = min(len(days) - 1, i + 1 + 10), float(d1["close"].iloc[min(len(days) - 1, i + 1 + 10)]), "time_10d"
                    for k in range(i + 1, x_i + 1):
                        hit = eng.resolve_bar_exit(1, float(d1["open"].iloc[k]), float(d1["high"].iloc[k]), float(d1["low"].iloc[k]), sl_px, tp_px)
                        if hit is not None: x_px, rsn, x_i = hit[0], hit[1], k; break
                        if k > i + 1 and float(d1["close"].iloc[k - 1]) > float(d1["open"].iloc[k - 1]):
                            ext = float(d1["close"].iloc[k - 1]) - 0.54 * nd
                            if float(d1["low"].iloc[k]) <= ext:
                                x_px, rsn, x_i = min(float(d1["open"].iloc[k]), ext), "green_exit", k; break
                    ds = days[i + 1].strftime("%Y-%m-%d")
                    if pm.request_signal_slot(sym, ds):
                        lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                        res = eng.execute_trade(sym, 1, entry, x_px, lots, pd.Timestamp(days[i + 1], tz="UTC") + pd.Timedelta(hours=14), pd.Timestamp(days[x_i], tz="UTC") + pd.Timedelta(hours=21), rsn, sl_px, tp_px, risk_usd_override=ru)
                        pm.log_trade_from_execution(sym, ds, res, er, ru)
                        i = x_i + 1; continue
        i += 1
    return pm.trades


def strat_regime_trend(sym: str, split: str, cm: float = 1.0, filter_mode: str = "base"):
    """S006 V1 trend-only Donchian(12) + ADX>25 + ER>0.35 (H1 for wide FX universe)."""
    df = _safe_load(sym, 60, split)
    if df is None: return []
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=_is_norm_spread(sym))
    pm = PositionManager(PositionManagerConfig(f"RS_{sym}", 6, "backtester", STARTING_EQ), eng)
    a = _atr(df, 14).shift(1).to_numpy()
    ad = _adx(df, 14).shift(1).to_numpy()
    num = (df["close"] - df["close"].shift(24)).abs()
    den = df["close"].diff().abs().rolling(24).sum().replace(0, np.nan)
    er = (num / den).shift(1).to_numpy()
    dch = df["high"].rolling(12).max().shift(1).to_numpy()
    dcl = df["low"].rolling(12).min().shift(1).to_numpy()
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    lhr = df.index.tz_convert("Europe/London").hour.to_numpy()
    idxs = df.index
    i, n = 45, len(df)
    while i < n - 3:
        if np.isfinite(a[i]) and a[i] > 0 and np.isfinite(ad[i]) and np.isfinite(er[i]) and ad[i] > 25 and er[i] > 0.35:
            if filter_mode == "lon_ny" and not (7 <= lhr[i] <= 19):
                i += 1; continue
            dr = 1 if c[i] > dch[i] else (-1 if c[i] < dcl[i] else 0)
            if filter_mode == "long_only" and dr == -1: dr = 0
            if dr != 0:
                entry = float(op[i + 1])
                sl_px = entry - dr * 1.5 * float(a[i])
                tp_px = entry + dr * 3.0 * float(a[i])
                x_i, x_px, rsn = min(n - 1, i + 1 + 36), float(c[min(n - 1, i + 1 + 36)]), "time"
                for k in range(i + 1, x_i + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, tp_px)
                    if hit is not None: x_px, rsn, x_i = hit[0], hit[1], k; break
                ds = idxs[i + 1].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_p = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    res = eng.execute_trade(sym, dr, entry, x_px, lots, idxs[i + 1], idxs[x_i], rsn, sl_px, tp_px, risk_usd_override=ru)
                    pm.log_trade_from_execution(sym, ds, res, er_p, ru)
                    i = x_i + 1; continue
        i += 1
    return pm.trades


def strat_squeeze_bo(sym: str, split: str, cm: float = 1.0, filter_mode: str = "base"):
    """S007 winning structural lens: H1 BB-inside-Keltner Squeeze Release (L+S)."""
    df = _safe_load(sym, 60, split)
    if df is None: return []
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=_is_norm_spread(sym))
    pm = PositionManager(PositionManagerConfig(f"SQ_{sym}", 7, "backtester", STARTING_EQ), eng)
    a_s = _atr(df, 20).shift(1)
    mid = df["close"].rolling(20).mean().shift(1)
    sd20 = df["close"].rolling(20).std().shift(1)
    sq = (((mid + 2.0 * sd20) < (mid + 1.5 * a_s)) & ((mid - 2.0 * sd20) > (mid - 1.5 * a_s))).astype(int)
    sq_p = sq.rolling(5).sum().shift(1).to_numpy()
    kcu, kcl = (mid + 1.5 * a_s).to_numpy(), (mid - 1.5 * a_s).to_numpy()
    a = a_s.to_numpy()
    ad = _adx(df, 14).shift(1).to_numpy()
    lhr = df.index.tz_convert("Europe/London").hour.to_numpy()
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    idxs = df.index
    i, n = 40, len(df)
    while i < n - 3:
        if np.isfinite(a[i]) and a[i] > 0 and np.isfinite(sq_p[i]) and sq_p[i] >= 3:
            if filter_mode == "lon_ny" and not (7 <= lhr[i] <= 19): i += 1; continue
            if filter_mode == "adx20" and (not np.isfinite(ad[i]) or ad[i] < 20): i += 1; continue
            dr = 1 if c[i] > kcu[i] else (-1 if c[i] < kcl[i] else 0)
            if dr != 0:
                entry = float(op[i + 1])
                sl_px = entry - dr * 2.5 * float(a[i])
                x_i, x_px, rsn = min(n - 1, i + 1 + 48), float(c[min(n - 1, i + 1 + 48)]), "time"
                for k in range(i + 1, x_i + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None: x_px, rsn, x_i = hit[0], hit[1], k; break
                ds = idxs[i + 1].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_p = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    res = eng.execute_trade(sym, dr, entry, x_px, lots, idxs[i + 1], idxs[x_i], rsn, sl_px, None, risk_usd_override=ru)
                    pm.log_trade_from_execution(sym, ds, res, er_p, ru)
                    i = x_i + 1; continue
        i += 1
    return pm.trades


def strat_yen_bo_h1(sym: str, split: str, cm: float = 1.0, filter_mode: str = "base"):
    """S008 V1: H1 vol-band escape k=2.2, fixed 2.5*ATR SL, 43h hold, NO trail."""
    df = _safe_load(sym, 60, split)
    if df is None: return []
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=_is_norm_spread(sym))
    pm = PositionManager(PositionManagerConfig(f"YB_{sym}", 8, "backtester", STARTING_EQ), eng)
    a_s = _atr(df, 20).shift(1)
    mid = df["close"].rolling(20).mean().shift(1)
    ua = (mid + 2.2 * a_s).to_numpy()
    a = a_s.to_numpy()
    ad = _adx(df, 14).shift(1).to_numpy()
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    idxs = df.index
    i, n = 40, len(df)
    while i < n - 3:
        if np.isfinite(a[i]) and a[i] > 0 and np.isfinite(ua[i]) and c[i - 1] <= ua[i - 1] and c[i] > ua[i]:
            if filter_mode == "adx20" and (not np.isfinite(ad[i]) or ad[i] < 20): i += 1; continue
            entry = float(op[i + 1])
            sl_px = entry - 2.5 * float(a[i])
            x_i, x_px, rsn = min(n - 1, i + 1 + 43), float(c[min(n - 1, i + 1 + 43)]), "time_43h"
            for k in range(i + 1, x_i + 1):
                hit = eng.resolve_bar_exit(1, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                if hit is not None: x_px, rsn, x_i = hit[0], hit[1], k; break
            ds = idxs[i + 1].strftime("%Y-%m-%d")
            if pm.request_signal_slot(sym, ds):
                lots, ru, er_p = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                res = eng.execute_trade(sym, 1, entry, x_px, lots, idxs[i + 1], idxs[x_i], rsn, sl_px, None, risk_usd_override=ru)
                pm.log_trade_from_execution(sym, ds, res, er_p, ru)
                i = x_i + 1; continue
        i += 1
    return pm.trades


def strat_london_bo(sym: str, split: str, cm: float = 1.0, filter_mode: str = "base"):
    """S009 V1: Asian(00-08 London)->London BO, Midpoint SL, causal entry, min range 0.25*ATR_D1."""
    df = _safe_load(sym, 15, split)
    if df is None: return []
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False, price_normalized_spread=_is_norm_spread(sym))
    pm = PositionManager(PositionManagerConfig(f"LB_{sym}", 9, "backtester", STARTING_EQ), eng)
    loc = df.copy()
    loc.index = loc.index.tz_convert("Europe/London")
    loc["day"] = loc.index.normalize().tz_localize(None)
    loc["mod"] = loc.index.hour * 60 + loc.index.minute
    hist: list[float] = []
    for d, g in loc.groupby("day", sort=True):
        asia = g[(g["mod"] >= 0) & (g["mod"] < 8 * 60)]
        lon = g[(g["mod"] >= 8 * 60) & (g["mod"] < 16 * 60)]
        if len(asia) < 8 or len(lon) < 4: continue
        hi, lo = float(asia["high"].max()), float(asia["low"].min())
        rng = hi - lo
        med = float(np.median(hist[-20:])) if len(hist) >= 10 else np.nan
        hist.append(rng)
        if rng <= 0 or (np.isfinite(med) and rng < 0.5 * med): continue
        sl_px = 0.5 * (hi + lo)
        op, h, l, c = lon["open"].to_numpy(), lon["high"].to_numpy(), lon["low"].to_numpy(), lon["close"].to_numpy()
        idxs = lon.index
        for k in range(len(lon) - 1):
            if filter_mode == "close_confirm":
                ok = c[k] > hi
                ei = k + 1
            else:
                ok = h[k] >= hi
                ei = k
            if ok and ei < len(lon):
                entry = float(op[ei]) if filter_mode == "close_confirm" else max(float(op[ei]), hi)
                if entry <= sl_px: break
                x_i, x_px, rsn = len(lon) - 1, float(c[-1]), "eod"
                for m in range(ei + 1, len(lon)):
                    hit = eng.resolve_bar_exit(1, float(op[m]), float(h[m]), float(l[m]), sl_px, None)
                    if hit is not None: x_px, rsn, x_i = hit[0], hit[1], m; break
                ds = d.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_p = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    res = eng.execute_trade(sym, 1, entry, x_px, lots, idxs[ei].tz_convert("UTC"), idxs[x_i].tz_convert("UTC"), rsn, sl_px, None, risk_usd_override=ru)
                    pm.log_trade_from_execution(sym, ds, res, er_p, ru)
                break
    return pm.trades


def strat_open_mom(sym: str, split: str, cm: float = 1.0, filter_mode: str = "base"):
    """S010 M1: First 30m extreme drive (|mv|/rng >= 0.70, z in [1.2, 3.0]), EOD flat."""
    df = _safe_load(sym, 15, split)
    if df is None: return []
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False, price_normalized_spread=_is_norm_spread(sym))
    pm = PositionManager(PositionManagerConfig(f"OM_{sym}", 10, "backtester", STARTING_EQ), eng)
    ny = df.copy()
    tz = "Europe/London" if sym in FX_ALL else "America/New_York"
    s_hr = 8 if sym in FX_ALL else 9
    s_mn = 0 if sym in FX_ALL else 30
    e_hr = 16
    ny.index = ny.index.tz_convert(tz)
    ny["day"] = ny.index.normalize().tz_localize(None)
    ny["mod"] = ny.index.hour * 60 + ny.index.minute
    sm, em, fm = s_hr * 60 + s_mn, s_hr * 60 + s_mn + 30, e_hr * 60
    hist: list[float] = []
    for d, g in ny.groupby("day", sort=True):
        mo = g[(g["mod"] >= sm) & (g["mod"] < em)]
        af = g[(g["mod"] >= em) & (g["mod"] <= fm)]
        if len(mo) < 2 or len(af) < 4: continue
        mv = float(mo["close"].iloc[-1] - mo["open"].iloc[0])
        rng = float(mo["high"].max() - mo["low"].min())
        if len(hist) >= 20 and rng > 0:
            sd = float(np.std(hist[-20:], ddof=1))
            if sd > 0:
                z = abs(mv) / sd
                if 1.2 <= z <= 3.0 and (abs(mv) / rng >= 0.70):
                    dr = 1 if mv > 0 else -1
                    if filter_mode == "long_only" and dr == -1: hist.append(mv); continue
                    entry = float(af["open"].iloc[0])
                    sl_px = entry - dr * rng
                    x_px, t_out, rsn = float(af["close"].iloc[-1]), af.index[-1].tz_convert("UTC"), "eod"
                    for ts2, r2 in af.iterrows():
                        hit = eng.resolve_bar_exit(dr, float(r2["open"]), float(r2["high"]), float(r2["low"]), sl_px, None)
                        if hit is not None: x_px, rsn, t_out = hit[0], hit[1], ts2.tz_convert("UTC"); break
                    ds = d.strftime("%Y-%m-%d")
                    if pm.request_signal_slot(sym, ds):
                        lots, ru, er_p = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                        res = eng.execute_trade(sym, dr, entry, x_px, lots, af.index[0].tz_convert("UTC"), t_out, rsn, sl_px, None, risk_usd_override=ru)
                        pm.log_trade_from_execution(sym, ds, res, er_p, ru)
        hist.append(mv)
    return pm.trades


def strat_ibs_dip(sym: str, split: str, cm: float = 1.0, filter_mode: str = "base"):
    """S011 K1 winning structural lens: D1 IBS < 0.20 above SMA200, exit close > prev_high."""
    df = _safe_load(sym, 60, split)
    if df is None: return []
    d1 = df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    if len(d1) < 80: return []
    tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()], axis=1).max(axis=1)
    d1["atr"] = tr.rolling(14).mean().shift(1)
    d1["sma200"] = d1["close"].rolling(200, min_periods=50).mean()
    d1["ibs"] = (d1["close"] - d1["low"]) / (d1["high"] - d1["low"]).replace(0, np.nan)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=_is_norm_spread(sym))
    pm = PositionManager(PositionManagerConfig(f"IB_{sym}", 11, "backtester", STARTING_EQ), eng)
    days = list(d1.index)
    i = 55
    while i < len(days) - 8:
        a = float(d1["atr"].iloc[i])
        sm = float(d1["sma200"].iloc[i])
        if np.isfinite(a) and a > 0 and np.isfinite(sm) and float(d1["close"].iloc[i]) > sm and float(d1["ibs"].iloc[i]) < 0.20:
            entry = float(d1["open"].iloc[i + 1])
            sl_px = entry - 2.5 * a
            x_i, x_px, rsn = min(len(days) - 1, i + 1 + 5), float(d1["close"].iloc[min(len(days) - 1, i + 1 + 5)]), "time_5d"
            for k in range(i + 1, x_i + 1):
                if float(d1["low"].iloc[k]) <= sl_px: x_px, x_i, rsn = sl_px, k, "sl"; break
                if k > i + 1 and float(d1["close"].iloc[k]) > float(d1["high"].iloc[k - 1]):
                    x_px, x_i, rsn = float(d1["close"].iloc[k]), k, "prev_hi"; break
            ds = days[i + 1].strftime("%Y-%m-%d")
            if pm.request_signal_slot(sym, ds):
                lots, ru, er_p = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                res = eng.execute_trade(sym, 1, entry, x_px, lots, days[i + 1], days[x_i], rsn, sl_px, None, risk_usd_override=ru)
                pm.log_trade_from_execution(sym, ds, res, er_p, ru)
                i = x_i + 1; continue
        i += 1
    return pm.trades


def strat_front_runner(sym: str, split: str, cm: float = 1.0, filter_mode: str = "lon_ny"):
    """S012/S013 best structural lens: H1 major pivot, 3-stage wide neg-RR trail, London/NY hours."""
    df = _safe_load(sym, 60, split)
    if df is None: return []
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=_is_norm_spread(sym))
    pm = PositionManager(PositionManagerConfig(f"FR_{sym}", 13, "backtester", STARTING_EQ, max_trades_per_day_per_pair=10), eng)
    atr = _atr(df, 14).shift(1).to_numpy()
    lhr = df.index.tz_convert("Europe/London").hour.to_numpy()
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    idxs = df.index
    ph, pl = _causal_pivots(h, l, 10, 5)
    ahi, alo = [], []
    i, n = 40, len(df)
    while i < n - 3:
        if np.isfinite(ph[i]): ahi.append((float(ph[i]), i))
        if np.isfinite(pl[i]): alo.append((float(pl[i]), i))
        ahi = [(p, ci) for (p, ci) in ahi if (i - ci) <= 140 and h[i] < p]
        alo = [(p, ci) for (p, ci) in alo if (i - ci) <= 140 and l[i] > p]
        a = float(atr[i])
        if not (np.isfinite(a) and a > 0): i += 1; continue
        if filter_mode == "lon_ny" and not (7 <= lhr[i] <= 19): i += 1; continue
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
            skey = f"{sym}_{idxs[i + 1].strftime('%Y-%m-%d_%H')}"
            ds = idxs[i + 1].strftime("%Y-%m-%d")
            if pm.request_signal_slot(skey, ds):
                lots, ru, er_p = pm.calculate_position_size(sym, entry, sl_px, 0.005)
                x_i, x_px, rsn = min(n - 1, i + 1 + 120), float(c[min(n - 1, i + 1 + 120)]), "time"
                for k in range(i + 1, x_i + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), st if k > i + 1 else sl_px, None)
                    if hit is not None: x_px, x_i = hit[0], k; break
                    fav = float(h[k]) if dr == 1 else float(l[k])
                    if dr * (fav - peak) > 0: peak = fav
                    if not hit_sw and dr * (fav - lvl) >= 0:
                        hit_sw, st, rsn = True, entry + dr * 0.15 * a, "be"
                    if hit_sw and dr * (peak - lvl) > 0.2 * a:
                        cand = peak - dr * 1.0 * a
                        if dr * (cand - st) > 0: st, rsn = cand, "trail"
                if dr == 1: ahi = [(p, ci) for (p, ci) in ahi if p != lvl]
                else: alo = [(p, ci) for (p, ci) in alo if p != lvl]
                res = eng.execute_trade(sym, dr, entry, x_px, lots, idxs[i + 1], idxs[x_i], rsn, sl_px, None, risk_usd_override=ru)
                pm.log_trade_from_execution(skey, ds, res, er_p, ru)
                i = x_i + 1; continue
        i += 1
    return pm.trades


def strat_h4_adx_ema(sym: str, split: str, cm: float = 1.0, filter_mode: str = "base"):
    """S015 Q3 winning structural lens: H4 EMA 10/50 + ADX(14) > 20."""
    df = _safe_load(sym, 240, split)
    if df is None: return []
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=_is_norm_spread(sym))
    pm = PositionManager(PositionManagerConfig(f"Q3_{sym}", 15, "backtester", STARTING_EQ), eng)
    a = _atr(df, 14).shift(1).to_numpy()
    ad = _adx(df, 14).shift(1).to_numpy()
    ef = df["close"].ewm(span=10, adjust=False).mean().shift(1).to_numpy()
    es = df["close"].ewm(span=50, adjust=False).mean().shift(1).to_numpy()
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    idxs = df.index
    i, n = 55, len(df)
    while i < n - 3:
        if np.isfinite(a[i]) and a[i] > 0 and np.isfinite(ad[i]) and ad[i] > 20:
            dr = 1 if (ef[i - 1] <= es[i - 1] and ef[i] > es[i]) else (-1 if (ef[i - 1] >= es[i - 1] and ef[i] < es[i]) else 0)
            if filter_mode == "long_only" and dr == -1: dr = 0
            if dr != 0:
                entry = float(op[i + 1])
                sl_px = entry - dr * 3.0 * float(a[i])
                x_i, x_px, rsn = min(n - 1, i + 1 + 42), float(c[min(n - 1, i + 1 + 42)]), "time"
                for k in range(i + 1, x_i + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None: x_px, rsn, x_i = hit[0], hit[1], k; break
                    if (dr == 1 and ef[k] < es[k]) or (dr == -1 and ef[k] > es[k]): x_px, rsn, x_i = float(c[k]), "ma_x", k; break
                ds = idxs[i + 1].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_p = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    res = eng.execute_trade(sym, dr, entry, x_px, lots, idxs[i + 1], idxs[x_i], rsn, sl_px, None, risk_usd_override=ru)
                    pm.log_trade_from_execution(sym, ds, res, er_p, ru)
                    i = x_i + 1; continue
        i += 1
    return pm.trades


def strat_orb_long_eod(sym: str, split: str, cm: float = 1.0, filter_mode: str = "base"):
    """S005a winning structural lens: Long-only 30m ORB + SMA20 + range<=1.3*med + EOD flat."""
    df = _safe_load(sym, 15, split)
    if df is None: return []
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False, price_normalized_spread=_is_norm_spread(sym))
    pm = PositionManager(PositionManagerConfig(f"OB_{sym}", 5, "backtester", STARTING_EQ), eng)
    tz = "Europe/London" if sym in FX_ALL else "America/New_York"
    sh, sm = (8, 0) if sym in FX_ALL else ((8, 20) if sym in METALS_CMD else (9, 30))
    loc = df.copy()
    loc.index = loc.index.tz_convert(tz)
    loc["day"] = loc.index.normalize().tz_localize(None)
    loc["mod"] = loc.index.hour * 60 + loc.index.minute
    s_m, e_m, f_m = sh * 60 + sm, sh * 60 + sm + 30, 16 * 60
    sess = loc[(loc["mod"] >= s_m) & (loc["mod"] <= f_m)]
    d_c = sess.groupby("day")["close"].last()
    sma20 = d_c.rolling(20).mean().shift(1)
    pc = d_c.shift(1)
    hist: list[float] = []
    for d, g in sess.groupby("day", sort=True):
        ob = g[(g["mod"] >= s_m) & (g["mod"] < e_m)]
        af = g[g["mod"] >= e_m]
        if len(ob) < 2 or len(af) < 2: continue
        hi, lo = float(ob["high"].max()), float(ob["low"].min())
        rng = hi - lo
        med = float(np.median(hist[-20:])) if len(hist) >= 10 else np.nan
        hist.append(rng)
        if rng <= 0 or not np.isfinite(med) or rng > 1.3 * med: continue
        sv, pcv = sma20.get(d, np.nan), pc.get(d, np.nan)
        if not (np.isfinite(sv) and np.isfinite(pcv) and pcv > sv): continue
        op, h, l, c = af["open"].to_numpy(), af["high"].to_numpy(), af["low"].to_numpy(), af["close"].to_numpy()
        idxs = af.index
        for k in range(len(af) - 1):
            if c[k] > hi:
                entry = float(op[k + 1])
                sl_px = lo
                if entry <= sl_px: break
                x_i, x_px, rsn = len(af) - 1, float(c[-1]), "eod"
                for m in range(k + 1, len(af)):
                    hit = eng.resolve_bar_exit(1, float(op[m]), float(h[m]), float(l[m]), sl_px, None)
                    if hit is not None: x_px, rsn, x_i = hit[0], hit[1], m; break
                ds = d.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_p = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    res = eng.execute_trade(sym, 1, entry, x_px, lots, idxs[k + 1].tz_convert("UTC"), idxs[x_i].tz_convert("UTC"), rsn, sl_px, None, risk_usd_override=ru)
                    pm.log_trade_from_execution(sym, ds, res, er_p, ru)
                break
    return pm.trades


def _eval_calmar_expansion(label: str, native: list[str], fn: Callable, candidates: list[str]) -> dict:
    dev_tr: dict[str, list] = {}
    val_tr: dict[str, list] = {}
    for sym in candidates:
        dev_tr[sym] = fn(sym, "dev", 1.0)
        val_tr[sym] = fn(sym, "validation", 1.0)

    def combine(syms: list[str], src: dict[str, list]) -> dict:
        scale = 1.0 / max(1, len(syms))
        all_t = [t for s in syms for t in src.get(s, [])]
        return _calmar_from_trades(all_t, STARTING_EQ, scale=scale, min_years=2.0)

    base_syms = [s for s in native if dev_tr.get(s)]
    if not base_syms:
        return {"label": label, "status": "NO_DEV_TRADES"}

    base_dev = combine(base_syms, dev_tr)
    base_val = combine(base_syms, val_tr)

    # Greedy forward Calmar addition strictly on DEV (<= 2019), max +4 new pairs!
    chosen = list(base_syms)
    cur_dev_calmar = base_dev["calmar"]
    pool = [s for s in candidates if s not in chosen and len(dev_tr.get(s, [])) >= 15]
    steps = []
    for _ in range(4):
        best_add = None
        for cand in pool:
            if cand in chosen: continue
            m = combine(chosen + [cand], dev_tr)
            if m["calmar"] > cur_dev_calmar and m["pf"] >= 1.05:
                if best_add is None or m["calmar"] > best_add[0]:
                    best_add = (m["calmar"], cand, m)
        if best_add is None:
            break
        cur_dev_calmar = best_add[0]
        chosen.append(best_add[1])
        steps.append({"added": best_add[1], "dev_calmar": best_add[0], "dev_pf": best_add[2]["pf"]})

    # Single-shot Validation comparison: Native vs Expanded basket!
    exp_dev = combine(chosen, dev_tr)
    exp_val = combine(chosen, val_tr)
    improved_val = (len(chosen) > len(base_syms)) and (exp_val["calmar"] > base_val["calmar"])

    # Also find top 3 individual pairs by Dev Calmar for insight
    indiv = []
    for s in candidates:
        md = _calmar_from_trades(dev_tr[s], STARTING_EQ, 1.0, 2.0)
        mv = _calmar_from_trades(val_tr[s], STARTING_EQ, 1.0, 2.0)
        if md["n"] >= 15:
            indiv.append({"sym": s, "dev_pf": md["pf"], "dev_calmar": md["calmar"], "val_pf": mv["pf"], "val_calmar": mv["calmar"]})
    indiv.sort(key=lambda x: x["dev_calmar"], reverse=True)

    tag = "CALMAR_UP" if improved_val else ("DEV_ONLY" if len(chosen) > len(base_syms) else "NATIVE_BEST")
    print(f"  {tag:11s} {label:22s} | Native {base_syms}: Dev Cal={base_dev['calmar']:+.2f} PF={base_dev['pf']:.2f} DD={base_dev['max_dd_pct']:.1f}% | Val Cal={base_val['calmar']:+.2f} PF={base_val['pf']:.2f} DD={base_val['max_dd_pct']:.1f}%", flush=True)
    if len(chosen) > len(base_syms):
        added = [s for s in chosen if s not in base_syms]
        print(f"              + Added {added}: Dev Cal={exp_dev['calmar']:+.2f} PF={exp_dev['pf']:.2f} DD={exp_dev['max_dd_pct']:.1f}% | Val Cal={exp_val['calmar']:+.2f} PF={exp_val['pf']:.2f} DD={exp_val['max_dd_pct']:.1f}%", flush=True)
    return {
        "label": label, "native": base_syms, "chosen": chosen, "added": [s for s in chosen if s not in base_syms],
        "improved_val_calmar": improved_val, "base_dev": base_dev, "base_val": base_val,
        "exp_dev": exp_dev, "exp_val": exp_val, "top3_indiv_dev": indiv[:3],
    }


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    print("\n=== PART 1: STRICTLY CAUSAL RE-CHECK OF S014a GL1_close_rng6 ===", flush=True)
    gd, gdt = verify_gl1_causal("dev", 1.0)
    gd2, _ = verify_gl1_causal("dev", 2.0)
    gv, gvt = verify_gl1_causal("validation", 1.0)
    gv2, _ = verify_gl1_causal("validation", 2.0)
    gl1_check = {
        "dev": {"n": gd.total_trades, "pf": gd.profit_factor, "pf2x": gd2.profit_factor, "net": gd.total_net_pnl_usd, "dd": gd.max_drawdown_pct},
        "val": {"n": gv.total_trades, "pf": gv.profit_factor, "pf2x": gv2.profit_factor, "net": gv.total_net_pnl_usd, "dd": gv.max_drawdown_pct},
    }
    print(f"  CAUSAL GL1 | DEV n={gd.total_trades} PF={gd.profit_factor:.3f} (2x={gd2.profit_factor:.3f}) ${gd.total_net_pnl_usd:+.2f} | VAL n={gv.total_trades} PF={gv.profit_factor:.3f} (2x={gv2.profit_factor:.3f}) ${gv.total_net_pnl_usd:+.2f} DD={gv.max_drawdown_pct:.1f}%", flush=True)

    print("\n=== PART 2: TAILORED PER-STRATEGY WINNING-LENS CHECKS (<=2019 -> 2020-22) ===", flush=True)
    custom_tests = [
        ("S001_TC_ema100",    lambda sp, cm: strat_tokyo_coil_c1("USDJPY", sp, cm, "ema100")),
        ("S001_TC_mid_sl",    lambda sp, cm: strat_tokyo_coil_c1("USDJPY", sp, cm, "mid_sl")),
        ("S003_Apollo_sma50", lambda sp, cm: strat_apollo("US100", sp, cm, "sma50")),
        ("S006_RS_lon_ny",    lambda sp, cm: strat_regime_trend("US100", sp, cm, "lon_ny")),
        ("S006_RS_long_only", lambda sp, cm: strat_regime_trend("US100", sp, cm, "long_only")),
        ("S007_SQ_lon_ny",    lambda sp, cm: strat_squeeze_bo("XAUUSD", sp, cm, "lon_ny")),
        ("S007_SQ_adx20",     lambda sp, cm: strat_squeeze_bo("XAUUSD", sp, cm, "adx20")),
        ("S008_YB_adx20",     lambda sp, cm: strat_yen_bo_h1("USDJPY", sp, cm, "adx20")),
        ("S010_OM_long_only", lambda sp, cm: strat_open_mom("US100", sp, cm, "long_only")),
    ]
    custom_out = []
    for name, fn in custom_tests:
        td, td2 = fn("dev", 1.0), fn("dev", 2.0)
        tv, tv2 = fn("validation", 1.0), fn("validation", 2.0)
        md, md2 = _calmar_from_trades(td), _calmar_from_trades(td2)
        mv, mv2 = _calmar_from_trades(tv), _calmar_from_trades(tv2)
        print(f"  {name:20s} | DEV n={md['n']:3d} PF={md['pf']:.3f} (2x={md2['pf']:.3f}) Cal={md['calmar']:+.2f} | VAL n={mv['n']:3d} PF={mv['pf']:.3f} (2x={mv2['pf']:.3f}) Cal={mv['calmar']:+.2f} DD={mv['max_dd_pct']:.1f}%", flush=True)
        custom_out.append({"name": name, "dev": md, "dev_pf2x": md2["pf"], "val": mv, "val_pf2x": mv2["pf"]})

    print("\n=== PART 3: CROSS-PAIR CALMAR EXPANSION (ALL STRATEGIES, 17-PAIR UNIVERSE, <=2019 -> 2020-22) ===", flush=True)
    calmar_jobs = [
        ("S001_TokyoCoil_C1",    ["USDJPY"], strat_tokyo_coil_c1, FX_ALL),
        ("S003_Apollo_Long",     ["US100"],  strat_apollo,        UNIVERSE),
        ("S005_ORB_LongEOD",     ["US100"],  strat_orb_long_eod,  UNIVERSE),
        ("S006_RegimeTrend_H1",  ["US100"],  strat_regime_trend,  UNIVERSE),
        ("S007_SqueezeBO_H1",    ["XAUUSD"], strat_squeeze_bo,    UNIVERSE),
        ("S008_YenBO_H1_43h",    ["USDJPY"], strat_yen_bo_h1,     UNIVERSE),
        ("S009_LondonBO_MidSL",  ["USDJPY"], strat_london_bo,     FX_ALL + ["XAUUSD"]),
        ("S010_OpenMom_Drive",   ["US100"],  strat_open_mom,      UNIVERSE),
        ("S011_IBS_Dip_D1",      ["US100"],  strat_ibs_dip,       UNIVERSE),
        ("S012_13_FrontRunner",  ["USDJPY", "XAUUSD"], strat_front_runner, ["USDJPY", "XAUUSD", "GBPJPY", "EURUSD", "GBPUSD", "US100", "US30", "BRENTCMDUSD"]),
        ("S015_H4_ADX20_EMA",    ["GBPJPY", "USDJPY", "GBPUSD"], strat_h4_adx_ema, UNIVERSE),
    ]
    calmar_out = []
    for label, native, fn, cands in calmar_jobs:
        calmar_out.append(_eval_calmar_expansion(label, native, fn, cands))

    REPORT_PATH.write_text(json.dumps({"gl1_causal_check": gl1_check, "custom_lenses": custom_out, "calmar_expansion": calmar_out, "audit": {"passed": bool(rep.passed)}}, indent=2))
    print(f"\nSaved -> {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()

"""Fresh Structural Variations for ALL Failed & Partial/Marginal Strategies (16 families, 48 variants).

Hypothesis-driven structural changes ONLY (different triggers, entry/exit mechanics,
direction biases, session anchors, timeframes, volatility/trend filters, mean-reversion vs breakout)
— NO lazy indicator-period grid sweeps!

Split discipline:
- Pre-2023 families (S001b, S004a/b/c, S009, S011, S014a/b/c, S015):
    Dev <= 2019-12-31 -> Single-shot Val 2020-2022 (ZERO 2023+ access).
- Post-2021-frame families (S005b/c/d/e, S007, S012, S013):
    Dev 2021-2022 -> Single-shot Val 2023 (HARD LOCK >= 2024-01-01!).
- Starting equity: $100.00 everywhere. Full positive costs + 2x cost stress on every run.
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
from engine.core_engine.logger import ResearchLogger
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from engine.data_feeder.data_loader import (
    POST2021_DEV_START_UTC,
    POST2021_HARD_LOCK_UTC,
    POST2021_VAL_START_UTC,
    assert_post2023_locked,
    load_bars,
    load_daily_session,
    load_post2021_bars,
)
from engine.validation.statistical_rigor import deflated_sharpe_ratio

STARTING_EQ = 100.0
REPORT_PATH = REPO_ROOT / "reports" / "structural_variations_all_failed.json"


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


def _rsi(close: pd.Series, n: int = 2) -> pd.Series:
    d = close.diff()
    g = d.clip(lower=0.0).ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    l = (-d.clip(upper=0.0)).ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    return 100.0 - 100.0 / (1.0 + g / l.replace(0, np.nan))


def _causal_pivots(highs: np.ndarray, lows: np.ndarray, left: int, right: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(highs)
    ph = np.full(n, np.nan)
    pl = np.full(n, np.nan)
    for i in range(left + right, n):
        c = i - right
        if np.all(highs[c] >= highs[c - left : c]) and np.all(highs[c] > highs[c + 1 : i + 1]):
            ph[i] = highs[c]
        if np.all(lows[c] <= lows[c - left : c]) and np.all(lows[c] < lows[c + 1 : i + 1]):
            pl[i] = lows[c]
    return ph, pl


def _load_p21(symbol: str, tf: int, split: str, sid: str) -> tuple[pd.DataFrame, pd.Timestamp, pd.Timestamp]:
    w_df, _ = load_post2021_bars(symbol, tf, "warmup_2020_2022", strategy_id=sid)
    if split == "dev_2021_2022":
        return w_df, POST2021_DEV_START_UTC, POST2021_VAL_START_UTC
    v_df, _ = load_post2021_bars(symbol, tf, "val_2023", strategy_id=sid)
    tail = w_df.loc[w_df.index >= pd.Timestamp("2022-10-01 00:00:00", tz="UTC")]
    cols = [c for c in ("open", "high", "low", "close", "volume", "spread") if c in tail.columns and c in v_df.columns]
    comb = pd.concat([tail[cols], v_df[cols]]).sort_index()
    comb = comb[~comb.index.duplicated(keep="last")]
    return assert_post2023_locked(comb, f"{sid}_comb"), POST2021_VAL_START_UTC, POST2021_HARD_LOCK_UTC


def _sp_at(spreads, idx: int) -> Optional[float]:
    if spreads is None:
        return None
    v = spreads[idx]
    return float(v) if (np.isfinite(v) and v > 0) else None


# ---------------------------------------------------------------------
# 1. S001b Tokyo Coil C3 Stop-Run Reclaim (USDJPY M5, <=2019 -> 2020-22)
# ---------------------------------------------------------------------
def v_s001b(split: str, var: str, cm: float = 1.0):
    df, _ = load_bars("USDJPY", 5, split)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False)
    pm = PositionManager(PositionManagerConfig(f"SV_S001b_{var}", 101, "backtester", STARTING_EQ), eng)
    loc = df.copy()
    loc.index = loc.index.tz_convert("Asia/Tokyo")
    loc["day"] = loc.index.normalize().tz_localize(None)
    loc["mod"] = loc.index.hour * 60 + loc.index.minute
    flat_m = (16 * 60) if var == "T2_london_1600_exit" else (21 * 60)
    tp_r = 3.0 if var == "T1_wide_tp3r" else 2.0
    for d, g in loc.groupby("day", sort=True):
        asia = g[(g["mod"] >= 0) & (g["mod"] < 9 * 60)]
        after = g[(g["mod"] >= 9 * 60) & (g["mod"] < flat_m)]
        if len(asia) < 20 or len(after) < 10:
            continue
        hi, lo = float(asia["high"].max()), float(asia["low"].min())
        if hi - lo <= 0.05:
            continue
        op, h, l, c = after["open"].to_numpy(), after["high"].to_numpy(), after["low"].to_numpy(), after["close"].to_numpy()
        idxs = after.index
        swept_hi = swept_lo = False
        for k in range(len(after) - 1):
            if h[k] > hi:
                swept_hi = True
            if l[k] < lo:
                swept_lo = True
            dr = 0
            if swept_hi and c[k] < hi:
                wick = h[k] - max(op[k], c[k])
                body = max(abs(c[k] - op[k]), 1e-6)
                if var != "T3_strict_wick" or wick >= 1.5 * body:
                    dr, sl_px = -1, float(h[k]) + 0.02
            elif swept_lo and c[k] > lo:
                wick = min(op[k], c[k]) - l[k]
                body = max(abs(c[k] - op[k]), 1e-6)
                if var != "T3_strict_wick" or wick >= 1.5 * body:
                    dr, sl_px = 1, float(l[k]) - 0.02
            if dr != 0:
                entry = float(op[k + 1])
                risk = dr * (entry - sl_px)
                if risk <= 0:
                    break
                tp_px = entry + dr * tp_r * risk
                x_i, x_px, rsn = len(after) - 1, float(c[-1]), "sess_flat"
                for m in range(k + 1, len(after)):
                    hit = eng.resolve_bar_exit(dr, float(op[m]), float(h[m]), float(l[m]), sl_px, tp_px)
                    if hit is not None:
                        x_px, rsn, x_i = hit[0], hit[1], m
                        break
                ds = d.strftime("%Y-%m-%d")
                if pm.request_signal_slot("USDJPY", ds):
                    lots, ru, er = pm.calculate_position_size("USDJPY", entry, sl_px, 0.01)
                    res = eng.execute_trade("USDJPY", dr, entry, x_px, lots, idxs[k + 1].tz_convert("UTC"), idxs[x_i].tz_convert("UTC"), rsn, sl_px, tp_px, risk_usd_override=ru)
                    pm.log_trade_from_execution("USDJPY", ds, res, er, ru)
                break
    return pm.finalize(), pm.trades


# ---------------------------------------------------------------------
# 2. S004a/b Turtle Soup Fails (intraday M15 / short fade / RSI2 Connors)
# ---------------------------------------------------------------------
def v_s004ab(split: str, var: str, cm: float = 1.0):
    if var == "A1_m15_intraday_sweep":
        df, _ = load_bars("US100", 15, split)
        eng = ExecutionEngine(cost_multiplier=cm, include_swap=False, price_normalized_spread=True)
        pm = PositionManager(PositionManagerConfig(f"SV_S004ab_{var}", 4, "backtester", STARTING_EQ), eng)
        atr = _atr(df, 14).shift(1).to_numpy()
        lo20 = df["low"].rolling(20).min().shift(1).to_numpy()
        op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
        idxs = df.index
        i, n = 25, len(df)
        while i < n - 20:
            a = atr[i]
            if np.isfinite(a) and a > 0 and l[i] < lo20[i] and c[i] > lo20[i]:
                entry = float(op[i + 1])
                sl_px = float(l[i]) - 0.1 * a
                risk = entry - sl_px
                if risk > 0:
                    tp_px = entry + 2.0 * risk
                    ds = idxs[i + 1].strftime("%Y-%m-%d")
                    if pm.request_signal_slot("US100", ds):
                        lots, ru, er = pm.calculate_position_size("US100", entry, sl_px, 0.01)
                        x_i, x_px, rsn = min(n - 1, i + 1 + 16), float(c[min(n - 1, i + 1 + 16)]), "time_4h"
                        for k in range(i + 1, x_i + 1):
                            hit = eng.resolve_bar_exit(1, float(op[k]), float(h[k]), float(l[k]), sl_px, tp_px)
                            if hit is not None:
                                x_px, rsn, x_i = hit[0], hit[1], k
                                break
                        res = eng.execute_trade("US100", 1, entry, x_px, lots, idxs[i + 1], idxs[x_i], rsn, sl_px, tp_px, risk_usd_override=ru)
                        pm.log_trade_from_execution("US100", ds, res, er, ru)
                        i = x_i + 1
                        continue
            i += 1
        return pm.finalize(), pm.trades

    df, _ = load_bars("US100", 5, "pre2023")
    d1 = load_daily_session(df, "America/New_York", "09:30", "16:15")
    d1 = d1[d1["bar_count"] >= 60].copy()
    tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()], axis=1).max(axis=1)
    d1["atr"] = tr.rolling(14).mean().shift(1)
    d1["lo10"] = d1["low"].rolling(10).min().shift(1)
    d1["hi20"] = d1["high"].rolling(20).max().shift(1)
    d1["rsi2"] = _rsi(d1["close"], 2)
    sc, ec = (pd.Timestamp("2020-01-01"), pd.Timestamp("2022-12-31")) if split == "validation" else (pd.Timestamp("2010-01-01"), pd.Timestamp("2019-12-31"))
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"SV_S004ab_{var}", 4, "backtester", STARTING_EQ), eng)
    days = list(d1.index)
    i = 25
    while i < len(days) - 12:
        d = days[i]
        a = float(d1["atr"].iloc[i])
        if sc <= d <= ec and np.isfinite(a) and a > 0:
            if var == "A2_d1_short_20d_sweep":
                sig = float(d1["high"].iloc[i]) > float(d1["hi20"].iloc[i]) and float(d1["close"].iloc[i]) < float(d1["hi20"].iloc[i])
                dr, sl_px = -1, float(d1["high"].iloc[i]) + 0.1 * a
            else:  # A3_d1_rsi2_sweep_prevhi
                sig = float(d1["low"].iloc[i]) < float(d1["lo10"].iloc[i]) and float(d1["close"].iloc[i]) > float(d1["lo10"].iloc[i]) and float(d1["rsi2"].iloc[i]) < 25
                dr, sl_px = 1, float(d1["low"].iloc[i]) - 0.1 * a
            entry = float(d1["open"].iloc[i + 1])
            if sig and dr * (entry - sl_px) > 0:
                x_i = min(len(days) - 1, i + 1 + 10)
                x_px, rsn = float(d1["close"].iloc[x_i]), "time_10d"
                for k in range(i + 1, x_i + 1):
                    if (dr == 1 and float(d1["low"].iloc[k]) <= sl_px) or (dr == -1 and float(d1["high"].iloc[k]) >= sl_px):
                        x_px, x_i, rsn = sl_px, k, "stop_loss"
                        break
                    if var == "A3_d1_rsi2_sweep_prevhi" and k > i + 1 and float(d1["close"].iloc[k]) > float(d1["high"].iloc[k - 1]):
                        x_px, x_i, rsn = float(d1["close"].iloc[k]), k, "connors_hi"
                        break
                ds = days[i + 1].strftime("%Y-%m-%d")
                if pm.request_signal_slot("US100", ds):
                    lots, ru, er = pm.calculate_position_size("US100", entry, sl_px, 0.01)
                    res = eng.execute_trade("US100", dr, entry, x_px, lots, pd.Timestamp(days[i + 1], tz="UTC") + pd.Timedelta(hours=14), pd.Timestamp(days[x_i], tz="UTC") + pd.Timedelta(hours=21), rsn, sl_px, None, risk_usd_override=ru)
                    pm.log_trade_from_execution("US100", ds, res, er, ru)
                    i = x_i + 1
                    continue
        i += 1
    return pm.finalize(), pm.trades


# ---------------------------------------------------------------------
# 3. S004c P2.08 Runner (higher-freq 5d low / BE+1.5R / US100+US30)
# ---------------------------------------------------------------------
def v_s004c(split: str, var: str, cm: float = 1.0):
    syms = ["US100", "US30"] if var == "P3_us100_us30" else ["US100"]
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"SV_S004c_{var}", 43, "backtester", STARTING_EQ, max_trades_per_day_per_pair=2), eng)
    sc, ec = (pd.Timestamp("2020-01-01"), pd.Timestamp("2022-12-31")) if split == "validation" else (pd.Timestamp("2010-01-01"), pd.Timestamp("2019-12-31"))
    for sym in syms:
        df, _ = load_bars(sym, 5, "pre2023")
        d1 = load_daily_session(df, "America/New_York", "09:30", "16:15")
        d1 = d1[d1["bar_count"] >= 60].copy()
        tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()], axis=1).max(axis=1)
        d1["atr"] = tr.rolling(14).mean().shift(1)
        lb = 5 if var == "P1_5d_low_sma50" else 10
        d1["lo_n"] = d1["low"].rolling(lb).min().shift(1)
        d1["sma50"] = d1["close"].rolling(50, min_periods=20).mean().shift(1)
        days = list(d1.index)
        i = 25
        while i < len(days) - 22:
            d = days[i]
            a = float(d1["atr"].iloc[i])
            if sc <= d <= ec and np.isfinite(a) and a > 0:
                sig = float(d1["low"].iloc[i]) < float(d1["lo_n"].iloc[i]) and float(d1["close"].iloc[i]) > float(d1["lo_n"].iloc[i])
                if var == "P1_5d_low_sma50":
                    sig = sig and float(d1["close"].iloc[i]) > float(d1["sma50"].iloc[i])
                entry = float(d1["open"].iloc[i + 1])
                sl_px = float(d1["low"].iloc[i]) - 0.1 * a
                if sig and sl_px < entry:
                    h1_b, h2_b = (5, 10) if var == "P1_5d_low_sma50" else (10, 20)
                    x1, x2 = min(len(days) - 1, i + 1 + h1_b), min(len(days) - 1, i + 1 + h2_b)
                    risk = entry - sl_px
                    eff_x = 0.5 * float(d1["close"].iloc[x1]) + 0.5 * float(d1["close"].iloc[x2])
                    t_out, rsn = pd.Timestamp(days[x2], tz="UTC") + pd.Timedelta(hours=21), "half_runner"
                    if var == "P2_be_15r_trail5d":
                        half_hit = False
                        st = sl_px
                        p1 = 0.0
                        for k in range(i + 1, x2 + 1):
                            if float(d1["low"].iloc[k]) <= st:
                                eff_x = (0.5 * p1 + 0.5 * st) if half_hit else st
                                t_out, rsn = pd.Timestamp(days[k], tz="UTC") + pd.Timedelta(hours=21), ("half_be" if half_hit else "sl")
                                x2 = k
                                break
                            if not half_hit and float(d1["high"].iloc[k]) >= entry + 1.5 * risk:
                                half_hit, p1, st = True, entry + 1.5 * risk, entry
                            if half_hit and k > i + 5:
                                st = max(st, float(d1["low"].iloc[k - 5 : k].min()))
                    else:
                        stopped = None
                        for k in range(i + 1, x2 + 1):
                            if float(d1["low"].iloc[k]) <= sl_px:
                                stopped = (k, float(min(d1["open"].iloc[k], sl_px)))
                                break
                        if stopped is not None and stopped[0] <= x1:
                            eff_x, t_out, rsn, x2 = stopped[1], pd.Timestamp(days[stopped[0]], tz="UTC") + pd.Timedelta(hours=21), "sl_full", stopped[0]
                        elif stopped is not None:
                            eff_x, t_out, rsn, x2 = 0.5 * float(d1["close"].iloc[x1]) + 0.5 * stopped[1], pd.Timestamp(days[stopped[0]], tz="UTC") + pd.Timedelta(hours=21), "half_sl", stopped[0]
                    ds = days[i + 1].strftime("%Y-%m-%d")
                    if pm.request_signal_slot(sym, ds):
                        lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01 / len(syms))
                        res = eng.execute_trade(sym, 1, entry, eff_x, lots, pd.Timestamp(days[i + 1], tz="UTC") + pd.Timedelta(hours=14), t_out, rsn, sl_px, None, risk_usd_override=ru)
                        pm.log_trade_from_execution(sym, ds, res, er, ru)
                        i = x2 + 1
                        continue
            i += 1
    return pm.finalize(), pm.trades


# ---------------------------------------------------------------------
# 4. S005b (US30), S005c (DAX), S005d (XAUUSD), S005e (EURUSD) [2021-22 -> 2023]
# ---------------------------------------------------------------------
def v_s005_mkt(sym: str, tz: str, or_s: str, fl: str, tf: int, split: str, var: str, cm: float = 1.0):
    df, start_ts, end_ts = _load_p21(sym, tf, split, "S005")
    loc = df.copy()
    loc.index = loc.index.tz_convert(tz)
    loc["day"] = loc.index.normalize().tz_localize(None)
    loc["mod"] = loc.index.hour * 60 + loc.index.minute
    sh, sm = map(int, or_s.split(":"))
    fh, fm = map(int, fl.split(":"))
    if var == "E2_london_0800_bo":
        loc.index = df.index.tz_convert("Europe/London")
        loc["day"] = loc.index.normalize().tz_localize(None)
        loc["mod"] = loc.index.hour * 60 + loc.index.minute
        sh, sm, fh, fm = 8, 0, 16, 0
    elif var == "D1_frankfurt_0900_fade":
        sh, sm, fh, fm = 9, 0, 17, 30
    or_mins = 15 if var in ("D3_15m_drive_eod", "X2_15m_2r") else 30
    s_min, e_min, f_min = sh * 60 + sm, sh * 60 + sm + or_mins, fh * 60 + fm
    sess = loc[(loc["mod"] >= s_min) & (loc["mod"] <= f_min)].copy()
    sd_n, ed_n = start_ts.tz_localize(None), (end_ts - pd.Timedelta(days=1)).tz_localize(None)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False)
    pm = PositionManager(PositionManagerConfig(f"SV_S005_{sym}_{var}", 5, "backtester", STARTING_EQ), eng)
    hist_r: list[float] = []
    for d, g in sess.groupby("day", sort=True):
        ob = g[(g["mod"] >= s_min) & (g["mod"] < e_min)]
        af = g[g["mod"] >= e_min]
        if len(ob) < 2 or len(af) < 2:
            continue
        hi, lo = float(ob["high"].max()), float(ob["low"].min())
        rng = hi - lo
        if rng <= 0:
            continue
        med = float(np.median(hist_r[-20:])) if len(hist_r) >= 10 else np.nan
        if sd_n <= d <= ed_n and np.isfinite(med):
            if var == "E3_comp08_2r" and rng > 0.8 * med:
                hist_r.append(rng); continue
            if var == "X3_rng_ge4_3r" and rng < 4.0:
                hist_r.append(rng); continue
            if var in ("D3_15m_drive_eod", "U2_drive060_2r"):
                mv = float(ob["close"].iloc[-1] - ob["open"].iloc[0])
                if abs(mv) / rng < 0.60:
                    hist_r.append(rng); continue
            op, h, l, c = af["open"].to_numpy(), af["high"].to_numpy(), af["low"].to_numpy(), af["close"].to_numpy()
            idxs = af.index
            for k in range(len(af) - 1):
                bu, bd = c[k] > hi, c[k] < lo
                if not (bu or bd):
                    continue
                if var in ("D2_1000_long_eod", "U1_long_eod", "X1_long_eod") and not bu:
                    break
                dr = 1 if bu else -1
                if var in ("D1_frankfurt_0900_fade", "E1_ny_orb_fade", "U3_fade_mid"):
                    dr = -dr
                entry = float(op[k + 1])
                if var in ("D1_frankfurt_0900_fade", "E1_ny_orb_fade", "U3_fade_mid"):
                    sl_px = entry - dr * rng
                    tp_px = 0.5 * (hi + lo)
                    if dr * (tp_px - entry) <= 0:
                        break
                elif var == "U2_drive060_2r":
                    sl_px = 0.5 * (hi + lo)
                    risk = dr * (entry - sl_px)
                    if risk <= 0: break
                    tp_px = entry + dr * 2.0 * risk
                else:
                    sl_px = lo if dr == 1 else hi
                    risk = dr * (entry - sl_px)
                    if risk <= 0: break
                    tp_m = None if "eod" in var else (3.0 if "3r" in var else 2.0)
                    tp_px = (entry + dr * tp_m * risk) if tp_m is not None else None
                x_i, x_px, rsn = len(af) - 1, float(c[-1]), "eod_flat"
                for m in range(k + 1, len(af)):
                    hit = eng.resolve_bar_exit(dr, float(op[m]), float(h[m]), float(l[m]), sl_px, tp_px)
                    if hit is not None:
                        x_px, rsn, x_i = hit[0], hit[1], m
                        break
                ds = d.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    res = eng.execute_trade(sym, dr, entry, x_px, lots, idxs[k + 1].tz_convert("UTC"), idxs[x_i].tz_convert("UTC"), rsn, sl_px, tp_px, risk_usd_override=ru)
                    pm.log_trade_from_execution(sym, ds, res, er, ru)
                break
        hist_r.append(rng)
    return pm.finalize(), pm.trades


# ---------------------------------------------------------------------
# 5. S007 Gold Breakout (H4 Donchian / H1 BB-Keltner Squeeze / D1 Turtle)
# ---------------------------------------------------------------------
def v_s007(split: str, var: str, cm: float = 1.0):
    tf = 240 if var == "G1_h4_dc30_notrail" else (60 if var == "G2_h1_squeeze_ls" else 1440)
    df, start_ts, end_ts = _load_p21("XAUUSD", tf, split, "S007")
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"SV_S007_{var}", 7, "backtester", STARTING_EQ), eng)
    a = _atr(df, 20).shift(1).to_numpy()
    mid = df["close"].rolling(20).mean().shift(1)
    sd20 = df["close"].rolling(20).std().shift(1)
    bb_up, bb_lo = (mid + 2.0 * sd20).to_numpy(), (mid - 2.0 * sd20).to_numpy()
    kc_up, kc_lo = (mid + 1.5 * _atr(df, 20).shift(1)).to_numpy(), (mid - 1.5 * _atr(df, 20).shift(1)).to_numpy()
    sq = ((bb_up < kc_up) & (bb_lo > kc_lo)).astype(int)
    sq_prev = pd.Series(sq).rolling(5).sum().shift(1).to_numpy()
    hi_n = df["high"].rolling(30 if tf == 240 else 20).max().shift(1).to_numpy()
    lo_n = df["low"].rolling(20).min().shift(1).to_numpy()
    lo10 = df["low"].rolling(10).min().shift(1).to_numpy()
    hi10 = df["high"].rolling(10).max().shift(1).to_numpy()
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    idxs = df.index
    hold = 60 if tf == 240 else (48 if tf == 60 else 40)
    i, n = 35, len(df)
    while i < n - 2:
        ts_n = idxs[i + 1]
        if ts_n < start_ts: i += 1; continue
        if ts_n >= end_ts: break
        ai = a[i]
        if np.isfinite(ai) and ai > 0:
            dr = 0
            if var == "G1_h4_dc30_notrail" and c[i - 1] <= hi_n[i - 1] and c[i] > hi_n[i]:
                dr = 1
            elif var == "G2_h1_squeeze_ls" and np.isfinite(sq_prev[i]) and sq_prev[i] >= 3:
                if c[i] > kc_up[i]: dr = 1
                elif c[i] < kc_lo[i]: dr = -1
            elif var == "G3_d1_turtle_ls":
                if c[i - 1] <= hi_n[i - 1] and c[i] > hi_n[i]: dr = 1
                elif c[i - 1] >= lo_n[i - 1] and c[i] < lo_n[i]: dr = -1
            if dr != 0:
                entry = float(op[i + 1])
                sl_px = entry - dr * 2.5 * float(ai)
                x_i, x_px, rsn = min(n - 1, i + 1 + hold), float(c[min(n - 1, i + 1 + hold)]), "time_limit"
                for k in range(i + 1, x_i + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None:
                        x_px, rsn, x_i = hit[0], hit[1], k; break
                    if var == "G3_d1_turtle_ls" and ((dr == 1 and c[k] < lo10[k]) or (dr == -1 and c[k] > hi10[k])):
                        x_px, rsn, x_i = float(c[k]), "ch10_exit", k; break
                ds = ts_n.strftime("%Y-%m-%d")
                if pm.request_signal_slot("XAUUSD", ds):
                    lots, ru, er = pm.calculate_position_size("XAUUSD", entry, sl_px, 0.01)
                    res = eng.execute_trade("XAUUSD", dr, entry, x_px, lots, ts_n, idxs[x_i], rsn, sl_px, None, risk_usd_override=ru)
                    pm.log_trade_from_execution("XAUUSD", ds, res, er, ru)
                    i = x_i + 1; continue
        i += 1
    return pm.finalize(), pm.trades


# ---------------------------------------------------------------------
# 6. S009 USDJPY London BO (skip tiny coils / trail past 16:00 / close confirm)
# ---------------------------------------------------------------------
def v_s009(split: str, var: str, cm: float = 1.0):
    df, _ = load_bars("USDJPY", 15, split)
    loc = df.copy()
    loc.index = loc.index.tz_convert("Europe/London")
    loc["day"] = loc.index.normalize().tz_localize(None)
    loc["mod"] = loc.index.hour * 60 + loc.index.minute
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False)
    pm = PositionManager(PositionManagerConfig(f"SV_S009_{var}", 9, "backtester", STARTING_EQ), eng)
    end_m = (20 * 60) if var == "L2_trail_to_ny2000" else (16 * 60)
    for d, g in loc.groupby("day", sort=True):
        asia = g[(g["mod"] >= 0) & (g["mod"] < 8 * 60)]
        lon = g[(g["mod"] >= 8 * 60) & (g["mod"] < end_m)]
        if len(asia) < 12 or len(lon) < 4:
            continue
        hi, lo = float(asia["high"].max()), float(asia["low"].min())
        rng = hi - lo
        min_r = 0.25 if var == "L1_minrng025_midsl" else 0.05
        if rng < min_r or rng > 1.20:
            continue
        sl_px = 0.5 * (hi + lo)
        op, h, l, c = lon["open"].to_numpy(), lon["high"].to_numpy(), lon["low"].to_numpy(), lon["close"].to_numpy()
        idxs = lon.index
        for k in range(len(lon) - 1):
            trig_ok = (c[k] > hi + 0.005) if var == "L3_close_confirm" else (h[k] >= hi + 0.005)
            if trig_ok:
                ei = k + 1 if var == "L3_close_confirm" else k
                entry = float(op[ei]) if var == "L3_close_confirm" else max(float(op[ei]), hi + 0.005)
                risk = entry - sl_px
                if risk <= 0: break
                st = sl_px
                x_i, x_px, rsn = len(lon) - 1, float(c[-1]), "eod"
                for m in range(ei + 1, len(lon)):
                    hit = eng.resolve_bar_exit(1, float(op[m]), float(h[m]), float(l[m]), st, None)
                    if hit is not None:
                        x_px, rsn, x_i = hit[0], hit[1], m; break
                    if var == "L2_trail_to_ny2000" and h[m] >= entry + risk:
                        st = max(st, hi)
                ds = d.strftime("%Y-%m-%d")
                if pm.request_signal_slot("USDJPY", ds):
                    lots, ru, er = pm.calculate_position_size("USDJPY", entry, sl_px, 0.01)
                    res = eng.execute_trade("USDJPY", 1, entry, x_px, lots, idxs[ei].tz_convert("UTC"), idxs[x_i].tz_convert("UTC"), rsn, sl_px, None, risk_usd_override=ru)
                    pm.log_trade_from_execution("USDJPY", ds, res, er, ru)
                break
    return pm.finalize(), pm.trades


# ---------------------------------------------------------------------
# 7. S011 US100 Buy-the-Dip D1 (IBS / Gap-down green / Connors RSI2->SMA5)
# ---------------------------------------------------------------------
def v_s011(split: str, var: str, cm: float = 1.0):
    df, _ = load_bars("US100", 5, "pre2023")
    d1 = load_daily_session(df, "America/New_York", "09:30", "16:15")
    d1 = d1[d1["bar_count"] >= 60].copy()
    tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()], axis=1).max(axis=1)
    d1["atr"] = tr.rolling(14).mean().shift(1)
    d1["sma200"] = d1["close"].rolling(200, min_periods=50).mean()
    d1["sma5"] = d1["close"].rolling(5).mean()
    d1["rsi2"] = _rsi(d1["close"], 2)
    d1["ibs"] = (d1["close"] - d1["low"]) / (d1["high"] - d1["low"]).replace(0, np.nan)
    sc, ec = (pd.Timestamp("2020-01-01"), pd.Timestamp("2022-12-31")) if split == "validation" else (pd.Timestamp("2010-01-01"), pd.Timestamp("2019-12-31"))
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"SV_S011_{var}", 11, "backtester", STARTING_EQ), eng)
    days = list(d1.index)
    i = 55
    while i < len(days) - 10:
        d = days[i]
        a = float(d1["atr"].iloc[i])
        sm = float(d1["sma200"].iloc[i])
        if sc <= d <= ec and np.isfinite(a) and a > 0 and np.isfinite(sm):
            above = float(d1["close"].iloc[i]) > sm
            if var == "K1_ibs020_prevhi":
                sig = above and float(d1["ibs"].iloc[i]) < 0.20
            elif var == "K2_gapdn_green_5d":
                sig = above and float(d1["open"].iloc[i]) < float(d1["low"].iloc[i - 1]) and float(d1["close"].iloc[i]) > float(d1["open"].iloc[i])
            else:
                sig = above and float(d1["rsi2"].iloc[i]) < 10.0
            if sig:
                entry = float(d1["open"].iloc[i + 1])
                sl_px = entry - 2.5 * a
                x_i, x_px, rsn = min(len(days) - 1, i + 1 + 5), float(d1["close"].iloc[min(len(days) - 1, i + 1 + 5)]), "time_5d"
                for k in range(i + 1, x_i + 1):
                    if float(d1["low"].iloc[k]) <= sl_px:
                        x_px, x_i, rsn = sl_px, k, "sl"; break
                    if var == "K1_ibs020_prevhi" and k > i + 1 and float(d1["close"].iloc[k]) > float(d1["high"].iloc[k - 1]):
                        x_px, x_i, rsn = float(d1["close"].iloc[k]), k, "prev_hi"; break
                    if var == "K3_rsi2_lt10_sma5" and k > i + 1 and float(d1["close"].iloc[k]) > float(d1["sma5"].iloc[k]):
                        x_px, x_i, rsn = float(d1["close"].iloc[k]), k, "sma5"; break
                ds = days[i + 1].strftime("%Y-%m-%d")
                if pm.request_signal_slot("US100", ds):
                    lots, ru, er = pm.calculate_position_size("US100", entry, sl_px, 0.01)
                    res = eng.execute_trade("US100", 1, entry, x_px, lots, pd.Timestamp(days[i + 1], tz="UTC") + pd.Timedelta(hours=14), pd.Timestamp(days[x_i], tz="UTC") + pd.Timedelta(hours=21), rsn, sl_px, None, risk_usd_override=ru)
                    pm.log_trade_from_execution("US100", ds, res, er, ru)
                    i = x_i + 1; continue
        i += 1
    return pm.finalize(), pm.trades


# ---------------------------------------------------------------------
# 8. S012 Gold FR & S013 Yen FR (trend-aligned / London-NY / profit-lock)
# ---------------------------------------------------------------------
def v_fr(sym: str, num: int, split: str, var: str, cm: float = 1.0):
    sid = f"S0{num}"
    df, start_ts, end_ts = _load_p21(sym, 60, split, sid)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"SV_{sid}_{var}", num, "backtester", STARTING_EQ, max_trades_per_day_per_pair=12), eng)
    atr = _atr(df, 14).shift(1).to_numpy()
    ema100 = df["close"].ewm(span=100, adjust=False).mean().shift(1).to_numpy()
    lon_hr = df.index.tz_convert("Europe/London").hour.to_numpy()
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    idxs = df.index
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    left, right = (12, 6) if sym == "USDJPY" else (8, 4)
    ph, pl = _causal_pivots(h, l, left, right)
    ahi, alo = [], []
    i, n = 105, len(df)
    while i < n - 3:
        if np.isfinite(ph[i]): ahi.append((float(ph[i]), i))
        if np.isfinite(pl[i]): alo.append((float(pl[i]), i))
        ahi = [(p, ci) for (p, ci) in ahi if (i - ci) <= 140 and h[i] < p]
        alo = [(p, ci) for (p, ci) in alo if (i - ci) <= 140 and l[i] > p]
        ts_n = idxs[i + 1]
        if ts_n < start_ts: i += 1; continue
        if ts_n >= end_ts: break
        a = float(atr[i])
        if not (np.isfinite(a) and a > 0): i += 1; continue
        if "lon_ny" in var and not (7 <= lon_hr[i] <= 19):
            i += 1; continue
        cn, cp = float(c[i]), float(c[i - 2])
        dr, lvl, entry = 0, 0.0, 0.0
        hi_c = [(p - cn, p) for (p, _) in ahi if 0.25 * a <= (p - cn) <= 2.0 * a]
        lo_c = [(cn - p, p) for (p, _) in alo if 0.25 * a <= (cn - p) <= 2.0 * a]
        if hi_c and cn > cp and ("trend" not in var or cn > ema100[i]):
            _, lvl = min(hi_c, key=lambda x: x[0])
            trig = lvl - 0.30 * a
            if h[i + 1] >= trig and op[i + 1] < lvl:
                dr, entry = 1, max(float(op[i + 1]), trig)
        elif lo_c and cn < cp and ("trend" not in var or cn < ema100[i]):
            _, lvl = min(lo_c, key=lambda x: x[0])
            trig = lvl + 0.30 * a
            if l[i + 1] <= trig and op[i + 1] > lvl:
                dr, entry = -1, min(float(op[i + 1]), trig)
        if dr != 0:
            sl_px = entry - dr * 4.5 * a
            st, hit_sw, peak = sl_px, False, entry
            skey = f"{sym}_{ts_n.strftime('%Y-%m-%d_%H')}"
            ds = ts_n.strftime("%Y-%m-%d")
            if pm.request_signal_slot(skey, ds):
                lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.005)
                x_i, x_px, rsn = min(n - 1, i + 1 + 120), float(c[min(n - 1, i + 1 + 120)]), "time_limit"
                for k in range(i + 1, x_i + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), st if k > i + 1 else sl_px, None)
                    if hit is not None:
                        x_px, x_i = hit[0], k
                        if not hit_sw: rsn = "sl_init"
                        break
                    fav = float(h[k]) if dr == 1 else float(l[k])
                    if dr * (fav - peak) > 0: peak = fav
                    if not hit_sw and dr * (fav - lvl) >= 0:
                        hit_sw = True
                        be_b = 0.15 if "profit_lock" not in var else 0.05
                        st, rsn = entry + dr * be_b * a, "be"
                    if hit_sw:
                        bey = dr * (peak - lvl)
                        if "profit_lock" in var and bey > 0.3 * a:
                            cand = entry + dr * 0.35 * a
                            if dr * (cand - st) > 0: st, rsn = cand, "lock"
                            cand2 = peak - dr * 1.2 * a
                            if dr * (cand2 - st) > 0: st, rsn = cand2, "trail"
                        elif bey > 0.2 * a:
                            cand = peak - dr * 1.0 * a
                            if dr * (cand - st) > 0: st, rsn = cand, "trail"
                if dr == 1: ahi = [(p, ci) for (p, ci) in ahi if p != lvl]
                else: alo = [(p, ci) for (p, ci) in alo if p != lvl]
                res = eng.execute_trade(sym, dr, entry, x_px, lots, ts_n, idxs[x_i], rsn, sl_px, None, _sp_at(sp, i + 1), _sp_at(sp, x_i), risk_usd_override=ru)
                pm.log_trade_from_execution(skey, ds, res, er, ru)
                i = x_i + 1; continue
        i += 1
    return pm.finalize(), pm.trades


# ---------------------------------------------------------------------
# 9. S014a Gold London BO (body close / long-only trail / compression)
# ---------------------------------------------------------------------
def v_s014a(split: str, var: str, cm: float = 1.0):
    df, _ = load_bars("XAUUSD", 60, split)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False)
    pm = PositionManager(PositionManagerConfig(f"SV_S014a_{var}", 14, "backtester", STARTING_EQ), eng)
    loc = df.copy()
    loc["atr"] = _atr(loc, 14).shift(1)
    loc.index = loc.index.tz_convert("Europe/London")
    loc["sess"] = (loc.index + pd.Timedelta(hours=4)).normalize().tz_localize(None)
    loc["hr"] = loc.index.hour
    hist_r: list[float] = []
    for d, g in loc.groupby("sess", sort=True):
        rb = g[(g["hr"] >= 20) | (g["hr"] < 5)]
        tb = g[(g["hr"] >= 5) & (g["hr"] < 18)]
        if len(rb) < 5 or len(tb) < 4: continue
        hi, lo = float(rb["high"].max()), float(rb["low"].min())
        rng = hi - lo
        med = float(np.median(hist_r[-20:])) if len(hist_r) >= 10 else np.nan
        hist_r.append(rng)
        if var == "GL1_close_rng6" and rng < 6.0: continue
        if var == "GL3_comp12_rng4" and (rng < 4.0 or not np.isfinite(med) or rng > 1.2 * med): continue
        if rng < 2.5: continue
        a0 = float(tb["atr"].iloc[0])
        for pk, (ts, r) in enumerate(tb.iterrows()):
            if var == "GL1_close_rng6":
                bu, bd = float(r["close"]) > hi, float(r["close"]) < lo
            else:
                bu, bd = float(r["high"]) >= hi, float(r["low"]) <= lo
            if bu and bd: break
            if bu or bd:
                dr = 1 if bu else -1
                if var == "GL2_long_trail15" and dr == -1: break
                entry = max(float(r["open"]), hi) if dr == 1 else min(float(r["open"]), lo)
                sl_px = lo if dr == 1 else hi
                tp_px = None if var == "GL2_long_trail15" else entry + dr * 2.0 * rng
                st, hi_s = sl_px, entry
                x_px, t_out, rsn = float(tb["close"].iloc[-1]), tb.index[-1].tz_convert("UTC"), "eod"
                for ts2, r2 in tb.iloc[pk + 1:].iterrows():
                    hit = eng.resolve_bar_exit(dr, float(r2["open"]), float(r2["high"]), float(r2["low"]), st, tp_px)
                    if hit is not None:
                        x_px, rsn, t_out = hit[0], hit[1], ts2.tz_convert("UTC"); break
                    if var == "GL2_long_trail15" and np.isfinite(a0):
                        hi_s = max(hi_s, float(r2["high"]))
                        st = max(st, hi_s - 1.5 * a0)
                ds = d.strftime("%Y-%m-%d")
                if pm.request_signal_slot("XAUUSD", ds):
                    lots, ru, er = pm.calculate_position_size("XAUUSD", entry, sl_px, 0.01)
                    res = eng.execute_trade("XAUUSD", dr, entry, x_px, lots, ts.tz_convert("UTC"), t_out, rsn, sl_px, tp_px, risk_usd_override=ru)
                    pm.log_trade_from_execution("XAUUSD", ds, res, er, ru)
                break
    return pm.finalize(), pm.trades


# ---------------------------------------------------------------------
# 10. S014b Gold EMA+ADX (H1 shift / M15 pullback / H1 pullback trail)
# ---------------------------------------------------------------------
def v_s014b(split: str, var: str, cm: float = 1.0):
    tf = 15 if var == "B2_m15_session_pullback" else 60
    df, _ = load_bars("XAUUSD", tf, split)
    h1, _ = (df, None) if tf == 60 else load_bars("XAUUSD", 60, split)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False)
    pm = PositionManager(PositionManagerConfig(f"SV_S014b_{var}", 142, "backtester", STARTING_EQ), eng)
    hma = h1["close"].rolling(200).mean().shift(1).reindex(df.index, method="ffill").to_numpy()
    ef = df["close"].ewm(span=9, adjust=False).mean().shift(1).to_numpy()
    es = df["close"].ewm(span=21, adjust=False).mean().shift(1).to_numpy()
    ad = _adx(df, 14).shift(1).to_numpy()
    aa = _atr(df, 14).shift(1).to_numpy()
    lhr = df.index.tz_convert("Europe/London").hour.to_numpy()
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    idxs = df.index
    i, n = 220, len(df)
    while i < n - 50:
        if not (np.isfinite(ad[i]) and np.isfinite(hma[i]) and np.isfinite(aa[i]) and aa[i] > 0):
            i += 1; continue
        if var == "B2_m15_session_pullback" and not (8 <= lhr[i] <= 16):
            i += 1; continue
        dr = 0
        if var == "B1_h1_ema9_21_adx22" and ad[i] > 22:
            if ef[i - 1] <= es[i - 1] and ef[i] > es[i] and c[i] > hma[i]: dr = 1
            elif ef[i - 1] >= es[i - 1] and ef[i] < es[i] and c[i] < hma[i]: dr = -1
        else:  # pullback to EMA21 inside trend
            thr = 22 if "m15" in var else 20
            if ad[i] > thr:
                if c[i] > hma[i] and ef[i] > es[i] and l[i] <= es[i] and c[i] > es[i]: dr = 1
                elif c[i] < hma[i] and ef[i] < es[i] and h[i] >= es[i] and c[i] < es[i]: dr = -1
        if dr != 0:
            entry = float(op[i + 1])
            sl_px = entry - dr * 2.0 * float(aa[i])
            tp_px = None if var == "B3_h1_pullback_trail" else entry + dr * 4.0 * float(aa[i])
            st, pk = sl_px, entry
            x_i, x_px, rsn = min(n - 1, i + 1 + 48), float(c[min(n - 1, i + 1 + 48)]), "time_limit"
            for k in range(i + 1, x_i + 1):
                hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), st, tp_px)
                if hit is not None:
                    x_px, rsn, x_i = hit[0], hit[1], k; break
                if var == "B3_h1_pullback_trail":
                    fav = float(h[k]) if dr == 1 else float(l[k])
                    if dr * (fav - pk) > 0: pk = fav
                    cand = pk - dr * 2.0 * float(aa[i])
                    if dr * (cand - st) > 0: st = cand
            ds = idxs[i + 1].strftime("%Y-%m-%d")
            if pm.request_signal_slot("XAUUSD", ds):
                lots, ru, er = pm.calculate_position_size("XAUUSD", entry, sl_px, 0.01)
                res = eng.execute_trade("XAUUSD", dr, entry, x_px, lots, idxs[i + 1], idxs[x_i], rsn, sl_px, tp_px, risk_usd_override=ru)
                pm.log_trade_from_execution("XAUUSD", ds, res, er, ru)
                i = x_i + 1; continue
        i += 1
    return pm.finalize(), pm.trades


# ---------------------------------------------------------------------
# 11. S014c Gold Calendar (Fri intraday / Inverted Thu->Fri / Month-end 3d)
# ---------------------------------------------------------------------
def v_s014c(split: str, var: str, cm: float = 1.0):
    df, _ = load_bars("XAUUSD", 60, split)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=(var != "C1_fri_intraday_lon"))
    pm = PositionManager(PositionManagerConfig(f"SV_S014c_{var}", 143, "backtester", STARTING_EQ), eng)
    if var == "C1_fri_intraday_lon":
        loc = df.copy()
        loc.index = loc.index.tz_convert("Europe/London")
        for d, g in loc.groupby(loc.index.normalize(), sort=True):
            if d.weekday() != 4: continue
            tb = g[(g.index.hour >= 8) & (g.index.hour <= 17)]
            if len(tb) < 4: continue
            res = eng.execute_trade("XAUUSD", 1, float(tb["open"].iloc[0]), float(tb["close"].iloc[-1]), 0.005, tb.index[0].tz_convert("UTC"), tb.index[-1].tz_convert("UTC"), "fri_lon", risk_usd_override=1.0)
            pm.log_trade_from_execution("XAUUSD", d.strftime("%Y-%m-%d"), res, 0.0, 1.0)
    elif var == "C2_thu_fri_short":
        by_d = {d: g for d, g in df.groupby(df.index.normalize(), sort=True)}
        days = sorted(by_d)
        for k in range(len(days) - 1):
            d1, d2 = days[k], days[k + 1]
            if d1.weekday() != 3 or (d2 - d1).days != 1: continue
            g1, g2 = by_d[d1][by_d[d1].index.hour >= 18], by_d[d2][by_d[d2].index.hour >= 18]
            if len(g1) == 0 or len(g2) == 0: continue
            res = eng.execute_trade("XAUUSD", -1, float(g1["open"].iloc[0]), float(g2["open"].iloc[0]), 0.005, g1.index[0], g2.index[0], "thufri_s", risk_usd_override=1.0)
            pm.log_trade_from_execution("XAUUSD", d1.strftime("%Y-%m-%d"), res, 0.0, 1.0)
    else:  # C3_month_end_last3d
        d1 = df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        d1["ym"] = d1.index.to_period("M")
        for ym, g in d1.groupby("ym"):
            if len(g) < 5: continue
            sub = g.iloc[-3:]
            res = eng.execute_trade("XAUUSD", 1, float(sub["open"].iloc[0]), float(sub["close"].iloc[-1]), 0.005, sub.index[0], sub.index[-1], "me_3d", risk_usd_override=1.0)
            pm.log_trade_from_execution("XAUUSD", str(ym), res, 0.0, 1.0)
    return pm.finalize(), pm.trades


# ---------------------------------------------------------------------
# 12. S015 Multi-Market Structural Trend (D1 TSMOM / H4 Turtle / H4 ADX20)
# ---------------------------------------------------------------------
def v_s015(split: str, var: str, cm: float = 1.0):
    all8 = ["US100", "US30", "XAUUSD", "USDJPY", "GBPJPY", "EURUSD", "GBPUSD", "BRENTCMDUSD"]
    mks = ["GBPJPY", "USDJPY", "GBPUSD"] if var == "Q3_h4_adx20_top3" else all8
    tf = 1440 if var == "Q1_d1_tsmom_all8" else 240
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"SV_S015_{var}", 15, "backtester", STARTING_EQ, max_trades_per_day_per_pair=len(mks)), eng)
    rp = 0.01 / len(mks)
    for sym in mks:
        df, _ = load_bars(sym, tf, split)
        if len(df) < 80: continue
        aa = _atr(df, 14).shift(1).to_numpy()
        ad = _adx(df, 14).shift(1).to_numpy()
        ef = df["close"].ewm(span=10, adjust=False).mean().shift(1).to_numpy()
        es = df["close"].ewm(span=50, adjust=False).mean().shift(1).to_numpy()
        hi20 = df["high"].rolling(20).max().shift(1).to_numpy()
        lo20 = df["low"].rolling(20).min().shift(1).to_numpy()
        hi10 = df["high"].rolling(10).max().shift(1).to_numpy()
        lo10 = df["low"].rolling(10).min().shift(1).to_numpy()
        c_sh = df["close"].shift(21).to_numpy()
        op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
        idxs = df.index
        i, n = 55, len(df)
        while i < n - 2:
            ai = aa[i]
            if np.isfinite(ai) and ai > 0:
                dr = 0
                if var == "Q1_d1_tsmom_all8" and np.isfinite(c_sh[i]):
                    dr = 1 if c[i] > c_sh[i] else -1
                    hold = 5
                elif var == "Q2_h4_turtle_20_10":
                    if c[i - 1] <= hi20[i - 1] and c[i] > hi20[i]: dr = 1
                    elif c[i - 1] >= lo20[i - 1] and c[i] < lo20[i]: dr = -1
                    hold = 60
                else:
                    if np.isfinite(ad[i]) and ad[i] > 20:
                        if ef[i - 1] <= es[i - 1] and ef[i] > es[i]: dr = 1
                        elif ef[i - 1] >= es[i - 1] and ef[i] < es[i]: dr = -1
                    hold = 42
                if dr != 0:
                    entry = float(op[i + 1])
                    sl_px = entry - dr * (3.0 if var != "Q2_h4_turtle_20_10" else 2.5) * float(ai)
                    x_i, x_px, rsn = min(n - 1, i + 1 + hold), float(c[min(n - 1, i + 1 + hold)]), "time"
                    for k in range(i + 1, x_i + 1):
                        hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                        if hit is not None:
                            x_px, rsn, x_i = hit[0], hit[1], k; break
                        if var == "Q2_h4_turtle_20_10" and ((dr == 1 and c[k] < lo10[k]) or (dr == -1 and c[k] > hi10[k])):
                            x_px, rsn, x_i = float(c[k]), "ch10", k; break
                        if var == "Q3_h4_adx20_top3" and ((dr == 1 and ef[k] < es[k]) or (dr == -1 and ef[k] > es[k])):
                            x_px, rsn, x_i = float(c[k]), "ma_x", k; break
                    ds = idxs[i + 1].strftime("%Y-%m-%d")
                    if pm.request_signal_slot(sym, ds):
                        lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, rp)
                        res = eng.execute_trade(sym, dr, entry, x_px, lots, idxs[i + 1], idxs[x_i], rsn, sl_px, None, risk_usd_override=ru)
                        pm.log_trade_from_execution(sym, ds, res, er, ru)
                        i = x_i + 1; continue
            i += 1
    return pm.finalize(), pm.trades


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    logger = ResearchLogger(REPO_ROOT)
    jobs = [
        ("S001b_TokyoCoil_C3", ("dev", "validation"), ["T1_wide_tp3r", "T2_london_1600_exit", "T3_strict_wick"], v_s001b),
        ("S004ab_TurtleSoup", ("dev", "validation"), ["A1_m15_intraday_sweep", "A2_d1_short_20d_sweep", "A3_d1_rsi2_sweep_prevhi"], v_s004ab),
        ("S004c_P208_Runner", ("dev", "validation"), ["P1_5d_low_sma50", "P2_be_15r_trail5d", "P3_us100_us30"], v_s004c),
        ("S005b_ORB_US30", ("dev_2021_2022", "val_2023"), ["U1_long_eod", "U2_drive060_2r", "U3_fade_mid"], lambda sp, v, cm: v_s005_mkt("US30", "America/New_York", "09:30", "16:00", 1, sp, v, cm)),
        ("S005c_ORB_DAX", ("dev_2021_2022", "val_2023"), ["D1_frankfurt_0900_fade", "D2_1000_long_eod", "D3_15m_drive_eod"], lambda sp, v, cm: v_s005_mkt("DAX", "Europe/Berlin", "10:00", "17:30", 1, sp, v, cm)),
        ("S005d_ORB_XAUUSD", ("dev_2021_2022", "val_2023"), ["X1_long_eod", "X2_15m_2r", "X3_rng_ge4_3r"], lambda sp, v, cm: v_s005_mkt("XAUUSD", "America/New_York", "08:20", "16:00", 5, sp, v, cm)),
        ("S005e_ORB_EURUSD", ("dev_2021_2022", "val_2023"), ["E1_ny_orb_fade", "E2_london_0800_bo", "E3_comp08_2r"], lambda sp, v, cm: v_s005_mkt("EURUSD", "America/New_York", "08:00", "16:00", 1, sp, v, cm)),
        ("S007_GoldBO", ("dev_2021_2022", "val_2023"), ["G1_h4_dc30_notrail", "G2_h1_squeeze_ls", "G3_d1_turtle_ls"], v_s007),
        ("S009_LondonBO", ("dev", "validation"), ["L1_minrng025_midsl", "L2_trail_to_ny2000", "L3_close_confirm"], v_s009),
        ("S011_BuyDip_D1", ("dev", "validation"), ["K1_ibs020_prevhi", "K2_gapdn_green_5d", "K3_rsi2_lt10_sma5"], v_s011),
        ("S012_GoldFR", ("dev_2021_2022", "val_2023"), ["FRG1_trend", "FRG2_lon_ny", "FRG3_profit_lock"], lambda sp, v, cm: v_fr("XAUUSD", 12, sp, v, cm)),
        ("S013_YenFR", ("dev_2021_2022", "val_2023"), ["FRY1_trend", "FRY2_lon_ny", "FRY3_profit_lock"], lambda sp, v, cm: v_fr("USDJPY", 13, sp, v, cm)),
        ("S014a_Gold_LonBO", ("dev", "validation"), ["GL1_close_rng6", "GL2_long_trail15", "GL3_comp12_rng4"], v_s014a),
        ("S014b_Gold_Scalp", ("dev", "validation"), ["B1_h1_ema9_21_adx22", "B2_m15_session_pullback", "B3_h1_pullback_trail"], v_s014b),
        ("S014c_Gold_Cal", ("dev", "validation"), ["C1_fri_intraday_lon", "C2_thu_fri_short", "C3_month_end_last3d"], v_s014c),
        ("S015_Ensemble", ("dev", "validation"), ["Q1_d1_tsmom_all8", "Q2_h4_turtle_20_10", "Q3_h4_adx20_top3"], v_s015),
    ]

    results = []
    for label, (d_sp, v_sp), variants, fn in jobs:
        print(f"\n=== {label} ({d_sp} -> {v_sp}) ===", flush=True)
        best = None
        f_rows = []
        for v in variants:
            sd, trd = fn(d_sp, v, 1.0)
            sd2, _ = fn(d_sp, v, 2.0)
            sv, trv = fn(v_sp, v, 1.0)
            sv2, _ = fn(v_sp, v, 2.0)
            r_arr = np.array([t.r_multiple for t in trv], dtype=float)
            trials = logger.record_trial(f"{label}_{v}", v_sp, "structural_var")
            dsr = deflated_sharpe_ratio(r_arr, n_trials=trials, ann_factor=max(12.0, sv.trades_per_year)) if len(r_arr) >= 10 else {"dsr_prob": None}
            row = {
                "variant": v,
                "dev_n": sd.total_trades, "dev_pf": sd.profit_factor, "dev_pf2x": sd2.profit_factor, "dev_net": sd.total_net_pnl_usd, "dev_dd": sd.max_drawdown_pct,
                "val_n": sv.total_trades, "val_wr": sv.win_rate_pct, "val_pf": sv.profit_factor, "val_pf2x": sv2.profit_factor, "val_net": sv.total_net_pnl_usd, "val_dd": sv.max_drawdown_pct,
                "dsr_prob": dsr.get("dsr_prob"),
            }
            f_rows.append(row)
            tag = "WIN_2X" if (sd.profit_factor >= 1.0 and sv.profit_factor >= 1.0 and sv2.profit_factor >= 1.0 and sv.total_trades >= 20) else ("POS" if (sv.profit_factor >= 1.0 and sv.total_net_pnl_usd > 0) else "FAIL")
            print(f"  {tag:6s} {v:25s} | DEV n={sd.total_trades:4d} PF={sd.profit_factor:.3f} (2x={sd2.profit_factor:.3f}) ${sd.total_net_pnl_usd:+6.2f} | VAL n={sv.total_trades:4d} PF={sv.profit_factor:.3f} (2x={sv2.profit_factor:.3f}) WR={sv.win_rate_pct:4.1f}% ${sv.total_net_pnl_usd:+6.2f} DD={sv.max_drawdown_pct:4.1f}%", flush=True)
            if sv.total_trades >= 15 and (best is None or sd.total_r > best[0]):
                best = (sd.total_r, v)
        results.append({"label": label, "dev_split": d_sp, "val_split": v_sp, "dev_winner": best[1] if best else None, "rows": f_rows})

    REPORT_PATH.write_text(json.dumps({"results": results, "audit": {"passed": bool(rep.passed)}}, indent=2))
    print(f"\nSaved -> {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()

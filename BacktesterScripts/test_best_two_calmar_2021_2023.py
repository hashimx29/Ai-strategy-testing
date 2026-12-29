"""Frozen Out-of-Sample Test of #1 and #2 Best Calmar Portfolios + Front-Runners on 2021-2023.

Portfolios (EXACT frozen weights from 2018-2021 Book v2 — ZERO refitting!):
  #1 Best Calmar (3.50 in 2018-2021): Core 4 Inv-DD 1.00x
       [S01_TokyoCoil, S03_Apollo_SMA50, S10_OpenMom_Drv, S11_IBS_3Mkt]
  #2 Best Calmar (3.13 in 2018-2021): Top 6 Inv-DD 1.00x
       [S01_TokyoCoil, S03_Apollo_SMA50, S08_BO43h_US100, S10_OpenMom_Drv, S11_IBS_3Mkt, S12_FR_US100]

Front-Runner Additions (3-stage creator negative-4:1-RR trailing stop, Lon/NY 07-19h):
  - S12_FR_US100 (US100 H1, p10_5) — already inside Top 6
  - S12_FR_Gold  (XAUUSD H1, p8_4) — Day 90 FRG2_lon_ny
  - S13_FR_Yen   (USDJPY H1, p12_6) — Day 90 FRY2_lon_ny

For portfolios adding FR_Gold / FR_Yen, frozen 2018-2021 DD weights are kept for Book v2 sleeves,
while FR_Gold & FR_Yen use strictly 2021-only DD (zero lookahead into pure OOS 2022-2023).
Also reports Equal-Risk 1.00x side-by-side AND isolates pure OOS 2022-2023 separately from 2021!
Data hygiene:
  - >= 2024-01-01 UTC PERMANENTLY SEALED & NEVER TOUCHED (assert_post2023_locked everywhere).
  - Full positive IC-Markets costs + 2x cost stress test.
  - Starting equity = $100.00 USD everywhere.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
ART_DIR = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/c0d51aff-d960-46e4-ba82-b82fb1290479")
sys.path.insert(0, str(REPO_ROOT))

from engine.auditor.audit import audit_script
from engine.core_engine.execution_costs import ExecutionEngine
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from engine.data_feeder.data_loader import (
    POST2021_DEV_START_UTC,
    POST2021_HARD_LOCK_UTC,
    POST2021_VAL_DIR,
    _standardize_ohlcv,
    assert_post2023_locked,
    load_post2021_bars,
)
from engine.validation.portfolio_book import drawdown_correlation_matrix

STARTING_EQ = 100.0
START_UTC = POST2021_DEV_START_UTC
END_UTC = POST2021_HARD_LOCK_UTC
REPORT_PATH = REPO_ROOT / "reports" / "best_two_calmar_2021_2023.json"
CHART_PATH = ART_DIR / "best_two_calmar_2021_2023.png"

# EXACT frozen 2018-2021 max DD % used ONLY to compute Inverse-DD weights (ZERO lookahead!)
FROZEN_2018_2021_DD = {
    "S01_TokyoCoil": 25.23,
    "S03_Apollo_SMA50": 2.42,
    "S08_BO43h_US100": 11.68,
    "S10_OpenMom_Drv": 5.72,
    "S11_IBS_3Mkt": 1.40,
    "S12_FR_US100": 2.34,
}
CORE4 = ["S01_TokyoCoil", "S03_Apollo_SMA50", "S10_OpenMom_Drv", "S11_IBS_3Mkt"]
TOP6 = ["S01_TokyoCoil", "S03_Apollo_SMA50", "S08_BO43h_US100", "S10_OpenMom_Drv", "S11_IBS_3Mkt", "S12_FR_US100"]
FR_TRIO = ["S12_FR_US100", "S12_FR_Gold", "S13_FR_Yen"]
CORE4_ALL3FR = CORE4 + FR_TRIO
ALL8 = TOP6 + ["S12_FR_Gold", "S13_FR_Yen"]


def _inv_dd_weights(cols: list[str], dd_map: Optional[dict[str, float]] = None) -> dict[str, float]:
    src = dd_map if dd_map is not None else FROZEN_2018_2021_DD
    inv = np.array([1.0 / max(src[c], 1.5) for c in cols])
    w = inv / inv.mean()
    return {c: float(w[i]) for i, c in enumerate(cols)}


def _is_norm_spread(sym: str) -> bool:
    return sym in ("US100", "US30", "DAX", "XAUUSD", "XAGUSD", "BRENTCMDUSD")


def _sp_at(sp, i: int) -> Optional[float]:
    if sp is None:
        return None
    v = sp[i]
    return float(v) if (np.isfinite(v) and v > 0) else None


def _load_2020_2023(sym: str, tf: int, sid: str) -> pd.DataFrame:
    """Load 2020-2023 bars causally (left-joining US100 ask onto full bid; hard <2024 lock)."""
    w_df, _ = load_post2021_bars(sym, tf, "warmup_2020_2022", strategy_id=sid)
    if sym.upper() == "US100":
        bid_p = POST2021_VAL_DIR / "usatechidxusd_m5_bid.parquet"
        ask_p = POST2021_VAL_DIR / "usatechidxusd_m5_ask.parquet"
        bid = _standardize_ohlcv(assert_post2023_locked(pd.read_parquet(bid_p), bid_p.name))
        ask = _standardize_ohlcv(assert_post2023_locked(pd.read_parquet(ask_p), ask_p.name))
        v_df = bid[["open", "high", "low", "close", "volume"]].copy()
        sp = (ask["close"].reindex(v_df.index) - v_df["close"]).clip(lower=0.0)
        v_df["spread"] = sp.where(sp > 0, np.nan)
        if tf > 5:
            rule = f"{tf}min"
            agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum", "spread": "median"}
            v_df = v_df.resample(rule, label="left", closed="left").agg(agg).dropna(subset=["open", "high", "low", "close"])
    else:
        v_df, _ = load_post2021_bars(sym, tf, "val_2023", strategy_id=sid)

    cols = [c for c in ("open", "high", "low", "close", "volume", "spread") if c in w_df.columns and c in v_df.columns]
    comb = pd.concat([w_df[cols], v_df[cols]]).sort_index()
    comb = comb[~comb.index.duplicated(keep="last")]
    return assert_post2023_locked(comb, f"{sym}_{tf}_2020_2023")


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


def _in_window(trades: list) -> list:
    out = []
    for t in trades:
        en = pd.Timestamp(t.entry_time)
        et = pd.Timestamp(t.exit_time)
        if en.tz is None: en = en.tz_localize("UTC")
        if et.tz is None: et = et.tz_localize("UTC")
        if START_UTC <= en and et < END_UTC:
            out.append(t)
    return out


# 1. Exact PDF S001 Tokyo Coil C1 (USDJPY M5 from real M1 bid/ask)
def run_s01_tokyo(cm: float = 1.0) -> list:
    df = _load_2020_2023("USDJPY", 5, "S001")
    ny = df.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    ny["session"] = (ny.index - pd.Timedelta(hours=17)).normalize().tz_localize(None)
    ny["mod"] = ny.index.hour * 60 + ny.index.minute
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(
        PositionManagerConfig("S001_TokyoCoil_C1", 1, "backtester", STARTING_EQ, use_equity_brake=True, brake_n=20, brake_floor_r=-4.0),
        eng,
    )
    valid_widths: list[float] = []
    by_sess = {s: g for s, g in ny.groupby("session", sort=True)}
    for sess in sorted(by_sess.keys()):
        g = by_sess[sess]
        wd = sess.weekday()
        is_box_wd = wd == 6 or (0 <= wd <= 3)
        box = g[(g["mod"] >= 20 * 60) & (g["mod"] <= 22 * 60 + 55)]
        cnt = len(box)
        box_hi = float(box["high"].max()) if cnt else np.nan
        box_lo = float(box["low"].min()) if cnt else np.nan
        width = box_hi - box_lo if cnt else 0.0
        box_valid = is_box_wd and cnt >= 30 and width >= 0.02
        rel_w = (width / float(np.median(valid_widths[-20:]))) if (len(valid_widths) >= 10 and np.median(valid_widths[-20:]) > 0) else -1.0

        if box_valid and sess >= pd.Timestamp("2021-01-01") and 0 < rel_w < 1.0:
            trade_day = sess.strftime("%Y-%m-%d")
            win = g[(g["mod"] >= 23 * 60) | (g["mod"] < 12 * 60)]
            direction, entry_ts, entry_px, stop_px, entry_sp = 0, None, 0.0, 0.0, None
            for pos_k, (ts_ny, row) in enumerate(win.iterrows()):
                mod_k = int(row["mod"])
                if direction == 0:
                    if not (mod_k >= 23 * 60 or mod_k < 3 * 60): break
                    hu = row["high"] >= box_hi + 0.001
                    hd = row["low"] <= box_lo - 0.001
                    if hu and hd: break
                    if hu: direction, entry_px, stop_px = 1, max(float(row["open"]), box_hi + 0.001), box_lo
                    elif hd: direction, entry_px, stop_px = -1, min(float(row["open"]), box_lo - 0.001), box_hi
                    if direction != 0:
                        entry_ts = ts_ny.tz_convert("UTC")
                        entry_sp = float(row["spread"]) if ("spread" in row and pd.notna(row["spread"])) else None
                        hit_sl = eng.resolve_bar_exit(direction, float(row["open"]), float(row["high"]), float(row["low"]), stop_px, None)
                        if hit_sl is not None and pos_k > 0:
                            lots, ru, er = pm.calculate_position_size("USDJPY", entry_px, stop_px, 0.01)
                            if lots > 0 and pm.request_signal_slot("USDJPY", trade_day):
                                res = eng.execute_trade("USDJPY", direction, entry_px, hit_sl[0], lots, entry_ts, entry_ts, hit_sl[1], stop_px, None, entry_sp, entry_sp, risk_usd_override=ru)
                                pm.log_trade_from_execution("USDJPY", trade_day, res, er, ru)
                            direction = 99; break
                else:
                    hit = eng.resolve_bar_exit(direction, float(row["open"]), float(row["high"]), float(row["low"]), stop_px, None)
                    if hit is not None:
                        xsp = float(row["spread"]) if ("spread" in row and pd.notna(row["spread"])) else None
                        lots, ru, er = pm.calculate_position_size("USDJPY", entry_px, stop_px, 0.01)
                        if lots > 0 and pm.request_signal_slot("USDJPY", trade_day):
                            res = eng.execute_trade("USDJPY", direction, entry_px, hit[0], lots, entry_ts, ts_ny.tz_convert("UTC"), hit[1], stop_px, None, entry_sp, xsp, risk_usd_override=ru)
                            pm.log_trade_from_execution("USDJPY", trade_day, res, er, ru)
                        direction = 99; break
            if direction in (1, -1):
                nb = g[(g["mod"] >= 12 * 60) & (g["mod"] < 17 * 60)]
                if len(nb):
                    x_ts, x_px = nb.index[0].tz_convert("UTC"), float(nb["open"].iloc[0])
                    xsp = float(nb["spread"].iloc[0]) if ("spread" in nb.columns and pd.notna(nb["spread"].iloc[0])) else None
                else:
                    x_ts, x_px, xsp = win.index[-1].tz_convert("UTC"), float(win["close"].iloc[-1]), None
                lots, ru, er = pm.calculate_position_size("USDJPY", entry_px, stop_px, 0.01)
                if lots > 0 and pm.request_signal_slot("USDJPY", trade_day):
                    res = eng.execute_trade("USDJPY", direction, entry_px, x_px, lots, entry_ts, x_ts, "time_noon", stop_px, None, entry_sp, xsp, risk_usd_override=ru)
                    pm.log_trade_from_execution("USDJPY", trade_day, res, er, ru)
        if box_valid:
            valid_widths.append(width)
    return _in_window(pm.trades)


# 2. S03 Apollo Buy-Only + SMA50 (US100)
def run_s03_apollo(cm: float = 1.0) -> list:
    df = _load_2020_2023("US100", 15, "S003")
    loc = df.copy()
    loc.index = loc.index.tz_convert("America/New_York")
    s_df = loc.between_time("09:30", "16:15", inclusive="both")
    d1 = s_df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    d1["bc"] = s_df["close"].resample("1D").count().reindex(d1.index).fillna(0)
    d1 = d1[d1["bc"] >= 4].copy()
    d1.index = d1.index.tz_localize(None)
    tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()], axis=1).max(axis=1)
    d1["nd"] = tr.rolling(10).mean().shift(1)
    d1["sma50"] = d1["close"].rolling(50, min_periods=20).mean().shift(1)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig("S03_Apollo_SMA50", 3, "backtester", STARTING_EQ), eng)
    days = list(d1.index)
    i = 25
    while i < len(days) - 2:
        nd, sm = float(d1["nd"].iloc[i]), float(d1["sma50"].iloc[i])
        if days[i] >= pd.Timestamp("2021-01-01") and np.isfinite(nd) and nd > 0 and np.isfinite(sm) and float(d1["close"].iloc[i]) >= sm and float(d1["close"].iloc[i]) < float(d1["open"].iloc[i]):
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
                    res = eng.execute_trade("US100", 1, entry, x_px, lots, pd.Timestamp(days[i + 1], tz="UTC") + pd.Timedelta(hours=14), pd.Timestamp(days[x_i], tz="UTC") + pd.Timedelta(hours=21), rsn, sl_px, tp_px, risk_usd_override=ru)
                    pm.log_trade_from_execution("US100", ds, res, er, ru)
                    i = x_i + 1; continue
        i += 1
    return _in_window(pm.trades)


# 3. S08 43h Vol-Band Escape (US100 H1)
def run_s08_us100(cm: float = 1.0) -> list:
    df = _load_2020_2023("US100", 60, "S008")
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig("S08_BO43h_US100", 8, "backtester", STARTING_EQ), eng)
    a_s = _atr(df, 20).shift(1)
    ua = (df["close"].rolling(20).mean().shift(1) + 2.2 * a_s).to_numpy()
    a = a_s.to_numpy()
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    i, n = 40, len(df)
    while i < n - 3:
        ts_n = idxs[i + 1]
        if ts_n >= START_UTC and ts_n < END_UTC and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(ua[i]) and c[i - 1] <= ua[i - 1] and c[i] > ua[i]:
            entry, sl_px = float(op[i + 1]), float(op[i + 1]) - 2.5 * float(a[i])
            x_i, x_px, rsn = min(n - 1, i + 1 + 43), float(c[min(n - 1, i + 1 + 43)]), "time_43h"
            for k in range(i + 1, x_i + 1):
                hit = eng.resolve_bar_exit(1, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                if hit is not None: x_px, rsn, x_i = hit[0], hit[1], k; break
            ds = ts_n.strftime("%Y-%m-%d")
            if pm.request_signal_slot("US100", ds):
                lots, ru, er = pm.calculate_position_size("US100", entry, sl_px, 0.01)
                res = eng.execute_trade("US100", 1, entry, x_px, lots, ts_n, idxs[x_i], rsn, sl_px, None, _sp_at(sp, i + 1), _sp_at(sp, x_i), risk_usd_override=ru)
                pm.log_trade_from_execution("US100", ds, res, er, ru)
                i = x_i + 1; continue
        i += 1
    return _in_window(pm.trades)


# 4. S10 Opening Momentum Drive (US100 M15 — matches Book v2 exact runner!)
def run_s10_openmom(cm: float = 1.0) -> list:
    df = _load_2020_2023("US100", 15, "S010")
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig("S10_OpenMom_Drv", 10, "backtester", STARTING_EQ), eng)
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
        if d >= pd.Timestamp("2021-01-01") and len(hist) >= 20 and rng > 0:
            sd = float(np.std(hist[-20:], ddof=1))
            if sd > 0 and 1.2 <= (abs(mv) / sd) <= 3.0 and (abs(mv) / rng >= 0.70):
                dr = 1 if mv > 0 else -1
                entry = float(af["open"].iloc[0])
                sl_px = entry - dr * rng
                x_px, t_out, rsn = float(af["close"].iloc[-1]), af.index[-1].tz_convert("UTC"), "eod"
                for ts2, r2 in af.iterrows():
                    hit = eng.resolve_bar_exit(dr, float(r2["open"]), float(r2["high"]), float(r2["low"]), sl_px, None)
                    if hit is not None: x_px, rsn, t_out = hit[0], hit[1], ts2.tz_convert("UTC"); break
                ds = d.strftime("%Y-%m-%d")
                if pm.request_signal_slot("US100", ds):
                    lots, ru, er = pm.calculate_position_size("US100", entry, sl_px, 0.01)
                    sp0 = float(af["spread"].iloc[0]) if ("spread" in af.columns and pd.notna(af["spread"].iloc[0]) and af["spread"].iloc[0] > 0) else None
                    res = eng.execute_trade("US100", dr, entry, x_px, lots, af.index[0].tz_convert("UTC"), t_out, rsn, sl_px, None, sp0, sp0, risk_usd_override=ru)
                    pm.log_trade_from_execution("US100", ds, res, er, ru)
        hist.append(mv)
    return _in_window(pm.trades)


# 5. S11 IBS<0.20 3-Market Basket (US100 + EURGBP + BRENTCMDUSD, 1/3 weight each)
def run_s11_ibs_3mkt(cm: float = 1.0) -> list:
    all_tr = []
    for sym in ("US100", "EURGBP", "BRENTCMDUSD"):
        df = _load_2020_2023(sym, 60, "S011")
        d1 = df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()], axis=1).max(axis=1)
        d1["atr"] = tr.rolling(14).mean().shift(1)
        d1["sma200"] = d1["close"].rolling(200, min_periods=50).mean()
        d1["ibs"] = (d1["close"] - d1["low"]) / (d1["high"] - d1["low"]).replace(0, np.nan)
        eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=_is_norm_spread(sym))
        pm = PositionManager(PositionManagerConfig(f"S11_IBS_{sym}", 11, "backtester", STARTING_EQ), eng)
        days = list(d1.index)
        i = 55
        while i < len(days) - 8:
            a, sm = float(d1["atr"].iloc[i]), float(d1["sma200"].iloc[i])
            if days[i] >= START_UTC and np.isfinite(a) and a > 0 and np.isfinite(sm) and float(d1["close"].iloc[i]) > sm and float(d1["ibs"].iloc[i]) < 0.20:
                entry = float(d1["open"].iloc[i + 1])
                sl_px = entry - 2.5 * a
                x_i, x_px, rsn = min(len(days) - 1, i + 1 + 5), float(d1["close"].iloc[min(len(days) - 1, i + 1 + 5)]), "time_5d"
                for k in range(i + 1, x_i + 1):
                    if float(d1["low"].iloc[k]) <= sl_px: x_px, x_i, rsn = sl_px, k, "sl"; break
                    if k > i + 1 and float(d1["close"].iloc[k]) > float(d1["high"].iloc[k - 1]): x_px, x_i, rsn = float(d1["close"].iloc[k]), k, "prev_hi"; break
                ds = days[i + 1].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    res = eng.execute_trade(sym, 1, entry, x_px, lots, days[i + 1], days[x_i], rsn, sl_px, None, risk_usd_override=ru)
                    pm.log_trade_from_execution(sym, ds, res, er, ru)
                    i = x_i + 1; continue
            i += 1
        all_tr.extend(_in_window(pm.trades))
    return all_tr


# 6. Front-Runner Trio (US100 p10_5, Gold p8_4, Yen p12_6 — 3-stage creator neg-RR trail, Lon/NY 07-19h)
def run_fr(sym: str, sid: str, strat_num: int, label: str, left: int, right: int, cm: float = 1.0) -> list:
    df = _load_2020_2023(sym, 60, sid)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=_is_norm_spread(sym))
    pm = PositionManager(PositionManagerConfig(label, strat_num, "backtester", STARTING_EQ, max_trades_per_day_per_pair=10), eng)
    atr = _atr(df, 14).shift(1).to_numpy()
    lhr = df.index.tz_convert("Europe/London").hour.to_numpy()
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    ph, pl = _causal_pivots(h, l, left, right)
    ahi, alo = [], []
    i, n = 40, len(df)
    while i < n - 3:
        if np.isfinite(ph[i]): ahi.append((float(ph[i]), i))
        if np.isfinite(pl[i]): alo.append((float(pl[i]), i))
        ahi = [(p, ci) for (p, ci) in ahi if (i - ci) <= 140 and h[i] < p]
        alo = [(p, ci) for (p, ci) in alo if (i - ci) <= 140 and l[i] > p]
        ts_n = idxs[i + 1]
        if ts_n < START_UTC: i += 1; continue
        if ts_n >= END_UTC: break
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
            skey, ds = f"{sym}_{ts_n.strftime('%Y-%m-%d_%H')}", ts_n.strftime("%Y-%m-%d")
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
                    if not hit_sw and dr * (fav - lvl) >= 0: hit_sw, st, rsn = True, entry + dr * 0.15 * a, "be"
                    if hit_sw and dr * (peak - lvl) > 0.2 * a:
                        cand = peak - dr * 1.0 * a
                        if dr * (cand - st) > 0: st, rsn = cand, "trail"
                if dr == 1: ahi = [(p, ci) for (p, ci) in ahi if p != lvl]
                else: alo = [(p, ci) for (p, ci) in alo if p != lvl]
                res = eng.execute_trade(sym, dr, entry, x_px, lots, ts_n, idxs[x_i], rsn, sl_px, None, _sp_at(sp, i + 1), _sp_at(sp, x_i), risk_usd_override=ru)
                pm.log_trade_from_execution(skey, ds, res, er, ru)
                i = x_i + 1; continue
        i += 1
    return _in_window(pm.trades)


def run_s12_fr_us100(cm: float = 1.0) -> list:
    return run_fr("US100", "S012", 12, "S12_FR_US100", 10, 5, cm)


def run_s12_fr_gold(cm: float = 1.0) -> list:
    return run_fr("XAUUSD", "S012", 12, "S12_FR_Gold", 8, 4, cm)


def run_s13_fr_yen(cm: float = 1.0) -> list:
    return run_fr("USDJPY", "S013", 13, "S13_FR_Yen", 12, 6, cm)


def _fr_diag(trades1: list, trades2: list) -> dict:
    def _pf(vals: list[float]) -> float:
        gp = sum(v for v in vals if v > 0)
        gl = abs(sum(v for v in vals if v < 0))
        return round(gp / gl, 3) if gl > 0 else (99.0 if gp > 0 else 0.0)

    n = len(trades1)
    nets = [float(t.net_pnl_usd) for t in trades1]
    grosses = [float(t.gross_pnl_usd) for t in trades1]
    spread_c = sum(float(t.spread_cost_usd) for t in trades1)
    slip_c = sum(float(t.slippage_cost_usd) for t in trades1)
    comm_c = sum(float(t.commission_usd) for t in trades1)
    swap_c = sum(float(t.swap_cost_usd) for t in trades1)
    total_c = spread_c + slip_c + comm_c + swap_c
    nets2 = [float(t.net_pnl_usd) for t in trades2]
    rsn_cnt = Counter(str(t.exit_reason) for t in trades1)
    reached_swing = n - rsn_cnt.get("sl_init", 0)
    wins = [v for v in nets if v > 0]
    losses = [abs(v) for v in nets if v < 0]
    wl = round((np.mean(wins) / np.mean(losses)), 2) if (wins and losses) else 0.0
    return {
        "n": n,
        "wr_net_pct": round(float(np.mean([v > 0 for v in nets]) * 100.0), 1) if n else 0.0,
        "wr_gross_pct": round(float(np.mean([v > 0 for v in grosses]) * 100.0), 1) if n else 0.0,
        "pf_gross_0x": _pf(grosses),
        "pf_net_1x": _pf(nets),
        "pf_net_2x": _pf(nets2),
        "wl_ratio": wl,
        "gross_pnl_usd": round(sum(grosses), 2),
        "total_cost_usd": round(total_c, 2),
        "cost_breakdown": {
            "spread": round(spread_c, 2),
            "slippage": round(slip_c, 2),
            "commission": round(comm_c, 2),
            "swap": round(swap_c, 2),
        },
        "net_pnl_1x_usd": round(sum(nets), 2),
        "net_pnl_2x_usd": round(sum(nets2), 2),
        "reached_swing_pct": round(reached_swing / n * 100.0, 1) if n else 0.0,
        "exit_reasons": dict(rsn_cnt),
    }


def _monthly_series(trades: list, months: list[str], scale: float = 1.0) -> pd.Series:
    ser = pd.Series(0.0, index=months)
    for t in trades:
        ym = pd.Timestamp(t.exit_time).strftime("%Y-%m")
        if ym in ser.index:
            ser.loc[ym] += float(t.net_pnl_usd) * scale
    return ser


def _curve_metrics(ser: pd.Series, years: float) -> dict:
    eq = STARTING_EQ + ser.cumsum().to_numpy()
    pk = np.maximum.accumulate(np.insert(eq, 0, STARTING_EQ))[1:]
    pk = np.maximum(pk, STARTING_EQ)
    uw = (eq - pk) / pk * 100.0
    end = float(eq[-1])
    ret = end - STARTING_EQ
    mdd = float(abs(uw.min()))
    cal = (ret / years) / max(mdd, 0.5)
    # Compounded reference
    ceq = float(STARTING_EQ * np.prod(np.maximum(0.01, 1.0 + ser.to_numpy() / STARTING_EQ)))
    return {
        "end_usd": round(end, 2), "ret_pct": round(ret, 1), "comp_end_usd": round(ceq, 2),
        "max_dd_pct": round(mdd, 2), "calmar": round(cal, 2),
        "green_mo_pct": round(float((ser > 0).mean() * 100.0), 1),
        "eq": eq, "uw": uw,
    }


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    months_21_23 = list(pd.period_range("2021-01", "2023-12", freq="M").strftime("%Y-%m"))

    def run_all(cm: float):
        tr = {
            "S01_TokyoCoil":    run_s01_tokyo(cm),
            "S03_Apollo_SMA50": run_s03_apollo(cm),
            "S08_BO43h_US100":  run_s08_us100(cm),
            "S10_OpenMom_Drv":  run_s10_openmom(cm),
            "S11_IBS_3Mkt":     run_s11_ibs_3mkt(cm),
            "S12_FR_US100":     run_s12_fr_us100(cm),
            "S12_FR_Gold":      run_s12_fr_gold(cm),
            "S13_FR_Yen":       run_s13_fr_yen(cm),
        }
        ser = {k: _monthly_series(v, months_21_23, (1.0 / 3.0) if k == "S11_IBS_3Mkt" else 1.0) for k, v in tr.items()}
        return tr, ser

    print("=== RUNNING FROZEN #1 CORE 4, #2 TOP 6 & FRONT-RUNNER TRIO ON 2021–2023 (1× & 2× COST, >=2024 LOCKED) ===", flush=True)
    tr1, s1x = run_all(1.0)
    tr2, s2x = run_all(2.0)
    mdf1 = pd.DataFrame(s1x, index=months_21_23)
    mdf2 = pd.DataFrame(s2x, index=months_21_23)

    print("\n--- FRONT-RUNNER TRAILING-STOP DIAGNOSTIC (2021–2023, 3-Stage Creator Neg-RR Trail, Lon/NY 07–19h) ---")
    fr_diags = {}
    for k in FR_TRIO:
        d = _fr_diag(tr1[k], tr2[k])
        fr_diags[k] = d
        print(
            f"  {k:14s} | n={d['n']:3d} | SwingHit={d['reached_swing_pct']:5.1f}% | "
            f"WR(Grs/Net)={d['wr_gross_pct']:4.1f}%/{d['wr_net_pct']:4.1f}% | WL={d['wl_ratio']:.2f} | "
            f"PF(0x/1x/2x)={d['pf_gross_0x']:.3f}/{d['pf_net_1x']:.3f}/{d['pf_net_2x']:.3f} | "
            f"Grs=${d['gross_pnl_usd']:+6.2f} Cost=${d['total_cost_usd']:5.2f} Net1x=${d['net_pnl_1x_usd']:+6.2f} | "
            f"Exits={d['exit_reasons']}"
        )

    print("\n--- SLEEVE BREAKDOWN (USD Fixed on $100 Start, 1× Cost) ---")
    sleeve_yr = {}
    for c in ALL8:
        y21 = float(mdf1.loc["2021-01":"2021-12", c].sum())
        y22 = float(mdf1.loc["2022-01":"2022-12", c].sum())
        y23 = float(mdf1.loc["2023-01":"2023-12", c].sum())
        tot = y21 + y22 + y23
        m_all = _curve_metrics(mdf1[c], 3.0)
        m2x = _curve_metrics(mdf2[c], 3.0)
        m21 = _curve_metrics(mdf1.loc["2021-01":"2021-12", c], 1.0)
        sleeve_yr[c] = {
            "2021": round(y21, 2), "2022": round(y22, 2), "2023": round(y23, 2),
            "total_21_23": round(tot, 2), "dd_pct": m_all["max_dd_pct"],
            "dd_2021_only_pct": m21["max_dd_pct"],
            "calmar": m_all["calmar"], "end_2x": m2x["end_usd"],
        }
        print(f"  {c:18s} | 2021=${y21:+6.2f} | 2022=${y22:+6.2f} | 2023=${y23:+6.2f} | Tot=${tot:+6.2f} | DD={m_all['max_dd_pct']:5.2f}% | Cal={m_all['calmar']:+.2f} | 2xEnd=${m2x['end_usd']:.2f}")

    # Zero-OOS-lookahead DD map: Book v2 sleeves use FROZEN 2018-2021 DD; new FR_Gold/FR_Yen use 2021-only DD!
    dd_map_ext = dict(FROZEN_2018_2021_DD)
    dd_map_ext["S12_FR_Gold"] = sleeve_yr["S12_FR_Gold"]["dd_2021_only_pct"]
    dd_map_ext["S13_FR_Yen"] = sleeve_yr["S13_FR_Yen"]["dd_2021_only_pct"]

    w_c4 = _inv_dd_weights(CORE4)
    w_t6 = _inv_dd_weights(TOP6)
    w_c4_fr = _inv_dd_weights(CORE4_ALL3FR, dd_map_ext)
    w_a8 = _inv_dd_weights(ALL8, dd_map_ext)

    print("\nWeights (Book v2 sleeves frozen from 2018-2021; FR_Gold/FR_Yen from 2021-only DD):")
    print("  Core 4       :", {k: round(v, 3) for k, v in w_c4.items()})
    print("  Top 6        :", {k: round(v, 3) for k, v in w_t6.items()})
    print("  Core4+All3FR :", {k: round(v, 3) for k, v in w_c4_fr.items()})
    print("  Top6+GY_FR   :", {k: round(v, 3) for k, v in w_a8.items()})

    port_defs = [
        ("#1_Core4_InvDD_1x",      CORE4,        w_c4),
        ("#2_Top6_InvDD_1x",       TOP6,         w_t6),
        ("Core4+All3FR_InvDD",     CORE4_ALL3FR, w_c4_fr),
        ("Top6+GoldYenFR_InvDD",   ALL8,         w_a8),
        ("Core4_Equal_1x",         CORE4,        {k: 1.0 for k in CORE4}),
        ("Top6_Equal_1x",          TOP6,         {k: 1.0 for k in TOP6}),
        ("Core4+All3FR_Equal",     CORE4_ALL3FR, {k: 1.0 for k in CORE4_ALL3FR}),
        ("Top6+GoldYenFR_Equal",   ALL8,         {k: 1.0 for k in ALL8}),
        ("FR_Trio_Equal_1x",       FR_TRIO,      {k: 1.0 for k in FR_TRIO}),
    ]

    print("\n--- PORTFOLIO RESULTS: FULL 2021–2023 (3yr) vs PURE OOS 2022–2023 (2yr) ---")
    summary = {}
    plot_curves = {}
    for lbl, cols, w in port_defs:
        ser1 = sum(mdf1[c] * w[c] for c in cols)
        ser2 = sum(mdf2[c] * w[c] for c in cols)
        m_full = _curve_metrics(ser1, 3.0)
        m_full_2x = _curve_metrics(ser2, 3.0)
        m_oos = _curve_metrics(ser1.loc["2022-01":"2023-12"], 2.0)
        m_oos_2x = _curve_metrics(ser2.loc["2022-01":"2023-12"], 2.0)
        y21 = round(float(ser1.loc["2021-01":"2021-12"].sum()), 2)
        y22 = round(float(ser1.loc["2022-01":"2022-12"].sum()), 2)
        y23 = round(float(ser1.loc["2023-01":"2023-12"].sum()), 2)
        plot_curves[lbl] = (m_full["eq"], m_full["uw"], m_full["end_usd"], m_full["max_dd_pct"], m_full["calmar"])
        summary[lbl] = {
            "2021_pnl": y21, "2022_pnl": y22, "2023_pnl": y23,
            "full_21_23_1x": {k: v for k, v in m_full.items() if k not in ("eq", "uw")},
            "full_21_23_2x": {k: v for k, v in m_full_2x.items() if k not in ("eq", "uw")},
            "pure_oos_22_23_1x": {k: v for k, v in m_oos.items() if k not in ("eq", "uw")},
            "pure_oos_22_23_2x": {k: v for k, v in m_oos_2x.items() if k not in ("eq", "uw")},
        }
        print(f"  {lbl:22s} | 21–23: ${m_full['end_usd']:6.2f} ({m_full['ret_pct']:+5.1f}%, DD={m_full['max_dd_pct']:5.2f}%, Cal={m_full['calmar']:+.2f}, 2x=${m_full_2x['end_usd']:.2f}) | OOS 22–23: ${m_oos['end_usd']:6.2f} (DD={m_oos['max_dd_pct']:5.2f}%, Cal={m_oos['calmar']:+.2f}, 2x=${m_oos_2x['end_usd']:.2f}) | yrs={y21:+.1f}/{y22:+.1f}/{y23:+.1f}")

    # Out-of-sample DD correlation matrix across all 8 sleeves on 2021-2023
    dd_corr = drawdown_correlation_matrix(mdf1[ALL8])
    print("\n--- OUT-OF-SAMPLE DD CORRELATION MATRIX (ALL 8 INCL. FR TRIO, 2021–2023) ---")
    print(dd_corr.round(2).to_string())

    # 4-panel chart
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.2), dpi=150)
    fig.patch.set_facecolor("#0b1120")
    fig.suptitle("#1 Core 4, #2 Top 6 & Front-Runner Trio — 2021–2023 Test ($100 Start, >=2024 Locked)", color="#f8fafc", fontsize=13.5, fontweight="bold", y=0.985)
    for ax in axes.flat:
        ax.set_facecolor("#111827")
        ax.tick_params(colors="#cbd5e1", labelsize=8.5)
        for sp in ax.spines.values(): sp.set_color("#334155")
        ax.grid(alpha=0.15, color="#94a3b8")

    xd = pd.to_datetime([m + "-01" for m in months_21_23])
    oos_line = pd.Timestamp("2022-01-01")
    styles = [
        ("#1_Core4_InvDD_1x",    "#fbbf24", 2.5, "-"),
        ("#2_Top6_InvDD_1x",     "#38bdf8", 2.5, "-"),
        ("Core4+All3FR_InvDD",   "#34d399", 2.0, "--"),
        ("Top6+GoldYenFR_InvDD", "#e879f9", 2.0, "--"),
        ("Top6_Equal_1x",        "#f97316", 1.5, "-."),
        ("FR_Trio_Equal_1x",     "#f43f5e", 1.8, ":"),
    ]
    for lbl, col, lw, ls in styles:
        eq, uw, end, mdd, cal = plot_curves[lbl]
        axes[0, 0].plot(xd, eq, label=f"{lbl} (${end:.0f} | DD -{mdd:.1f}% | Cal {cal:.2f})", color=col, linewidth=lw, linestyle=ls)
        axes[0, 1].plot(xd, uw, label=f"{lbl} (-{mdd:.1f}%)", color=col, linewidth=lw, linestyle=ls)
        if lbl in ("#1_Core4_InvDD_1x", "#2_Top6_InvDD_1x"):
            axes[0, 1].fill_between(xd, uw, 0, color=col, alpha=0.16)

    y0_lo, y0_hi = axes[0, 0].get_ylim()
    y1_lo, y1_hi = axes[0, 1].get_ylim()
    axes[0, 0].axvline(oos_line, color="#f8fafc", linewidth=1.2, linestyle=":")
    axes[0, 0].text(oos_line + pd.Timedelta(days=14), y0_lo + 0.08 * (y0_hi - y0_lo), "← 2021  |  Pure OOS 2022–2023 →", color="#e2e8f0", fontsize=7.6, va="bottom", ha="left", bbox=dict(boxstyle="round,pad=0.22", facecolor="#0f172a", edgecolor="#475569", alpha=0.85))
    axes[0, 1].axvline(oos_line, color="#f8fafc", linewidth=1.2, linestyle=":")
    axes[0, 1].text(oos_line + pd.Timedelta(days=14), y1_lo + 0.06 * (y1_hi - y1_lo), "Pure OOS 2022–2023 →", color="#e2e8f0", fontsize=7.6, va="bottom", ha="left", bbox=dict(boxstyle="round,pad=0.22", facecolor="#0f172a", edgecolor="#475569", alpha=0.85))

    axes[0, 0].axhline(100, color="#64748b", linewidth=0.8, linestyle="--")
    axes[0, 0].set_title("Equity Curves — Frozen 2018–2021 Weights + FR Additions (1× Cost)", color="#f8fafc", fontsize=10.8, pad=8)
    axes[0, 0].set_ylabel("Balance (USD)", color="#cbd5e1")
    axes[0, 0].legend(fontsize=7.2, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", loc="upper left")

    axes[0, 1].set_title("Underwater Drawdown % (2021–2023)", color="#f8fafc", fontsize=10.8, pad=8)
    axes[0, 1].set_ylabel("Drawdown from Peak (%)", color="#cbd5e1")
    axes[0, 1].legend(fontsize=7.4, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", loc="lower left")

    # Panel 3: Yearly grouped bars per sleeve (all 8)
    ax3 = axes[1, 0]
    x = np.arange(len(ALL8))
    bw = 0.25
    ax3.bar(x - bw, [sleeve_yr[c]["2021"] for c in ALL8], width=bw, label="2021", color="#94a3b8")
    ax3.bar(x,      [sleeve_yr[c]["2022"] for c in ALL8], width=bw, label="2022 (OOS)", color="#38bdf8")
    ax3.bar(x + bw, [sleeve_yr[c]["2023"] for c in ALL8], width=bw, label="2023 (OOS)", color="#34d399")
    ax3.axhline(0, color="#64748b", linewidth=0.8)
    ax3.set_xticks(x)
    ax3.set_xticklabels([c.split("_", 1)[1] for c in ALL8], rotation=28, ha="right", fontsize=7.8)
    ax3.set_ylabel("Fixed Net P&L (USD on $100)", color="#cbd5e1")
    ax3.set_title("Sleeve P&L by Year: 2021 vs Pure OOS 2022 & 2023 (Incl. FR Trio)", color="#f8fafc", fontsize=10.8, pad=8)
    ax3.legend(fontsize=8, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0")

    # Panel 4: OOS 2021-2023 DD correlation matrix (all 8)
    ax4 = axes[1, 1]
    mat = dd_corr.to_numpy()
    lbls = [c.split("_", 1)[1] for c in ALL8]
    im = ax4.imshow(mat, vmin=-0.5, vmax=1.0, cmap="RdYlGn_r")
    ax4.set_xticks(range(len(lbls))); ax4.set_yticks(range(len(lbls)))
    ax4.set_xticklabels(lbls, rotation=32, ha="right", fontsize=8.0)
    ax4.set_yticklabels(lbls, fontsize=8.0)
    for r_i in range(len(lbls)):
        for c_i in range(len(lbls)):
            v = mat[r_i, c_i]
            ax4.text(c_i, r_i, f"{v:.2f}", ha="center", va="center", color="#0f172a" if -0.15 < v < 0.65 else "#f8fafc", fontsize=7.4, fontweight="bold")
    ax4.set_title("OOS DD Correlation Matrix — Top 6 + Gold & Yen FR (2021–2023)", color="#f8fafc", fontsize=10.8, pad=8)
    cb = fig.colorbar(im, ax=ax4, fraction=0.046, pad=0.04)
    cb.ax.tick_params(colors="#cbd5e1", labelsize=8)

    plt.tight_layout(rect=[0, 0.01, 1, 0.96])
    fig.savefig(CHART_PATH, facecolor=fig.get_facecolor())
    plt.close(fig)

    end_disp = (END_UTC - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    out = {
        "window": f"{START_UTC.strftime('%Y-%m-%d')} .. {end_disp} (post-lock permanently sealed)",
        "pure_oos_window": f"2022-01-01 .. {end_disp}",
        "frozen_weights_from": "2018-2021 for Book v2 sleeves; 2021-only DD for FR_Gold & FR_Yen (zero OOS 2022-2023 lookahead)",
        "weights_core4": {k: round(v, 4) for k, v in w_c4.items()},
        "weights_top6": {k: round(v, 4) for k, v in w_t6.items()},
        "weights_core4_all3fr": {k: round(v, 4) for k, v in w_c4_fr.items()},
        "weights_all8": {k: round(v, 4) for k, v in w_a8.items()},
        "fr_trailing_stop_diagnostics": fr_diags,
        "sleeves": sleeve_yr,
        "portfolios": summary,
        "dd_corr_2021_2023": dd_corr.round(4).to_dict(),
        "chart_path": str(CHART_PATH),
        "audit": {"passed": bool(rep.passed)},
    }
    REPORT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED: {REPORT_PATH} & {CHART_PATH}", flush=True)


if __name__ == "__main__":
    main()

"""Step 6: ONE-SHOT BLIND HOLDOUT TEST on 2022-2023 (100% FROZEN FROM 2018-2021!).

ZERO tuning, ZERO peeking, ZERO changes after viewing 2022-2023!
>= 2024-01-01 UTC PERMANENTLY SEALED & NEVER TOUCHED (assert_post2023_locked everywhere).
REAL observed spreads enforced everywhere (US100 fallback = 3.07 pts when 2023 ask ends Feb 20).

Frozen Upgrades (chosen STRICTLY on 2018-2021):
  - P_S01_v2: rel_cap=0.65, trend="ema50_d1" (USDJPY M5)
  - P_S03_v2: trend="sma200", trig_k=0.35 (US100 D1)
  - P_S08_v2: hold_h=72, sess="lon_ny", body_min=0.55 (US100 H1)
  - P_S10_v2: body_min=0.60, tp_r=2.0, be_r=1.0 (US100 M15)
  - P_S11_v2: US100 + XAUUSD, exit_m="ibs_75" (D1, 0.5/0.5 risk parity)
  - P_S12_v2: US100 H4, piv=(8,4), sess="all", sl_k=6.0
  - X_FR_US30_H4: US30 H4, piv=(5,3), sess="all"
  - X_S04c_3Mkt: US100(sma200) + BRENTCMDUSD(sma200) + XAUUSD(base) (1/3 each)

Generates:
  1. reports/promax_holdout_2022_2023.json
  2. <artifact_dir>/pro_max_audit_and_upgrades.png
  3. <artifact_dir>/pro_max_books_2018_2023.png
"""

from __future__ import annotations

import json
import sys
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
    POST2021_HARD_LOCK_UTC,
    POST2021_VAL_DIR,
    _standardize_ohlcv,
    assert_post2023_locked,
    load_bars,
    load_post2021_bars,
)
from engine.validation.portfolio_book import drawdown_correlation_matrix

STARTING_EQ = 100.0
DEV_START = pd.Timestamp("2018-01-01 00:00:00", tz="UTC")
DEV_END = pd.Timestamp("2021-12-31 23:59:59", tz="UTC")
HO_START = pd.Timestamp("2022-01-01 00:00:00", tz="UTC")
HO_END = POST2021_HARD_LOCK_UTC  # strictly < 2024-01-01

REPORT_PATH = REPO_ROOT / "reports" / "promax_holdout_2022_2023.json"
CHART1_PATH = ART_DIR / "pro_max_audit_and_upgrades.png"
CHART2_PATH = ART_DIR / "pro_max_books_2018_2023.png"

REAL_SPREAD_FLOOR = {"US100": 3.07, "US30": 2.55, "XAUUSD": 0.32, "USDJPY": 0.009, "EURUSD": 0.00008}
NORM_SYMS = {"US100", "US30", "DAX", "XAUUSD", "XAGUSD", "BRENTCMDUSD"}
_FULL_CACHE: dict[tuple[str, int], pd.DataFrame] = {}


def _load_full_pre2024(sym: str, tf: int, sid: str) -> pd.DataFrame:
    k = (sym, tf)
    if k in _FULL_CACHE:
        return _FULL_CACHE[k]
    pre, _ = load_bars(sym, tf, "pre2023")
    pre = pre[pre.index >= pd.Timestamp("2017-01-01", tz="UTC")].copy()
    if sym.upper() == "US100":
        bid_p = POST2021_VAL_DIR / "usatechidxusd_m5_bid.parquet"
        ask_p = POST2021_VAL_DIR / "usatechidxusd_m5_ask.parquet"
        bid = _standardize_ohlcv(assert_post2023_locked(pd.read_parquet(bid_p), bid_p.name))
        ask = _standardize_ohlcv(assert_post2023_locked(pd.read_parquet(ask_p), ask_p.name))
        v = bid[["open", "high", "low", "close", "volume"]].copy()
        sp = (ask["close"].reindex(v.index) - v["close"]).clip(lower=0.0)
        v["spread"] = sp.where(sp > 0, np.nan)
        if tf > 5:
            agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum", "spread": "median"}
            v = v.resample(f"{tf}min", label="left", closed="left").agg(agg).dropna(subset=["open", "high", "low", "close"])
    else:
        v, _ = load_post2021_bars(sym, tf, "val_2023", strategy_id=sid)
    cols = [c for c in ("open", "high", "low", "close", "volume", "spread") if c in pre.columns and c in v.columns]
    comb = pd.concat([pre[cols], v[cols]]).sort_index()
    comb = comb[~comb.index.duplicated(keep="last")]
    comb = assert_post2023_locked(comb, f"{sym}_{tf}_pre2024")
    _FULL_CACHE[k] = comb
    return comb


def _sp(sp_arr: Optional[np.ndarray], i: int, sym: str) -> Optional[float]:
    if sp_arr is not None:
        v = sp_arr[i]
        if np.isfinite(v) and v > 0:
            return float(v)
    return REAL_SPREAD_FLOOR.get(sym)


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
        if np.all(h[c] >= h[c - left : c]) and np.all(h[c] > h[c + 1 : i + 1]): ph[i] = h[c]
        if np.all(l[c] <= l[c - left : c]) and np.all(l[c] < l[c + 1 : i + 1]): pl[i] = l[c]
    return ph, pl


def _clip(trades: list, start: pd.Timestamp, end: pd.Timestamp, exclusive_end: bool = False) -> list:
    out = []
    for t in trades:
        en, et = pd.Timestamp(t.entry_time), pd.Timestamp(t.exit_time)
        if en.tz is None: en = en.tz_localize("UTC")
        if et.tz is None: et = et.tz_localize("UTC")
        if en >= start and (et < end if exclusive_end else et <= end):
            out.append(t)
    return out


def _trade_metrics(trades: list, scale: float = 1.0, years: float = 2.0) -> dict:
    if not trades:
        return {"n": 0, "wr": 0.0, "pf": 0.0, "net": 0.0, "dd": 0.0, "calmar": -99.0}
    ts = sorted(trades, key=lambda t: t.exit_time)
    eq, pk, mdd, gp, gl, wins = STARTING_EQ, STARTING_EQ, 0.0, 0.0, 0.0, 0
    for t in ts:
        p = float(t.net_pnl_usd) * scale
        if p > 0: gp += p; wins += 1
        else: gl += abs(p)
        eq += p
        if eq > pk: pk = eq
        dd = (pk - eq) / pk * 100.0 if pk > 0 else 100.0
        if dd > mdd: mdd = dd
    net = eq - STARTING_EQ
    pf = gp / gl if gl > 0 else (9.99 if gp > 0 else 0.0)
    cal = ((net / STARTING_EQ) * 100.0 / years) / max(mdd, 0.5)
    return {"n": len(ts), "wr": round(wins / len(ts) * 100.0, 1), "pf": round(pf, 3), "net": round(net, 2), "dd": round(mdd, 2), "calmar": round(cal, 2)}


def _monthly(trades: list, months: list[str], scale: float = 1.0) -> pd.Series:
    ser = pd.Series(0.0, index=months)
    for t in trades:
        ym = pd.Timestamp(t.exit_time).strftime("%Y-%m")
        if ym in ser.index:
            ser.loc[ym] += float(t.net_pnl_usd) * scale
    return ser


def _curve_stats(ser: pd.Series, years: float) -> dict:
    eq = STARTING_EQ + ser.cumsum().to_numpy()
    pk = np.maximum.accumulate(np.insert(eq, 0, STARTING_EQ))[1:]
    pk = np.maximum(pk, STARTING_EQ)
    uw = (eq - pk) / pk * 100.0
    net = float(eq[-1] - STARTING_EQ)
    mdd = float(abs(uw.min()))
    cal = (net / years) / max(mdd, 0.5)
    gp = float(ser[ser > 0].sum())
    gl = float(abs(ser[ser < 0].sum()))
    return {
        "end_usd": round(float(eq[-1]), 2), "ret_pct": round(net, 1),
        "dd_pct": round(mdd, 2), "calmar": round(cal, 2),
        "monthly_pf": round(gp / gl if gl > 0 else 9.99, 2),
        "green_mo_pct": round(float((ser > 0).mean() * 100.0), 1),
        "eq": eq, "uw": uw,
    }


def _inv_dd_w(dd_map: dict[str, float], cols: list[str]) -> dict[str, float]:
    inv = np.array([1.0 / max(dd_map[c], 1.5) for c in cols])
    w = inv / inv.mean()
    return {c: float(w[i]) for i, c in enumerate(cols)}


# ---------------- FULL 2018-2023 CAUSAL RUNNERS ----------------
def r_s01(cm: float, upgraded: bool) -> list:
    df = _load_full_pre2024("USDJPY", 5, "S001")
    ny = df.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    ny["session"] = (ny.index - pd.Timedelta(hours=17)).normalize().tz_localize(None)
    ny["mod"] = ny.index.hour * 60 + ny.index.minute
    d1 = ny.groupby("session").agg(close=("close", "last"))
    d1["ema50"] = d1["close"].ewm(span=50, adjust=False).mean().shift(1)
    d1["prev_c"] = d1["close"].shift(1)
    rel_cap = 0.65 if upgraded else 1.0
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig("S01", 1, "backtester", STARTING_EQ, use_equity_brake=True, brake_n=20, brake_floor_r=-4.0), eng)
    vw: list[float] = []
    for sess, g in ny.groupby("session", sort=True):
        wd = sess.weekday()
        is_box_wd = wd == 6 or (0 <= wd <= 3)
        box = g[(g["mod"] >= 20 * 60) & (g["mod"] <= 22 * 60 + 55)]
        cnt = len(box)
        hi = float(box["high"].max()) if cnt else np.nan
        lo = float(box["low"].min()) if cnt else np.nan
        w = hi - lo if cnt else 0.0
        bv = is_box_wd and cnt >= 30 and w >= 0.02
        rw = (w / float(np.median(vw[-20:]))) if (len(vw) >= 10 and np.median(vw[-20:]) > 0) else -1.0
        if bv and sess >= pd.Timestamp("2018-01-01") and 0 < rw < rel_cap:
            td = sess.strftime("%Y-%m-%d")
            win = g[(g["mod"] >= 23 * 60) | (g["mod"] < 12 * 60)]
            dr, e_ts, e_px, st_px, e_sp = 0, None, 0.0, 0.0, None
            drow = d1.loc[sess] if sess in d1.index else None
            for _, (ts_ny, row) in enumerate(win.iterrows()):
                mk = int(row["mod"])
                if dr == 0:
                    if not (mk >= 23 * 60 or mk < 3 * 60): break
                    hu, hd = row["high"] >= hi + 0.001, row["low"] <= lo - 0.001
                    if hu and hd: break
                    cand = 1 if hu else (-1 if hd else 0)
                    if cand == 0: continue
                    if upgraded and drow is not None and np.isfinite(drow["ema50"]) and cand * (drow["prev_c"] - drow["ema50"]) < 0: break
                    dr = cand
                    e_px = max(float(row["open"]), hi + 0.001) if dr == 1 else min(float(row["open"]), lo - 0.001)
                    st_px = lo if dr == 1 else hi
                    e_ts = ts_ny.tz_convert("UTC")
                    e_sp = float(row["spread"]) if ("spread" in row and pd.notna(row["spread"]) and row["spread"] > 0) else REAL_SPREAD_FLOOR["USDJPY"]
                    hit = eng.resolve_bar_exit(dr, float(row["open"]), float(row["high"]), float(row["low"]), st_px, None)
                    if hit is not None:
                        lots, ru, er = pm.calculate_position_size("USDJPY", e_px, st_px, 0.01)
                        if lots > 0 and pm.request_signal_slot("USDJPY", td):
                            pm.log_trade_from_execution("USDJPY", td, eng.execute_trade("USDJPY", dr, e_px, hit[0], lots, e_ts, e_ts, hit[1], st_px, None, e_sp, e_sp, risk_usd_override=ru), er, ru)
                        dr = 99; break
                else:
                    hit = eng.resolve_bar_exit(dr, float(row["open"]), float(row["high"]), float(row["low"]), st_px, None)
                    if hit is not None:
                        xsp = float(row["spread"]) if ("spread" in row and pd.notna(row["spread"]) and row["spread"] > 0) else REAL_SPREAD_FLOOR["USDJPY"]
                        lots, ru, er = pm.calculate_position_size("USDJPY", e_px, st_px, 0.01)
                        if lots > 0 and pm.request_signal_slot("USDJPY", td):
                            pm.log_trade_from_execution("USDJPY", td, eng.execute_trade("USDJPY", dr, e_px, hit[0], lots, e_ts, ts_ny.tz_convert("UTC"), hit[1], st_px, None, e_sp, xsp, risk_usd_override=ru), er, ru)
                        dr = 99; break
            if dr in (1, -1):
                nb = g[(g["mod"] >= 12 * 60) & (g["mod"] < 17 * 60)]
                if len(nb):
                    x_ts, x_px = nb.index[0].tz_convert("UTC"), float(nb["open"].iloc[0])
                    xsp = float(nb["spread"].iloc[0]) if ("spread" in nb.columns and pd.notna(nb["spread"].iloc[0]) and nb["spread"].iloc[0] > 0) else REAL_SPREAD_FLOOR["USDJPY"]
                else:
                    x_ts, x_px, xsp = win.index[-1].tz_convert("UTC"), float(win["close"].iloc[-1]), REAL_SPREAD_FLOOR["USDJPY"]
                lots, ru, er = pm.calculate_position_size("USDJPY", e_px, st_px, 0.01)
                if lots > 0 and pm.request_signal_slot("USDJPY", td):
                    pm.log_trade_from_execution("USDJPY", td, eng.execute_trade("USDJPY", dr, e_px, x_px, lots, e_ts, x_ts, "time_noon", st_px, None, e_sp, xsp, risk_usd_override=ru), er, ru)
        if bv: vw.append(w)
    return pm.trades


def r_s03(cm: float, upgraded: bool) -> list:
    df = _load_full_pre2024("US100", 15, "S003")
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
    d1["sma"] = d1["close"].rolling(200 if upgraded else 50, min_periods=80 if upgraded else 50).mean().shift(1)
    trig_k = 0.35 if upgraded else 0.54
    sp_arr = d1["sp"].to_numpy()
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig("S03", 3, "backtester", STARTING_EQ), eng)
    days = list(d1.index)
    i = 55
    while i < len(days) - 2:
        nd, sm = float(d1["nd"].iloc[i]), float(d1["sma"].iloc[i])
        if days[i] >= pd.Timestamp("2018-01-01") and np.isfinite(nd) and nd > 0 and np.isfinite(sm) and float(d1["close"].iloc[i]) >= sm and float(d1["close"].iloc[i]) < float(d1["open"].iloc[i]):
            trig = float(d1["close"].iloc[i]) + trig_k * nd
            if float(d1["high"].iloc[i + 1]) >= trig:
                entry = max(float(d1["open"].iloc[i + 1]), trig)
                sl_px, tp_px = entry - 2.60 * nd, entry + 2.45 * nd
                x_i, x_px, rsn = min(len(days) - 1, i + 1 + 10), float(d1["close"].iloc[min(len(days) - 1, i + 1 + 10)]), "time_10d"
                for k in range(i + 1, x_i + 1):
                    hit = eng.resolve_bar_exit(1, float(d1["open"].iloc[k]), float(d1["high"].iloc[k]), float(d1["low"].iloc[k]), sl_px, tp_px)
                    if hit is not None: x_px, rsn, x_i = hit[0], hit[1], k; break
                    if k > i + 1 and float(d1["close"].iloc[k - 1]) > float(d1["open"].iloc[k - 1]):
                        ext = float(d1["close"].iloc[k - 1]) - trig_k * nd
                        if float(d1["low"].iloc[k]) <= ext: x_px, rsn, x_i = min(float(d1["open"].iloc[k]), ext), "green_exit", k; break
                ds = days[i + 1].strftime("%Y-%m-%d")
                if pm.request_signal_slot("US100", ds):
                    lots, ru, er = pm.calculate_position_size("US100", entry, sl_px, 0.01)
                    pm.log_trade_from_execution("US100", ds, eng.execute_trade("US100", 1, entry, x_px, lots, pd.Timestamp(days[i + 1], tz="UTC") + pd.Timedelta(hours=14), pd.Timestamp(days[x_i], tz="UTC") + pd.Timedelta(hours=21), rsn, sl_px, tp_px, _sp(sp_arr, i + 1, "US100"), _sp(sp_arr, x_i, "US100"), risk_usd_override=ru), er, ru)
                    i = x_i + 1; continue
        i += 1
    return pm.trades


def r_s08(cm: float, upgraded: bool) -> list:
    df = _load_full_pre2024("US100", 60, "S008")
    a_s = _atr(df, 20).shift(1)
    ua = (df["close"].rolling(20).mean().shift(1) + 2.2 * a_s).to_numpy()
    a = a_s.to_numpy()
    lhr = df.index.tz_convert("Europe/London").hour.to_numpy()
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    hold_h = 72 if upgraded else 43
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig("S08", 8, "backtester", STARTING_EQ), eng)
    i, n = 40, len(df)
    while i < n - 3:
        ts_n = idxs[i + 1]
        if ts_n >= DEV_START and ts_n < HO_END and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(ua[i]) and c[i - 1] <= ua[i - 1] and c[i] > ua[i]:
            ok = True
            if upgraded:
                if not (7 <= lhr[i] <= 19): ok = False
                rb = h[i] - l[i]
                if rb <= 0 or (c[i] - op[i]) / rb < 0.55: ok = False
            if ok:
                entry, sl_px = float(op[i + 1]), float(op[i + 1]) - 2.5 * float(a[i])
                x_i, x_px, rsn = min(n - 1, i + 1 + hold_h), float(c[min(n - 1, i + 1 + hold_h)]), f"time_{hold_h}h"
                for k in range(i + 1, x_i + 1):
                    hit = eng.resolve_bar_exit(1, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None: x_px, rsn, x_i = hit[0], hit[1], k; break
                ds = ts_n.strftime("%Y-%m-%d")
                if pm.request_signal_slot("US100", ds):
                    lots, ru, er = pm.calculate_position_size("US100", entry, sl_px, 0.01)
                    pm.log_trade_from_execution("US100", ds, eng.execute_trade("US100", 1, entry, x_px, lots, ts_n, idxs[x_i], rsn, sl_px, None, _sp(sp, i + 1, "US100"), _sp(sp, x_i, "US100"), risk_usd_override=ru), er, ru)
                    i = x_i + 1; continue
        i += 1
    return pm.trades


def r_s10(cm: float, upgraded: bool) -> list:
    df = _load_full_pre2024("US100", 15, "S010")
    ny = df.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    ny["day"] = ny.index.normalize().tz_localize(None)
    ny["mod"] = ny.index.hour * 60 + ny.index.minute
    sm, em, fm = 9 * 60 + 30, 10 * 60, 16 * 60
    bmin = 0.60 if upgraded else 0.70
    tp_r = 2.0 if upgraded else None
    be_r = 1.0 if upgraded else None
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig("S10", 10, "backtester", STARTING_EQ), eng)
    hist: list[float] = []
    for d, g in ny.groupby("day", sort=True):
        mo = g[(g["mod"] >= sm) & (g["mod"] < em)]
        af = g[(g["mod"] >= em) & (g["mod"] <= fm)]
        if len(mo) < 2 or len(af) < 4: continue
        mv = float(mo["close"].iloc[-1] - mo["open"].iloc[0])
        rng = float(mo["high"].max() - mo["low"].min())
        if d >= pd.Timestamp("2018-01-01") and len(hist) >= 20 and rng > 0:
            sd = float(np.std(hist[-20:], ddof=1))
            if sd > 0 and 1.2 <= (abs(mv) / sd) <= 3.0 and (abs(mv) / rng >= bmin):
                dr = 1 if mv > 0 else -1
                entry = float(af["open"].iloc[0])
                sl_px = entry - dr * rng
                tp_px = (entry + dr * tp_r * rng) if tp_r else None
                st_cur, be_done = sl_px, False
                x_px, t_out, rsn = float(af["close"].iloc[-1]), af.index[-1].tz_convert("UTC"), "eod"
                xsp_r = af["spread"].iloc[-1] if "spread" in af.columns else np.nan
                for ts2, r2 in af.iterrows():
                    hit = eng.resolve_bar_exit(dr, float(r2["open"]), float(r2["high"]), float(r2["low"]), st_cur, tp_px)
                    if hit is not None:
                        x_px, rsn, t_out = hit[0], ("be" if be_done and hit[1] == "sl" else hit[1]), ts2.tz_convert("UTC")
                        xsp_r = r2["spread"] if "spread" in r2 else np.nan
                        break
                    if be_r and not be_done:
                        fav = float(r2["high"]) if dr == 1 else float(r2["low"])
                        if dr * (fav - entry) >= be_r * rng: st_cur, be_done = entry + dr * 0.05 * rng, True
                ds = d.strftime("%Y-%m-%d")
                if pm.request_signal_slot("US100", ds):
                    sp0 = float(af["spread"].iloc[0]) if ("spread" in af.columns and pd.notna(af["spread"].iloc[0]) and af["spread"].iloc[0] > 0) else REAL_SPREAD_FLOOR["US100"]
                    spx = float(xsp_r) if (pd.notna(xsp_r) and xsp_r > 0) else REAL_SPREAD_FLOOR["US100"]
                    lots, ru, er = pm.calculate_position_size("US100", entry, sl_px, 0.01)
                    pm.log_trade_from_execution("US100", ds, eng.execute_trade("US100", dr, entry, x_px, lots, af.index[0].tz_convert("UTC"), t_out, rsn, sl_px, tp_px, sp0, spx, risk_usd_override=ru), er, ru)
        hist.append(mv)
    return pm.trades


def r_s11(cm: float, syms: tuple[str, ...], exit_m: str) -> list:
    out = []
    for sym in syms:
        df = _load_full_pre2024(sym, 60, "S011")
        d1 = df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        d1["bc"] = df["close"].resample("1D").count().reindex(d1.index).fillna(0)
        d1["sp"] = df["spread"].resample("1D").median().reindex(d1.index) if "spread" in df.columns else np.nan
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
            if days[i] >= DEV_START and np.isfinite(a) and a > 0 and np.isfinite(sm) and float(d1["close"].iloc[i]) > sm and float(d1["ibs"].iloc[i]) < 0.20:
                entry = float(d1["open"].iloc[i + 1])
                sl_px = entry - 2.5 * a
                x_i, x_px, rsn = min(len(days) - 1, i + 1 + 5), float(d1["close"].iloc[min(len(days) - 1, i + 1 + 5)]), "time_5d"
                for k in range(i + 1, x_i + 1):
                    hit = eng.resolve_bar_exit(1, float(d1["open"].iloc[k]), float(d1["high"].iloc[k]), float(d1["low"].iloc[k]), sl_px, None)
                    if hit is not None: x_px, x_i, rsn = hit[0], k, hit[1]; break
                    if k > i + 1:
                        if exit_m == "prev_hi" and float(d1["close"].iloc[k]) > float(d1["high"].iloc[k - 1]): x_px, x_i, rsn = float(d1["close"].iloc[k]), k, "prev_hi"; break
                        if exit_m == "ibs_75" and float(d1["ibs"].iloc[k]) > 0.75: x_px, x_i, rsn = float(d1["close"].iloc[k]), k, "ibs_75"; break
                ds = days[i + 1].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, 1, entry, x_px, lots, days[i + 1], days[x_i], rsn, sl_px, None, _sp(sp_arr, i + 1, sym), _sp(sp_arr, x_i, sym), risk_usd_override=ru), er, ru)
                    i = x_i + 1; continue
            i += 1
        out.extend(pm.trades)
    return out


def r_s12(sym: str, cm: float, tf: int, piv: tuple[int, int], sess: str, sl_k: float) -> list:
    df = _load_full_pre2024(sym, tf, "S012")
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"S12_{sym}", 12, "backtester", STARTING_EQ, max_trades_per_day_per_pair=10), eng)
    atr = _atr(df, 14).shift(1).to_numpy()
    lhr = df.index.tz_convert("Europe/London").hour.to_numpy()
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    ph, pl = _causal_pivots(h, l, piv[0], piv[1])
    ahi, alo = [], []
    i, n = 45, len(df)
    while i < n - 3:
        if np.isfinite(ph[i]): ahi.append((float(ph[i]), i))
        if np.isfinite(pl[i]): alo.append((float(pl[i]), i))
        ahi = [(p, ci) for (p, ci) in ahi if (i - ci) <= 140 and h[i] < p]
        alo = [(p, ci) for (p, ci) in alo if (i - ci) <= 140 and l[i] > p]
        ts_n = idxs[i + 1]
        if ts_n < DEV_START: i += 1; continue
        if ts_n >= HO_END: break
        a = float(atr[i])
        if not (np.isfinite(a) and a > 0): i += 1; continue
        if sess == "lon_ny" and not (7 <= lhr[i] <= 19): i += 1; continue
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
            sl_px = entry - dr * sl_k * a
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
                pm.log_trade_from_execution(skey, ds, eng.execute_trade(sym, dr, entry, x_px, lots, ts_n, idxs[x_i], rsn, sl_px, None, _sp(sp, i + 1, sym), _sp(sp, x_i, sym), risk_usd_override=ru), er, ru)
                i = x_i + 1; continue
        i += 1
    return pm.trades


def r_s04c_3mkt(cm: float) -> list:
    out = []
    for sym, trend_col in (("US100", "sma200"), ("BRENTCMDUSD", "sma200"), ("XAUUSD", "sma50")):
        df = _load_full_pre2024(sym, 60, "S003")  # daily OHLCV (authorized pre2024 slice)
        d1 = df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        d1["bc"] = df["close"].resample("1D").count().reindex(d1.index).fillna(0)
        d1["sp"] = df["spread"].resample("1D").median().reindex(d1.index) if "spread" in df.columns else np.nan
        d1 = d1[d1["bc"] >= 4].copy()
        tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()], axis=1).max(axis=1)
        d1["atr"] = tr.rolling(14).mean().shift(1)
        d1["sma50"] = d1["close"].rolling(50, min_periods=50).mean()
        d1["sma200"] = d1["close"].rolling(200, min_periods=80).mean()
        d1["lo5"] = d1["low"].rolling(5).min().shift(1)
        d1["sma5"] = d1["close"].rolling(5).mean()
        sp_arr = d1["sp"].to_numpy()
        eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
        pm = PositionManager(PositionManagerConfig(f"S04c_{sym}", 4, "backtester", STARTING_EQ), eng)
        days = list(d1.index)
        i = 55
        while i < len(days) - 10:
            a, sm, lv = float(d1["atr"].iloc[i]), float(d1[trend_col].iloc[i]), float(d1["lo5"].iloc[i])
            if days[i] >= DEV_START and np.isfinite(a) and a > 0 and np.isfinite(sm) and np.isfinite(lv) and float(d1["close"].iloc[i]) > sm and float(d1["close"].iloc[i]) < lv:
                entry = float(d1["open"].iloc[i + 1])
                sl_px = entry - 2.5 * a
                x_i, x_px, rsn = min(len(days) - 1, i + 1 + 8), float(d1["close"].iloc[min(len(days) - 1, i + 1 + 8)]), "time_8d"
                for k in range(i + 1, x_i + 1):
                    hit = eng.resolve_bar_exit(1, float(d1["open"].iloc[k]), float(d1["high"].iloc[k]), float(d1["low"].iloc[k]), sl_px, None)
                    if hit is not None: x_px, x_i, rsn = hit[0], k, hit[1]; break
                    if k > i + 1 and float(d1["close"].iloc[k]) > float(d1["sma5"].iloc[k]): x_px, x_i, rsn = float(d1["close"].iloc[k]), k, "sma5"; break
                ds = days[i + 1].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, 1, entry, x_px, lots, days[i + 1], days[x_i], rsn, sl_px, None, _sp(sp_arr, i + 1, sym), _sp(sp_arr, x_i, sym), risk_usd_override=ru), er, ru)
                    i = x_i + 1; continue
            i += 1
        out.extend(pm.trades)
    return out


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    months_all = list(pd.period_range("2018-01", "2023-12", freq="M").strftime("%Y-%m"))
    months_dev = list(pd.period_range("2018-01", "2021-12", freq="M").strftime("%Y-%m"))
    months_ho = list(pd.period_range("2022-01", "2023-12", freq="M").strftime("%Y-%m"))

    def run_set(cm: float):
        return {
            "B_S01": (r_s01(cm, False), 1.0),
            "B_S03": (r_s03(cm, False), 1.0),
            "B_S08": (r_s08(cm, False), 1.0),
            "B_S10": (r_s10(cm, False), 1.0),
            "B_S11": (r_s11(cm, ("US100", "EURGBP", "BRENTCMDUSD"), "prev_hi"), 1.0 / 3.0),
            "B_S12": (r_s12("US100", cm, 60, (10, 5), "lon_ny", 4.5), 1.0),
            "P_S01": (r_s01(cm, True), 1.0),
            "P_S03": (r_s03(cm, True), 1.0),
            "P_S08": (r_s08(cm, True), 1.0),
            "P_S10": (r_s10(cm, True), 1.0),
            "P_S11": (r_s11(cm, ("US100", "XAUUSD"), "ibs_75"), 0.5),
            "P_S12": (r_s12("US100", cm, 240, (8, 4), "all", 6.0), 1.0),
            "X_FR_US30": (r_s12("US30", cm, 240, (5, 3), "all", 4.5), 1.0),
            "X_S04c_3Mkt": (r_s04c_3mkt(cm), 1.0 / 3.0),
        }

    print("=== RUNNING ONE-SHOT FROZEN 2018–2021 DEV vs 2022–2023 BLIND HOLDOUT (REAL SPREADS, >=2024 LOCKED) ===", flush=True)
    tr1 = run_set(1.0)
    tr2 = run_set(2.0)

    mdf1 = pd.DataFrame({k: _monthly(v[0], months_all, v[1]) for k, v in tr1.items()}, index=months_all)
    mdf2 = pd.DataFrame({k: _monthly(v[0], months_all, v[1]) for k, v in tr2.items()}, index=months_all)

    print("\n--- SLEEVE-BY-SLEEVE: 2018–2021 DEV vs 2022–2023 BLIND HOLDOUT (REAL SPREADS, $100 START) ---")
    sleeve_cmp = {}
    for k, (ts1, sc) in tr1.items():
        ts2 = tr2[k][0]
        d1 = _trade_metrics(_clip(ts1, DEV_START, DEV_END), sc, 4.0)
        d2 = _trade_metrics(_clip(ts2, DEV_START, DEV_END), sc, 4.0)
        h1 = _trade_metrics(_clip(ts1, HO_START, HO_END, True), sc, 2.0)
        h2 = _trade_metrics(_clip(ts2, HO_START, HO_END, True), sc, 2.0)
        sleeve_cmp[k] = {"dev_1x": d1, "dev_2x_pf": d2["pf"], "ho_1x": h1, "ho_2x_pf": h2["pf"], "ho_2x_net": h2["net"]}
        print(
            f"  {k:12s} | DEV: n={d1['n']:3d} PF={d1['pf']:.3f} (2x={d2['pf']:.3f}) Net=${d1['net']:+6.2f} DD={d1['dd']:5.2f}% Cal={d1['calmar']:+5.2f} "
            f"| HOLDOUT 22–23: n={h1['n']:3d} PF={h1['pf']:.3f} (2x={h2['pf']:.3f}) Net=${h1['net']:+6.2f} DD={h1['dd']:5.2f}% Cal={h1['calmar']:+5.2f}",
            flush=True,
        )

    # STRICTLY compute Inv-DD weights from 2018-2021 DEV monthly curves ONLY (zero holdout lookahead!)
    dev_dd_map = {k: _curve_stats(mdf1.loc[months_dev, k], 4.0)["dd_pct"] for k in mdf1.columns}

    book_defs = {
        "BASE_Core4_RealSp": ["B_S01", "B_S03", "B_S10", "B_S11"],
        "BASE_Top6_RealSp":  ["B_S01", "B_S03", "B_S08", "B_S10", "B_S11", "B_S12"],
        "PROMAX_Core4_v2":   ["P_S01", "P_S03", "P_S10", "P_S11"],
        "PROMAX_Top6_v2":    ["P_S01", "P_S03", "P_S08", "P_S10", "P_S11", "P_S12"],
        "PROMAX_Best_8_v3":  ["P_S01", "P_S03", "P_S08", "P_S10", "P_S11", "P_S12", "X_FR_US30", "X_S04c_3Mkt"],
    }

    print("\n--- PORTFOLIO RESULTS: 2018–2021 DEV (Frozen Weights) vs 2022–2023 BLIND HOLDOUT ---")
    book_res = {}
    plot_eq = {}
    for bn, cols in book_defs.items():
        w = _inv_dd_w(dev_dd_map, cols)
        si1 = sum(mdf1[c] * w[c] for c in cols)
        si2 = sum(mdf2[c] * w[c] for c in cols)
        se1 = sum(mdf1[c] for c in cols)
        se2 = sum(mdf2[c] for c in cols)
        d_i1 = _curve_stats(si1.loc[months_dev], 4.0)
        h_i1 = _curve_stats(si1.loc[months_ho], 2.0)
        h_i2 = _curve_stats(si2.loc[months_ho], 2.0)
        a_i1 = _curve_stats(si1, 6.0)
        a_i2 = _curve_stats(si2, 6.0)
        d_e1 = _curve_stats(se1.loc[months_dev], 4.0)
        h_e1 = _curve_stats(se1.loc[months_ho], 2.0)
        h_e2 = _curve_stats(se2.loc[months_ho], 2.0)
        y22 = round(float(si1.loc["2022-01":"2022-12"].sum()), 2)
        y23 = round(float(si1.loc["2023-01":"2023-12"].sum()), 2)
        plot_eq[bn] = (a_i1["eq"], a_i1["uw"], d_i1["calmar"], h_i1["calmar"], h_i1["end_usd"], h_i1["dd_pct"])
        book_res[bn] = {
            "weights_frozen_dev": {k: round(v, 4) for k, v in w.items()},
            "dev_invdd_1x": {k: v for k, v in d_i1.items() if k not in ("eq", "uw")},
            "ho_invdd_1x": {k: v for k, v in h_i1.items() if k not in ("eq", "uw")},
            "ho_invdd_2x": {k: v for k, v in h_i2.items() if k not in ("eq", "uw")},
            "full_6yr_invdd_1x": {k: v for k, v in a_i1.items() if k not in ("eq", "uw")},
            "full_6yr_invdd_2x": {k: v for k, v in a_i2.items() if k not in ("eq", "uw")},
            "ho_2022_pnl": y22, "ho_2023_pnl": y23,
            "dev_eq_1x": {k: v for k, v in d_e1.items() if k not in ("eq", "uw")},
            "ho_eq_1x": {k: v for k, v in h_e1.items() if k not in ("eq", "uw")},
            "ho_eq_2x": {k: v for k, v in h_e2.items() if k not in ("eq", "uw")},
        }
        print(
            f"  {bn:18s} | DEV InvDD: ${d_i1['end_usd']:6.2f} (DD={d_i1['dd_pct']:4.2f}%, Cal={d_i1['calmar']:5.2f}) "
            f"| HO 22–23 InvDD: ${h_i1['end_usd']:6.2f} (DD={h_i1['dd_pct']:4.2f}%, Cal={h_i1['calmar']:+5.2f}, mPF={h_i1['monthly_pf']:4.2f}, 2x=${h_i2['end_usd']:6.2f}, 22/23={y22:+.1f}/{y23:+.1f}) "
            f"| HO Eq: ${h_e1['end_usd']:6.2f} (DD={h_e1['dd_pct']:4.2f}%, Cal={h_e1['calmar']:+5.2f}, 2x=${h_e2['end_usd']:6.2f})",
            flush=True,
        )

    # Holdout 2022-2023 DD correlation matrix for Best 8 v3
    best8_cols = book_defs["PROMAX_Best_8_v3"]
    ho_dd_corr = drawdown_correlation_matrix(mdf1.loc[months_ho, best8_cols])
    print("\n--- BLIND HOLDOUT 2022–2023 DD CORRELATION MATRIX (PROMAX Best 8 v3) ---")
    print(ho_dd_corr.round(2).to_string())

    # ------------------------------------------------------------------
    # CHART 1: Sleeve-by-Sleeve Audit & Upgrade (PF + Calmar: DEV vs HO!)
    # ------------------------------------------------------------------
    fig1, axes = plt.subplots(1, 2, figsize=(15.6, 6.2), dpi=150)
    fig1.patch.set_facecolor("#0b1120")
    fig1.suptitle("PRO MAX Sleeve Upgrades vs Leak-Fixed Real-Spread Baselines (2018–2021 Dev → 2022–2023 Holdout)", color="#f8fafc", fontsize=12.5, fontweight="bold", y=0.98)
    for ax in axes:
        ax.set_facecolor("#111827")
        ax.tick_params(colors="#cbd5e1", labelsize=8.5)
        for sp in ax.spines.values(): sp.set_color("#334155")
        ax.grid(alpha=0.15, color="#94a3b8", axis="y")

    pairs = [("S01", "B_S01", "P_S01"), ("S03", "B_S03", "P_S03"), ("S08", "B_S08", "P_S08"), ("S10", "B_S10", "P_S10"), ("S11", "B_S11", "P_S11"), ("S12", "B_S12", "P_S12")]
    x = np.arange(len(pairs))
    bw = 0.20
    axes[0].bar(x - 1.5*bw, [sleeve_cmp[b]["dev_1x"]["pf"] for _, b, _ in pairs], width=bw, label="Base DEV 18–21", color="#64748b")
    axes[0].bar(x - 0.5*bw, [sleeve_cmp[p]["dev_1x"]["pf"] for _, _, p in pairs], width=bw, label="PROMAX DEV 18–21", color="#38bdf8")
    axes[0].bar(x + 0.5*bw, [sleeve_cmp[b]["ho_1x"]["pf"] for _, b, _ in pairs], width=bw, label="Base HO 22–23", color="#f97316")
    axes[0].bar(x + 1.5*bw, [sleeve_cmp[p]["ho_1x"]["pf"] for _, _, p in pairs], width=bw, label="PROMAX HO 22–23", color="#34d399")
    axes[0].axhline(1.0, color="#f43f5e", linestyle="--", linewidth=1.0)
    axes[0].set_xticks(x); axes[0].set_xticklabels([l for l, _, _ in pairs], fontsize=9)
    axes[0].set_ylabel("Profit Factor (1× Real Spread)", color="#cbd5e1")
    axes[0].set_title("Profit Factor: Baseline vs PRO MAX (DEV vs Blind HO)", color="#f8fafc", fontsize=10.8, pad=8)
    axes[0].legend(fontsize=7.6, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0")

    axes[1].bar(x - 1.5*bw, [sleeve_cmp[b]["dev_1x"]["calmar"] for _, b, _ in pairs], width=bw, label="Base DEV 18–21", color="#64748b")
    axes[1].bar(x - 0.5*bw, [sleeve_cmp[p]["dev_1x"]["calmar"] for _, _, p in pairs], width=bw, label="PROMAX DEV 18–21", color="#38bdf8")
    axes[1].bar(x + 0.5*bw, [sleeve_cmp[b]["ho_1x"]["calmar"] for _, b, _ in pairs], width=bw, label="Base HO 22–23", color="#f97316")
    axes[1].bar(x + 1.5*bw, [sleeve_cmp[p]["ho_1x"]["calmar"] for _, _, p in pairs], width=bw, label="PROMAX HO 22–23", color="#34d399")
    axes[1].axhline(0.0, color="#94a3b8", linestyle="-", linewidth=0.8)
    axes[1].set_xticks(x); axes[1].set_xticklabels([l for l, _, _ in pairs], fontsize=9)
    axes[1].set_ylabel("Calmar Ratio (AnnRet / MaxDD)", color="#cbd5e1")
    axes[1].set_title("Calmar Ratio: Baseline vs PRO MAX (DEV vs Blind HO)", color="#f8fafc", fontsize=10.8, pad=8)
    axes[1].legend(fontsize=7.6, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0")

    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    fig1.savefig(CHART1_PATH, facecolor=fig1.get_facecolor())
    plt.close(fig1)

    # ------------------------------------------------------------------
    # CHART 2: 6-Year Equity, Underwater DD, Holdout Bars & DD Corr
    # ------------------------------------------------------------------
    fig2, axes = plt.subplots(2, 2, figsize=(16.5, 11.0), dpi=150)
    fig2.patch.set_facecolor("#0b1120")
    fig2.suptitle("Frozen PRO MAX Books vs Real-Spread Baselines — 2018–2021 Dev → 2022–2023 Blind Holdout ($100 Start, >=2024 Locked)", color="#f8fafc", fontsize=13.0, fontweight="bold", y=0.985)
    for ax in axes.flat:
        ax.set_facecolor("#111827")
        ax.tick_params(colors="#cbd5e1", labelsize=8.3)
        for sp in ax.spines.values(): sp.set_color("#334155")
        ax.grid(alpha=0.15, color="#94a3b8")

    xd = pd.to_datetime([m + "-01" for m in months_all])
    split_dt = pd.Timestamp("2022-01-01")
    styles = [
        ("BASE_Core4_RealSp", "#94a3b8", 1.8, ":"),
        ("BASE_Top6_RealSp",  "#f97316", 1.8, "--"),
        ("PROMAX_Core4_v2",   "#fbbf24", 2.4, "-"),
        ("PROMAX_Top6_v2",    "#38bdf8", 2.5, "-"),
        ("PROMAX_Best_8_v3",  "#34d399", 2.6, "-"),
    ]
    for bn, col, lw, ls in styles:
        eq, uw, dcal, hcal, hend, hdd = plot_eq[bn]
        axes[0, 0].plot(xd, eq, label=f"{bn} (DevC {dcal:.1f} | HO ${hend:.0f}, C {hcal:+.1f})", color=col, linewidth=lw, linestyle=ls)
        axes[0, 1].plot(xd, uw, label=f"{bn} (Max {uw.min():.1f}%)", color=col, linewidth=lw, linestyle=ls)
        if bn in ("PROMAX_Best_8_v3", "BASE_Top6_RealSp"):
            axes[0, 1].fill_between(xd, uw, 0, color=col, alpha=0.15)

    y0l, y0h = axes[0, 0].get_ylim()
    y1l, y1h = axes[0, 1].get_ylim()
    axes[0, 0].axvline(split_dt, color="#f8fafc", linewidth=1.2, linestyle=":")
    axes[0, 0].text(split_dt + pd.Timedelta(days=20), y0l + 0.06 * (y0h - y0l), "← 2018–21 Dev | Blind HO 2022–23 →", color="#e2e8f0", fontsize=7.6, bbox=dict(boxstyle="round,pad=0.2", facecolor="#0f172a", edgecolor="#475569", alpha=0.88))
    axes[0, 1].axvline(split_dt, color="#f8fafc", linewidth=1.2, linestyle=":")
    axes[0, 1].text(split_dt + pd.Timedelta(days=20), y1l + 0.07 * (y1h - y1l), "Blind HO 2022–23 →", color="#e2e8f0", fontsize=7.6, bbox=dict(boxstyle="round,pad=0.2", facecolor="#0f172a", edgecolor="#475569", alpha=0.88))
    axes[0, 0].axhline(100, color="#64748b", linewidth=0.8, linestyle="--")
    axes[0, 0].set_title("6-Year Equity Curves (Frozen 2018–2021 Inv-DD Weights, 1× RealSp)", color="#f8fafc", fontsize=10.8, pad=8)
    axes[0, 0].set_ylabel("Balance (USD)", color="#cbd5e1")
    axes[0, 0].legend(fontsize=7.2, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", loc="upper left")
    axes[0, 1].set_title("Underwater Drawdown % (2018–2023)", color="#f8fafc", fontsize=10.8, pad=8)
    axes[0, 1].set_ylabel("Drawdown from Peak (%)", color="#cbd5e1")
    axes[0, 1].legend(fontsize=7.4, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", loc="lower left")

    # Panel 3: Holdout 2022-2023 Calmar & 2x-Cost End Balance bars
    ax3 = axes[1, 0]
    bnames = list(book_defs.keys())
    xb = np.arange(len(bnames))
    b_w = 0.34
    ax3.bar(xb - b_w/2, [book_res[b]["ho_invdd_1x"]["calmar"] for b in bnames], width=b_w, label="HO 22–23 Calmar (1× RealSp)", color="#38bdf8")
    ax3.bar(xb + b_w/2, [book_res[b]["ho_invdd_2x"]["calmar"] for b in bnames], width=b_w, label="HO 22–23 Calmar (2× RealSp)", color="#34d399")
    ax3.axhline(0, color="#f43f5e", linewidth=0.9, linestyle="--")
    ax3.set_xticks(xb); ax3.set_xticklabels([b.replace("_RealSp", "") for b in bnames], rotation=20, ha="right", fontsize=8.0)
    ax3.set_ylabel("Blind Holdout Calmar Ratio", color="#cbd5e1")
    ax3.set_title("Blind Holdout 2022–2023 Calmar: 1× vs 2× Real-Spread Stress", color="#f8fafc", fontsize=10.8, pad=8)
    ax3.legend(fontsize=8.0, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0")

    # Panel 4: Blind Holdout 2022-2023 DD correlation matrix (PROMAX Best 8 v3)
    ax4 = axes[1, 1]
    mat = ho_dd_corr.to_numpy()
    lbls = [c.replace("P_", "").replace("X_", "") for c in best8_cols]
    im = ax4.imshow(mat, vmin=-0.5, vmax=1.0, cmap="RdYlGn_r")
    ax4.set_xticks(range(len(lbls))); ax4.set_yticks(range(len(lbls)))
    ax4.set_xticklabels(lbls, rotation=30, ha="right", fontsize=8.0)
    ax4.set_yticklabels(lbls, fontsize=8.0)
    for ri in range(len(lbls)):
        for ci in range(len(lbls)):
            v = mat[ri, ci]
            ax4.text(ci, ri, f"{v:.2f}", ha="center", va="center", color="#0f172a" if -0.15 < v < 0.65 else "#f8fafc", fontsize=7.6, fontweight="bold")
    ax4.set_title("Blind Holdout 2022–2023 DD Correlation (PROMAX Best 8 v3)", color="#f8fafc", fontsize=10.8, pad=8)
    cb = fig2.colorbar(im, ax=ax4, fraction=0.046, pad=0.04)
    cb.ax.tick_params(colors="#cbd5e1", labelsize=8)

    plt.tight_layout(rect=[0, 0.01, 1, 0.96])
    fig2.savefig(CHART2_PATH, facecolor=fig2.get_facecolor())
    plt.close(fig2)

    end_disp = (HO_END - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    out = {
        "dev_window": "2018-01-01 .. 2021-12-31",
        "holdout_window": f"2022-01-01 .. {end_disp} (post-lock permanently sealed)",
        "real_spread_floors": REAL_SPREAD_FLOOR,
        "sleeves": sleeve_cmp,
        "books": book_res,
        "ho_dd_corr_best8": ho_dd_corr.round(4).to_dict(),
        "charts": [str(CHART1_PATH), str(CHART2_PATH)],
        "audit": {"passed": bool(rep.passed)},
    }
    REPORT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED: {REPORT_PATH}, {CHART1_PATH}, {CHART2_PATH}", flush=True)


if __name__ == "__main__":
    main()

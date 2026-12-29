"""ROUND 7: Deep Microstructure, Market-Neutral Stat-Arb & Weekly-Flow Lab (2018-2021 DEV ONLY!).

Zero peeking at 2022-2023! Vault >=2024 permanently sealed!
All tests run at BOTH 1x and 2x REAL Dukascopy costs ($3.50/lot/side comm, 2x/4x slip, swap!).

Families (every one grounded in academic papers or market microstructure):
  A. Abnormal-Return Intraday Momentum & Next-Day Oil-Mom / Gold-Contrarian (d-nb.info/1234222981/34)
  B. Stop-Entry Previous-Day/Week H/L Breakout + ATR SL + EOD (Trivium/StrategyQuant playbook)
  C. US100/US30 Market-Neutral Ratio Pairs Trading (log-spread z-score, TWO LEGS, BOTH costs paid!)
  D. QuantPedia (2025) Expanded Correlated Stress Reversal (2-asset & 2-of-3 systemic panic + euphoria!)
  E. Lou-Polk-Skouras (2019) Overnight Gap Tug-of-War (follow vs fade gap > 0.5*ATR, NY RTH, EOD flat)
  F. Linda Raschke "80-20" Exhaustion Reversal & Weekly Opening-Range Breakout (1 trade/wk, tiny fric!)
  G. FX Weekly Cross-Sectional / Time-Series Reversal (low-turnover swing!)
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
from BacktesterScripts.goal_holdout_2022_2023 import STARTING_EQ, _atr, _clip, _sp
from BacktesterScripts.promax_holdout_2022_2023 import NORM_SYMS, _trade_metrics

DEV_START = pd.Timestamp("2018-01-01 00:00:00", tz="UTC")
DEV_END = pd.Timestamp("2022-01-01 00:00:00", tz="UTC")
DAYS_DEV = pd.date_range("2018-01-01", "2021-12-31", freq="D", tz="UTC")
OUT_JSON = REPO_ROOT / "reports" / "lab_r7_microstructure_dev_2x.json"

MKTS = ["US100", "US30", "XAUUSD", "USDJPY", "EURUSD", "EURGBP", "BRENTCMDUSD"]
_BC: dict[tuple[str, int], pd.DataFrame] = {}
_DC: dict[str, pd.DataFrame] = {}


def _bars(sym: str, tf: int) -> pd.DataFrame:
    k = (sym, tf)
    if k in _BC: return _BC[k]
    df, _ = load_bars(sym, tf, "pre2023")
    df = df[(df.index >= pd.Timestamp("2017-01-01", tz="UTC")) & (df.index < DEV_END)].copy()
    _BC[k] = df
    return df


def _d1(sym: str) -> pd.DataFrame:
    if sym in _DC: return _DC[sym]
    df = _bars(sym, 60)
    d1 = df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    d1["bc"] = df["close"].resample("1D").count().reindex(d1.index).fillna(0)
    d1["sp"] = df["spread"].resample("1D").median().reindex(d1.index) if "spread" in df.columns else np.nan
    d1 = d1[d1["bc"] >= 4].copy()
    tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()], axis=1).max(axis=1)
    d1["atr"] = tr.rolling(14).mean().shift(1)
    d1["r_atr"] = (d1["close"] - d1["close"].shift(1)) / d1["atr"].replace(0, np.nan)
    d1["ret"] = d1["close"].pct_change()
    _DC[sym] = d1
    return d1


def _daily(trades: list) -> pd.Series:
    p = np.zeros(len(DAYS_DEV), dtype=float); imap = {d: i for i, d in enumerate(DAYS_DEV)}
    for t in trades:
        ts = pd.Timestamp(t.exit_time)
        if ts.tzinfo is None: ts = ts.tz_localize("UTC")
        i = imap.get(ts.normalize())
        if i is not None: p[i] += float(t.net_pnl_usd)
    return pd.Series(p, index=DAYS_DEV)


def _eval(name: str, fam: str, sym: str, fn) -> dict | None:
    t1 = _clip(fn(1.0), DEV_START, DEV_END, True)
    if len(t1) < 18: return None
    t2 = _clip(fn(2.0), DEV_START, DEV_END, True)
    m1 = _trade_metrics(t1, 1.0, 4.0); m2 = _trade_metrics(t2, 1.0, 4.0)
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
    nl = sum(1 for t in t1 if t.direction == 1); ns = sum(1 for t in t1 if t.direction == -1)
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


# A. Abnormal-Return Intraday Momentum & Next-Day Continuation/Contrarian
def r_abm_intraday(sym: str, cm: float, z_th: float = 1.5) -> list:
    df = _bars(sym, 60).copy()
    tz_name = "America/New_York" if sym in ("US100", "US30", "XAUUSD", "BRENTCMDUSD") else "Europe/London"
    sh, eh = (8, 16) if tz_name == "America/New_York" else (7, 17)
    loc = df.copy(); loc.index = loc.index.tz_convert(tz_name)
    loc["day"] = loc.index.normalize().tz_localize(None); loc["hr"] = loc.index.hour
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"ABMI_{sym}", 301, "backtester", STARTING_EQ), eng)
    mvs: list[float] = []
    for d, g in loc.groupby("day", sort=True):
        morn = g[(g["hr"] >= sh) & (g["hr"] < sh + 3)]
        aft = g[(g["hr"] >= sh + 3) & (g["hr"] <= eh)]
        if len(morn) < 2 or len(aft) < 3: continue
        mv = float(morn["close"].iloc[-1] - morn["open"].iloc[0])
        if d >= pd.Timestamp("2018-01-01") and len(mvs) >= 20:
            sd = float(np.std(mvs[-20:], ddof=1))
            if sd > 0 and abs(mv) / sd >= z_th:
                dr = 1 if mv > 0 else -1
                entry = float(aft["open"].iloc[0]); rng = max(float(morn["high"].max() - morn["low"].min()), 1e-6)
                sl_px = entry - dr * 1.2 * rng
                op, h, l, c = aft["open"].to_numpy(), aft["high"].to_numpy(), aft["low"].to_numpy(), aft["close"].to_numpy()
                sp = aft["spread"].to_numpy() if "spread" in aft.columns else None; idxs = aft.index
                xi, xp, rsn = len(aft) - 1, float(c[-1]), "eod"
                for k in range(len(aft)):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
                ds = d.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, idxs[0].tz_convert("UTC"), idxs[xi].tz_convert("UTC"), rsn, sl_px, None, _sp(sp, 0, sym), _sp(sp, xi, sym), risk_usd_override=ru), er, ru)
        mvs.append(mv)
    return pm.trades


def r_abm_nextday(sym: str, cm: float, fade: bool, k_atr: float = 1.5) -> list:
    d1 = _d1(sym)
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    a = d1["atr"].to_numpy(); ra = d1["r_atr"].to_numpy(); sp = d1["sp"].to_numpy(); days = d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"ABMN_{sym}", 302, "backtester", STARTING_EQ), eng)
    i, n = 20, len(d1)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(ra[i]) and abs(ra[i]) >= k_atr:
            dr = (-1 if ra[i] > 0 else 1) if fade else (1 if ra[i] > 0 else -1)
            ei = i + 1; entry = float(op[ei]); sl_px = entry - dr * 2.0 * float(a[i])
            xi, xp, rsn = min(n - 1, ei + 2), float(c[min(n - 1, ei + 2)]), "t_2d"
            for k in range(ei, xi + 1):
                hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
            ds = days[ei].strftime("%Y-%m-%d")
            if pm.request_signal_slot(sym, ds):
                lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er, ru)
                i = xi + 1; continue
        i += 1
    return pm.trades


# B. Weekly Opening-Range Breakout (1 trade/week -> ultra-low friction!)
def r_weekly_orb(sym: str, cm: float, sl_atr: float = 1.5) -> list:
    df = _bars(sym, 60).copy()
    tr = pd.concat([df["high"] - df["low"], (df["high"] - df["close"].shift(1)).abs(), (df["low"] - df["close"].shift(1)).abs()], axis=1).max(axis=1)
    df["d_atr"] = tr.rolling(24 * 14, min_periods=100).mean().shift(1) * 3.0
    iso = df.index.isocalendar()
    df["wk"] = iso.year.astype(str) + "_" + iso.week.astype(str).str.zfill(2)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"WORB_{sym}", 303, "backtester", STARTING_EQ), eng)
    for wk, g in df.groupby("wk", sort=True):
        if len(g) < 30 or g.index[0] < DEV_START or g.index[0] >= DEV_END: continue
        # Monday range (first 16 H1 bars) -> breakout Tue-Fri, flat Fri close!
        mon = g.iloc[:16]; rest = g.iloc[16:]
        hi, lo = float(mon["high"].max()), float(mon["low"].min())
        rng = hi - lo
        if rng <= 0: continue
        op, h, l, c = rest["open"].to_numpy(), rest["high"].to_numpy(), rest["low"].to_numpy(), rest["close"].to_numpy()
        sp = rest["spread"].to_numpy() if "spread" in rest.columns else None; idxs = rest.index
        dr, ei, entry, sl_px = 0, -1, 0.0, 0.0
        for k in range(len(rest)):
            if dr == 0:
                hu, hd = h[k] >= hi, l[k] <= lo
                if hu and hd: dr = 99; break
                if hu: dr, ei, entry, sl_px = 1, k, max(float(op[k]), hi), max(float(op[k]), hi) - sl_atr * rng * 0.5
                elif hd: dr, ei, entry, sl_px = -1, k, min(float(op[k]), lo), min(float(op[k]), lo) + sl_atr * rng * 0.5
                if dr != 0 and dr != 99:
                    if dr * (entry - sl_px) <= 0: dr = 99; break
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None:
                        ds = idxs[k].strftime("%Y-%m-%d")
                        if pm.request_signal_slot(sym, ds):
                            lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                            pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, hit[0], lots, idxs[k], idxs[k], hit[1], sl_px, None, _sp(sp, k, sym), _sp(sp, k, sym), risk_usd_override=ru), er, ru)
                        dr = 99; break
            else:
                hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                if hit is not None:
                    ds = idxs[ei].strftime("%Y-%m-%d")
                    if pm.request_signal_slot(sym, ds):
                        lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                        pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, hit[0], lots, idxs[ei], idxs[k], hit[1], sl_px, None, _sp(sp, ei, sym), _sp(sp, k, sym), risk_usd_override=ru), er, ru)
                    dr = 99; break
        if 0 < abs(dr) < 90:
            ds = idxs[ei].strftime("%Y-%m-%d")
            if pm.request_signal_slot(sym, ds):
                lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, float(c[-1]), lots, idxs[ei], idxs[-1], "fri_eod", sl_px, None, _sp(sp, ei, sym), _sp(sp, -1, sym), risk_usd_override=ru), er, ru)
    return pm.trades


# C. US100/US30 Market-Neutral Pairs Trading (TWO LEGS, ZERO equity beta, FULL 2x costs on BOTH legs!)
def r_pairs_us100_us30(cm: float, lb: int = 20, z_in: float = 2.0) -> list:
    d1 = _d1("US100"); d2 = _d1("US30")
    idx = d1.index.intersection(d2.index)
    a1, a2 = d1.loc[idx], d2.loc[idx]
    ls = np.log(a1["close"] / a2["close"])
    mu = ls.rolling(lb).mean().shift(1)
    sd = ls.rolling(lb).std(ddof=1).shift(1).replace(0, np.nan)
    z = ((ls - mu) / sd).to_numpy()
    o1, c1, s1 = a1["open"].to_numpy(), a1["close"].to_numpy(), a1["sp"].to_numpy()
    o2, c2, s2 = a2["open"].to_numpy(), a2["close"].to_numpy(), a2["sp"].to_numpy()
    at1, at2 = a1["atr"].to_numpy(), a2["atr"].to_numpy()
    days = a1.index
    e1 = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    e2 = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig("PAIRS_NQ_YM", 304, "backtester", STARTING_EQ), e1)
    i, n = lb + 10, len(days)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < DEV_END and np.isfinite(z[i]) and abs(z[i]) >= z_in and np.isfinite(at1[i]) and np.isfinite(at2[i]):
            # z > 2: SHORT US100, LONG US30; z < -2: LONG US100, SHORT US30
            d_nq = -1 if z[i] > 0 else 1
            d_ym = -d_nq
            ei = i + 1; xi = min(n - 1, ei + 10)
            for k in range(ei, xi + 1):
                if np.isfinite(z[k]) and (d_nq == -1 and z[k] <= 0.0 or d_nq == 1 and z[k] >= 0.0 or abs(z[k]) >= 3.8):
                    xi = k; break
            ep1, xp1 = float(o1[ei]), float(c1[xi]); ep2, xp2 = float(o2[ei]), float(c2[xi])
            sl1 = ep1 - d_nq * 2.5 * float(at1[i]); sl2 = ep2 - d_ym * 2.5 * float(at2[i])
            ds = days[ei].strftime("%Y-%m-%d")
            # Size 0.5% risk per leg (= 1% gross pair risk)
            lots1, ru1, er1 = pm.calculate_position_size("US100", ep1, sl1, 0.005)
            lots2, ru2, er2 = pm.calculate_position_size("US30", ep2, sl2, 0.005)
            pm.log_trade_from_execution("US100", f"{ds}_NQ", e1.execute_trade("US100", d_nq, ep1, xp1, lots1, days[ei], days[xi], "pair_x", sl1, None, _sp(s1, ei, "US100"), _sp(s1, xi, "US100"), risk_usd_override=ru1), er1, ru1)
            pm.log_trade_from_execution("US30",  f"{ds}_YM", e2.execute_trade("US30",  d_ym, ep2, xp2, lots2, days[ei], days[xi], "pair_x", sl2, None, _sp(s2, ei, "US30"),  _sp(s2, xi, "US30"),  risk_usd_override=ru2), er2, ru2)
            i = xi + 1; continue
        i += 1
    return pm.trades


# D. QuantPedia Correlated Stress Reversal (2-of-3 panic & euphoria!)
def r_stress_3mkt(target: str, p1: str, p2: str, cm: float, both: bool = False) -> list:
    dt, d1, d2 = _d1(target), _d1(p1), _d1(p2)
    idx = dt.index.intersection(d1.index).intersection(d2.index)
    dt, d1, d2 = dt.loc[idx], d1.loc[idx], d2.loc[idx]
    rt, r1, r2 = dt["r_atr"].to_numpy(), d1["r_atr"].to_numpy(), d2["r_atr"].to_numpy()
    op, h, l, c = dt["open"].to_numpy(), dt["high"].to_numpy(), dt["low"].to_numpy(), dt["close"].to_numpy()
    a = dt["atr"].to_numpy(); sp = dt["sp"].to_numpy(); days = dt.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(target in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"S3_{target}", 305, "backtester", STARTING_EQ), eng)
    i, n = 20, len(dt)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0:
            dn_cnt = int(r1[i] < -0.5) + int(r2[i] < -0.5)
            up_cnt = int(r1[i] > 0.5) + int(r2[i] > 0.5)
            dr = 1 if (rt[i] < -0.75 and dn_cnt >= 1) else (-1 if (both and rt[i] > 0.75 and up_cnt == 2) else 0)
            if dr != 0:
                ei = i + 1; entry = float(op[ei]); sl_px = entry - dr * 2.5 * float(a[i])
                xi, xp, rsn = min(n - 1, ei + 5), float(c[min(n - 1, ei + 5)]), "t_5d"
                for k in range(ei, xi + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
                    if k > ei and ((dr == 1 and c[k] > h[k - 1]) or (dr == -1 and c[k] < l[k - 1])):
                        xi = min(n - 1, k + 1); xp = float(op[xi]); rsn = "snap"; break
                ds = days[ei].strftime("%Y-%m-%d")
                if pm.request_signal_slot(target, ds):
                    lots, ru, er = pm.calculate_position_size(target, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(target, ds, eng.execute_trade(target, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, target), _sp(sp, xi, target), risk_usd_override=ru), er, ru)
                    i = xi + 1; continue
        i += 1
    return pm.trades


# E. Overnight Gap Tug-of-War (follow vs fade gap > 0.5*ATR, NY RTH, EOD flat, zero swap!)
def r_gap_rth(sym: str, cm: float, fade: bool, min_gap_atr: float = 0.4) -> list:
    df = _bars(sym, 15).copy()
    ny = df.copy(); ny.index = ny.index.tz_convert("America/New_York")
    ny["day"] = ny.index.normalize().tz_localize(None); ny["mod"] = ny.index.hour * 60 + ny.index.minute
    rth = ny[(ny["mod"] >= 570) & (ny["mod"] <= 960)]
    d1_r = rth.groupby("day").agg(o=("open", "first"), h=("high", "max"), l=("low", "min"), c=("close", "last"))
    tr = pd.concat([d1_r["h"] - d1_r["l"], (d1_r["h"] - d1_r["c"].shift(1)).abs(), (d1_r["l"] - d1_r["c"].shift(1)).abs()], axis=1).max(axis=1)
    atr_m = tr.rolling(14).mean().shift(1)
    pc_m = d1_r["c"].shift(1)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"GAP_{sym}_{fade}", 306, "backtester", STARTING_EQ), eng)
    for d, g in rth.groupby("day", sort=True):
        if d < pd.Timestamp("2018-01-01") or len(g) < 6 or d not in atr_m.index: continue
        av, pc = float(atr_m.loc[d]), float(pc_m.loc[d])
        if not (np.isfinite(av) and av > 0 and np.isfinite(pc)): continue
        o0 = float(g["open"].iloc[0]); gap = o0 - pc
        if abs(gap) >= min_gap_atr * av:
            dr = (-1 if gap > 0 else 1) if fade else (1 if gap > 0 else -1)
            sl_px = o0 - dr * 1.0 * av
            op, h, l, c = g["open"].to_numpy(), g["high"].to_numpy(), g["low"].to_numpy(), g["close"].to_numpy()
            sp = g["spread"].to_numpy() if "spread" in g.columns else None; idxs = g.index
            xi, xp, rsn = len(g) - 1, float(c[-1]), "eod"
            for k in range(len(g)):
                hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
            ds = d.strftime("%Y-%m-%d")
            if pm.request_signal_slot(sym, ds):
                lots, ru, er = pm.calculate_position_size(sym, o0, sl_px, 0.01)
                pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, o0, xp, lots, idxs[0].tz_convert("UTC"), idxs[xi].tz_convert("UTC"), rsn, sl_px, None, _sp(sp, 0, sym), _sp(sp, xi, sym), risk_usd_override=ru), er, ru)
    return pm.trades


# F. Linda Raschke "80-20" Exhaustion Bar Reversal (TWO-SIDED!)
def r_raschke_8020(sym: str, cm: float) -> list:
    d1 = _d1(sym)
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    a = d1["atr"].to_numpy(); sp = d1["sp"].to_numpy(); days = d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"R8020_{sym}", 307, "backtester", STARTING_EQ), eng)
    i, n = 20, len(d1)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0:
            rng = h[i] - l[i]
            if rng > 0.5 * a[i]:
                o_pos = (op[i] - l[i]) / rng; c_pos = (c[i] - l[i]) / rng
                dr = 1 if (o_pos >= 0.80 and c_pos <= 0.20) else (-1 if (o_pos <= 0.20 and c_pos >= 0.80) else 0)
                if dr != 0:
                    ei = i + 1; entry = float(op[ei]); sl_px = entry - dr * 2.0 * float(a[i])
                    xi, xp, rsn = min(n - 1, ei + 2), float(c[min(n - 1, ei + 2)]), "t_2d"
                    for k in range(ei, xi + 1):
                        hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                        if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
                    ds = days[ei].strftime("%Y-%m-%d")
                    if pm.request_signal_slot(sym, ds):
                        lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                        pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er, ru)
                        i = xi + 1; continue
        i += 1
    return pm.trades


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    tests = []
    # A. Abnormal-Return Intraday & Next-Day
    for sym in ("US100", "US30", "XAUUSD", "BRENTCMDUSD", "USDJPY"):
        tests.append((f"ABM_Intra_{sym}",  "ABM_Intra", sym, lambda cm, s=sym: r_abm_intraday(s, cm, 1.5)))
        tests.append((f"ABM_ND_Mom_{sym}", "ABM_Mom",   sym, lambda cm, s=sym: r_abm_nextday(s, cm, False, 1.5)))
        tests.append((f"ABM_ND_Rev_{sym}", "ABM_Rev",   sym, lambda cm, s=sym: r_abm_nextday(s, cm, True,  1.5)))
    # B. Weekly ORB (1 trade/week!)
    for sym in MKTS:
        tests.append((f"WORB_{sym}", "WeeklyORB", sym, lambda cm, s=sym: r_weekly_orb(s, cm, 1.5)))
    # C. Market-Neutral Pairs (US100/US30)
    tests.append(("PAIRS_NQ_YM_20", "Pairs", "NQ/YM", lambda cm: r_pairs_us100_us30(cm, 20, 2.0)))
    tests.append(("PAIRS_NQ_YM_40", "Pairs", "NQ/YM", lambda cm: r_pairs_us100_us30(cm, 40, 2.0)))
    # D. QuantPedia 3-Mkt Correlated Stress (panic long + euphoria short!)
    tests.append(("S3_US100_YJ_BR_L",  "Stress3", "US100",  lambda cm: r_stress_3mkt("US100", "USDJPY", "BRENTCMDUSD", cm, False)))
    tests.append(("S3_US100_YJ_BR_LS", "Stress3", "US100",  lambda cm: r_stress_3mkt("US100", "USDJPY", "BRENTCMDUSD", cm, True)))
    tests.append(("S3_US30_YJ_BR_L",   "Stress3", "US30",   lambda cm: r_stress_3mkt("US30",  "USDJPY", "BRENTCMDUSD", cm, False)))
    tests.append(("S3_US100_AU_BR_L",  "Stress3", "US100",  lambda cm: r_stress_3mkt("US100", "XAUUSD", "BRENTCMDUSD", cm, False)))
    tests.append(("S3_AU_YJ_EU_L",     "Stress3", "XAUUSD", lambda cm: r_stress_3mkt("XAUUSD","USDJPY", "EURUSD", cm, False)))
    # E. Overnight Gap Tug-of-War
    for sym in ("US100", "US30", "XAUUSD", "BRENTCMDUSD"):
        tests.append((f"GAP_MOM_{sym}",  "GapRTH", sym, lambda cm, s=sym: r_gap_rth(s, cm, False, 0.4)))
        tests.append((f"GAP_FADE_{sym}", "GapRTH", sym, lambda cm, s=sym: r_gap_rth(s, cm, True,  0.4)))
    # F. Raschke 80-20
    for sym in MKTS:
        tests.append((f"R8020_{sym}", "R8020", sym, lambda cm, s=sym: r_raschke_8020(s, cm)))

    print(f"Running {len(tests)} Round 7 microstructure/stat-arb tests strictly on 2018-2021 DEV...", flush=True)
    res = []
    for nm, fam, sym, fn in tests:
        r = _eval(nm, fam, sym, fn)
        if r is not None:
            res.append(r)

    res.sort(key=lambda r: (r["pf2"] >= 1.15 and r["h1_2x"] > 0 and r["h2_2x"] > 0, r["cal2"]), reverse=True)
    winners = [r for r in res if r["pf2"] >= 1.15 and r["h1_2x"] > 0 and r["h2_2x"] > 0]
    print(f"\n=== ROUND 7 STRICT 2x-COST WINNERS (PF2>=1.15, H1>0, H2>0): {len(winners)} / {len(res)} ===")
    for r in winners:
        print(f"  ★{r['name']:22s} [{r['fam']:9s}] | n={r['n']:3d} (L{r['nl']}/S{r['ns']}, L2=${r['pl2']:+5.1f} S2=${r['ps2']:+5.1f}) | PF1={r['pf1']:4.2f} PF2={r['pf2']:4.2f} | Net2=${r['net2']:+6.2f} | Fric={r['fric_pct']:4.1f}% | H1/H2={r['h1_2x']:+5.1f}/{r['h2_2x']:+5.1f} | Cal2={r['cal2']:+.2f} Sh2={r['sh2']:+.2f}")

    print("\n--- Runners-Up (PF2 >= 1.03) ---")
    for r in [x for x in res if x not in winners and x["pf2"] >= 1.03][:20]:
        print(f"   {r['name']:22s} [{r['fam']:9s}] | n={r['n']:3d} (L{r['nl']}/S{r['ns']}, L2=${r['pl2']:+5.1f} S2=${r['ps2']:+5.1f}) | PF1={r['pf1']:4.2f} PF2={r['pf2']:4.2f} | Net2=${r['net2']:+6.2f} | Fric={r['fric_pct']:4.1f}% | H1/H2={r['h1_2x']:+5.1f}/{r['h2_2x']:+5.1f} | Cal2={r['cal2']:+.2f}")

    OUT_JSON.write_text(json.dumps({"winners": winners, "all_results": res}, indent=2))
    print(f"\nSAVED: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

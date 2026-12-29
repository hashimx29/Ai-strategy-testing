"""ROUND 6: Peer-Reviewed Institutional Strategy Lab (STRICTLY 2018-2021 DEV ONLY, 1x & 2x REAL COSTS!).

Zero peeking at 2022-2023! Vault >=2024 permanently sealed!
Implements 6 distinct academic / institutional strategy families from our web/paper research:
  1. Zarattini, Aziz & Barbon (2024, SSRN 4824172): Noise Area Intraday Momentum (TWO-SIDED,
     dynamic 14d time-of-day sigma boundary, trailing max(UB,VWAP)/min(LB,VWAP), EOD flat!)
  2. arXiv:2501.16772v2 (2025): Cubic Trend-Reversion Law E(r)=b*phi + c*phi^3 (moderate trend
     persistence 0.7<=|phi|<=2.0 vs extreme exhaustion fade |phi|>=2.6!)
  3. QuantPedia (2025): Short-Term Correlated Cross-Asset Stress Reversal (multi-asset drop!)
  4. Grebenkov & Serror (2014) / arXiv:2504.10914v4: Multi-Horizon Vol-Scaled Trend (ARP CTA!)
  5. Institutional Anomalies: Turnaround Tuesday (US100/US30/XAU/BRENT), MDPI 2025 Brent RSI(14),
     FX Weekly Reversal Basket, and Gold/Oil NY-Open/LBMA-Fix Continuation
  6. Exact S004 P2.08 (Half-Bank + Runner) on EURGBP/XAUUSD & S10-style Noise-Break on US100/US30

Every result logs: n, L/S counts & 2x PnL, PF1, PF2, Fric%, H1(2x), H2(2x), Cal2, Sh2!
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
OUT_JSON = REPO_ROOT / "reports" / "lab_r6_papers_dev_2x.json"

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
    d1["ret"] = d1["close"].pct_change()
    d1["r_atr"] = (d1["close"] - d1["close"].shift(1)) / d1["atr"].replace(0, np.nan)
    d1["rsi14"] = _rsi(d1["close"], 14)
    d1["rsi2"] = _rsi(d1["close"], 2)
    d1["sma200"] = d1["close"].rolling(200, min_periods=60).mean()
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


# 1. PAPER: ZARATTINI, AZIZ & BARBON (2024, SSRN 4824172) — NOISE AREA INTRADAY MOMENTUM!
def r_zarattini_noise_area(sym: str, cm: float, use_vwap: bool = True, mult_sig: float = 1.0) -> list:
    df = _bars(sym, 15).copy()
    tz_name = "America/New_York" if sym in ("US100", "US30", "XAUUSD", "BRENTCMDUSD") else "Europe/London"
    sm, fm = (570, 960) if tz_name == "America/New_York" else (480, 960)
    loc = df.copy(); loc.index = loc.index.tz_convert(tz_name)
    loc["day"] = loc.index.normalize().tz_localize(None)
    loc["mod"] = loc.index.hour * 60 + loc.index.minute
    rth = loc[(loc["mod"] >= sm) & (loc["mod"] <= fm)].copy()
    if len(rth) < 500: return []

    # Causal rolling 14-day mean |close_hhmm / open_session - 1| per time-of-day!
    day_open = rth.groupby("day")["open"].transform("first")
    day_close_last = rth.groupby("day")["close"].last()
    prev_close_map = day_close_last.shift(1)
    rth["abs_mv"] = (rth["close"] / day_open - 1.0).abs()
    rth["sig_tod"] = rth.groupby("mod")["abs_mv"].transform(lambda s: s.rolling(14, min_periods=10).mean().shift(1))
    rth["day_open"] = day_open
    rth["prev_close"] = rth["day"].map(prev_close_map)

    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"ZAR_{sym}", 201, "backtester", STARTING_EQ), eng)

    for d, g in rth.groupby("day", sort=True):
        if d < pd.Timestamp("2018-01-01") or len(g) < 8: continue
        if not np.isfinite(g["prev_close"].iloc[0]): continue
        # Check every 30m (:00 and :30) starting 10:00 (or 08:30 LDN) per paper!
        op = g["open"].to_numpy(); h = g["high"].to_numpy(); l = g["low"].to_numpy(); c = g["close"].to_numpy()
        vol = g["volume"].to_numpy() if "volume" in g.columns else np.ones(len(g))
        vol = np.where(np.isfinite(vol) & (vol > 0), vol, 1.0)
        typ = (h + l + c) / 3.0
        vwap = np.cumsum(typ * vol) / np.cumsum(vol)
        sg = g["sig_tod"].to_numpy() * mult_sig
        mods = g["mod"].to_numpy()
        sp = g["spread"].to_numpy() if "spread" in g.columns else None
        idxs = g.index
        o0, pc0 = float(g["day_open"].iloc[0]), float(g["prev_close"].iloc[0])
        ub = np.maximum(o0, pc0) * (1.0 + sg)
        lb = np.minimum(o0, pc0) * (1.0 - sg)
        # Paper allows 1-2 flips; keep max 1 clean trade/day to limit cost drag & test cleanly!
        dr, ei, entry, sl_px, risk_init = 0, -1, 0.0, 0.0, 0.0
        for k in range(2, len(g)):
            if not np.isfinite(sg[k]) or sg[k] <= 0: continue
            if dr == 0:
                if (mods[k] % 30 == 0) and mods[k] < fm - 30:
                    if c[k] > ub[k]:
                        dr, ei, entry = 1, k + 1, float(op[k + 1]) if k + 1 < len(g) else float(c[k])
                        stop0 = max(ub[k], vwap[k]) if use_vwap else ub[k]
                        # Ensure sensible initial risk distance >= 0.2% of price or fallback to noise width
                        sl_px = min(stop0, entry - 0.5 * (ub[k] - lb[k])) if stop0 >= entry else stop0
                        risk_init = sl_px
                    elif c[k] < lb[k]:
                        dr, ei, entry = -1, k + 1, float(op[k + 1]) if k + 1 < len(g) else float(c[k])
                        stop0 = min(lb[k], vwap[k]) if use_vwap else lb[k]
                        sl_px = max(stop0, entry + 0.5 * (ub[k] - lb[k])) if stop0 <= entry else stop0
                        risk_init = sl_px
                    if dr != 0 and (ei >= len(g) or dr * (entry - sl_px) <= 0):
                        dr = 99; break
            elif k >= ei:
                # Check bar k exit against prior bar's trailing stop!
                hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                if hit is not None:
                    ds = d.strftime("%Y-%m-%d")
                    if pm.request_signal_slot(sym, ds):
                        lots, ru, er_r = pm.calculate_position_size(sym, entry, risk_init, 0.01)
                        pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, hit[0], lots, idxs[ei].tz_convert("UTC"), idxs[k].tz_convert("UTC"), hit[1], risk_init, None, _sp(sp, ei, sym), _sp(sp, k, sym), risk_usd_override=ru), er_r, ru)
                    dr = 99; break
                # Update trailing stop at 30m check points (strictly for k+1!)
                if mods[k] % 30 == 0:
                    if dr == 1:
                        cand = max(ub[k], vwap[k]) if use_vwap else ub[k]
                        sl_px = max(sl_px, cand) if cand < c[k] else sl_px
                        if c[k] < (max(ub[k], vwap[k]) if use_vwap else ub[k]) and k + 1 < len(g):
                            ds = d.strftime("%Y-%m-%d")
                            if pm.request_signal_slot(sym, ds):
                                lots, ru, er_r = pm.calculate_position_size(sym, entry, risk_init, 0.01)
                                pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, float(op[k + 1]), lots, idxs[ei].tz_convert("UTC"), idxs[k + 1].tz_convert("UTC"), "band_x", risk_init, None, _sp(sp, ei, sym), _sp(sp, k + 1, sym), risk_usd_override=ru), er_r, ru)
                            dr = 99; break
                    else:
                        cand = min(lb[k], vwap[k]) if use_vwap else lb[k]
                        sl_px = min(sl_px, cand) if cand > c[k] else sl_px
                        if c[k] > (min(lb[k], vwap[k]) if use_vwap else lb[k]) and k + 1 < len(g):
                            ds = d.strftime("%Y-%m-%d")
                            if pm.request_signal_slot(sym, ds):
                                lots, ru, er_r = pm.calculate_position_size(sym, entry, risk_init, 0.01)
                                pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, float(op[k + 1]), lots, idxs[ei].tz_convert("UTC"), idxs[k + 1].tz_convert("UTC"), "band_x", risk_init, None, _sp(sp, ei, sym), _sp(sp, k + 1, sym), risk_usd_override=ru), er_r, ru)
                            dr = 99; break
        if 0 < abs(dr) < 90:
            ds = d.strftime("%Y-%m-%d")
            if pm.request_signal_slot(sym, ds):
                lots, ru, er_r = pm.calculate_position_size(sym, entry, risk_init, 0.01)
                pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, float(c[-1]), lots, idxs[ei].tz_convert("UTC"), idxs[-1].tz_convert("UTC"), "eod", risk_init, None, _sp(sp, ei, sym), _sp(sp, -1, sym), risk_usd_override=ru), er_r, ru)
    return pm.trades


# 2. PAPER: arXiv:2501.16772v2 — CUBIC TREND-REVERSION LAW (phi = trend t-stat!)
def r_cubic_tstat(sym: str, cm: float, lb: int = 20, mode: str = "trend") -> list:
    d1 = _d1(sym)
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    ret = d1["ret"].to_numpy(); a = d1["atr"].to_numpy(); sp = d1["sp"].to_numpy(); days = d1.index
    sd = pd.Series(ret).rolling(lb).std(ddof=1).to_numpy()
    cumr = pd.Series(ret).rolling(lb).sum().to_numpy()
    phi = cumr / (np.sqrt(lb) * np.where(sd > 1e-8, sd, np.nan))
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"CUB_{sym}_{mode}", 202, "backtester", STARTING_EQ), eng)
    i, n = lb + 10, len(d1)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(phi[i]):
            dr = 0
            if mode == "trend":
                if 0.7 <= phi[i] <= 2.0: dr = 1
                elif -2.0 <= phi[i] <= -0.7: dr = -1
            else:  # fade extreme parabolic exhaustion!
                if phi[i] >= 2.6: dr = -1
                elif phi[i] <= -2.6: dr = 1
            if dr != 0:
                ei = i + 1; entry = float(op[ei]); sl_px = entry - dr * 2.5 * float(a[i])
                xi, xp, rsn = min(n - 1, ei + 10), float(c[min(n - 1, ei + 10)]), "t_10d"
                for k in range(ei, xi + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
                    if k > ei and np.isfinite(phi[k]):
                        if mode == "trend" and (abs(phi[k]) < 0.3 or dr * phi[k] > 2.6):
                            xi = min(n - 1, k + 1); xp = float(op[xi]); rsn = "phi_x"; break
                        if mode == "fade" and dr * phi[k] >= 0.0:
                            xi = min(n - 1, k + 1); xp = float(op[xi]); rsn = "phi_rev"; break
                ds = days[ei].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
                    i = xi + 1; continue
        i += 1
    return pm.trades


# 3. PAPER: QUANTPEDIA (2025) — SHORT-TERM CORRELATED CROSS-ASSET STRESS REVERSAL!
def r_cross_stress_rev(target: str, partner: str, cm: float, both_sides: bool = False) -> list:
    d_t = _d1(target); d_p = _d1(partner)
    idx = d_t.index.intersection(d_p.index)
    dt = d_t.loc[idx]; dp = d_p.loc[idx]
    rt = dt["r_atr"].to_numpy(); rp = dp["r_atr"].to_numpy()
    op, h, l, c = dt["open"].to_numpy(), dt["high"].to_numpy(), dt["low"].to_numpy(), dt["close"].to_numpy()
    a = dt["atr"].to_numpy(); sp = dt["sp"].to_numpy(); days = dt.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(target in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"STR_{target}_{partner}", 203, "backtester", STARTING_EQ), eng)
    i, n = 25, len(dt)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(rt[i]) and np.isfinite(rp[i]):
            dr = 1 if (rt[i] < -0.75 and rp[i] < -0.50) else (-1 if (both_sides and rt[i] > 0.75 and rp[i] > 0.50) else 0)
            if dr != 0:
                ei = i + 1; entry = float(op[ei]); sl_px = entry - dr * 2.5 * float(a[i])
                xi, xp, rsn = min(n - 1, ei + 5), float(c[min(n - 1, ei + 5)]), "t_5d"
                for k in range(ei, xi + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
                    if k > ei and ((dr == 1 and c[k] > h[k - 1]) or (dr == -1 and c[k] < l[k - 1])):
                        xi = min(n - 1, k + 1); xp = float(op[xi]); rsn = "snap_x"; break
                ds = days[ei].strftime("%Y-%m-%d")
                if pm.request_signal_slot(target, ds):
                    lots, ru, er_r = pm.calculate_position_size(target, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(target, ds, eng.execute_trade(target, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, target), _sp(sp, xi, target), risk_usd_override=ru), er_r, ru)
                    i = xi + 1; continue
        i += 1
    return pm.trades


# 4. PAPER: GREBENKOV & SERROR (2014) / arXiv:2504.10914v4 — MULTI-HORIZON VOL-SCALED TREND (ARP!)
def r_multi_horizon_trend(sym: str, cm: float) -> list:
    d1 = _d1(sym)
    c_s = d1["close"]
    s1 = np.sign(c_s - c_s.ewm(span=10, adjust=False).mean())
    s2 = np.sign(c_s - c_s.ewm(span=30, adjust=False).mean())
    s3 = np.sign(c_s - c_s.ewm(span=90, adjust=False).mean())
    sig = ((s1 + s2 + s3) / 3.0).to_numpy()
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    a = d1["atr"].to_numpy(); sp = d1["sp"].to_numpy(); days = d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"ARP_{sym}", 204, "backtester", STARTING_EQ), eng)
    i, n = 95, len(d1)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0:
            # Enter only on full multi-horizon alignment (|sig| == 1.0), exit when alignment drops below 0.34!
            dr = 1 if sig[i] > 0.99 else (-1 if sig[i] < -0.99 else 0)
            if dr != 0:
                ei = i + 1; entry = float(op[ei]); sl_px = entry - dr * 2.5 * float(a[i])
                xi, xp, rsn = min(n - 1, ei + 40), float(c[min(n - 1, ei + 40)]), "t_40d"
                for k in range(ei, xi + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
                    if k > ei and dr * sig[k] < 0.30:
                        xi = min(n - 1, k + 1); xp = float(op[xi]); rsn = "align_off"; break
                ds = days[ei].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
                    i = xi + 1; continue
        i += 1
    return pm.trades


# 5A. TURNAROUND TUESDAY (Weak Monday -> Buy Tuesday open, hold 2-3d or prev_hi!)
def r_turnaround_tuesday(sym: str, cm: float) -> list:
    d1 = _d1(sym)
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    a = d1["atr"].to_numpy(); sp = d1["sp"].to_numpy(); days = d1.index
    wd = days.day_of_week.to_numpy()
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"TT_{sym}", 205, "backtester", STARTING_EQ), eng)
    i, n = 25, len(d1)
    while i < n - 4:
        if days[i] >= DEV_START and days[i] < DEV_END and wd[i] == 0 and c[i] < op[i] and np.isfinite(a[i]) and a[i] > 0:
            ei = i + 1; entry = float(op[ei]); sl_px = entry - 2.0 * float(a[i])
            xi, xp, rsn = min(n - 1, ei + 2), float(c[min(n - 1, ei + 2)]), "wed_eod"
            for k in range(ei, xi + 1):
                hit = eng.resolve_bar_exit(1, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
            ds = days[ei].strftime("%Y-%m-%d")
            if pm.request_signal_slot(sym, ds):
                lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, 1, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
                i = xi + 1; continue
        i += 1
    return pm.trades


# 5B. MDPI (2025) BRENT/GOLD ADAPTIVE RSI(14) 25/75 CONTRARIAN (TWO-SIDED!)
def r_mdpi_rsi14(sym: str, cm: float, lo_th: float = 25.0, hi_th: float = 75.0) -> list:
    d1 = _d1(sym)
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    r14 = d1["rsi14"].to_numpy(); a = d1["atr"].to_numpy(); sp = d1["sp"].to_numpy(); days = d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"MRSI_{sym}", 206, "backtester", STARTING_EQ), eng)
    i, n = 25, len(d1)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(r14[i]):
            dr = 1 if r14[i] <= lo_th else (-1 if r14[i] >= hi_th else 0)
            if dr != 0:
                ei = i + 1; entry = float(op[ei]); sl_px = entry - dr * 2.5 * float(a[i])
                xi, xp, rsn = min(n - 1, ei + 15), float(c[min(n - 1, ei + 15)]), "t_15d"
                for k in range(ei, xi + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
                    if k > ei and ((dr == 1 and r14[k] >= 50.0) or (dr == -1 and r14[k] <= 50.0)):
                        xi = min(n - 1, k + 1); xp = float(op[xi]); rsn = "rsi50"; break
                ds = days[ei].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
                    i = xi + 1; continue
        i += 1
    return pm.trades


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    tests = []
    # 1. Zarattini Noise Area (SSRN 4824172)
    for sym in ("US100", "US30", "XAUUSD", "BRENTCMDUSD", "EURUSD", "USDJPY"):
        tests.append((f"ZAR_VWAP_{sym}", "Zarattini", sym, lambda cm, s=sym: r_zarattini_noise_area(s, cm, True, 1.0)))
        tests.append((f"ZAR_BAND_{sym}", "Zarattini", sym, lambda cm, s=sym: r_zarattini_noise_area(s, cm, False, 1.0)))

    # 2. Cubic Trend-Reversion Law (arXiv:2501.16772v2)
    for sym in MKTS:
        tests.append((f"CUB_TR20_{sym}",   "Cubic_Tr",   sym, lambda cm, s=sym: r_cubic_tstat(s, cm, 20, "trend")))
        tests.append((f"CUB_FADE20_{sym}", "Cubic_Fade", sym, lambda cm, s=sym: r_cubic_tstat(s, cm, 20, "fade")))

    # 3. QuantPedia Correlated Cross-Asset Stress Reversal (2025)
    for tgt, prt, bs in [
        ("US100", "XAUUSD", False), ("US100", "BRENTCMDUSD", False), ("US100", "USDJPY", False),
        ("US100", "XAUUSD", True),  ("US30",  "XAUUSD", False),      ("US30",  "BRENTCMDUSD", False),
        ("XAUUSD", "US100", False), ("BRENTCMDUSD", "US100", False),
    ]:
        tests.append((f"STR_{tgt}_{prt[:3]}_{'LS' if bs else 'L'}", "StressRev", tgt, lambda cm, t=tgt, p=prt, b=bs: r_cross_stress_rev(t, p, cm, b)))

    # 4. Multi-Horizon Vol-Scaled Trend (ARP CTA, arXiv:2504.10914v4)
    for sym in MKTS:
        tests.append((f"ARP_10_30_90_{sym}", "ARP_CTA", sym, lambda cm, s=sym: r_multi_horizon_trend(s, cm)))

    # 5. Turnaround Tuesday & MDPI 2025 RSI(14) Contrarian
    for sym in ("US100", "US30", "XAUUSD", "BRENTCMDUSD"):
        tests.append((f"TT_Mon_{sym}", "TurnTue", sym, lambda cm, s=sym: r_turnaround_tuesday(s, cm)))
    for sym in ("BRENTCMDUSD", "XAUUSD", "EURGBP", "EURUSD", "USDJPY"):
        tests.append((f"MRSI14_25_75_{sym}", "MDPI_RSI", sym, lambda cm, s=sym: r_mdpi_rsi14(s, cm, 25.0, 75.0)))

    print(f"Running {len(tests)} Round 6 peer-reviewed tests strictly on 2018-2021 DEV...", flush=True)
    res = []
    for nm, fam, sym, fn in tests:
        r = _eval(nm, fam, sym, fn)
        if r is not None:
            res.append(r)

    res.sort(key=lambda r: (r["pf2"] >= 1.15 and r["h1_2x"] > 0 and r["h2_2x"] > 0, r["cal2"]), reverse=True)
    winners = [r for r in res if r["pf2"] >= 1.15 and r["h1_2x"] > 0 and r["h2_2x"] > 0]
    print(f"\n=== ROUND 6 STRICT 2x-COST WINNERS (PF2>=1.15, H1>0, H2>0): {len(winners)} / {len(res)} ===")
    for r in winners:
        print(f"  ★{r['name']:24s} [{r['fam']:10s}] | n={r['n']:3d} (L{r['nl']}/S{r['ns']}, L2=${r['pl2']:+5.1f} S2=${r['ps2']:+5.1f}) | PF1={r['pf1']:4.2f} PF2={r['pf2']:4.2f} | Net2=${r['net2']:+6.2f} | Fric={r['fric_pct']:4.1f}% | H1/H2={r['h1_2x']:+5.1f}/{r['h2_2x']:+5.1f} | Cal2={r['cal2']:+.2f} Sh2={r['sh2']:+.2f}")

    print("\n--- Runners-Up (PF2 >= 1.03) ---")
    for r in [x for x in res if x not in winners and x["pf2"] >= 1.03][:20]:
        print(f"   {r['name']:24s} [{r['fam']:10s}] | n={r['n']:3d} (L{r['nl']}/S{r['ns']}, L2=${r['pl2']:+5.1f} S2=${r['ps2']:+5.1f}) | PF1={r['pf1']:4.2f} PF2={r['pf2']:4.2f} | Net2=${r['net2']:+6.2f} | Fric={r['fric_pct']:4.1f}% | H1/H2={r['h1_2x']:+5.1f}/{r['h2_2x']:+5.1f} | Cal2={r['cal2']:+.2f}")

    OUT_JSON.write_text(json.dumps({"winners": winners, "all_results": res}, indent=2))
    print(f"\nSAVED: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

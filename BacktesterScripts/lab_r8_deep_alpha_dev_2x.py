"""ROUND 8: Deep-Research High-Sharpe Structural Alpha Lab (STRICTLY 2018-2021 DEV ONLY, 1x & 2x REAL COSTS!).

Zero peeking at 2022-2023! Vault >=2024 permanently sealed!
Fixes the two structural gaps found in Rounds 6-7:
  - Dukascopy M15 parquet 'volume' is all-zero -> Zarattini Noise Area uses TWAP (not broken VWAP)
    and drops the whipsaw 0.5*width stop in favor of exact :00/:30 bar-close band/TWAP exit +
    wide 3.0*ATR_D1 catastrophe SL + 1 flip allowed (2 trades/day max, exact SSRN 4824172).
  - Adds 2026 ResearchGate 410608403 London-30m Intraday Momentum (USDJPY/EUR/XAU/BRENT),
    Gao/Baltussen (2018/2021) hedging-demand momentum, Connors RSI(2)/Double-7/IBS (two-sided!),
    CTA Donchian Turtle (20/10, 40/20) & Multi-EMA Consensus & TTM Squeeze (D1/H4, two-sided!),
    Bear-Breakdown Shorts, Cross-Asset Safe-Haven Rotation, S11 Sell-the-Rip Mirror, and Apollo Bear!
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
OUT_JSON = REPO_ROOT / "reports" / "lab_r8_deep_alpha_dev_2x.json"

MKTS = ["US100", "US30", "XAUUSD", "USDJPY", "EURUSD", "EURGBP", "BRENTCMDUSD"]
_BC: dict[tuple[str, int], pd.DataFrame] = {}
_DC: dict[str, pd.DataFrame] = {}


def _bars(sym: str, tf: int) -> pd.DataFrame:
    k = (sym, tf)
    if k in _BC:
        return _BC[k]
    df, _ = load_bars(sym, tf, "pre2023")
    df = df[(df.index >= pd.Timestamp("2017-01-01", tz="UTC")) & (df.index < DEV_END)].copy()
    _BC[k] = df
    return df


def _d1(sym: str) -> pd.DataFrame:
    if sym in _DC:
        return _DC[sym]
    df = _bars(sym, 60)
    d1 = df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    d1["bc"] = df["close"].resample("1D").count().reindex(d1.index).fillna(0)
    d1["sp"] = df["spread"].resample("1D").median().reindex(d1.index) if "spread" in df.columns else np.nan
    d1 = d1[d1["bc"] >= 4].copy()
    tr = pd.concat(
        [
            d1["high"] - d1["low"],
            (d1["high"] - d1["close"].shift(1)).abs(),
            (d1["low"] - d1["close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    d1["atr"] = tr.rolling(14).mean().shift(1)
    d1["atr10"] = tr.rolling(10).mean().shift(1)
    d1["ret"] = d1["close"].pct_change()
    d1["r_atr"] = (d1["close"] - d1["close"].shift(1)) / d1["atr"].replace(0, np.nan)
    d1["rsi2"] = _rsi(d1["close"], 2)
    d1["sma5"] = d1["close"].rolling(5).mean()
    d1["sma50"] = d1["close"].rolling(50, min_periods=30).mean()
    d1["sma200"] = d1["close"].rolling(200, min_periods=60).mean()
    d1["ema20"] = d1["close"].ewm(span=20, adjust=False).mean()
    d1["ema60"] = d1["close"].ewm(span=60, adjust=False).mean()
    d1["ema120"] = d1["close"].ewm(span=120, adjust=False).mean()
    d1["ibs"] = (d1["close"] - d1["low"]) / (d1["high"] - d1["low"]).replace(0, np.nan)
    d1["hi7"] = d1["close"].rolling(7).max()
    d1["lo7"] = d1["close"].rolling(7).min()
    d1["hh20"] = d1["high"].rolling(20).max().shift(1)
    d1["ll20"] = d1["low"].rolling(20).min().shift(1)
    d1["hh40"] = d1["high"].rolling(40).max().shift(1)
    d1["ll40"] = d1["low"].rolling(40).min().shift(1)
    d1["hh10"] = d1["high"].rolling(10).max().shift(1)
    d1["ll10"] = d1["low"].rolling(10).min().shift(1)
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
    if len(t1) < 15:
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


def _d1_atr_map(sym: str) -> dict:
    d1 = _d1(sym)
    return {k.tz_localize(None).normalize(): float(v) for k, v in d1["atr"].dropna().items()}


# 1. ZARATTINI NOISE AREA FIXED (TWAP + exact :00/:30 exit + wide catastrophe SL + optional flip!)
def r_zarattini_fixed(sym: str, cm: float, mult_sig: float = 1.0, use_pc: bool = True, allow_flip: bool = True) -> list:
    df = _bars(sym, 15).copy()
    tz_name = "America/New_York" if sym in ("US100", "US30", "XAUUSD", "BRENTCMDUSD") else "Europe/London"
    sm, fm = (570, 960) if tz_name == "America/New_York" else (480, 960)
    loc = df.copy()
    loc.index = loc.index.tz_convert(tz_name)
    loc["day"] = loc.index.normalize().tz_localize(None)
    loc["mod"] = loc.index.hour * 60 + loc.index.minute
    rth = loc[(loc["mod"] >= sm) & (loc["mod"] <= fm)].copy()
    if len(rth) < 500:
        return []
    day_open = rth.groupby("day")["open"].transform("first")
    day_close_last = rth.groupby("day")["close"].last()
    rth["abs_mv"] = (rth["close"] / day_open - 1.0).abs()
    rth["sig_tod"] = rth.groupby("mod")["abs_mv"].transform(lambda s: s.rolling(14, min_periods=10).mean().shift(1))
    rth["day_open"] = day_open
    rth["prev_close"] = rth["day"].map(day_close_last.shift(1))
    amap = _d1_atr_map(sym)

    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"ZARF_{sym}", 301, "backtester", STARTING_EQ), eng)

    for d, g in rth.groupby("day", sort=True):
        if d < pd.Timestamp("2018-01-01") or len(g) < 10:
            continue
        atr_d = amap.get(d, 0.0)
        if atr_d <= 0 or not np.isfinite(g["prev_close"].iloc[0]):
            continue
        op = g["open"].to_numpy()
        h = g["high"].to_numpy()
        l = g["low"].to_numpy()
        c = g["close"].to_numpy()
        typ = (h + l + c) / 3.0
        twap = np.cumsum(typ) / np.arange(1, len(g) + 1)
        sg = g["sig_tod"].to_numpy() * mult_sig
        mods = g["mod"].to_numpy()
        sp = g["spread"].to_numpy() if "spread" in g.columns else None
        idxs = g.index
        o0 = float(g["day_open"].iloc[0])
        pc0 = float(g["prev_close"].iloc[0]) if use_pc else o0
        ub = np.maximum(o0, pc0) * (1.0 + sg)
        lb = np.minimum(o0, pc0) * (1.0 - sg)
        max_tr = 2 if allow_flip else 1
        ntr = 0
        dr, ei, entry, cat_sl = 0, -1, 0.0, 0.0
        ds = d.strftime("%Y-%m-%d")

        for k in range(2, len(g) - 1):
            if not np.isfinite(sg[k]) or sg[k] <= 0:
                continue
            if dr != 0 and k >= ei:
                hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), cat_sl, None)
                if hit is not None:
                    if pm.request_signal_slot(sym, f"{ds}_{ntr}"):
                        lots, ru, er_r = pm.calculate_position_size(sym, entry, cat_sl, 0.01)
                        pm.log_trade_from_execution(sym, f"{ds}_{ntr}", eng.execute_trade(sym, dr, entry, hit[0], lots, idxs[ei].tz_convert("UTC"), idxs[k].tz_convert("UTC"), "cat_sl", cat_sl, None, _sp(sp, ei, sym), _sp(sp, k, sym), risk_usd_override=ru), er_r, ru)
                    dr = 0
                    ntr += 1
                    continue
                if mods[k] % 30 == 0:
                    line = max(ub[k], twap[k]) if dr == 1 else min(lb[k], twap[k])
                    if (dr == 1 and c[k] < line) or (dr == -1 and c[k] > line):
                        xi = k + 1
                        if pm.request_signal_slot(sym, f"{ds}_{ntr}"):
                            lots, ru, er_r = pm.calculate_position_size(sym, entry, cat_sl, 0.01)
                            pm.log_trade_from_execution(sym, f"{ds}_{ntr}", eng.execute_trade(sym, dr, entry, float(op[xi]), lots, idxs[ei].tz_convert("UTC"), idxs[xi].tz_convert("UTC"), "twap_x", cat_sl, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
                        dr = 0
                        ntr += 1
            if dr == 0 and ntr < max_tr and (mods[k] % 30 == 0) and mods[k] < fm - 30:
                if c[k] > ub[k]:
                    dr, ei, entry = 1, k + 1, float(op[k + 1])
                    cat_sl = entry - 2.0 * atr_d
                elif c[k] < lb[k]:
                    dr, ei, entry = -1, k + 1, float(op[k + 1])
                    cat_sl = entry + 2.0 * atr_d
        if dr != 0 and ei < len(g):
            if pm.request_signal_slot(sym, f"{ds}_{ntr}"):
                lots, ru, er_r = pm.calculate_position_size(sym, entry, cat_sl, 0.01)
                pm.log_trade_from_execution(sym, f"{ds}_{ntr}", eng.execute_trade(sym, dr, entry, float(c[-1]), lots, idxs[ei].tz_convert("UTC"), idxs[-1].tz_convert("UTC"), "eod", cat_sl, None, _sp(sp, ei, sym), _sp(sp, -1, sym), risk_usd_override=ru), er_r, ru)
    return pm.trades


# 2. LONDON OPEN 30-MIN SIGN MOMENTUM (ResearchGate 410608403, 2026!)
def r_ldn30_mom(sym: str, cm: float, min_atr_frac: float = 0.12, end_hm: int = 960) -> list:
    df = _bars(sym, 15).copy()
    loc = df.copy()
    loc.index = loc.index.tz_convert("Europe/London")
    loc["day"] = loc.index.normalize().tz_localize(None)
    loc["mod"] = loc.index.hour * 60 + loc.index.minute
    amap = _d1_atr_map(sym)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"LDN30_{sym}", 302, "backtester", STARTING_EQ), eng)
    for d, g in loc.groupby("day", sort=True):
        if d < pd.Timestamp("2018-01-01"):
            continue
        atr_d = amap.get(d, 0.0)
        if atr_d <= 0:
            continue
        mo = g[(g["mod"] >= 480) & (g["mod"] < 510)]
        af = g[(g["mod"] >= 510) & (g["mod"] <= end_hm)]
        if len(mo) < 2 or len(af) < 4:
            continue
        mv = float(mo["close"].iloc[-1] - mo["open"].iloc[0])
        if abs(mv) < min_atr_frac * atr_d:
            continue
        dr = 1 if mv > 0 else -1
        entry = float(af["open"].iloc[0])
        sl_px = entry - dr * 1.5 * atr_d
        xp, tout, rsn = float(af["close"].iloc[-1]), af.index[-1].tz_convert("UTC"), "eod"
        xsp = af["spread"].iloc[-1] if "spread" in af.columns else np.nan
        for ts2, r2 in af.iterrows():
            hit = eng.resolve_bar_exit(dr, float(r2["open"]), float(r2["high"]), float(r2["low"]), sl_px, None)
            if hit is not None:
                xp, rsn, tout = hit[0], hit[1], ts2.tz_convert("UTC")
                xsp = r2["spread"] if "spread" in r2 else np.nan
                break
        ds = d.strftime("%Y-%m-%d")
        if pm.request_signal_slot(sym, ds):
            sp0 = af["spread"].iloc[0] if "spread" in af.columns else np.nan
            lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
            pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, af.index[0].tz_convert("UTC"), tout, rsn, sl_px, None, _sp([sp0], 0, sym), _sp([xsp], 0, sym), risk_usd_override=ru), er_r, ru)
    return pm.trades


# 3. GAO / BALTUSSEN (2018/2021) INTRADAY HEDGING-DEMAND MOMENTUM (r_ONFH agrees w/ r_day -> last hour!)
def r_gao_last_hour(sym: str, cm: float, min_atr_frac: float = 0.40, entry_mod: int = 870) -> list:
    df = _bars(sym, 15).copy()
    loc = df.copy()
    loc.index = loc.index.tz_convert("America/New_York")
    loc["day"] = loc.index.normalize().tz_localize(None)
    loc["mod"] = loc.index.hour * 60 + loc.index.minute
    amap = _d1_atr_map(sym)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"GAO_{sym}", 303, "backtester", STARTING_EQ), eng)
    prev_close = np.nan
    for d, g in loc.groupby("day", sort=True):
        rth = g[(g["mod"] >= 570) & (g["mod"] <= 960)]
        if len(rth) < 12:
            continue
        atr_d = amap.get(d, 0.0)
        fh = rth[(rth["mod"] >= 570) & (rth["mod"] < 600)]
        mid = rth[(rth["mod"] >= 600) & (rth["mod"] < entry_mod)]
        lh = rth[(rth["mod"] >= entry_mod) & (rth["mod"] <= 960)]
        if d >= pd.Timestamp("2018-01-01") and np.isfinite(prev_close) and atr_d > 0 and len(fh) >= 2 and len(mid) >= 2 and len(lh) >= 2:
            r_onfh = float(fh["close"].iloc[-1] - prev_close)
            r_mid = float(mid["close"].iloc[-1] - fh["close"].iloc[-1])
            if (r_onfh * r_mid > 0) and abs(r_onfh) >= min_atr_frac * atr_d:
                dr = 1 if r_onfh > 0 else -1
                entry = float(lh["open"].iloc[0])
                sl_px = entry - dr * 1.0 * atr_d
                xp, tout, rsn = float(lh["close"].iloc[-1]), lh.index[-1].tz_convert("UTC"), "eod"
                xsp = lh["spread"].iloc[-1] if "spread" in lh.columns else np.nan
                for ts2, r2 in lh.iterrows():
                    hit = eng.resolve_bar_exit(dr, float(r2["open"]), float(r2["high"]), float(r2["low"]), sl_px, None)
                    if hit is not None:
                        xp, rsn, tout = hit[0], hit[1], ts2.tz_convert("UTC")
                        xsp = r2["spread"] if "spread" in r2 else np.nan
                        break
                ds = d.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    sp0 = lh["spread"].iloc[0] if "spread" in lh.columns else np.nan
                    lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, lh.index[0].tz_convert("UTC"), tout, rsn, sl_px, None, _sp([sp0], 0, sym), _sp([xsp], 0, sym), risk_usd_override=ru), er_r, ru)
        prev_close = float(rth["close"].iloc[-1])
    return pm.trades


# 4. CONNORS MEAN REVERSION: RSI(2), DOUBLE-7, IBS (TWO-SIDED w/ trend regime!)
def r_connors(sym: str, cm: float, kind: str = "rsi2", sides: str = "LS") -> list:
    d1 = _d1(sym)
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    a, sp, days = d1["atr"].to_numpy(), d1["sp"].to_numpy(), d1.index
    r2 = d1["rsi2"].to_numpy()
    s5, s50, s200 = d1["sma5"].to_numpy(), d1["sma50"].to_numpy(), d1["sma200"].to_numpy()
    hi7, lo7, ibs = d1["hi7"].to_numpy(), d1["lo7"].to_numpy(), d1["ibs"].to_numpy()
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"CON_{kind}_{sym}", 304, "backtester", STARTING_EQ), eng)
    i, n = 65, len(d1)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(s200[i]):
            dr = 0
            if kind == "rsi2":
                if "L" in sides and c[i] > s200[i] and r2[i] < 10.0:
                    dr = 1
                elif "S" in sides and c[i] < s200[i] and r2[i] > 90.0:
                    dr = -1
            elif kind == "dbl7":
                if "L" in sides and c[i] > s200[i] and c[i] <= lo7[i] + 1e-12:
                    dr = 1
                elif "S" in sides and c[i] < s200[i] and c[i] >= hi7[i] - 1e-12:
                    dr = -1
            elif kind == "ibs":
                if "L" in sides and c[i] > s200[i] and np.isfinite(ibs[i]) and ibs[i] < 0.20:
                    dr = 1
                elif "S" in sides and c[i] < s50[i] and np.isfinite(ibs[i]) and ibs[i] > 0.80:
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
                    if k >= ei:
                        ex = False
                        if kind == "rsi2" and ((dr == 1 and c[k] > s5[k]) or (dr == -1 and c[k] < s5[k])):
                            ex = True
                        elif kind == "dbl7" and ((dr == 1 and c[k] >= hi7[k] - 1e-12) or (dr == -1 and c[k] <= lo7[k] + 1e-12)):
                            ex = True
                        elif kind == "ibs" and ((dr == 1 and c[k] > h[k - 1]) or (dr == -1 and c[k] < l[k - 1])):
                            ex = True
                        if ex and k + 1 < n:
                            xi, xp, rsn = k + 1, float(op[k + 1]), "sig_x"
                            break
                ds = days[ei].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
                    i = xi + 1
                    continue
        i += 1
    return pm.trades


# 5. MACRO CTA CRISIS-ALPHA: DONCHIAN TURTLE, MULTI-EMA CONSENSUS, BEAR BREAKDOWN, TTM SQUEEZE
def r_cta_d1(sym: str, cm: float, kind: str = "don20") -> list:
    d1 = _d1(sym)
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    a, sp, days = d1["atr"].to_numpy(), d1["sp"].to_numpy(), d1.index
    hh20, ll20, hh40, ll40, hh10, ll10 = d1["hh20"].to_numpy(), d1["ll20"].to_numpy(), d1["hh40"].to_numpy(), d1["ll40"].to_numpy(), d1["hh10"].to_numpy(), d1["ll10"].to_numpy()
    e20, e60, e120, s50 = d1["ema20"].to_numpy(), d1["ema60"].to_numpy(), d1["ema120"].to_numpy(), d1["sma50"].to_numpy()
    # TTM squeeze: BB(20, 2.0) inside KC(20, 1.5)
    ma20 = pd.Series(c).rolling(20).mean().to_numpy()
    sd20 = pd.Series(c).rolling(20).std(ddof=1).to_numpy()
    sqz = (2.0 * sd20 < 1.5 * a)
    sqz_prev = np.roll(sqz, 1)
    sqz_prev[0] = False

    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"CTA_{kind}_{sym}", 305, "backtester", STARTING_EQ), eng)
    i, n = 65, len(d1)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0:
            dr = 0
            if kind == "don20":
                if c[i] > hh20[i]: dr = 1
                elif c[i] < ll20[i]: dr = -1
            elif kind == "don40":
                if c[i] > hh40[i]: dr = 1
                elif c[i] < ll40[i]: dr = -1
            elif kind == "mema":
                sc = (1 if c[i] > e20[i] else -1) + (1 if c[i] > e60[i] else -1) + (1 if c[i] > e120[i] else -1)
                if sc == 3 and c[i - 1] <= e20[i - 1]: dr = 1
                elif sc == -3 and c[i - 1] >= e20[i - 1]: dr = -1
            elif kind == "bear_brk":
                if np.isfinite(s50[i]) and c[i] < s50[i] and c[i] < ll20[i]: dr = -1
            elif kind == "sqz":
                if sqz_prev[i] and c[i] > ma20[i] + 1.5 * a[i]: dr = 1
                elif sqz_prev[i] and c[i] < ma20[i] - 1.5 * a[i]: dr = -1
            if dr != 0:
                ei = i + 1
                entry = float(op[ei])
                init_sl = entry - dr * 2.5 * float(a[i])
                cur_sl = init_sl
                peak = entry
                xi, xp, rsn = min(n - 1, ei + 40), float(c[min(n - 1, ei + 40)]), "t40"
                for k in range(ei, xi + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), cur_sl, None)
                    if hit is not None:
                        xp, xi, rsn = hit[0], k, "sl_tr"
                        break
                    if kind == "don20" and ((dr == 1 and c[k] < ll10[k]) or (dr == -1 and c[k] > hh10[k])) and k + 1 < n:
                        xi, xp, rsn = k + 1, float(op[k + 1]), "ch_x"
                        break
                    if kind == "don40" and ((dr == 1 and c[k] < ll20[k]) or (dr == -1 and c[k] > hh20[k])) and k + 1 < n:
                        xi, xp, rsn = k + 1, float(op[k + 1]), "ch_x"
                        break
                    if kind in ("mema", "bear_brk", "sqz") and np.isfinite(a[k]):
                        peak = max(peak, float(h[k])) if dr == 1 else min(peak, float(l[k]))
                        cand = peak - dr * 3.0 * float(a[k])
                        cur_sl = max(cur_sl, cand) if dr == 1 else min(cur_sl, cand)
                ds = days[ei].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, entry, init_sl, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, days[ei], days[xi], rsn, init_sl, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
                    i = xi + 1
                    continue
        i += 1
    return pm.trades


# 6. S11 SELL-THE-RIP MIRROR (Short after 2d surge in downtrend!) + APOLLO BEAR-MODE
def r_s11_rip_short(sym: str, cm: float, hold_d: int = 5, mode: str = "sma50") -> list:
    d1 = _d1(sym)
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    a, sp, days = d1["atr"].to_numpy(), d1["sp"].to_numpy(), d1.index
    ma = d1["sma50"].to_numpy() if mode == "sma50" else d1["sma200"].to_numpy()
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"S11S_{sym}", 306, "backtester", STARTING_EQ), eng)
    i, n = 65, len(d1)
    while i < n - hold_d - 2:
        if days[i] >= DEV_START and days[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(ma[i]):
            if c[i] < ma[i] and (c[i] - c[i - 2]) >= 1.8 * a[i]:
                ei = i + 1
                entry = float(op[ei])
                sl_px = entry + 2.5 * float(a[i])
                xi, xp, rsn = ei + hold_d, float(c[ei + hold_d]), f"t{hold_d}d"
                for k in range(ei, xi + 1):
                    hit = eng.resolve_bar_exit(-1, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None:
                        xp, xi, rsn = hit[0], k, hit[1]
                        break
                ds = days[ei].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, -1, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
                    i = xi + 1
                    continue
        i += 1
    return pm.trades


def r_safe_haven_rot(target: str, ref: str, cm: float, mode: str = "flight_to_au") -> list:
    dt = _d1(target)
    drf = _d1(ref)
    idx = dt.index.intersection(drf.index)
    t, r = dt.loc[idx], drf.loc[idx]
    rt, rr = t["r_atr"].to_numpy(), r["r_atr"].to_numpy()
    op, h, l, c = t["open"].to_numpy(), t["high"].to_numpy(), t["low"].to_numpy(), t["close"].to_numpy()
    a, sp, days = t["atr"].to_numpy(), t["sp"].to_numpy(), t.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(target in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"SHR_{target}_{ref}", 307, "backtester", STARTING_EQ), eng)
    i, n = 25, len(t)
    while i < n - 6:
        if days[i] >= DEV_START and days[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0:
            dr = 0
            if mode == "flight_to_au" and rr[i] < -0.75 and rt[i] > 0.30:
                dr = 1  # US100 dropped while Gold surged -> ride Gold flight-to-safety!
            elif mode == "risk_off_eq" and rt[i] < -0.75 and rr[i] > 0.50:
                dr = -1  # US100 dropped while Gold surged -> short US100 continuation?
            if dr != 0:
                ei = i + 1
                entry = float(op[ei])
                sl_px = entry - dr * 2.0 * float(a[i])
                xi, xp, rsn = ei + 5, float(c[ei + 5]), "t5d"
                for k in range(ei, xi + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None:
                        xp, xi, rsn = hit[0], k, hit[1]
                        break
                ds = days[ei].strftime("%Y-%m-%d")
                if pm.request_signal_slot(target, ds):
                    lots, ru, er_r = pm.calculate_position_size(target, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(target, ds, eng.execute_trade(target, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, target), _sp(sp, xi, target), risk_usd_override=ru), er_r, ru)
                    i = xi + 1
                    continue
        i += 1
    return pm.trades


def r_s003_bear_short(sym: str, cm: float, sma_len: int = 200, trig_k: float = 0.35) -> list:
    d1 = _d1(sym)
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    nd, sp, days = d1["atr10"].to_numpy(), d1["sp"].to_numpy(), d1.index
    ma = d1["close"].rolling(sma_len, min_periods=50).mean().to_numpy()
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"APOB_{sym}", 308, "backtester", STARTING_EQ), eng)
    i, n = 60, len(d1)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < DEV_END and np.isfinite(nd[i]) and nd[i] > 0 and np.isfinite(ma[i]):
            if c[i] < ma[i] and c[i] > op[i]:
                trig = float(c[i]) - trig_k * float(nd[i])
                if float(l[i + 1]) <= trig:
                    ei = i + 1
                    entry = min(float(op[ei]), trig)
                    sl_px = entry + 2.60 * float(nd[i])
                    tp_px = entry - 2.45 * float(nd[i])
                    xi, xp, rsn = min(n - 1, ei + 10), float(c[min(n - 1, ei + 10)]), "t10d"
                    for k in range(ei, xi + 1):
                        hit = eng.resolve_bar_exit(-1, float(op[k]), float(h[k]), float(l[k]), sl_px, tp_px)
                        if hit is not None:
                            xp, xi, rsn = hit[0], k, hit[1]
                            break
                        if k > ei and c[k] < op[k] and k + 1 < n and float(h[k + 1]) >= float(c[k]) + trig_k * float(nd[k]):
                            xi = k + 1
                            xp = max(float(op[xi]), float(c[k]) + trig_k * float(nd[k]))
                            rsn = "red_x"
                            break
                    ds = days[ei].strftime("%Y-%m-%d")
                    if pm.request_signal_slot(sym, ds):
                        lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                        pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, -1, entry, xp, lots, days[ei], days[xi], rsn, sl_px, tp_px, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
                        i = xi + 1
                        continue
        i += 1
    return pm.trades


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    tests = []
    # 1. Zarattini fixed (TWAP + flip + wide SL)
    for sym in ("US100", "US30", "XAUUSD", "BRENTCMDUSD", "USDJPY", "EURUSD"):
        tests.append((f"ZARF_10_PC_{sym}", "ZarFix", sym, lambda cm, s=sym: r_zarattini_fixed(s, cm, 1.0, True, True)))
    for sym in ("US100", "US30", "XAUUSD"):
        tests.append((f"ZARF_12_O0_{sym}", "ZarFix", sym, lambda cm, s=sym: r_zarattini_fixed(s, cm, 1.2, False, False)))
    # 2. London 30m sign momentum (2026 ResearchGate 410608403)
    for sym in ("USDJPY", "EURUSD", "EURGBP", "XAUUSD", "BRENTCMDUSD"):
        tests.append((f"LDN30_{sym}", "LDN30", sym, lambda cm, s=sym: r_ldn30_mom(s, cm, 0.12, 960)))
    # 3. Gao / Baltussen hedging-demand last-hour momentum
    for sym in ("US100", "US30", "XAUUSD", "BRENTCMDUSD"):
        tests.append((f"GAO_1430_{sym}", "GaoLH", sym, lambda cm, s=sym: r_gao_last_hour(s, cm, 0.40, 870)))
    # 4. Connors mean reversion (RSI2, Dbl7, IBS — two-sided!)
    for sym in MKTS:
        tests.append((f"RSI2_LS_{sym}", "RSI2", sym, lambda cm, s=sym: r_connors(s, cm, "rsi2", "LS")))
        tests.append((f"DBL7_LS_{sym}", "DBL7", sym, lambda cm, s=sym: r_connors(s, cm, "dbl7", "LS")))
        tests.append((f"IBS_LS_{sym}", "IBS", sym, lambda cm, s=sym: r_connors(s, cm, "ibs", "LS")))
    # 5. Macro CTA Crisis-Alpha (D1, low friction!)
    for sym in MKTS:
        tests.append((f"DON20_{sym}", "Don20", sym, lambda cm, s=sym: r_cta_d1(s, cm, "don20")))
        tests.append((f"DON40_{sym}", "Don40", sym, lambda cm, s=sym: r_cta_d1(s, cm, "don40")))
        tests.append((f"MEMA_{sym}", "MEMA", sym, lambda cm, s=sym: r_cta_d1(s, cm, "mema")))
        tests.append((f"SQZ_{sym}", "SQZ", sym, lambda cm, s=sym: r_cta_d1(s, cm, "sqz")))
    for sym in ("US100", "US30", "BRENTCMDUSD", "EURUSD"):
        tests.append((f"BRK_S_{sym}", "BearBrk", sym, lambda cm, s=sym: r_cta_d1(s, cm, "bear_brk")))
    # 6. S11 Sell-the-Rip Mirror + Safe-Haven Rotation + Apollo Bear
    for sym in ("US100", "US30", "XAUUSD", "BRENTCMDUSD", "USDJPY", "EURUSD"):
        tests.append((f"S11S_5d_{sym}", "S11Rip", sym, lambda cm, s=sym: r_s11_rip_short(s, cm, 5, "sma50")))
    tests.append(("SHR_AU_vs_US1", "SafeHav", "XAUUSD", lambda cm: r_safe_haven_rot("XAUUSD", "US100", cm, "flight_to_au")))
    tests.append(("SHR_US1S_vs_AU", "SafeHav", "US100", lambda cm: r_safe_haven_rot("US100", "XAUUSD", cm, "risk_off_eq")))
    for sym in ("US100", "US30", "BRENTCMDUSD", "EURUSD"):
        tests.append((f"APOB_{sym}", "ApoBear", sym, lambda cm, s=sym: r_s003_bear_short(s, cm, 200, 0.35)))

    print(f"Running {len(tests)} Round 8 deep-alpha tests strictly on 2018-2021 DEV...", flush=True)
    res = []
    for nm, fam, sym, fn in tests:
        r = _eval(nm, fam, sym, fn)
        if r is not None:
            res.append(r)

    res.sort(key=lambda x: x["cal2"], reverse=True)
    wins = [r for r in res if r["pf2"] >= 1.15 and r["h1_2x"] > 0 and r["h2_2x"] > 0]
    print(f"\n=== ROUND 8 STRICT 2x-COST WINNERS (PF2>=1.15, H1>0, H2>0): {len(wins)} / {len(res)} ===")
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

"""PHASE A: Thesis-Driven High-Claim Failed Strategy Rebuild Lab (STRICTLY 2018-2021 DEV ONLY!).

Zero peeking at 2022-2023! Zero FAM10/B6_HARD carryover! Vault >=2024 permanently sealed!
Rebuilds 8 high-claim strategies from PDFs/videos whose naive implementations failed or
diverged from claimed performance, fixing the REAL structural/microstructure mismatch:

  1. S002 Gotobi Fix (USDJPY M1, EURJPY M5): corporate 09:55 JST settlement flow (Long/Short/Both)
  2. S004 Turtle Soup Extended (P2.08 20d sweep trap, TWO-SIDED) across 7 markets
  3. S005 Inline 30m ORB (D1 SMA20 TWO-SIDED + compression<=1.3x, EOD vs 4R) across 6 markets
  4. S006 Regime-Switch Trend-Only (ER24+ADX14 hysteresis, TWO-SIDED Donchian, M15/H1) across 6 mkts
  5. S007 Gold Volatility-Band (fix WL 1.75x vs 3.07x via Chandelier trailing stop, H1/H4, L & LS)
  6. S008 USDJPY Volatility-Band (fix 2018-20 chop via ER/ADX + TWO-SIDED + Chandelier/72h)
  7. S009 USDJPY Asian->London BO (Asian compression + D1 SMA50 TWO-SIDED + NY close hold)
  8. S014a Gold London BO (Asian compression + D1 EMA50 TWO-SIDED + Chandelier/NY close)

Reports side-by-side: PF1, PF2, WR, WL ratio, Net1, Net2, H1/H2(2x), Cal2, Sh2, Fric%,
and explicit comparison vs original naive result & creator claim!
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
from BacktesterScripts.promax_holdout_2022_2023 import NORM_SYMS, REAL_SPREAD_FLOOR, _trade_metrics
from BacktesterScripts.run_exact_s001_to_s005 import gotobi_dates_for_range

DEV_START = pd.Timestamp("2018-01-01 00:00:00", tz="UTC")
DEV_END = pd.Timestamp("2022-01-01 00:00:00", tz="UTC")
DAYS_DEV = pd.date_range("2018-01-01", "2021-12-31", freq="D", tz="UTC")
OUT_JSON = REPO_ROOT / "reports" / "research_lab_high_claim_rebuilds_dev.json"

_BCACHE: dict[tuple[str, int], pd.DataFrame] = {}


def _bars(sym: str, tf: int) -> pd.DataFrame:
    k = (sym, tf)
    if k in _BCACHE:
        return _BCACHE[k]
    df, _ = load_bars(sym, tf, "pre2023")
    df = df[(df.index >= pd.Timestamp("2017-01-01", tz="UTC")) & (df.index < DEV_END)].copy()
    _BCACHE[k] = df
    return df


def _daily(trades: list) -> pd.Series:
    p = np.zeros(len(DAYS_DEV), dtype=float)
    imap = {d: i for i, d in enumerate(DAYS_DEV)}
    for t in trades:
        ts = pd.Timestamp(t.exit_time)
        if ts.tzinfo is None: ts = ts.tz_localize("UTC")
        i = imap.get(ts.normalize())
        if i is not None: p[i] += float(t.net_pnl_usd)
    return pd.Series(p, index=DAYS_DEV)


def _eval(name: str, family: str, claim: str, fn) -> dict | None:
    t1 = _clip(fn(1.0), DEV_START, DEV_END, True)
    if len(t1) < 18:
        return None
    t2 = _clip(fn(2.0), DEV_START, DEV_END, True)
    m1 = _trade_metrics(t1, 1.0, 4.0)
    m2 = _trade_metrics(t2, 1.0, 4.0)
    wins = [float(t.net_pnl_usd) for t in t1 if t.net_pnl_usd > 0]
    loss = [abs(float(t.net_pnl_usd)) for t in t1 if t.net_pnl_usd <= 0]
    wl = (float(np.mean(wins)) / float(np.mean(loss))) if (wins and loss and np.mean(loss) > 0) else 0.0
    g1 = sum(float(t.gross_pnl_usd) for t in t1)
    f1 = sum(float(t.spread_cost_usd + t.slippage_cost_usd + t.commission_usd + t.swap_cost_usd) for t in t1)
    d2 = _daily(t2)
    h1 = float(d2.loc[d2.index < pd.Timestamp("2020-01-01", tz="UTC")].sum())
    h2 = float(d2.loc[d2.index >= pd.Timestamp("2020-01-01", tz="UTC")].sum())
    eq = STARTING_EQ + np.cumsum(d2.to_numpy(dtype=float))
    pk = np.maximum.accumulate(np.insert(eq, 0, STARTING_EQ))[1:]
    mdd2 = float(abs(((eq - pk) / np.maximum(pk, STARTING_EQ) * 100.0).min()))
    cal2 = ((eq[-1] - STARTING_EQ) / 4.0) / max(mdd2, 0.5)
    ms2 = d2.resample("ME").sum().to_numpy(dtype=float)
    sd2 = float(np.std(ms2, ddof=1)) if len(ms2) > 1 else 0.0
    sh2 = (float(np.mean(ms2)) / sd2 * np.sqrt(12.0)) if sd2 > 0 else 0.0
    return {
        "name": name, "family": family, "claim": claim, "n": len(t1),
        "wr": round(m1["wr"], 1), "wl": round(wl, 2),
        "pf1": round(m1["pf"], 3), "pf2": round(m2["pf"], 3),
        "net1": round(m1["net"], 2), "net2": round(m2["net"], 2),
        "fric_pct": round(f1 / max(g1, 1.0) * 100.0, 1) if g1 > 0 else 999.0,
        "h1_2x": round(h1, 2), "h2_2x": round(h2, 2),
        "dd2": round(mdd2, 2), "cal2": round(cal2, 2), "sh2": round(sh2, 2),
        "n_short": sum(1 for t in t1 if t.direction == -1),
        "n_long": sum(1 for t in t1 if t.direction == 1),
    }


def _er(s: pd.Series, n: int = 24) -> pd.Series:
    chg = (s - s.shift(n)).abs()
    vol = s.diff().abs().rolling(n).sum().replace(0, np.nan)
    return (chg / vol).fillna(0.0)


def _adx(df: pd.DataFrame, n: int = 14) -> pd.Series:
    up = df["high"].diff(); dn = -df["low"].diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - df["close"].shift(1)).abs(), (df["low"] - df["close"].shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean().replace(0, np.nan)
    pdi = 100.0 * pd.Series(pdm, index=df.index).ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean() / atr
    mdi = 100.0 * pd.Series(mdm, index=df.index).ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean() / atr
    dx = 100.0 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


# 1. S002 GOTOBI FIX (EXACT corporate Tokyo 09:55 JST settlement flow!)
def r_s002_dev(sym: str, tf: int, cm: float, leg: str = "both") -> list:
    df = _bars(sym, tf)
    tk = df.copy(); tk.index = tk.index.tz_convert("Asia/Tokyo")
    gdays = gotobi_dates_for_range(2018, 2021)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False, price_normalized_spread=False)
    pm = PositionManager(PositionManagerConfig(f"S002_{sym}_{leg}", 102, "backtester", STARTING_EQ), eng)
    tk["day"] = tk.index.date; tk["mod"] = tk.index.hour * 60 + tk.index.minute
    fixed_lot = 0.001
    for d, g in tk.groupby("day", sort=True):
        if d not in gdays or d < DEV_START.date() or d >= DEV_END.date():
            continue
        # Exact PDF Leg 1: 03:00 -> 09:55 JST LONG; Leg 2: 09:55 -> 10:30 JST SHORT
        if leg in ("long", "both"):
            b_in = g[(g["mod"] >= 180) & (g["mod"] < 595)]; b_out = g[g["mod"] >= 595]
            if len(b_in) and len(b_out) and b_in.index[0] < b_out.index[0]:
                t_in, t_out = b_in.index[0].tz_convert("UTC"), b_out.index[0].tz_convert("UTC")
                p_in, p_out = float(b_in["open"].iloc[0]), float(b_out["open"].iloc[0])
                sp_in = float(b_in["spread"].iloc[0]) if ("spread" in g.columns and pd.notna(b_in["spread"].iloc[0]) and b_in["spread"].iloc[0] > 0) else None
                sp_out = float(b_out["spread"].iloc[0]) if ("spread" in g.columns and pd.notna(b_out["spread"].iloc[0]) and b_out["spread"].iloc[0] > 0) else None
                pm.log_trade_from_execution(sym, f"{d}_L", eng.execute_trade(sym, 1, p_in, p_out, fixed_lot, t_in, t_out, "gotobi_L", observed_entry_spread=sp_in, observed_exit_spread=sp_out, risk_usd_override=1.0), 1.0, 1.0)
        if leg in ("short", "both"):
            b_in = g[g["mod"] >= 595]; b_out = g[g["mod"] >= 630]
            if len(b_in) and len(b_out) and b_in.index[0] < b_out.index[0]:
                t_in, t_out = b_in.index[0].tz_convert("UTC"), b_out.index[0].tz_convert("UTC")
                p_in, p_out = float(b_in["open"].iloc[0]), float(b_out["open"].iloc[0])
                sp_in = float(b_in["spread"].iloc[0]) if ("spread" in g.columns and pd.notna(b_in["spread"].iloc[0]) and b_in["spread"].iloc[0] > 0) else None
                sp_out = float(b_out["spread"].iloc[0]) if ("spread" in g.columns and pd.notna(b_out["spread"].iloc[0]) and b_out["spread"].iloc[0] > 0) else None
                pm.log_trade_from_execution(sym, f"{d}_S", eng.execute_trade(sym, -1, p_in, p_out, fixed_lot, t_in, t_out, "gotobi_S", observed_entry_spread=sp_in, observed_exit_spread=sp_out, risk_usd_override=1.0), 1.0, 1.0)
    return pm.trades


# 2. S004 TURTLE SOUP EXTENDED (TWO-SIDED 20d liquidity sweep trap, ATR-scaled!)
def r_s004_dev(sym: str, cm: float, n_lb: int = 20, hold_d: int = 5) -> list:
    df = _bars(sym, 60)
    d1 = df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    d1["bc"] = df["close"].resample("1D").count().reindex(d1.index).fillna(0)
    d1["sp"] = df["spread"].resample("1D").median().reindex(d1.index) if "spread" in df.columns else np.nan
    d1 = d1[d1["bc"] >= 4].copy()
    tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()], axis=1).max(axis=1)
    a = tr.rolling(14).mean().shift(1).to_numpy()
    hi_n = d1["high"].rolling(n_lb).max().shift(1).to_numpy()
    lo_n = d1["low"].rolling(n_lb).min().shift(1).to_numpy()
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    sp = d1["sp"].to_numpy(); days = d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"S004_{sym}", 104, "backtester", STARTING_EQ), eng)
    i, n = n_lb + 5, len(d1)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0:
            # Sweep 20d high and close back below -> SHORT; sweep 20d low and close back above -> LONG (causal next open!)
            dr = -1 if (h[i] > hi_n[i] and c[i] < hi_n[i]) else (1 if (l[i] < lo_n[i] and c[i] > lo_n[i]) else 0)
            if dr != 0:
                ei = i + 1; entry = float(op[ei])
                sl_px = (h[i] + 0.25 * a[i]) if dr == -1 else (l[i] - 0.25 * a[i])
                if dr * (entry - sl_px) > 0:
                    tp_px = entry + dr * 2.5 * abs(entry - sl_px)
                    xi, xp, rsn = min(n - 1, ei + hold_d), float(c[min(n - 1, ei + hold_d)]), f"t_{hold_d}d"
                    for k in range(ei, xi + 1):
                        hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, tp_px)
                        if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
                    ds = days[ei].strftime("%Y-%m-%d")
                    if pm.request_signal_slot(sym, ds):
                        lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                        pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, tp_px, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er, ru)
                        i = xi + 1; continue
        i += 1
    return pm.trades


# 3. S005 30-MIN ORB (TWO-SIDED D1 SMA20 + range <= 1.3x median20, EOD vs 4R!)
def r_s005_dev(sym: str, cm: float, tp_r: float | None = 4.0) -> list:
    df = _bars(sym, 15)
    tz_name = "America/New_York" if sym in ("US100", "US30", "XAUUSD", "BRENTCMDUSD") else "Europe/London"
    sm, em, fm = (570, 600, 960) if tz_name == "America/New_York" else (480, 510, 960)
    loc = df.copy(); loc.index = loc.index.tz_convert(tz_name)
    loc["day"] = loc.index.normalize().tz_localize(None); loc["mod"] = loc.index.hour * 60 + loc.index.minute
    d1 = loc.resample("1D")["close"].last().dropna()
    d1.index = d1.index.tz_localize(None)
    sma20 = d1.rolling(20).mean().shift(1)
    prev_c = d1.shift(1)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"S005_{sym}", 105, "backtester", STARTING_EQ), eng)
    rngs: list[float] = []
    for d, g in loc.groupby("day", sort=True):
        orr = g[(g["mod"] >= sm) & (g["mod"] < em)]
        af = g[(g["mod"] >= em) & (g["mod"] <= fm)]
        if len(orr) < 2 or len(af) < 4: continue
        hi, lo = float(orr["high"].max()), float(orr["low"].min()); rng = hi - lo
        if d >= pd.Timestamp("2018-01-01") and len(rngs) >= 20 and rng > 0 and d in sma20.index:
            s_val, pc_val = float(sma20.loc[d]), float(prev_c.loc[d])
            med_r = float(np.median(rngs[-20:]))
            if np.isfinite(s_val) and np.isfinite(pc_val) and rng <= 1.3 * med_r:
                allow = 1 if pc_val > s_val else -1
                op, h, l, c = af["open"].to_numpy(), af["high"].to_numpy(), af["low"].to_numpy(), af["close"].to_numpy()
                sp = af["spread"].to_numpy() if "spread" in af.columns else None; idxs = af.index
                dr, ei, entry, sl_px, tp_px = 0, -1, 0.0, 0.0, None
                for k in range(len(af) - 1):
                    if dr == 0:
                        if allow == 1 and c[k] > hi:
                            dr, ei, entry, sl_px = 1, k + 1, float(op[k + 1]), lo
                            tp_px = (entry + tp_r * (entry - sl_px)) if tp_r else None
                        elif allow == -1 and c[k] < lo:
                            dr, ei, entry, sl_px = -1, k + 1, float(op[k + 1]), hi
                            tp_px = (entry - tp_r * (sl_px - entry)) if tp_r else None
                        if dr != 0 and dr * (entry - sl_px) <= 0:
                            dr = 99; break
                    elif k >= ei:
                        hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, tp_px)
                        if hit is not None:
                            ds = d.strftime("%Y-%m-%d")
                            if pm.request_signal_slot(sym, ds):
                                lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                                pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, hit[0], lots, idxs[ei].tz_convert("UTC"), idxs[k].tz_convert("UTC"), hit[1], sl_px, tp_px, _sp(sp, ei, sym), _sp(sp, k, sym), risk_usd_override=ru), er, ru)
                            dr = 99; break
                if 0 < abs(dr) < 90:
                    ds = d.strftime("%Y-%m-%d")
                    if pm.request_signal_slot(sym, ds):
                        lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                        pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, float(c[-1]), lots, idxs[ei].tz_convert("UTC"), idxs[-1].tz_convert("UTC"), "eod", sl_px, tp_px, _sp(sp, ei, sym), _sp(sp, -1, sym), risk_usd_override=ru), er, ru)
        rngs.append(rng)
    return pm.trades


# 4. S006 REGIME-SWITCHING TREND-ONLY (TWO-SIDED Donchian + ER24/ADX14 hysteresis!)
def r_s006_trend_dev(sym: str, tf: int, cm: float) -> list:
    df = _bars(sym, tf)
    er = _er(df["close"], 24).shift(1).to_numpy()
    adx = _adx(df, 14).shift(1).to_numpy()
    a = _atr(df, 14).shift(1).to_numpy()
    hi12 = df["high"].rolling(12).max().shift(1).to_numpy()
    lo12 = df["low"].rolling(12).min().shift(1).to_numpy()
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None; idxs = df.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"S006_{sym}_{tf}", 106, "backtester", STARTING_EQ), eng)
    in_trend = False
    i, n = 40, len(df)
    while i < n - 3:
        if np.isfinite(adx[i]):
            if (not in_trend) and adx[i] >= 25.0 and er[i] >= 0.35: in_trend = True
            elif in_trend and (adx[i] < 20.0 or er[i] < 0.20): in_trend = False
        ts_n = idxs[i + 1]
        if in_trend and ts_n >= DEV_START and ts_n < DEV_END and np.isfinite(a[i]) and a[i] > 0:
            dr = 1 if c[i] > hi12[i] else (-1 if c[i] < lo12[i] else 0)
            if dr != 0:
                ei = i + 1; entry = float(op[ei]); sl_px = entry - dr * 2.0 * float(a[i])
                peak = entry; xi, xp, rsn = min(n - 1, ei + 48), float(c[min(n - 1, ei + 48)]), "t_48b"
                for k in range(ei, xi + 1):
                    # Regime-flip hard exit OR Chandelier 2.5*ATR trail
                    peak = max(peak, float(h[k])) if dr == 1 else min(peak, float(l[k]))
                    cur_sl = max(sl_px, peak - 2.5 * float(a[k])) if (dr == 1 and np.isfinite(a[k])) else (min(sl_px, peak + 2.5 * float(a[k])) if (dr == -1 and np.isfinite(a[k])) else sl_px)
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), cur_sl, None)
                    if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
                    if k > ei and np.isfinite(adx[k]) and adx[k] < 18.0:
                        xi = min(n - 1, k + 1); xp = float(op[xi]); rsn = "regime_off"; break
                ds = ts_n.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, ts_n, idxs[xi], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
                    i = xi + 1; continue
        i += 1
    return pm.trades


# 5 & 6. S007 GOLD & S008 USDJPY VOLATILITY-BAND BREAKOUT WITH CHANDELIER TRAIL (fixes WL 1.75x -> 3x!)
def r_volband_chandelier_dev(sym: str, tf: int, cm: float, both: bool, k_band: float = 2.0, er_min: float = 0.0, ch_mult: float = 3.0) -> list:
    df = _bars(sym, tf)
    a_s = _atr(df, 20).shift(1)
    mid = df["close"].rolling(20).mean().shift(1)
    ua = (mid + k_band * a_s).to_numpy(); la = (mid - k_band * a_s).to_numpy()
    a = a_s.to_numpy()
    er = _er(df["close"], 24).shift(1).to_numpy()
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None; idxs = df.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"VB_{sym}_{tf}", 107, "backtester", STARTING_EQ), eng)
    i, n = 45, len(df)
    while i < n - 3:
        ts_n = idxs[i + 1]
        if ts_n >= DEV_START and ts_n < DEV_END and np.isfinite(a[i]) and a[i] > 0 and er[i] >= er_min:
            dr = 1 if (c[i - 1] <= ua[i - 1] and c[i] > ua[i]) else (-1 if (both and c[i - 1] >= la[i - 1] and c[i] < la[i]) else 0)
            if dr != 0:
                ei = i + 1; entry = float(op[ei]); init_sl = entry - dr * 2.5 * float(a[i])
                peak = entry; cur_sl = init_sl
                max_b = 120 if tf == 60 else 60
                xi, xp, rsn = min(n - 1, ei + max_b), float(c[min(n - 1, ei + max_b)]), f"max_{max_b}b"
                for k in range(ei, xi + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), cur_sl, None)
                    if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
                    if dr == 1:
                        peak = max(peak, float(h[k]))
                        if np.isfinite(a[k]): cur_sl = max(cur_sl, peak - ch_mult * float(a[k]))
                    else:
                        peak = min(peak, float(l[k]))
                        if np.isfinite(a[k]): cur_sl = min(cur_sl, peak + ch_mult * float(a[k]))
                ds = ts_n.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, entry, init_sl, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, ts_n, idxs[xi], rsn, init_sl, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
                    i = xi + 1; continue
        i += 1
    return pm.trades


# 7 & 8. S009 USDJPY & S014a GOLD LONDON BREAKOUT (Asian compression + D1 EMA50 TWO-SIDED + NY close!)
def r_london_bo_compressed_dev(sym: str, cm: float, comp_k: float = 0.9, both: bool = True, end_hr: int = 20) -> list:
    df = _bars(sym, 15)
    loc = df.copy(); loc.index = loc.index.tz_convert("Europe/London")
    loc["day"] = loc.index.normalize().tz_localize(None); loc["hr"] = loc.index.hour
    d1 = loc.resample("1D")["close"].last().dropna()
    d1.index = d1.index.tz_localize(None)
    ema50 = d1.ewm(span=50, adjust=False).mean().shift(1)
    prev_c = d1.shift(1)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"LBO_{sym}", 109, "backtester", STARTING_EQ), eng)
    arngs: list[float] = []
    for d, g in loc.groupby("day", sort=True):
        asia = g[(g["hr"] >= 0) & (g["hr"] < 7)]
        post = g[(g["hr"] >= 7) & (g["hr"] < end_hr)]
        if len(asia) < 12 or len(post) < 8: continue
        hi, lo = float(asia["high"].max()), float(asia["low"].min()); rng = hi - lo
        if d >= pd.Timestamp("2018-01-01") and len(arngs) >= 20 and rng > 0 and d in ema50.index:
            med_r = float(np.median(arngs[-20:]))
            em_v, pc_v = float(ema50.loc[d]), float(prev_c.loc[d])
            if rng <= comp_k * med_r and np.isfinite(em_v) and np.isfinite(pc_v):
                allow = 1 if pc_v > em_v else (-1 if both else 0)
                if allow != 0:
                    op, h, l, c = post["open"].to_numpy(), post["high"].to_numpy(), post["low"].to_numpy(), post["close"].to_numpy()
                    sp = post["spread"].to_numpy() if "spread" in post.columns else None; idxs = post.index
                    dr, ei, entry, sl_px = 0, -1, 0.0, 0.0
                    for k in range(len(post) - 1):
                        if dr == 0:
                            if allow == 1 and c[k] > hi: dr, ei, entry, sl_px = 1, k + 1, float(op[k + 1]), lo
                            elif allow == -1 and c[k] < lo: dr, ei, entry, sl_px = -1, k + 1, float(op[k + 1]), hi
                            if dr != 0 and dr * (entry - sl_px) <= 0: dr = 99; break
                        elif k >= ei:
                            hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                            if hit is not None:
                                ds = d.strftime("%Y-%m-%d")
                                if pm.request_signal_slot(sym, ds):
                                    lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, hit[0], lots, idxs[ei].tz_convert("UTC"), idxs[k].tz_convert("UTC"), hit[1], sl_px, None, _sp(sp, ei, sym), _sp(sp, k, sym), risk_usd_override=ru), er_r, ru)
                                dr = 99; break
                    if 0 < abs(dr) < 90:
                        ds = d.strftime("%Y-%m-%d")
                        if pm.request_signal_slot(sym, ds):
                            lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                            pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, float(c[-1]), lots, idxs[ei].tz_convert("UTC"), idxs[-1].tz_convert("UTC"), "ny_close", sl_px, None, _sp(sp, ei, sym), _sp(sp, -1, sym), risk_usd_override=ru), er_r, ru)
        arngs.append(rng)
    return pm.trades


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    tests = [
        # S002 Gotobi Fix (PDF claimed PF 1.37-1.48)
        ("S002_USDJPY_M1_Both",  "S002", "PF 1.37-1.48", lambda cm: r_s002_dev("USDJPY", 1, cm, "both")),
        ("S002_USDJPY_M1_Long",  "S002", "PF 1.37-1.48", lambda cm: r_s002_dev("USDJPY", 1, cm, "long")),
        ("S002_USDJPY_M1_Short", "S002", "PF 1.37-1.48", lambda cm: r_s002_dev("USDJPY", 1, cm, "short")),
        ("S002_EURJPY_M5_Both",  "S002", "PF 1.37",      lambda cm: r_s002_dev("EURJPY", 5, cm, "both")),
        ("S002_GBPJPY_M15_Both", "S002", "PF 1.37",      lambda cm: r_s002_dev("GBPJPY", 15, cm, "both")),
        # S004 Turtle Soup Extended (TWO-SIDED 20d sweep trap across 7 markets, PDF P2.08 PF 1.68)
        *[
            (f"S004_TS20_{s}", "S004", "PF 1.68", lambda cm, sym=s: r_s004_dev(sym, cm, 20, 5))
            for s in ("US100", "US30", "XAUUSD", "USDJPY", "EURUSD", "EURGBP", "BRENTCMDUSD")
        ],
        # S005 Inline 30m ORB (TWO-SIDED D1 SMA20 + compression<=1.3x, EOD & 4R!)
        *[
            (f"S005_ORB_{s}_4R",  "S005", "PF 1.50(US100)/1.12(AU)", lambda cm, sym=s: r_s005_dev(sym, cm, 4.0))
            for s in ("US100", "US30", "XAUUSD", "EURUSD", "USDJPY", "BRENTCMDUSD")
        ],
        *[
            (f"S005_ORB_{s}_EOD", "S005", "PF 1.50(US100)", lambda cm, sym=s: r_s005_dev(sym, cm, None))
            for s in ("US100", "US30", "XAUUSD", "BRENTCMDUSD")
        ],
        # S006 Regime-Switch Trend-Only (TWO-SIDED ER24+ADX14 Donchian, M15 & H1!)
        *[
            (f"S006_T_{s}_H1",  "S006", "PF 1.30", lambda cm, sym=s: r_s006_trend_dev(sym, 60, cm))
            for s in ("US100", "US30", "XAUUSD", "USDJPY", "EURUSD", "BRENTCMDUSD")
        ],
        *[
            (f"S006_T_{s}_M15", "S006", "PF 1.30", lambda cm, sym=s: r_s006_trend_dev(sym, 15, cm))
            for s in ("US100", "XAUUSD", "USDJPY", "BRENTCMDUSD")
        ],
        # S007 Gold Volatility-Band w/ Chandelier trail (fix WL 1.75x -> 3.07x!)
        ("S007_AU_H1_L_Ch3",  "S007", "PF 1.33, WL 3.07x", lambda cm: r_volband_chandelier_dev("XAUUSD", 60, cm, False, 2.0, 0.0, 3.0)),
        ("S007_AU_H1_LS_Ch3", "S007", "PF 1.33, WL 3.07x", lambda cm: r_volband_chandelier_dev("XAUUSD", 60, cm, True,  2.0, 0.0, 3.0)),
        ("S007_AU_H4_L_Ch3",  "S007", "PF 1.33, WL 3.07x", lambda cm: r_volband_chandelier_dev("XAUUSD", 240, cm, False, 2.0, 0.0, 3.0)),
        ("S007_AU_H4_LS_Ch3", "S007", "PF 1.33, WL 3.07x", lambda cm: r_volband_chandelier_dev("XAUUSD", 240, cm, True,  2.0, 0.0, 3.0)),
        # S008 USDJPY Volatility-Band (Chandelier + ER + Two-Sided!)
        ("S008_YJ_H1_L_Ch3",    "S008", "PF 1.84, WL 1.89x", lambda cm: r_volband_chandelier_dev("USDJPY", 60, cm, False, 2.2, 0.0, 3.0)),
        ("S008_YJ_H1_LS_Ch3",   "S008", "PF 1.84",           lambda cm: r_volband_chandelier_dev("USDJPY", 60, cm, True,  2.2, 0.0, 3.0)),
        ("S008_YJ_H1_LS_ER30",  "S008", "PF 1.84",           lambda cm: r_volband_chandelier_dev("USDJPY", 60, cm, True,  2.2, 0.30, 3.0)),
        ("S008_YJ_H4_LS_Ch3",   "S008", "PF 1.84",           lambda cm: r_volband_chandelier_dev("USDJPY", 240, cm, True,  2.0, 0.0, 3.0)),
        # Also test S008 VolBand Chandelier LS on BRENT & EURUSD!
        ("S008_BR_H4_LS_Ch3",   "S008", "Cross-mkt",         lambda cm: r_volband_chandelier_dev("BRENTCMDUSD", 240, cm, True, 2.0, 0.0, 3.0)),
        ("S008_EU_H4_LS_Ch3",   "S008", "Cross-mkt",         lambda cm: r_volband_chandelier_dev("EURUSD", 240, cm, True, 2.0, 0.0, 3.0)),
        # S009 USDJPY & S014a Gold London BO (Asian compression + D1 EMA50 Two-Sided + NY close!)
        ("S009_YJ_LBO_LS_C09",  "S009", "PF 1.35", lambda cm: r_london_bo_compressed_dev("USDJPY", cm, 0.9, True, 20)),
        ("S009_YJ_LBO_L_C09",   "S009", "PF 1.35", lambda cm: r_london_bo_compressed_dev("USDJPY", cm, 0.9, False, 20)),
        ("S014a_AU_LBO_LS_C09", "S014a", "+169% gross", lambda cm: r_london_bo_compressed_dev("XAUUSD", cm, 0.9, True, 20)),
        ("S014a_AU_LBO_LS_C12", "S014a", "+169% gross", lambda cm: r_london_bo_compressed_dev("XAUUSD", cm, 1.2, True, 20)),
        ("S014a_EU_LBO_LS_C09", "S014a", "Cross-mkt",   lambda cm: r_london_bo_compressed_dev("EURUSD", cm, 0.9, True, 20)),
    ]

    print(f"\nRunning {len(tests)} thesis-driven high-claim rebuilds strictly on 2018-2021 DEV...", flush=True)
    res = []
    for nm, fam, cl, fn in tests:
        r = _eval(nm, fam, cl, fn)
        if r is not None:
            res.append(r)

    res.sort(key=lambda x: (x["pf2"] >= 1.15 and x["h1_2x"] > 0 and x["h2_2x"] > 0, x["cal2"]), reverse=True)
    winners = [r for r in res if r["pf2"] >= 1.15 and r["h1_2x"] > 0 and r["h2_2x"] > 0]
    print(f"\n=== STRONG 2x-COST WINNERS (PF2>=1.15, H1>0, H2>0): {len(winners)} / {len(res)} ===")
    for r in winners:
        print(f"  ★{r['name']:22s} [{r['family']:5s}] | n={r['n']:3d} (L{r['n_long']}/S{r['n_short']}) | WR={r['wr']:4.1f}% WL={r['wl']:4.2f}x | PF1={r['pf1']:5.2f} PF2={r['pf2']:5.2f} | Net1=${r['net1']:+6.2f} Net2=${r['net2']:+6.2f} | Fric={r['fric_pct']:4.1f}% | H1/H2={r['h1_2x']:+5.1f}/{r['h2_2x']:+5.1f} | Cal2={r['cal2']:+.2f} Sh2={r['sh2']:+.2f}")

    print("\n--- Runners-Up / Positive 1x (PF1 >= 1.05) ---")
    for r in [x for x in res if x not in winners and x["pf1"] >= 1.05]:
        print(f"   {r['name']:22s} [{r['family']:5s}] | n={r['n']:3d} (L{r['n_long']}/S{r['n_short']}) | WR={r['wr']:4.1f}% WL={r['wl']:4.2f}x | PF1={r['pf1']:5.2f} PF2={r['pf2']:5.2f} | Net1=${r['net1']:+6.2f} Net2=${r['net2']:+6.2f} | Fric={r['fric_pct']:4.1f}% | H1/H2={r['h1_2x']:+5.1f}/{r['h2_2x']:+5.1f} | Cal2={r['cal2']:+.2f}")

    print("\n--- Honest Failures (PF1 < 1.05) ---")
    for r in [x for x in res if x["pf1"] < 1.05]:
        print(f"   {r['name']:22s} [{r['family']:5s}] | n={r['n']:3d} | PF1={r['pf1']:4.2f} PF2={r['pf2']:4.2f} | Net1=${r['net1']:+6.2f} | Claim={r['claim']}")

    OUT_JSON.write_text(json.dumps({"winners": winners, "all_results": res}, indent=2))
    print(f"\nSAVED: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

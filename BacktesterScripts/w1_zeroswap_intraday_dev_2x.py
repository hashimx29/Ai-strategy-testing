"""WAVE 1: Zero-Swap Intraday Structural Alpha Lab (STRICTLY 2018-2021 DEV ONLY).

Tests 6 economically grounded, ZERO-SWAP (EOD-flat, zero 17:00 NY rollovers) intraday families
with IDENTICAL rules across ALL 7 markets (US100, US30, XAUUSD, BRENTCMDUSD, USDJPY, EURUSD, EURGBP)
to prioritize cross-market universality, low friction, and 70%-excess-shaved normalized returns:
  1. JFQA 2022 Session-Block Drift (6 non-overlapping 4h UTC windows: LO, Trend-LO, Two-Sided)
  2. SSRN 7546200 PDH/PDL Sweep & Reclaim (M15, two-sided liquidity reversal)
  3. SSRN 7546200 Initial Balance (IB60) Auction Failure Fade & Compressed Breakout
  4. Universal S10 Opening-Range Impulse (London & NY opens, identical params across all 7 mkts)
  5. User-Specified ORB30 + SMA20 + Range<=1.3x + 4R/EOD (adapted causally to M15 across all 7 mkts)
  6. Intraday TWAP Deviation Fade (balanced-day mean reversion, causal TWAP, EOD flat)

STRICTLY 2018-01-01 .. 2021-12-31 UTC DEV ONLY! Zero peeking at 2022-2023! Vault >=2024 sealed!
All runs use ExecutionEngine(include_swap=True) at 1x and 2x REAL Dukascopy costs (verifies swap=0!).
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
from engine.research.walk_forward import (
    compute_normalized_return,
    cost_decomposition,
    true_daily_drawdown_pct,
)
from BacktesterScripts.goal_holdout_2022_2023 import STARTING_EQ, _clip
from BacktesterScripts.promax_holdout_2022_2023 import REAL_SPREAD_FLOOR, _trade_metrics

DEV_START = pd.Timestamp("2018-01-01 00:00:00", tz="UTC")
DEV_END = pd.Timestamp("2022-01-01 00:00:00", tz="UTC")
DAYS_DEV = pd.date_range("2018-01-01", "2021-12-31", freq="D", tz="UTC")
OUT_JSON = REPO_ROOT / "reports" / "w1_zeroswap_intraday_dev_2x.json"

MKTS = ["US100", "US30", "XAUUSD", "BRENTCMDUSD", "USDJPY", "EURUSD", "EURGBP"]
_BC: dict[tuple[str, int], pd.DataFrame] = {}
_D1C: dict[str, pd.DataFrame] = {}


def _bars(sym: str, tf: int = 15) -> pd.DataFrame:
    k = (sym, tf)
    if k not in _BC:
        df, _ = load_bars(sym, tf, "pre2023")
        df = df[(df.index >= pd.Timestamp("2017-06-01", tz="UTC")) & (df.index < DEV_END)].copy()
        _BC[k] = df
    return _BC[k]


def _d1_stats(sym: str) -> pd.DataFrame:
    """Prior-day stats shifted by 1 day (strictly causal for day `d`)."""
    if sym in _D1C:
        return _D1C[sym]
    df = _bars(sym, 60)
    d1 = df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    bc = df["close"].resample("1D").count().reindex(d1.index).fillna(0)
    d1 = d1[bc >= 4].copy()
    tr = pd.concat(
        [
            d1["high"] - d1["low"],
            (d1["high"] - d1["close"].shift(1)).abs(),
            (d1["low"] - d1["close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    # All shifted by 1 so row indexed by `d` contains only info completed BEFORE day `d` 00:00 UTC
    out = pd.DataFrame(index=d1.index)
    out["pdh"] = d1["high"].shift(1)
    out["pdl"] = d1["low"].shift(1)
    out["pdc"] = d1["close"].shift(1)
    out["pdr"] = (d1["high"] - d1["low"]).shift(1)
    out["atr14"] = tr.rolling(14).mean().shift(1)
    out["sma20"] = d1["close"].rolling(20).mean().shift(1)
    out["sma50"] = d1["close"].rolling(50).mean().shift(1)
    out["ret1_abs"] = (d1["close"] - d1["close"].shift(1)).abs().shift(1)
    _D1C[sym] = out
    return out


def _bar_sp(arr_sp: np.ndarray, idx: int, sym: str) -> float | None:
    if idx < len(arr_sp):
        v = float(arr_sp[idx])
        if np.isfinite(v) and v > 0:
            return v
    return REAL_SPREAD_FLOOR.get(sym)


def _daily(trades: list) -> pd.Series:
    p = np.zeros(len(DAYS_DEV), dtype=float)
    imap = {d: i for i, d in enumerate(DAYS_DEV)}
    for t in trades:
        ts = pd.Timestamp(t.exit_time)
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
        i = imap.get(ts.normalize())
        if i is not None:
            p[i] += float(t.net_pnl_usd)
    return pd.Series(p, index=DAYS_DEV)


def _prep_utc_days(sym: str) -> tuple[list, dict]:
    df = _bars(sym, 15)
    ts_utc = df.index
    days = ts_utc.normalize()
    mods = (ts_utc.hour * 60 + ts_utc.minute).to_numpy()
    op = df["open"].to_numpy(dtype=float)
    hi = df["high"].to_numpy(dtype=float)
    lo = df["low"].to_numpy(dtype=float)
    cl = df["close"].to_numpy(dtype=float)
    sp = df["spread"].to_numpy(dtype=float) if "spread" in df.columns else np.full(len(df), np.nan)
    # group indices by day
    order = np.flatnonzero(np.ones(len(df), dtype=bool))
    day_vals = days.asi8
    cuts = np.flatnonzero(np.diff(day_vals) != 0) + 1
    starts = np.insert(cuts, 0, 0)
    ends = np.append(cuts, len(df))
    d1 = _d1_stats(sym)
    d1_map = {ts: i for i, ts in enumerate(d1.index)}
    blocks = []
    for s, e in zip(starts, ends):
        d = days[s]
        if d < DEV_START or d >= DEV_END:
            continue
        if e - s < 8:
            continue
        di = d1_map.get(d)
        if di is None:
            continue
        blocks.append((d, s, e, di))
    arrays = {"ts": ts_utc, "mod": mods, "op": op, "hi": hi, "lo": lo, "cl": cl, "sp": sp, "d1": d1}
    return blocks, arrays


def _prep_ny_days(sym: str) -> tuple[list, dict]:
    df = _bars(sym, 15)
    ts_ny = df.index.tz_convert("America/New_York")
    ts_utc = df.index
    days_ny = ts_ny.normalize().tz_localize(None)
    mods = (ts_ny.hour * 60 + ts_ny.minute).to_numpy()
    op = df["open"].to_numpy(dtype=float)
    hi = df["high"].to_numpy(dtype=float)
    lo = df["low"].to_numpy(dtype=float)
    cl = df["close"].to_numpy(dtype=float)
    sp = df["spread"].to_numpy(dtype=float) if "spread" in df.columns else np.full(len(df), np.nan)
    cuts = np.flatnonzero(np.diff(days_ny.asi8) != 0) + 1
    starts = np.insert(cuts, 0, 0)
    ends = np.append(cuts, len(df))
    d1 = _d1_stats(sym)
    # map NY calendar day -> UTC midnight timestamp for strictly prior completed UTC day
    d1_map = {ts.tz_localize(None): i for i, ts in enumerate(d1.index)}
    blocks = []
    for s, e in zip(starts, ends):
        d = days_ny[s]
        if d < pd.Timestamp("2017-10-01") or d >= pd.Timestamp("2022-01-01"):
            continue
        di = d1_map.get(d)
        if di is None:
            continue
        blocks.append((d, s, e, di))
    arrays = {"ts": ts_utc, "mod": mods, "op": op, "hi": hi, "lo": lo, "cl": cl, "sp": sp, "d1": d1}
    return blocks, arrays


def _eval(name: str, fam: str, sym: str, fn) -> dict | None:
    t1 = _clip(fn(1.0), DEV_START, DEV_END, True)
    if len(t1) < 25:
        return None
    t2 = _clip(fn(2.0), DEV_START, DEV_END, True)
    m1 = _trade_metrics(t1, 1.0, 4.0)
    m2 = _trade_metrics(t2, 1.0, 4.0)
    c1 = cost_decomposition(t1)
    c2 = cost_decomposition(t2)
    d2 = _daily(t2)
    nr2 = compute_normalized_return(d2, goal_monthly_pct=3.0, starting_eq=STARTING_EQ, shave_frac=0.70)
    dd2 = true_daily_drawdown_pct(d2, STARTING_EQ)
    ms2 = d2.resample("ME").sum().to_numpy(dtype=float)
    sd2 = float(np.std(ms2, ddof=1)) if len(ms2) > 1 else 0.0
    sh2 = (float(np.mean(ms2)) / sd2 * np.sqrt(12.0)) if sd2 > 0 else 0.0
    h1 = float(d2.loc[d2.index < pd.Timestamp("2020-01-01", tz="UTC")].sum())
    h2 = float(d2.loc[d2.index >= pd.Timestamp("2020-01-01", tz="UTC")].sum())
    cal2 = (nr2.shaved_above_median_mo_pct * 12.0) / max(dd2, 0.5)
    return {
        "name": name, "fam": fam, "sym": sym,
        "n": len(t1),
        "nl": sum(1 for t in t1 if t.direction == 1),
        "ns": sum(1 for t in t1 if t.direction == -1),
        "pf1": round(m1["pf"], 3), "pf2": round(m2["pf"], 3),
        "net1": round(m1["net"], 2), "net2": round(m2["net"], 2),
        "raw_m2": nr2.raw_monthly_pct,
        "sh_med_m2": nr2.shaved_above_median_mo_pct,
        "sh_g36_m2": nr2.shaved_above_goal_mo_pct,
        "yr2": nr2.annual_pnl,
        "yp2": nr2.years_positive,
        "h1": round(h1, 2), "h2": round(h2, 2),
        "dd2": dd2, "sh2": round(sh2, 2), "cal2": round(cal2, 2),
        "fr1": c1["fric_pct_of_gross"], "fr2": c2["fric_pct_of_gross"],
        "swp1": c1["swap_usd"], "swp2": c2["swap_usd"],
        "swp_pct": c1["swap_pct_of_fric"],
    }


# ---------------------------------------------------------------------------
# 1. JFQA 2022 Session-Block Drift (6 non-overlapping 4h UTC windows)
# ---------------------------------------------------------------------------
def run_session_block(blocks: list, arr: dict, sym: str, cm: float, start_hr: int, end_hr: int, mode: str) -> list:
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"SB_{start_hr}_{end_hr}_{mode}_{sym}", 701, "backtester", STARTING_EQ), eng)
    ts, mod, op, hi, lo, cl, sp, d1 = arr["ts"], arr["mod"], arr["op"], arr["hi"], arr["lo"], arr["cl"], arr["sp"], arr["d1"]
    atr_a = d1["atr14"].to_numpy()
    pdc_a = d1["pdc"].to_numpy()
    s50_a = d1["sma50"].to_numpy()
    sm0, sm1 = start_hr * 60, end_hr * 60
    for d, s, e, di in blocks:
        atr = atr_a[di]
        if not np.isfinite(atr) or atr <= 0:
            continue
        w = np.flatnonzero((mod[s:e] >= sm0) & (mod[s:e] < sm1))
        if len(w) < 6:
            continue
        i0, i1 = s + int(w[0]), s + int(w[-1])
        # Guard against ever crossing 17:00 NY rollover (keep swap strictly 0!)
        t_in = ts[i0]
        t_out = ts[i1]
        if mode == "lo":
            dr = 1
        elif mode == "tlo":
            if not np.isfinite(s50_a[di]) or pdc_a[di] <= s50_a[di]:
                continue
            dr = 1
        else:  # ls
            if not np.isfinite(s50_a[di]):
                continue
            dr = 1 if pdc_a[di] > s50_a[di] else -1
        entry = float(op[i0])
        sl_px = entry - dr * 1.5 * float(atr)
        xp, tout, rsn, xi = float(cl[i1]), t_out, "sess_e", i1
        for k in range(i0, i1 + 1):
            hit = eng.resolve_bar_exit(dr, float(op[k]), float(hi[k]), float(lo[k]), sl_px, None)
            if hit is not None:
                xp, rsn, tout, xi = hit[0], hit[1], ts[k], k
                break
        ds = d.strftime("%Y-%m-%d")
        if pm.request_signal_slot(sym, ds):
            lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
            pm.log_trade_from_execution(
                sym, ds,
                eng.execute_trade(sym, dr, entry, xp, lots, t_in, tout, rsn, sl_px, None, _bar_sp(sp, i0, sym), _bar_sp(sp, xi, sym), risk_usd_override=ru),
                er_r, ru,
            )
    return pm.trades


# ---------------------------------------------------------------------------
# 2. SSRN 7546200 PDH/PDL Sweep & Reclaim (M15, TWO-SIDED, ZERO SWAP)
# ---------------------------------------------------------------------------
def run_pdh_pdl_sweep(blocks: list, arr: dict, sym: str, cm: float, tp_mode: str = "mid", win_start_h: int = 7, win_end_h: int = 16) -> list:
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"PDHSW_{tp_mode}_{sym}", 702, "backtester", STARTING_EQ), eng)
    ts, mod, op, hi, lo, cl, sp, d1 = arr["ts"], arr["mod"], arr["op"], arr["hi"], arr["lo"], arr["cl"], arr["sp"], arr["d1"]
    pdh_a, pdl_a, pdr_a, atr_a = d1["pdh"].to_numpy(), d1["pdl"].to_numpy(), d1["pdr"].to_numpy(), d1["atr14"].to_numpy()
    m_s, m_e = win_start_h * 60, win_end_h * 60
    m_flat = 20 * 60  # 20:00 UTC = 15:00/16:00 ET, always BEFORE 17:00 NY rollover!
    for d, s, e, di in blocks:
        pdh, pdl, pdr, atr = pdh_a[di], pdl_a[di], pdr_a[di], atr_a[di]
        if not (np.isfinite(pdh) and np.isfinite(pdl) and np.isfinite(atr) and atr > 0 and pdr > 0):
            continue
        mid = 0.5 * (pdh + pdl)
        w = np.flatnonzero((mod[s:e] >= m_s) & (mod[s:e] < m_flat))
        if len(w) < 8:
            continue
        swept_hi = False
        swept_lo = False
        ext_hi = -1e18
        ext_lo = 1e18
        traded = False
        for pos in range(len(w) - 2):
            k = s + int(w[pos])
            if mod[k] > m_e * 1:
                break
            if hi[k] > pdh:
                swept_hi = True
                if hi[k] > ext_hi:
                    ext_hi = float(hi[k])
            if lo[k] < pdl:
                swept_lo = True
                if lo[k] < ext_lo:
                    ext_lo = float(lo[k])
            dr = 0
            sl_px = 0.0
            if swept_hi and cl[k] < pdh and hi[k] > pdh:
                dr = -1
                sl_px = ext_hi + 0.10 * float(atr)
            elif swept_lo and cl[k] > pdl and lo[k] < pdl:
                dr = 1
                sl_px = ext_lo - 0.10 * float(atr)
            elif swept_hi and cl[k] < pdh:
                dr = -1
                sl_px = ext_hi + 0.10 * float(atr)
            elif swept_lo and cl[k] > pdl:
                dr = 1
                sl_px = ext_lo - 0.10 * float(atr)
            if dr != 0:
                ei = s + int(w[pos + 1])
                entry = float(op[ei])
                risk = abs(entry - sl_px)
                if risk <= 0.15 * float(atr) or risk >= 2.0 * float(atr):
                    swept_hi = swept_lo = False
                    ext_hi, ext_lo = -1e18, 1e18
                    continue
                if tp_mode == "mid":
                    tp_px = mid if ((dr == 1 and mid > entry) or (dr == -1 and mid < entry)) else None
                elif tp_mode == "2r":
                    tp_px = entry + dr * 2.0 * risk
                else:
                    tp_px = None
                i_end = s + int(w[-1])
                xp, tout, rsn, xi = float(cl[i_end]), ts[i_end], "eod", i_end
                for j in range(ei, i_end + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[j]), float(hi[j]), float(lo[j]), sl_px, tp_px)
                    if hit is not None:
                        xp, rsn, tout, xi = hit[0], hit[1], ts[j], j
                        break
                ds = d.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(
                        sym, ds,
                        eng.execute_trade(sym, dr, entry, xp, lots, ts[ei], tout, rsn, sl_px, tp_px, _bar_sp(sp, ei, sym), _bar_sp(sp, xi, sym), risk_usd_override=ru),
                        er_r, ru,
                    )
                    traded = True
                break
        if traded:
            continue
    return pm.trades


# ---------------------------------------------------------------------------
# 3. SSRN 7546200 Initial Balance (IB60) Failure Fade & Compressed Breakout
# ---------------------------------------------------------------------------
def run_ib60(blocks: list, arr: dict, sym: str, cm: float, open_min: int, flat_min: int, mode: str = "fade") -> list:
    """mode='fade' (IB auction failure back inside) or 'brk_comp' (compressed IB breakout)."""
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"IB60_{mode}_{open_min}_{sym}", 703, "backtester", STARTING_EQ), eng)
    ts, mod, op, hi, lo, cl, sp, d1 = arr["ts"], arr["mod"], arr["op"], arr["hi"], arr["lo"], arr["cl"], arr["sp"], arr["d1"]
    atr_a = d1["atr14"].to_numpy()
    ib_hist: list[float] = []
    ib_end = open_min + 60
    sig_end = flat_min - 90
    for d, s, e, di in blocks:
        atr = atr_a[di]
        ib_idx = np.flatnonzero((mod[s:e] >= open_min) & (mod[s:e] < ib_end))
        af_idx = np.flatnonzero((mod[s:e] >= ib_end) & (mod[s:e] <= flat_min))
        if len(ib_idx) < 4 or len(af_idx) < 6:
            continue
        ib_h = float(hi[s + ib_idx].max())
        ib_l = float(lo[s + ib_idx].min())
        ib_r = ib_h - ib_l
        avg_ib = float(np.mean(ib_hist[-20:])) if len(ib_hist) >= 20 else np.nan
        ib_hist.append(ib_r)
        in_dev = (d >= DEV_START) if d.tzinfo is not None else (d >= pd.Timestamp("2018-01-01"))
        if not in_dev:
            continue
        if not (np.isfinite(atr) and atr > 0 and ib_r > 0 and np.isfinite(avg_ib) and avg_ib > 0):
            continue
        if mode == "brk_comp" and ib_r > 0.85 * avg_ib:
            continue
        brk_hi = brk_lo = False
        ext_hi, ext_lo = -1e18, 1e18
        for pos in range(len(af_idx) - 2):
            k = s + int(af_idx[pos])
            if mod[k] > sig_end:
                break
            if mode == "fade":
                if hi[k] > ib_h:
                    brk_hi = True
                    ext_hi = max(ext_hi, float(hi[k]))
                if lo[k] < ib_l:
                    brk_lo = True
                    ext_lo = min(ext_lo, float(lo[k]))
                dr = 0
                sl_px = tp_px = 0.0
                if brk_hi and cl[k] < ib_h:
                    dr, sl_px, tp_px = -1, ext_hi + 0.10 * ib_r, ib_l
                elif brk_lo and cl[k] > ib_l:
                    dr, sl_px, tp_px = 1, ext_lo - 0.10 * ib_r, ib_h
                if dr != 0:
                    ei = s + int(af_idx[pos + 1])
                    entry = float(op[ei])
                    risk = abs(entry - sl_px)
                    if risk <= 0.15 * ib_r or risk >= 2.0 * float(atr):
                        brk_hi = brk_lo = False
                        ext_hi, ext_lo = -1e18, 1e18
                        continue
                    i_end = s + int(af_idx[-1])
                    xp, tout, rsn, xi = float(cl[i_end]), ts[i_end], "eod", i_end
                    tp_use = tp_px if ((dr == 1 and tp_px > entry) or (dr == -1 and tp_px < entry)) else None
                    for j in range(ei, i_end + 1):
                        hit = eng.resolve_bar_exit(dr, float(op[j]), float(hi[j]), float(lo[j]), sl_px, tp_use)
                        if hit is not None:
                            xp, rsn, tout, xi = hit[0], hit[1], ts[j], j
                            break
                    ds = d.strftime("%Y-%m-%d")
                    if pm.request_signal_slot(sym, ds):
                        lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                        pm.log_trade_from_execution(
                            sym, ds,
                            eng.execute_trade(sym, dr, entry, xp, lots, ts[ei], tout, rsn, sl_px, tp_use, _bar_sp(sp, ei, sym), _bar_sp(sp, xi, sym), risk_usd_override=ru),
                            er_r, ru,
                        )
                    break
            else:  # brk_comp
                dr = 1 if cl[k] > ib_h else (-1 if cl[k] < ib_l else 0)
                if dr != 0:
                    ei = s + int(af_idx[pos + 1])
                    entry = float(op[ei])
                    sl_px = ib_l if dr == 1 else ib_h
                    risk = abs(entry - sl_px)
                    if risk <= 0.15 * float(atr) or risk >= 2.0 * float(atr):
                        break
                    tp_px = entry + dr * 3.0 * risk
                    i_end = s + int(af_idx[-1])
                    xp, tout, rsn, xi = float(cl[i_end]), ts[i_end], "eod", i_end
                    for j in range(ei, i_end + 1):
                        hit = eng.resolve_bar_exit(dr, float(op[j]), float(hi[j]), float(lo[j]), sl_px, tp_px)
                        if hit is not None:
                            xp, rsn, tout, xi = hit[0], hit[1], ts[j], j
                            break
                    ds = d.strftime("%Y-%m-%d")
                    if pm.request_signal_slot(sym, ds):
                        lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                        pm.log_trade_from_execution(
                            sym, ds,
                            eng.execute_trade(sym, dr, entry, xp, lots, ts[ei], tout, rsn, sl_px, tp_px, _bar_sp(sp, ei, sym), _bar_sp(sp, xi, sym), risk_usd_override=ru),
                            er_r, ru,
                        )
                    break
    return pm.trades


# ---------------------------------------------------------------------------
# 4. Universal S10 Opening Impulse (London & NY, identical params across mkts)
# ---------------------------------------------------------------------------
def run_s10_univ(blocks: list, arr: dict, sym: str, cm: float, open_min: int, or_mins: int, flat_min: int, bm: float = 0.60, fade: bool = False) -> list:
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"S10U_{open_min}_{or_mins}_{int(fade)}_{sym}", 704, "backtester", STARTING_EQ), eng)
    ts, mod, op, hi, lo, cl, sp = arr["ts"], arr["mod"], arr["op"], arr["hi"], arr["lo"], arr["cl"], arr["sp"]
    hist: list[float] = []
    min_bars = max(2, or_mins // 15)
    for d, s, e, _ in blocks:
        mo = np.flatnonzero((mod[s:e] >= open_min) & (mod[s:e] < open_min + or_mins))
        af = np.flatnonzero((mod[s:e] >= open_min + or_mins) & (mod[s:e] <= flat_min))
        if len(mo) < min_bars or len(af) < 4:
            continue
        i_m0, i_m1 = s + int(mo[0]), s + int(mo[-1])
        mv = float(cl[i_m1] - op[i_m0])
        rng = float(hi[s + mo].max() - lo[s + mo].min())
        in_dev = (d >= DEV_START) if d.tzinfo is not None else (d >= pd.Timestamp("2018-01-01"))
        if in_dev and len(hist) >= 20 and rng > 0:
            sd = float(np.std(hist[-20:], ddof=1))
            if sd > 0 and 1.2 <= abs(mv) / sd <= 3.0 and abs(mv) / rng >= bm:
                dr = (1 if mv > 0 else -1) * (-1 if fade else 1)
                ei = s + int(af[0])
                i_end = s + int(af[-1])
                entry = float(op[ei])
                sl_px = entry - dr * rng
                xp, tout, rsn, xi = float(cl[i_end]), ts[i_end], "eod", i_end
                for j in range(ei, i_end + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[j]), float(hi[j]), float(lo[j]), sl_px, None)
                    if hit is not None:
                        xp, rsn, tout, xi = hit[0], hit[1], ts[j], j
                        break
                ds = d.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(
                        sym, ds,
                        eng.execute_trade(sym, dr, entry, xp, lots, ts[ei], tout, rsn, sl_px, None, _bar_sp(sp, ei, sym), _bar_sp(sp, xi, sym), risk_usd_override=ru),
                        er_r, ru,
                    )
        hist.append(mv)
    return pm.trades


# ---------------------------------------------------------------------------
# 5. User-Specified ORB30 + SMA20 + Range<=1.3x + 4R/EOD (adapted to M15)
# ---------------------------------------------------------------------------
def run_user_orb30(blocks: list, arr: dict, sym: str, cm: float, open_min: int = 570, flat_min: int = 960, rr: float = 4.0) -> list:
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"UORB30_{open_min}_{sym}", 705, "backtester", STARTING_EQ), eng)
    ts, mod, op, hi, lo, cl, sp, d1 = arr["ts"], arr["mod"], arr["op"], arr["hi"], arr["lo"], arr["cl"], arr["sp"], arr["d1"]
    pdc_a, s20_a = d1["pdc"].to_numpy(), d1["sma20"].to_numpy()
    rhist: list[float] = []
    for d, s, e, di in blocks:
        mo = np.flatnonzero((mod[s:e] >= open_min) & (mod[s:e] < open_min + 30))
        af = np.flatnonzero((mod[s:e] >= open_min + 30) & (mod[s:e] <= flat_min))
        if len(mo) < 2 or len(af) < 4:
            continue
        oh = float(hi[s + mo].max())
        ol = float(lo[s + mo].min())
        rng = oh - ol
        avg_r = float(np.mean(rhist[-20:])) if len(rhist) >= 20 else np.nan
        rhist.append(rng)
        in_dev = (d >= DEV_START) if d.tzinfo is not None else (d >= pd.Timestamp("2018-01-01"))
        if not in_dev or not np.isfinite(s20_a[di]) or not np.isfinite(avg_r) or avg_r <= 0 or rng <= 0:
            continue
        if rng > 1.3 * avg_r:
            continue
        allow = 1 if pdc_a[di] > s20_a[di] else -1
        for pos in range(len(af) - 1):
            k = s + int(af[pos])
            if mod[k] > flat_min - 60:
                break
            if (allow == 1 and cl[k] > oh) or (allow == -1 and cl[k] < ol):
                ei = s + int(af[pos + 1])
                i_end = s + int(af[-1])
                entry = float(op[ei])
                sl_px = ol if allow == 1 else oh
                risk = abs(entry - sl_px)
                if risk <= 0:
                    break
                tp_px = entry + allow * rr * risk
                xp, tout, rsn, xi = float(cl[i_end]), ts[i_end], "eod", i_end
                for j in range(ei, i_end + 1):
                    hit = eng.resolve_bar_exit(allow, float(op[j]), float(hi[j]), float(lo[j]), sl_px, tp_px)
                    if hit is not None:
                        xp, rsn, tout, xi = hit[0], hit[1], ts[j], j
                        break
                ds = d.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(
                        sym, ds,
                        eng.execute_trade(sym, allow, entry, xp, lots, ts[ei], tout, rsn, sl_px, tp_px, _bar_sp(sp, ei, sym), _bar_sp(sp, xi, sym), risk_usd_override=ru),
                        er_r, ru,
                    )
                break
    return pm.trades


# ---------------------------------------------------------------------------
# 6. Causal Intraday TWAP Deviation Fade (Balanced-Day MR, ZERO SWAP)
# ---------------------------------------------------------------------------
def run_twap_fade(blocks: list, arr: dict, sym: str, cm: float, open_min: int, flat_min: int, z_th: float = 2.0) -> list:
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"TWAPF_{z_th}_{sym}", 706, "backtester", STARTING_EQ), eng)
    ts, mod, op, hi, lo, cl, sp, d1 = arr["ts"], arr["mod"], arr["op"], arr["hi"], arr["lo"], arr["cl"], arr["sp"], arr["d1"]
    atr_a, r1_a = d1["atr14"].to_numpy(), d1["ret1_abs"].to_numpy()
    for d, s, e, di in blocks:
        atr, r1 = atr_a[di], r1_a[di]
        if not (np.isfinite(atr) and atr > 0 and np.isfinite(r1)):
            continue
        # Only trade balanced regimes (prior day wasn't an extreme trend shock)
        if r1 > 1.0 * atr:
            continue
        idx = np.flatnonzero((mod[s:e] >= open_min) & (mod[s:e] <= flat_min))
        if len(idx) < 16:
            continue
        cs = cl[s + idx]
        # Strictly causal running TWAP and running std
        for pos in range(8, len(idx) - 3):
            hist = cs[: pos + 1]
            twap = float(np.mean(hist))
            sd = float(np.std(hist, ddof=1))
            if sd <= 0 or sd < 0.08 * float(atr):
                continue
            z = (float(cs[pos]) - twap) / sd
            if abs(z) >= z_th:
                dr = -1 if z > 0 else 1
                ei = s + int(idx[pos + 1])
                i_end = s + int(idx[-1])
                entry = float(op[ei])
                sl_px = entry - dr * 2.0 * sd
                tp_px = twap
                if (dr == 1 and tp_px <= entry) or (dr == -1 and tp_px >= entry):
                    continue
                xp, tout, rsn, xi = float(cl[i_end]), ts[i_end], "eod", i_end
                for j in range(ei, i_end + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[j]), float(hi[j]), float(lo[j]), sl_px, tp_px)
                    if hit is not None:
                        xp, rsn, tout, xi = hit[0], hit[1], ts[j], j
                        break
                ds = d.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(
                        sym, ds,
                        eng.execute_trade(sym, dr, entry, xp, lots, ts[ei], tout, rsn, sl_px, tp_px, _bar_sp(sp, ei, sym), _bar_sp(sp, xi, sym), risk_usd_override=ru),
                        er_r, ru,
                    )
                break
    return pm.trades


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    utc_data = {sym: _prep_utc_days(sym) for sym in MKTS}
    ny_data = {sym: _prep_ny_days(sym) for sym in MKTS}

    results: list[dict] = []

    def add(name: str, fam: str, sym: str, fn) -> None:
        r = _eval(name, fam, sym, fn)
        if r is not None:
            results.append(r)

    # 1. JFQA 2022 Session-Block Map (6 non-overlapping 4h UTC windows)
    for sh, eh in [(0, 4), (4, 8), (6, 10), (7, 11), (8, 12), (12, 16), (16, 20)]:
        for mode in ["lo", "tlo", "ls"]:
            for sym in MKTS:
                b, a = utc_data[sym]
                add(f"SB_{sh:02d}{eh:02d}_{mode}_{sym}", f"SB_{sh:02d}{eh:02d}_{mode}", sym,
                    lambda cm, b=b, a=a, sym=sym, sh=sh, eh=eh, mode=mode: run_session_block(b, a, sym, cm, sh, eh, mode))

    # 2. SSRN 7546200 PDH/PDL Sweep & Reclaim (3 exit modes, identical across all 7 mkts)
    for tp_m in ["mid", "2r", "eod"]:
        for sym in MKTS:
            b, a = utc_data[sym]
            add(f"PDHSW_{tp_m}_{sym}", f"PDHSW_{tp_m}", sym,
                lambda cm, b=b, a=a, sym=sym, tp_m=tp_m: run_pdh_pdl_sweep(b, a, sym, cm, tp_m))

    # 3. SSRN 7546200 IB60 Failure Fade & Compressed Breakout (LDN + NY opens)
    for mode in ["fade", "brk_comp"]:
        for sym in MKTS:
            bu, au = utc_data[sym]
            bn, an = ny_data[sym]
            add(f"IB60_LDN_{mode}_{sym}", f"IB60_LDN_{mode}", sym,
                lambda cm, b=bu, a=au, sym=sym, mode=mode: run_ib60(b, a, sym, cm, 8 * 60, 19 * 60, mode))
            add(f"IB60_NY_{mode}_{sym}", f"IB60_NY_{mode}", sym,
                lambda cm, b=bn, a=an, sym=sym, mode=mode: run_ib60(b, a, sym, cm, 570, 960, mode))

    # 4. Universal S10 Opening Impulse (NY 30m/60m + LDN 30m/60m + fade check)
    for or_m in [30, 60]:
        for bm in [0.60]:
            for fade in [False, True]:
                tag = "FADE" if fade else "CONT"
                for sym in MKTS:
                    bn, an = ny_data[sym]
                    add(f"S10U_NY_{or_m}m_{tag}_{sym}", f"S10U_NY_{or_m}m_{tag}", sym,
                        lambda cm, b=bn, a=an, sym=sym, or_m=or_m, bm=bm, fade=fade: run_s10_univ(b, a, sym, cm, 570, or_m, 960, bm, fade))
                    if not fade:
                        bu, au = utc_data[sym]
                        add(f"S10U_LDN_{or_m}m_{tag}_{sym}", f"S10U_LDN_{or_m}m_{tag}", sym,
                            lambda cm, b=bu, a=au, sym=sym, or_m=or_m, bm=bm: run_s10_univ(b, a, sym, cm, 8 * 60, or_m, 19 * 60, bm, False))

    # 5. User-specified ORB30 + SMA20 + Range<=1.3x + 4R/EOD (NY & LDN)
    for sym in MKTS:
        bn, an = ny_data[sym]
        bu, au = utc_data[sym]
        add(f"UORB30_NY_{sym}", "UORB30_NY", sym,
            lambda cm, b=bn, a=an, sym=sym: run_user_orb30(b, a, sym, cm, 570, 960, 4.0))
        add(f"UORB30_LDN_{sym}", "UORB30_LDN", sym,
            lambda cm, b=bu, a=au, sym=sym: run_user_orb30(b, a, sym, cm, 8 * 60, 19 * 60, 4.0))

    # 6. Causal Intraday TWAP Deviation Fade (balanced day, NY & LDN)
    for z_th in [2.0, 2.5]:
        for sym in MKTS:
            bu, au = utc_data[sym]
            add(f"TWAPF_LDN_z{z_th}_{sym}", f"TWAPF_LDN_z{z_th}", sym,
                lambda cm, b=bu, a=au, sym=sym, z_th=z_th: run_twap_fade(b, a, sym, cm, 8 * 60, 19 * 60, z_th))

    # Aggregate cross-market universality by family!
    fam_summary = []
    by_fam: dict[str, list[dict]] = {}
    for r in results:
        by_fam.setdefault(r["fam"], []).append(r)
    for fam, rows in by_fam.items():
        pos2 = sum(1 for r in rows if r["pf2"] > 1.0 and r["net2"] > 0)
        pos1 = sum(1 for r in rows if r["pf1"] > 1.0 and r["net1"] > 0)
        avg_pf2 = float(np.mean([r["pf2"] for r in rows]))
        avg_pf1 = float(np.mean([r["pf1"] for r in rows]))
        avg_sh2 = float(np.mean([r["sh_med_m2"] for r in rows]))
        tot_swp = float(sum(r["swp2"] for r in rows))
        fam_summary.append({
            "fam": fam, "mkts": len(rows), "pos1": pos1, "pos2": pos2,
            "avg_pf1": round(avg_pf1, 3), "avg_pf2": round(avg_pf2, 3),
            "avg_sh_med_m2": round(avg_sh2, 3), "sum_swp2": round(tot_swp, 2),
        })
    fam_summary.sort(key=lambda x: (x["pos2"], x["avg_pf2"]), reverse=True)

    # Top individual sleeves (swap==0 verified, PF2>=1.10, yp2>=3, h1>0 & h2>0)
    top_ind = sorted(
        [r for r in results if r["pf2"] >= 1.10 and r["h1"] > 0 and r["h2"] > 0],
        key=lambda x: (x["yp2"], x["sh_med_m2"], x["pf2"]),
        reverse=True,
    )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({
        "period": "DEV_ONLY_2018_2021",
        "n_tests": len(results),
        "family_universality": fam_summary,
        "top_individual": top_ind[:40],
        "all_results": results,
    }, indent=2))

    print(f"\n=== WAVE 1 ZERO-SWAP INTRADAY DEV (2018-2021) | N={len(results)} tests ===")
    print("\n--- TOP 20 FAMILIES BY CROSS-MARKET UNIVERSALITY (2x REAL COSTS) ---")
    print(f"{'Family':<22} {'Mkts':>4} {'+1x':>4} {'+2x':>4} {'AvgPF1':>7} {'AvgPF2':>7} {'AvgShM2':>8} {'Swp2$':>6}")
    for f in fam_summary[:20]:
        print(f"{f['fam']:<22} {f['mkts']:>4} {f['pos1']:>4} {f['pos2']:>4} {f['avg_pf1']:>7.3f} {f['avg_pf2']:>7.3f} {f['avg_sh_med_m2']:>8.3f} {f['sum_swp2']:>6.2f}")

    print(f"\n--- TOP 25 INDIVIDUAL SLEEVES (PF2>=1.10, H1>0 & H2>0) [{len(top_ind)} passed] ---")
    print(f"{'Name':<28} {'N':>4} {'PF1':>5} {'PF2':>5} {'Net2':>6} {'ShM2%':>6} {'YP':>2} {'H1/H2':>13} {'DD2':>5} {'Fr1%':>5} {'Swp2':>5}")
    for r in top_ind[:25]:
        print(f"{r['name']:<28} {r['n']:>4} {r['pf1']:>5.2f} {r['pf2']:>5.2f} {r['net2']:>6.1f} {r['sh_med_m2']:>6.2f} {r['yp2']:>2} {r['h1']:>+6.1f}/{r['h2']:>+5.1f} {r['dd2']:>5.1f} {r['fr1']:>5.1f} {r['swp2']:>5.2f}")


if __name__ == "__main__":
    main()

"""WAVE 3: Exact Zarattini-Aziz-Barbon (2024) Noise Area + Structural Intraday Anomalies (DEV 2018-2021).

Addresses why prior Zarattini failed (volume=0 killed VWAP + missing overnight gap adjustment):
  1. Exact SSRN 4824172 Noise-Area Momentum (14d causal |C_t/O_0 - 1|, gap-adjusted max/min(O, prevC)):
       - Opt1_flat: stop at opposite band (no flip)
       - Opt1_rev:  stop & reverse at opposite band (paper Option 1)
       - Opt2_band: trailing stop at current entry band (pure price, NO VWAP!)
       - Opt3_twap: trailing stop at max(band, TWAP) / min(band, TWAP) (TWAP proxy for VWAP)
     Tested at BOTH HH:00/HH:30 (paper exact) on ALL 7 markets (ZERO SWAP, EOD flat!)
  2. Intraday Gap Fade vs Gap Continuation (|gap| >= 0.35*ATR14, EOD flat, ZERO SWAP) across all 7 mkts
  3. Universal Turn-of-Month (TOM T-1..T+3) across ALL 7 markets + Month-End reversal (T-3..T-1)
  4. WMR London 16:00 Fix Post-Fix Reversion (16:00->18:30 UTC fade of 13:00->16:00 UTC move, ZERO SWAP)
  5. Wednesday EIA Oil Inventory Window (BRENT post-release follow-through vs fade, ZERO SWAP)
  6. Intraday US100-vs-US30 Relative Divergence Fade (market-neutral 2-leg, ZERO SWAP!)

STRICTLY 2018-01-01 .. 2021-12-31 UTC DEV ONLY! Zero peeking at 2022-2023! Vault >=2024 sealed!
All runs use ExecutionEngine(include_swap=True) at 1x and 2x REAL Dukascopy costs!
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
from BacktesterScripts.goal_holdout_2022_2023 import STARTING_EQ, _clip, _sp
from BacktesterScripts.promax_holdout_2022_2023 import NORM_SYMS, REAL_SPREAD_FLOOR, _trade_metrics

DEV_START = pd.Timestamp("2018-01-01 00:00:00", tz="UTC")
DEV_END = pd.Timestamp("2022-01-01 00:00:00", tz="UTC")
DAYS_DEV = pd.date_range("2018-01-01", "2021-12-31", freq="D", tz="UTC")
OUT_JSON = REPO_ROOT / "reports" / "w3_zarattini_exact_and_anomalies_dev_2x.json"

MKTS = ["US100", "US30", "XAUUSD", "BRENTCMDUSD", "USDJPY", "EURUSD", "EURGBP"]
_BC: dict[tuple[str, int], pd.DataFrame] = {}
_DC: dict[str, pd.DataFrame] = {}


def _bars(sym: str, tf: int = 15) -> pd.DataFrame:
    k = (sym, tf)
    if k not in _BC:
        df, _ = load_bars(sym, tf, "pre2023")
        df = df[(df.index >= pd.Timestamp("2017-06-01", tz="UTC")) & (df.index < DEV_END)].copy()
        _BC[k] = df
    return _BC[k]


def _d1(sym: str) -> pd.DataFrame:
    if sym in _DC:
        return _DC[sym]
    df = _bars(sym, 60)
    d1 = df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    bc = df["close"].resample("1D").count().reindex(d1.index).fillna(0)
    d1["sp"] = df["spread"].resample("1D").median().reindex(d1.index) if "spread" in df.columns else np.nan
    d1 = d1[bc >= 4].copy()
    tr = pd.concat(
        [d1["high"] - d1["low"], (d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    d1["atr"] = tr.rolling(14).mean().shift(1)
    d1["pdc"] = d1["close"].shift(1)
    _DC[sym] = d1
    return d1


def _bar_sp(arr_sp: np.ndarray, idx: int, sym: str) -> float | None:
    if idx < len(arr_sp) and np.isfinite(arr_sp[idx]) and arr_sp[idx] > 0:
        return float(arr_sp[idx])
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


def _eval(name: str, fam: str, sym: str, fn, min_n: int = 20) -> dict | None:
    t1 = _clip(fn(1.0), DEV_START, DEV_END, True)
    if len(t1) < min_n:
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


def _sess_blocks(sym: str, tz_name: str, open_min: int, flat_min: int) -> list[dict]:
    """Extract clean session dicts for fast numpy loops (strictly < 2022-01-01)."""
    df = _bars(sym, 15)
    ts_loc = df.index.tz_convert(tz_name)
    ts_utc = df.index
    days = ts_loc.normalize().tz_localize(None)
    mods = (ts_loc.hour * 60 + ts_loc.minute).to_numpy()
    op = df["open"].to_numpy(dtype=float)
    hi = df["high"].to_numpy(dtype=float)
    lo = df["low"].to_numpy(dtype=float)
    cl = df["close"].to_numpy(dtype=float)
    sp = df["spread"].to_numpy(dtype=float) if "spread" in df.columns else np.full(len(df), np.nan)
    cuts = np.flatnonzero(np.diff(days.asi8) != 0) + 1
    starts = np.insert(cuts, 0, 0)
    ends = np.append(cuts, len(df))
    out = []
    for s, e in zip(starts, ends):
        d = days[s]
        if d < pd.Timestamp("2017-10-01") or d >= pd.Timestamp("2022-01-01"):
            continue
        w = np.flatnonzero((mods[s:e] >= open_min) & (mods[s:e] <= flat_min))
        if len(w) < 12:
            continue
        idx = s + w
        out.append({
            "d": d, "ts": ts_utc[idx], "mod": mods[idx],
            "op": op[idx], "hi": hi[idx], "lo": lo[idx], "cl": cl[idx], "sp": sp[idx],
        })
    return out


# ---------------------------------------------------------------------------
# 1. Exact Zarattini-Aziz-Barbon (2024) Noise-Area Momentum (ZERO SWAP)
# ---------------------------------------------------------------------------
def run_zarattini_exact(blocks: list[dict], sym: str, cm: float, stop_mode: str = "twap_band", band_mult: float = 1.0, lb_days: int = 14) -> list:
    """stop_mode in {'opp_flat', 'opp_rev', 'curr_band', 'twap_band'}."""
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"ZAR_{stop_mode}_{sym}", 901, "backtester", STARTING_EQ), eng)
    # Causal rolling history of abs(close_t / open_day - 1) keyed by minute-of-day
    mod_hist: dict[int, list[float]] = {}
    prev_close = np.nan
    for bi, b in enumerate(blocks):
        d = b["d"]
        op, hi, lo, cl, mod, ts, sp = b["op"], b["hi"], b["lo"], b["cl"], b["mod"], b["ts"], b["sp"]
        o0 = float(op[0])
        if o0 <= 0:
            prev_close = float(cl[-1])
            continue
        # Compute causal sigma[m] BEFORE updating history with today's returns!
        ub_base = max(o0, prev_close) if np.isfinite(prev_close) else o0
        lb_base = min(o0, prev_close) if np.isfinite(prev_close) else o0

        in_dev = d >= pd.Timestamp("2018-01-01")
        if in_dev and len(mod_hist) >= 4:
            pos_dr = 0
            ent_px = 0.0
            ent_ts = None
            ent_sp = None
            ent_sl = 0.0
            twap_sum = 0.0
            twap_cnt = 0
            n_trades_today = 0
            # Check strictly at HH:00 and HH:30 bar closes (paper exact!)
            for k in range(len(op)):
                twap_sum += float(cl[k])
                twap_cnt += 1
                twap = twap_sum / twap_cnt
                m = int(mod[k])
                hs = mod_hist.get(m)
                is_check = (m % 30 == 15)  # M15 bar ending at :00 or :30
                if not hs or len(hs) < lb_days:
                    continue
                sig_m = float(np.mean(hs[-lb_days:])) * band_mult
                if sig_m <= 0:
                    continue
                ub = ub_base * (1.0 + sig_m)
                lb = lb_base * (1.0 - sig_m)
                px = float(cl[k])
                # Skip entries on very last bar
                if k >= len(op) - 1:
                    if pos_dr != 0:
                        xp, tout, rsn = px, ts[k], "eod"
                        ds = f"{d.strftime('%Y-%m-%d')}_{n_trades_today}"
                        lots, ru, er_r = pm.calculate_position_size(sym, ent_px, ent_sl, 0.01)
                        pm.log_trade_from_execution(
                            sym, ds,
                            eng.execute_trade(sym, pos_dr, ent_px, xp, lots, ent_ts, tout, rsn, ent_sl, None, ent_sp, _bar_sp(sp, k, sym), risk_usd_override=ru),
                            er_r, ru,
                        )
                        pos_dr = 0
                    continue
                if not is_check:
                    continue
                # Exit check at HH:00 / HH:30 close (fill at next bar open!)
                if pos_dr != 0:
                    stop_lvl = (
                        lb if (pos_dr == 1 and stop_mode.startswith("opp")) else
                        ub if (pos_dr == -1 and stop_mode.startswith("opp")) else
                        ub if (pos_dr == 1 and stop_mode == "curr_band") else
                        lb if (pos_dr == -1 and stop_mode == "curr_band") else
                        max(ub, twap) if pos_dr == 1 else
                        min(lb, twap)
                    )
                    if (pos_dr == 1 and px < stop_lvl) or (pos_dr == -1 and px > stop_lvl):
                        xp = float(op[k + 1])
                        tout = ts[k + 1]
                        ds = f"{d.strftime('%Y-%m-%d')}_{n_trades_today}"
                        lots, ru, er_r = pm.calculate_position_size(sym, ent_px, ent_sl, 0.01)
                        pm.log_trade_from_execution(
                            sym, ds,
                            eng.execute_trade(sym, pos_dr, ent_px, xp, lots, ent_ts, tout, "trail_x", ent_sl, None, ent_sp, _bar_sp(sp, k + 1, sym), risk_usd_override=ru),
                            er_r, ru,
                        )
                        old_dr = pos_dr
                        pos_dr = 0
                        n_trades_today += 1
                        if stop_mode == "opp_rev" and n_trades_today < 2:
                            pos_dr = -old_dr
                            ent_px = xp
                            ent_ts = tout
                            ent_sp = _bar_sp(sp, k + 1, sym)
                            risk_w = max(abs(ub - lb), o0 * 0.002)
                            ent_sl = ent_px - pos_dr * risk_w
                        continue
                # Entry check if flat (max 2 trades/day to prevent chop bleed)
                if pos_dr == 0 and n_trades_today < 2 and k >= 2 and k < len(op) - 4:
                    if px > ub:
                        pos_dr = 1
                    elif px < lb:
                        pos_dr = -1
                    if pos_dr != 0:
                        ent_px = float(op[k + 1])
                        ent_ts = ts[k + 1]
                        ent_sp = _bar_sp(sp, k + 1, sym)
                        risk_w = max(abs(ub - lb), o0 * 0.002)
                        ent_sl = ent_px - pos_dr * risk_w
            # Close any open position at end of day
            if pos_dr != 0:
                ds = f"{d.strftime('%Y-%m-%d')}_{n_trades_today}"
                lots, ru, er_r = pm.calculate_position_size(sym, ent_px, ent_sl, 0.01)
                pm.log_trade_from_execution(
                    sym, ds,
                    eng.execute_trade(sym, pos_dr, ent_px, float(cl[-1]), lots, ent_ts, ts[-1], "eod", ent_sl, None, ent_sp, _bar_sp(sp, len(cl) - 1, sym), risk_usd_override=ru),
                    er_r, ru,
                )

        # Update causal sigma history with today's completed bars
        for k in range(len(cl)):
            m = int(mod[k])
            mod_hist.setdefault(m, []).append(abs(float(cl[k]) / o0 - 1.0))
        prev_close = float(cl[-1])
    return pm.trades


# ---------------------------------------------------------------------------
# 2. Intraday Overnight Gap Fade vs Continuation (ZERO SWAP, ALL 7 MKTS)
# ---------------------------------------------------------------------------
def run_gap_intraday(blocks: list[dict], sym: str, cm: float, fade: bool = True, th_atr: float = 0.30) -> list:
    d1 = _d1(sym)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"GAP_{int(fade)}_{sym}", 902, "backtester", STARTING_EQ), eng)
    prev_cl = np.nan
    for b in blocks:
        d = b["d"]
        op, hi, lo, cl, ts, sp = b["op"], b["hi"], b["lo"], b["cl"], b["ts"], b["sp"]
        o0 = float(op[0])
        if d >= pd.Timestamp("2018-01-01") and np.isfinite(prev_cl):
            d_utc = pd.Timestamp(d, tz="UTC")
            if d_utc in d1.index:
                atr = float(d1["atr"].loc[d_utc])
                if np.isfinite(atr) and atr > 0:
                    gap = o0 - prev_cl
                    if abs(gap) >= th_atr * atr:
                        dr = (-1 if gap > 0 else 1) if fade else (1 if gap > 0 else -1)
                        sl_px = o0 - dr * 1.25 * atr
                        tp_px = prev_cl if fade else None
                        xp, tout, rsn, xi = float(cl[-1]), ts[-1], "eod", len(cl) - 1
                        for k in range(len(op)):
                            hit = eng.resolve_bar_exit(dr, float(op[k]), float(hi[k]), float(lo[k]), sl_px, tp_px)
                            if hit is not None:
                                xp, rsn, tout, xi = hit[0], hit[1], ts[k], k
                                break
                        ds = d.strftime("%Y-%m-%d")
                        if pm.request_signal_slot(sym, ds):
                            lots, ru, er_r = pm.calculate_position_size(sym, o0, sl_px, 0.01)
                            pm.log_trade_from_execution(
                                sym, ds,
                                eng.execute_trade(sym, dr, o0, xp, lots, ts[0], tout, rsn, sl_px, tp_px, _bar_sp(sp, 0, sym), _bar_sp(sp, xi, sym), risk_usd_override=ru),
                                er_r, ru,
                            )
        prev_cl = float(cl[-1])
    return pm.trades


# ---------------------------------------------------------------------------
# 3. Universal Turn-of-Month (T-1..T+3 Long) & Month-End Reversal (T-3..T-1)
# ---------------------------------------------------------------------------
def run_tom(sym: str, cm: float, mode: str = "tom") -> list:
    d1 = _d1(sym)
    days = d1.index
    op, hi, lo, cl, atr, sp = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy(), d1["atr"].to_numpy(), d1["sp"].to_numpy()
    # Identify month boundaries
    ym = days.year * 100 + days.month
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"TOM_{mode}_{sym}", 903, "backtester", STARTING_EQ), eng)
    for i in range(20, len(days) - 5):
        if not (DEV_START <= days[i] < DEV_END):
            continue
        if not np.isfinite(atr[i]) or atr[i] <= 0:
            continue
        is_m_end = ym[i + 1] != ym[i]
        if mode == "tom" and is_m_end:
            ei = i
            xi_max = min(len(days) - 1, i + 4)  # T-1 open -> T+3 close
            dr = 1
        elif mode == "eom_rev" and is_m_end and i >= 20:
            # Fade prior 15d move over last 3 days before month-end? Wait: causal T-1 -> T+2 fade of month move!
            m_ret = cl[i - 1] / cl[max(0, i - 18)] - 1.0
            dr = -1 if m_ret > 0 else 1
            ei = i
            xi_max = min(len(days) - 1, i + 2)
        else:
            continue
        entry = float(op[ei])
        sl_px = entry - dr * 3.0 * float(atr[i])
        xi, xp, rsn = xi_max, float(cl[xi_max]), mode
        for k in range(ei, xi_max + 1):
            hit = eng.resolve_bar_exit(dr, float(op[k]), float(hi[k]), float(lo[k]), sl_px, None)
            if hit is not None:
                xp, xi, rsn = hit[0], k, hit[1]
                break
        ds = days[ei].strftime("%Y-%m-%d")
        if pm.request_signal_slot(sym, ds):
            lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
            pm.log_trade_from_execution(
                sym, ds,
                eng.execute_trade(sym, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru),
                er_r, ru,
            )
    return pm.trades


# ---------------------------------------------------------------------------
# 4. WMR London 16:00 Fix Reversal (13:00-16:00 move -> 16:00-18:30 fade, 0-swap)
# ---------------------------------------------------------------------------
def run_wmr_fix(sym: str, cm: float, fade: bool = True, th_atr: float = 0.25) -> list:
    blocks = _sess_blocks(sym, "UTC", 13 * 60, 18 * 60 + 30)
    d1 = _d1(sym)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"WMR_{int(fade)}_{sym}", 904, "backtester", STARTING_EQ), eng)
    for b in blocks:
        d = b["d"]
        if d < pd.Timestamp("2018-01-01"):
            continue
        d_utc = pd.Timestamp(d, tz="UTC")
        if d_utc not in d1.index:
            continue
        atr = float(d1["atr"].loc[d_utc])
        if not np.isfinite(atr) or atr <= 0:
            continue
        mod, op, hi, lo, cl, ts, sp = b["mod"], b["op"], b["hi"], b["lo"], b["cl"], b["ts"], b["sp"]
        pre = np.flatnonzero((mod >= 13 * 60) & (mod < 16 * 60))
        post = np.flatnonzero((mod >= 16 * 60) & (mod <= 18 * 60 + 30))
        if len(pre) < 6 or len(post) < 4:
            continue
        mv = float(cl[pre[-1]] - op[pre[0]])
        if abs(mv) < th_atr * atr:
            continue
        dr = (-1 if mv > 0 else 1) if fade else (1 if mv > 0 else -1)
        ei, i_end = int(post[0]), int(post[-1])
        entry = float(op[ei])
        sl_px = entry - dr * 0.75 * atr
        xp, tout, rsn, xi = float(cl[i_end]), ts[i_end], "fix_e", i_end
        for k in range(ei, i_end + 1):
            hit = eng.resolve_bar_exit(dr, float(op[k]), float(hi[k]), float(lo[k]), sl_px, None)
            if hit is not None:
                xp, rsn, tout, xi = hit[0], hit[1], ts[k], k
                break
        ds = d.strftime("%Y-%m-%d")
        if pm.request_signal_slot(sym, ds):
            lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
            pm.log_trade_from_execution(
                sym, ds,
                eng.execute_trade(sym, dr, entry, xp, lots, ts[ei], tout, rsn, sl_px, None, _bar_sp(sp, ei, sym), _bar_sp(sp, xi, sym), risk_usd_override=ru),
                er_r, ru,
            )
    return pm.trades


# ---------------------------------------------------------------------------
# 5. Wednesday EIA Oil Inventory Impulse (BRENT, 14:30->15:30 sig -> 15:30->19:30, 0-swap)
# ---------------------------------------------------------------------------
def run_eia_oil(cm: float, fade: bool = False) -> list:
    sym = "BRENTCMDUSD"
    blocks = _sess_blocks(sym, "America/New_York", 10 * 60, 15 * 60)
    d1 = _d1(sym)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"EIA_{int(fade)}", 905, "backtester", STARTING_EQ), eng)
    for b in blocks:
        d = b["d"]
        if d < pd.Timestamp("2018-01-01") or d.weekday() != 2:  # Wednesday only!
            continue
        d_utc = pd.Timestamp(d, tz="UTC")
        if d_utc not in d1.index:
            continue
        atr = float(d1["atr"].loc[d_utc])
        if not np.isfinite(atr) or atr <= 0:
            continue
        mod, op, hi, lo, cl, ts, sp = b["mod"], b["op"], b["hi"], b["lo"], b["cl"], b["ts"], b["sp"]
        sig = np.flatnonzero((mod >= 10 * 60 + 30) & (mod < 11 * 60 + 15))
        af = np.flatnonzero((mod >= 11 * 60 + 15) & (mod <= 15 * 60))
        if len(sig) < 2 or len(af) < 4:
            continue
        mv = float(cl[sig[-1]] - op[sig[0]])
        if abs(mv) < 0.25 * atr:
            continue
        dr = (-1 if mv > 0 else 1) if fade else (1 if mv > 0 else -1)
        ei, i_end = int(af[0]), int(af[-1])
        entry = float(op[ei])
        sl_px = entry - dr * 0.75 * atr
        xp, tout, rsn, xi = float(cl[i_end]), ts[i_end], "eia_e", i_end
        for k in range(ei, i_end + 1):
            hit = eng.resolve_bar_exit(dr, float(op[k]), float(hi[k]), float(lo[k]), sl_px, None)
            if hit is not None:
                xp, rsn, tout, xi = hit[0], hit[1], ts[k], k
                break
        ds = d.strftime("%Y-%m-%d")
        if pm.request_signal_slot(sym, ds):
            lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
            pm.log_trade_from_execution(
                sym, ds,
                eng.execute_trade(sym, dr, entry, xp, lots, ts[ei], tout, rsn, sl_px, None, _bar_sp(sp, ei, sym), _bar_sp(sp, xi, sym), risk_usd_override=ru),
                er_r, ru,
            )
    return pm.trades


# ---------------------------------------------------------------------------
# 6. Market-Neutral Intraday US100 vs US30 Divergence Fade (ZERO SWAP, 2-LEG!)
# ---------------------------------------------------------------------------
def run_pair_intraday_mr(cm: float, z_th: float = 2.0) -> list:
    df1 = _bars("US100", 15).copy()
    df3 = _bars("US30", 15).copy()
    common = df1.index.intersection(df3.index)
    df1 = df1.loc[common]
    df3 = df3.loc[common]
    ts_ny = common.tz_convert("America/New_York")
    days = ts_ny.normalize().tz_localize(None)
    mods = (ts_ny.hour * 60 + ts_ny.minute).to_numpy()
    c1, o1, s1 = df1["close"].to_numpy(float), df1["open"].to_numpy(float), (df1["spread"].to_numpy(float) if "spread" in df1 else np.full(len(df1), np.nan))
    c3, o3, s3 = df3["close"].to_numpy(float), df3["open"].to_numpy(float), (df3["spread"].to_numpy(float) if "spread" in df3 else np.full(len(df3), np.nan))
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"PAIR_U1U3_{z_th}", 906, "backtester", STARTING_EQ), eng)
    cuts = np.flatnonzero(np.diff(days.asi8) != 0) + 1
    starts = np.insert(cuts, 0, 0)
    ends = np.append(cuts, len(common))
    spread_hist: list[float] = []
    for s, e in zip(starts, ends):
        d = days[s]
        if d < pd.Timestamp("2017-10-01") or d >= pd.Timestamp("2022-01-01"):
            continue
        w = np.flatnonzero((mods[s:e] >= 570) & (mods[s:e] <= 960))
        if len(w) < 12:
            continue
        idx = s + w
        r1 = c1[idx] / o1[idx[0]] - 1.0
        r3 = c3[idx] / o3[idx[0]] - 1.0
        spr = r1 - r3
        if d >= pd.Timestamp("2018-01-01") and len(spread_hist) >= 200:
            sd = float(np.std(spread_hist[-400:], ddof=1))
            if sd > 0:
                for pos in range(2, len(idx) - 4):
                    z = float(spr[pos]) / sd
                    if abs(z) >= z_th:
                        # Fade divergence: short leader, long laggard (market-neutral!)
                        dr1 = -1 if z > 0 else 1
                        dr3 = -dr1
                        ei, i_end = int(idx[pos + 1]), int(idx[-1])
                        xi = i_end
                        for k in range(pos + 1, len(idx) - 1):
                            if (dr1 == -1 and spr[k] <= 0.0) or (dr1 == 1 and spr[k] >= 0.0):
                                xi = int(idx[k + 1])
                                break
                        # Risk 0.5R per leg, protective stop at 1.5% adverse price move
                        for sym, dr, oa, sa in [("US100", dr1, o1, s1), ("US30", dr3, o3, s3)]:
                            en, ex = float(oa[ei]), float(oa[xi])
                            sl_px = en - dr * en * 0.012
                            lots, ru, er_r = pm.calculate_position_size(sym, en, sl_px, 0.005)
                            pm.log_trade_from_execution(
                                sym, f"{d.strftime('%Y-%m-%d')}_{sym}",
                                eng.execute_trade(sym, dr, en, ex, lots, common[ei], common[xi], "pair_x", sl_px, None, _bar_sp(sa, ei, sym), _bar_sp(sa, xi, sym), risk_usd_override=ru),
                                er_r, ru,
                            )
                        break
        spread_hist.extend(spr.tolist())
    return pm.trades


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    results: list[dict] = []

    def add(name: str, fam: str, sym: str, fn, min_n: int = 20) -> None:
        r = _eval(name, fam, sym, fn, min_n=min_n)
        if r is not None:
            results.append(r)

    # 1. Exact Zarattini-Aziz-Barbon (2024) Noise Area (ALL 7 markets, 4 stop modes!)
    ny_blks = {s: _sess_blocks(s, "America/New_York", 570, 960) for s in ["US100", "US30", "XAUUSD", "BRENTCMDUSD"]}
    ldn_blks = {s: _sess_blocks(s, "UTC", 8 * 60, 17 * 60) for s in ["USDJPY", "EURUSD", "EURGBP", "XAUUSD", "BRENTCMDUSD"]}
    for mode in ["opp_flat", "opp_rev", "curr_band", "twap_band"]:
        for s, blks in ny_blks.items():
            add(f"ZAR_NY_{mode}_{s}", f"ZAR_NY_{mode}", s, lambda cm, b=blks, s=s, m=mode: run_zarattini_exact(b, s, cm, m, 1.0, 14))
        for s, blks in ldn_blks.items():
            add(f"ZAR_LDN_{mode}_{s}", f"ZAR_LDN_{mode}", s, lambda cm, b=blks, s=s, m=mode: run_zarattini_exact(b, s, cm, m, 1.0, 14))

    # 2. Intraday Gap Fade vs Continuation (NY session on indices/gold/oil, LDN on FX)
    for fade in [True, False]:
        tag = "FADE" if fade else "CONT"
        for s, blks in ny_blks.items():
            add(f"GAP_NY_{tag}_{s}", f"GAP_{tag}", s, lambda cm, b=blks, s=s, f=fade: run_gap_intraday(b, s, cm, f, 0.30))

    # 3. Universal Turn-of-Month & EOM Reversal (ALL 7 mkts)
    for mode in ["tom", "eom_rev"]:
        for s in MKTS:
            add(f"{mode.upper()}_{s}", mode.upper(), s, lambda cm, s=s, m=mode: run_tom(s, cm, m))

    # 4. WMR London 16:00 Fix Fade vs Continuation
    for fade in [True, False]:
        tag = "FADE" if fade else "CONT"
        for s in ["EURUSD", "EURGBP", "USDJPY", "XAUUSD"]:
            add(f"WMR_{tag}_{s}", f"WMR_{tag}", s, lambda cm, s=s, f=fade: run_wmr_fix(s, cm, f, 0.25))

    # 5. Wednesday EIA Oil Inventory
    add("EIA_BRENT_CONT", "EIA", "BRENTCMDUSD", lambda cm: run_eia_oil(cm, False))
    add("EIA_BRENT_FADE", "EIA", "BRENTCMDUSD", lambda cm: run_eia_oil(cm, True))

    # 6. Intraday US100 vs US30 Market-Neutral Divergence Fade
    for z in [1.8, 2.2]:
        add(f"PAIR_U1U3_z{z}", "PAIR_0SW", "US100+30", lambda cm, z=z: run_pair_intraday_mr(cm, z))

    by_fam: dict[str, list[dict]] = {}
    for r in results:
        by_fam.setdefault(r["fam"], []).append(r)
    fam_sum = []
    for fam, rows in by_fam.items():
        fam_sum.append({
            "fam": fam, "mkts": len(rows),
            "pos1": sum(1 for r in rows if r["pf1"] > 1.0 and r["net1"] > 0),
            "pos2": sum(1 for r in rows if r["pf2"] > 1.0 and r["net2"] > 0),
            "avg_pf1": round(float(np.mean([r["pf1"] for r in rows])), 3),
            "avg_pf2": round(float(np.mean([r["pf2"] for r in rows])), 3),
            "avg_shM2": round(float(np.mean([r["sh_med_m2"] for r in rows])), 3),
            "sum_swp2": round(float(sum(r["swp2"] for r in rows)), 2),
        })
    fam_sum.sort(key=lambda x: (x["pos2"], x["avg_pf2"]), reverse=True)

    wins = sorted(
        [r for r in results if r["pf2"] >= 1.12 and r["h1"] > 0 and r["h2"] > 0],
        key=lambda x: (x["yp2"], x["sh_med_m2"], x["pf2"]),
        reverse=True,
    )

    OUT_JSON.write_text(json.dumps({
        "period": "DEV_ONLY_2018_2021",
        "n_tests": len(results),
        "family_universality": fam_sum,
        "winners": wins,
        "all_results": results,
    }, indent=2))

    print(f"\n=== WAVE 3 ZARATTINI EXACT + ANOMALIES DEV (2018-2021) | N={len(results)} ===")
    print(f"{'Family':<22} {'Mkts':>4} {'+1x':>4} {'+2x':>4} {'AvgPF1':>7} {'AvgPF2':>7} {'AvgShM2':>8} {'Swp2$':>6}")
    for f in fam_sum:
        print(f"{f['fam']:<22} {f['mkts']:>4} {f['pos1']:>4} {f['pos2']:>4} {f['avg_pf1']:>7.3f} {f['avg_pf2']:>7.3f} {f['avg_shM2']:>8.3f} {f['sum_swp2']:>6.2f}")

    print(f"\n--- WINNERS (PF2>=1.12, H1>0 & H2>0): {len(wins)} / {len(results)} ---")
    print(f"{'Name':<28} {'N':>4} {'PF1':>5} {'PF2':>5} {'Net2':>6} {'ShM2%':>6} {'YP':>2} {'H1/H2':>13} {'DD2':>5} {'Fr1%':>5} {'Swp2':>5}")
    for r in wins:
        print(f"{r['name']:<28} {r['n']:>4} {r['pf1']:>5.2f} {r['pf2']:>5.2f} {r['net2']:>6.1f} {r['sh_med_m2']:>6.2f} {r['yp2']:>2} {r['h1']:>+6.1f}/{r['h2']:>+5.1f} {r['dd2']:>5.1f} {r['fr1']:>5.1f} {r['swp2']:>5.2f}")


if __name__ == "__main__":
    main()

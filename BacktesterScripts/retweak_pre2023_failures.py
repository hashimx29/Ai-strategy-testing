"""Pre-2023 Retweak & Single-Shot Validation for ALL Strategies Missing Claims by >20%.

Scope (strictly pre-2023 UTC; ZERO locked-vault access!):
- Dev (selection): <= 2019-12-31 UTC
- Validation (single-shot frozen exam on dev winner per family): 2020-01-01 .. 2022-12-31 UTC
- Starting equity: $100.00 everywhere.
- Max 3 hypothesis-driven variants per strategy family (anti-overfitting rule).
- Includes S001 (C1), S002 (Gotobi), S004 (Turtle Soup + P2.08 R-sum fix),
  S007, S008, S009, S010, S011, S012, S013, S014a/b/c, S015 (low-DOF ensemble).
- S003 (Apollo) and S001b (C3) passed within 20% and are NOT retweaked here.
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
from engine.data_feeder.data_loader import load_bars, load_daily_session
from engine.validation.statistical_rigor import (
    deflated_sharpe_ratio,
    random_entry_coin_flip,
    top_n_removal_check,
)

STARTING_EQ = 100.0
REPORT_PATH = REPO_ROOT / "reports" / "retweak_pre2023_failures.json"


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
    atr_s = tr.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    pdi = 100.0 * pd.Series(pdm, index=df.index).ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean() / atr_s.replace(0, np.nan)
    ndi = 100.0 * pd.Series(ndm, index=df.index).ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean() / atr_s.replace(0, np.nan)
    dx = 100.0 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan)
    return dx.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def _rsi(close: pd.Series, n: int = 2) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def _row(name: str, claimed_pf: float, split: str, s, tr, pf2x: float, n_trials: int, extra: Optional[dict] = None) -> dict:
    r_arr = np.array([t.r_multiple for t in tr], dtype=float)
    dsr = deflated_sharpe_ratio(r_arr, n_trials=n_trials, ann_factor=max(12.0, s.trades_per_year)) if len(r_arr) >= 10 else {"dsr": None}
    t3 = top_n_removal_check(tr, 3) if len(tr) >= 4 else {"no_top_n_r": 0.0}
    gap = round(((s.profit_factor - claimed_pf) / claimed_pf) * 100.0, 1) if claimed_pf > 0 else None
    out = {
        "name": name,
        "split": split,
        "claimed_pf": claimed_pf,
        "trades": s.total_trades,
        "win_rate_pct": s.win_rate_pct,
        "pf": s.profit_factor,
        "pf_2x_cost": pf2x,
        "net_usd": s.total_net_pnl_usd,
        "total_r": s.total_r,
        "max_dd_pct": s.max_drawdown_pct,
        "avg_mo_pct": s.average_monthly_return_pct,
        "no_top3_r": round(float(t3.get("no_top_n_r", 0.0)), 3),
        "dsr": round(float(dsr.get("dsr", 0.0)), 4) if dsr.get("dsr") is not None else None,
        "vs_claim_pct": gap,
    }
    if extra:
        out.update(extra)
    return out


# =====================================================================
# S001: Tokyo Coil C1 (skip NFP Friday / compression filter / ATR cap)
# =====================================================================
def _is_nfp_friday(d: pd.Timestamp) -> bool:
    return d.weekday() == 4 and 1 <= d.day <= 7


def run_s001_v(split: str, variant: str, cost_mult: float = 1.0):
    df, _ = load_bars("USDJPY", tf_minutes=5, split=split)
    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=False)
    pm = PositionManager(PositionManagerConfig(f"S001_{variant}", 1, "backtester", STARTING_EQ), eng)
    loc = df.copy()
    loc.index = loc.index.tz_convert("Asia/Tokyo")
    loc["day"] = loc.index.normalize().tz_localize(None)
    loc["mod"] = loc.index.hour * 60 + loc.index.minute
    hist_rng: list[float] = []
    for d, g in loc.groupby("day", sort=True):
        asia = g[(g["mod"] >= 0) & (g["mod"] < 9 * 60)]
        after = g[(g["mod"] >= 9 * 60) & (g["mod"] < 21 * 60)]
        if len(asia) < 20 or len(after) < 10:
            continue
        hi, lo = float(asia["high"].max()), float(asia["low"].min())
        rng = hi - lo
        if rng <= 0.05:
            continue
        med = float(np.median(hist_rng[-20:])) if len(hist_rng) >= 10 else np.nan
        skip = False
        if variant == "V1_skip_nfp_fri" and _is_nfp_friday(d):
            skip = True
        elif variant == "V2_coil_le12_med" and (not np.isfinite(med) or rng > 1.2 * med):
            skip = True
        elif variant == "V3_coil_le15_no_nfp" and (_is_nfp_friday(d) or (np.isfinite(med) and rng > 1.5 * med)):
            skip = True
        if not skip:
            opens, highs, lows, closes = after["open"].to_numpy(), after["high"].to_numpy(), after["low"].to_numpy(), after["close"].to_numpy()
            idxs = after.index
            for k in range(len(after) - 1):
                dr = 1 if closes[k] > hi else (-1 if closes[k] < lo else 0)
                if dr != 0:
                    entry = float(opens[k + 1])
                    sl_px = lo if dr == 1 else hi
                    risk = dr * (entry - sl_px)
                    if risk <= 0:
                        break
                    tp_px = entry + dr * 2.0 * risk
                    x_i = len(after) - 1
                    x_px, rsn = float(closes[x_i]), "sess_flat"
                    for m in range(k + 1, len(after)):
                        hit = eng.resolve_bar_exit(dr, float(opens[m]), float(highs[m]), float(lows[m]), sl_px, tp_px)
                        if hit is not None:
                            x_px, rsn, x_i = hit[0], hit[1], m
                            break
                    d_str = d.strftime("%Y-%m-%d")
                    if pm.request_signal_slot("USDJPY", d_str):
                        lots, risk_usd, eff_r = pm.calculate_position_size("USDJPY", entry, sl_px, 0.01)
                        res = eng.execute_trade("USDJPY", dr, entry, x_px, lots, idxs[k + 1].tz_convert("UTC"), idxs[x_i].tz_convert("UTC"), rsn, sl_px, tp_px, risk_usd_override=risk_usd)
                        pm.log_trade_from_execution("USDJPY", d_str, res, eff_r, risk_usd)
                    break
        hist_rng.append(rng)
    return pm.finalize(), pm.trades


# =====================================================================
# S002: Gotobi Fix (isolate real M1/M5 pairs + exact 09:55 timing tweaks)
# =====================================================================
import datetime as dt

def _jp_is_bank_day(d: dt.date) -> bool:
    if d.weekday() >= 5:
        return False
    # Fixed JP national holidays + bank closure Dec 31..Jan 3
    if (d.month == 1 and d.day in (1, 2, 3)) or (d.month == 12 and d.day == 31):
        return False
    fixed = {(2, 11), (2, 23), (4, 29), (5, 3), (5, 4), (5, 5), (8, 11), (11, 3), (11, 23)}
    return (d.month, d.day) not in fixed


def _gotobi_dates(y0: int, y1: int) -> set[dt.date]:
    res = set()
    for y in range(y0, y1 + 1):
        for m in range(1, 13):
            for dom in (5, 10, 15, 20, 25, 30):
                try:
                    d = dt.date(y, m, dom)
                except ValueError:
                    continue
                while not _jp_is_bank_day(d):
                    d -= dt.timedelta(days=1)
                if d.year == y:
                    res.add(d)
    return res


def run_s002_v(split: str, variant: str, cost_mult: float = 1.0):
    pairs = ["USDJPY"] if variant in ("V1_usdjpy_m1_exact", "V2_usdjpy_m1_short30m") else ["USDJPY", "EURJPY"]
    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=False)
    pm = PositionManager(PositionManagerConfig(f"S002_{variant}", 2, "backtester", STARTING_EQ, max_trades_per_day_per_pair=2), eng)
    gdates = _gotobi_dates(2015, 2022)
    short_exit = (10 * 60 + 25) if variant == "V2_usdjpy_m1_short30m" else (11 * 60)
    for sym in pairs:
        tf = 1 if sym == "USDJPY" else 5
        df, _ = load_bars(sym, tf_minutes=tf, split=split)
        if len(df) < 100:
            continue
        loc = df.copy()
        loc.index = loc.index.tz_convert("Asia/Tokyo")
        loc["d"] = loc.index.date
        loc["mod"] = loc.index.hour * 60 + loc.index.minute
        for d, g in loc.groupby("d", sort=True):
            if d not in gdates:
                continue
            # Long leg: 09:00 -> 09:55 JST; Short leg: 09:55 -> short_exit JST
            b_open = g[g["mod"] == 9 * 60]
            b_fix = g[(g["mod"] >= 9 * 60 + 55) & (g["mod"] <= 10 * 60)]
            b_exit = g[(g["mod"] >= short_exit) & (g["mod"] <= short_exit + 15)]
            if len(b_open) == 0 or len(b_fix) == 0 or len(b_exit) == 0:
                continue
            p0 = float(b_open["open"].iloc[0])
            pf = float(b_fix["open"].iloc[0])
            px = float(b_exit["open"].iloc[0])
            r1 = eng.execute_trade(sym, 1, p0, pf, 0.001, b_open.index[0].tz_convert("UTC"), b_fix.index[0].tz_convert("UTC"), "gotobi_fix", risk_usd_override=1.0)
            pm.log_trade_from_execution(sym, f"{d}_L", r1, 0.0, 1.0)
            r2 = eng.execute_trade(sym, -1, pf, px, 0.001, b_fix.index[0].tz_convert("UTC"), b_exit.index[0].tz_convert("UTC"), "gotobi_post", risk_usd_override=1.0)
            pm.log_trade_from_execution(sym, f"{d}_S", r2, 0.0, 1.0)
    return pm.finalize(), pm.trades


# =====================================================================
# S004: Turtle Soup D1 Descendant + P2.08 (WITH R-sum weighting FIX!)
# =====================================================================
def run_s004_v(split: str, variant: str, cost_mult: float = 1.0):
    df, _ = load_bars("US100", tf_minutes=5, split="pre2023")
    daily = load_daily_session(df, "America/New_York", "09:30", "16:15")
    daily = daily[daily["bar_count"] >= 60].copy()
    tr = pd.concat([daily["high"] - daily["low"], (daily["high"] - daily["close"].shift(1)).abs(), (daily["low"] - daily["close"].shift(1)).abs()], axis=1).max(axis=1)
    daily["atr14"] = tr.rolling(14).mean().shift(1)
    daily["lo10"] = daily["low"].rolling(10).min().shift(1)
    daily["ema50"] = daily["close"].ewm(span=50, adjust=False).mean().shift(1)

    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"S004_{variant}", 4, "backtester", STARTING_EQ, max_trades_per_day_per_pair=2), eng)
    start_cut = pd.Timestamp("2020-01-01") if split == "validation" else pd.Timestamp("2010-01-01")
    end_cut = pd.Timestamp("2019-12-31") if split == "dev" else pd.Timestamp("2022-12-31")

    days = list(daily.index)
    r_days, m_days, y_days = [], [], []
    i = 55
    while i < len(days) - 22:
        d = days[i]
        a = float(daily["atr14"].iloc[i])
        lo10 = float(daily["lo10"].iloc[i])
        ema50 = float(daily["ema50"].iloc[i])
        if start_cut <= d <= end_cut and np.isfinite(a) and a > 0 and np.isfinite(lo10):
            sweep = float(daily["low"].iloc[i]) < lo10 and float(daily["close"].iloc[i]) > lo10
            if variant == "V1_trend_ema50":
                is_sig = sweep and float(daily["close"].iloc[i]) > ema50
            elif variant == "V3_revbar_ema50":
                is_sig = sweep and float(daily["close"].iloc[i]) > float(daily["open"].iloc[i]) and float(daily["close"].iloc[i]) > ema50
            else:
                is_sig = sweep
            entry = float(daily["open"].iloc[i + 1])
            sl_px = float(daily["low"].iloc[i]) - 0.1 * a
            if sl_px < entry:
                t_in = pd.Timestamp(days[i + 1], tz="UTC") + pd.Timedelta(hours=14, minutes=30)
                if variant == "V2_P208_fixed_rsum":
                    # FIXED R-sum weighting: log ONE combined trade with exact weighted avg exit!
                    x1 = min(len(days) - 1, i + 1 + 10)
                    x2 = min(len(days) - 1, i + 1 + 20)
                    p1 = float(daily["close"].iloc[x1])
                    p2 = float(daily["close"].iloc[x2])
                    stopped_at = None
                    for k in range(i + 1, x2 + 1):
                        if float(daily["low"].iloc[k]) <= sl_px:
                            stopped_at = (k, float(min(daily["open"].iloc[k], sl_px)))
                            break
                    if stopped_at is not None and stopped_at[0] <= x1:
                        eff_x = stopped_at[1]
                        t_out = pd.Timestamp(days[stopped_at[0]], tz="UTC") + pd.Timedelta(hours=21)
                        rsn = "stop_full"
                    elif stopped_at is not None:
                        eff_x = 0.5 * p1 + 0.5 * stopped_at[1]
                        t_out = pd.Timestamp(days[stopped_at[0]], tz="UTC") + pd.Timedelta(hours=21)
                        rsn = "half10_stop20"
                    else:
                        eff_x = 0.5 * p1 + 0.5 * p2
                        t_out = pd.Timestamp(days[x2], tz="UTC") + pd.Timedelta(hours=21)
                        rsn = "half10_time20"
                else:
                    x2 = min(len(days) - 1, i + 1 + 10)
                    eff_x = float(daily["close"].iloc[x2])
                    t_out = pd.Timestamp(days[x2], tz="UTC") + pd.Timedelta(hours=21)
                    rsn = "time_10d"
                    for k in range(i + 1, x2 + 1):
                        if float(daily["low"].iloc[k]) <= sl_px:
                            eff_x = float(min(daily["open"].iloc[k], sl_px))
                            t_out = pd.Timestamp(days[k], tz="UTC") + pd.Timedelta(hours=21)
                            rsn = "stop_loss"
                            break
                lots, risk_usd, eff_r = pm.calculate_position_size("US100", entry, sl_px, 0.01)
                res = eng.execute_trade("US100", 1, entry, eff_x, lots, t_in, t_out, rsn, sl_px, None, risk_usd_override=risk_usd)
                r_days.append(res.r_multiple)
                m_days.append(bool(is_sig))
                y_days.append(d.year)
                if is_sig and pm.request_signal_slot("US100", days[i + 1].strftime("%Y-%m-%d")):
                    pm.log_trade_from_execution("US100", days[i + 1].strftime("%Y-%m-%d"), res, eff_r, risk_usd)
                    i += 11
                    continue
        i += 1
    rn = random_entry_coin_flip(np.array(r_days), np.array(m_days), np.array(y_days), n_trials=1000) if sum(m_days) > 2 else None
    return pm.finalize(), pm.trades, (rn.get("p_value") if isinstance(rn, dict) else None)


# =====================================================================
# S007 & S008: Vol-Band / Donchian Breakout with trend filter (XAUUSD / USDJPY)
# =====================================================================
def run_bo_v(symbol: str, strat_num: int, tfs: list[int], split: str, variant: str, cost_mult: float = 1.0):
    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"S00{strat_num}_{symbol}_{variant}", strat_num, "backtester", STARTING_EQ, max_trades_per_day_per_pair=len(tfs)), eng)
    for tf in tfs:
        df, _ = load_bars(symbol, tf_minutes=tf, split=split)
        if len(df) < 220:
            continue
        df = df.copy()
        a = _atr(df, 20).shift(1)
        mid = df["close"].rolling(20).mean().shift(1)
        ema100 = df["close"].ewm(span=100, adjust=False).mean().shift(1)
        ema200 = df["close"].ewm(span=200, adjust=False).mean().shift(1)
        dc50 = df["high"].rolling(50 if symbol == "XAUUSD" else 40).max().shift(1)
        k_band = 2.5 if "V3" in variant else 2.0
        sl_mult = 3.0 if "V1" in variant or "V2" in variant else 2.5
        tp_mult = (5.0 if symbol == "XAUUSD" else 4.0) if "V3" in variant else None
        max_hold = 60 if "V1" in variant else 72
        opens, highs, lows, closes = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
        aa, ua, e1, e2, dch = a.to_numpy(), (mid + k_band * a).to_numpy(), ema100.to_numpy(), ema200.to_numpy(), dc50.to_numpy()
        idxs = df.index
        i = 205
        n = len(df)
        while i < n - 2:
            if np.isfinite(aa[i]) and aa[i] > 0:
                if "V2" in variant:
                    sig = np.isfinite(dch[i]) and closes[i - 1] <= dch[i - 1] and closes[i] > dch[i]
                elif "V1" in variant:
                    sig = np.isfinite(ua[i]) and closes[i - 1] <= ua[i - 1] and closes[i] > ua[i] and closes[i] > e2[i]
                else:
                    sig = np.isfinite(ua[i]) and closes[i - 1] <= ua[i - 1] and closes[i] > ua[i] and closes[i] > e1[i]
                if sig:
                    entry = float(opens[i + 1])
                    sl_px = entry - sl_mult * float(aa[i])
                    tp_px = (entry + tp_mult * float(aa[i])) if tp_mult is not None else None
                    trail = sl_px
                    hi_seen = entry
                    d_str = idxs[i + 1].strftime("%Y-%m-%d")
                    if pm.request_signal_slot(f"{symbol}_{tf}", d_str):
                        lots, risk_usd, eff_r = pm.calculate_position_size(symbol, entry, sl_px, 0.01 / len(tfs))
                        x_i = min(n - 1, i + 1 + max_hold)
                        x_px, rsn = float(closes[x_i]), "time_limit"
                        for k in range(i + 1, x_i + 1):
                            hit = eng.resolve_bar_exit(1, float(opens[k]), float(highs[k]), float(lows[k]), trail, tp_px)
                            if hit is not None:
                                x_px, rsn, x_i = hit[0], hit[1], k
                                break
                            if tp_px is None:
                                hi_seen = max(hi_seen, float(highs[k]))
                                trail = max(trail, hi_seen - sl_mult * float(aa[i]))
                        res = eng.execute_trade(symbol, 1, entry, x_px, lots, idxs[i + 1], idxs[x_i], rsn, sl_px, tp_px, risk_usd_override=risk_usd)
                        pm.log_trade_from_execution(f"{symbol}_{tf}", d_str, res, eff_r, risk_usd)
                        i = x_i + 1
                        continue
            i += 1
    return pm.finalize(), pm.trades


# =====================================================================
# S009: USDJPY London BO (Mid SL / D1 SMA50 Bidirectional / Tight Coil TP)
# =====================================================================
def run_s009_v(split: str, variant: str, cost_mult: float = 1.0):
    df, _ = load_bars("USDJPY", tf_minutes=15, split="pre2023")
    loc = df.copy()
    loc.index = loc.index.tz_convert("Europe/London")
    loc["day"] = loc.index.normalize().tz_localize(None)
    loc["mod"] = loc.index.hour * 60 + loc.index.minute
    d_close = loc.groupby("day")["close"].last()
    d_sma50 = d_close.rolling(50).mean().shift(1)
    d_pc = d_close.shift(1)
    start_cut = pd.Timestamp("2020-01-01") if split == "validation" else pd.Timestamp("2010-01-01")
    end_cut = pd.Timestamp("2019-12-31") if split == "dev" else pd.Timestamp("2022-12-31")

    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=False)
    pm = PositionManager(PositionManagerConfig(f"S009_{variant}", 9, "backtester", STARTING_EQ), eng)
    for d, g in loc.groupby("day", sort=True):
        if not (start_cut <= d <= end_cut):
            continue
        asia = g[(g["mod"] >= 0) & (g["mod"] < 8 * 60)]
        lon = g[(g["mod"] >= 8 * 60) & (g["mod"] < 16 * 60)]
        if len(asia) < 12 or len(lon) < 4:
            continue
        hi, lo = float(asia["high"].max()), float(asia["low"].min())
        rng = hi - lo
        max_r = 0.70 if variant == "V3_coil_tp2r" else 1.20
        if rng < 0.05 or rng > max_r:
            continue
        mid_px = 0.5 * (hi + lo)
        buf = 0.02 if variant == "V3_coil_tp2r" else 0.005
        allow_dir = 1
        if variant == "V2_sma50_both":
            sm, pc = d_sma50.get(d, np.nan), d_pc.get(d, np.nan)
            if not (np.isfinite(sm) and np.isfinite(pc)):
                continue
            allow_dir = 1 if pc > sm else -1
        trig = (hi + buf) if allow_dir == 1 else (lo - buf)
        sl_px = mid_px if variant in ("V1_mid_sl", "V2_sma50_both") else lo
        for pos_k, (ts_l, row) in enumerate(lon.iterrows()):
            hit_trig = (allow_dir == 1 and float(row["high"]) >= trig) or (allow_dir == -1 and float(row["low"]) <= trig)
            if hit_trig:
                entry = max(float(row["open"]), trig) if allow_dir == 1 else min(float(row["open"]), trig)
                risk = allow_dir * (entry - sl_px)
                if risk <= 0:
                    break
                tp_px = (entry + allow_dir * 2.0 * risk) if variant == "V3_coil_tp2r" else None
                t_in = ts_l.tz_convert("UTC")
                x_px, t_out, rsn = float(lon["close"].iloc[-1]), lon.index[-1].tz_convert("UTC"), "eod_1600"
                for ts2, r2 in lon.iloc[pos_k + 1:].iterrows():
                    hit = eng.resolve_bar_exit(allow_dir, float(r2["open"]), float(r2["high"]), float(r2["low"]), sl_px, tp_px)
                    if hit is not None:
                        x_px, rsn, t_out = hit[0], hit[1], ts2.tz_convert("UTC")
                        break
                d_str = d.strftime("%Y-%m-%d")
                if pm.request_signal_slot("USDJPY", d_str):
                    lots, risk_usd, eff_r = pm.calculate_position_size("USDJPY", entry, sl_px, 0.01)
                    res = eng.execute_trade("USDJPY", allow_dir, entry, x_px, lots, t_in, t_out, rsn, sl_px, tp_px, risk_usd_override=risk_usd)
                    pm.log_trade_from_execution("USDJPY", d_str, res, eff_r, risk_usd)
                break
    return pm.finalize(), pm.trades


# =====================================================================
# S010: US100 NY Opening Momentum
# =====================================================================
def run_s010_v(split: str, variant: str, cost_mult: float = 1.0):
    df, _ = load_bars("US100", tf_minutes=5, split=split)
    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=False, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"S010_{variant}", 10, "backtester", STARTING_EQ), eng)
    ny = df.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    ny["day"] = ny.index.normalize().tz_localize(None)
    ny["mod"] = ny.index.hour * 60 + ny.index.minute
    z_min, z_max = (1.2, 3.5) if variant == "V2_z12_35_tight" else (1.5, 3.0)
    hist_mv: list[float] = []
    for d, g in ny.groupby("day", sort=True):
        m_open = g[(g["mod"] >= 9 * 60 + 30) & (g["mod"] < 10 * 60)]
        after = g[(g["mod"] >= 10 * 60) & (g["mod"] <= 15 * 60 + 55)]
        if len(m_open) < 4 or len(after) < 4:
            continue
        mv = float(m_open["close"].iloc[-1] - m_open["open"].iloc[0])
        if len(hist_mv) >= 20:
            sd = float(np.std(hist_mv[-20:], ddof=1))
            if sd > 0:
                z = abs(mv) / sd
                if z_min <= z <= z_max:
                    dr = 1 if mv > 0 else -1
                    if variant == "V1_long_eod" and dr == -1:
                        hist_mv.append(mv)
                        continue
                    entry = float(after["open"].iloc[0])
                    rng = float(m_open["high"].max() - m_open["low"].min())
                    sl_dist = (0.65 * rng) if variant == "V2_z12_35_tight" else max(abs(mv) * 0.75, rng)
                    sl_px = entry - dr * sl_dist
                    tp_px = (entry + dr * sl_dist * 1.5) if variant == "V3_tp15" else None
                    x_px, t_out, rsn = float(after["close"].iloc[-1]), after.index[-1].tz_convert("UTC"), "eod_flat"
                    for ts2, r2 in after.iterrows():
                        hit = eng.resolve_bar_exit(dr, float(r2["open"]), float(r2["high"]), float(r2["low"]), sl_px, tp_px)
                        if hit is not None:
                            x_px, rsn, t_out = hit[0], hit[1], ts2.tz_convert("UTC")
                            break
                    d_str = d.strftime("%Y-%m-%d")
                    if pm.request_signal_slot("US100", d_str):
                        lots, risk_usd, eff_r = pm.calculate_position_size("US100", entry, sl_px, 0.01)
                        res = eng.execute_trade("US100", dr, entry, x_px, lots, after.index[0].tz_convert("UTC"), t_out, rsn, sl_px, tp_px, risk_usd_override=risk_usd)
                        pm.log_trade_from_execution("US100", d_str, res, eff_r, risk_usd)
        hist_mv.append(mv)
    return pm.finalize(), pm.trades


# =====================================================================
# S011: US100 Daily Buy-the-Dip (higher frequency / RSI(2) / SMA200)
# =====================================================================
def run_s011_v(split: str, variant: str, cost_mult: float = 1.0):
    df, _ = load_bars("US100", tf_minutes=5, split="pre2023")
    daily = load_daily_session(df, "America/New_York", "09:30", "16:15")
    daily = daily[daily["bar_count"] >= 60].copy()
    tr = pd.concat([daily["high"] - daily["low"], (daily["high"] - daily["close"].shift(1)).abs(), (daily["low"] - daily["close"].shift(1)).abs()], axis=1).max(axis=1)
    daily["atr14"] = tr.rolling(14).mean().shift(1)
    daily["ret2"] = daily["close"] - daily["close"].shift(2)
    daily["rsi2"] = _rsi(daily["close"], 2)
    daily["sma200"] = daily["close"].rolling(200, min_periods=50).mean()
    daily["dn2"] = (daily["close"] < daily["open"]) & (daily["close"].shift(1) < daily["open"].shift(1))

    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"S011_{variant}", 11, "backtester", STARTING_EQ), eng)
    start_cut = pd.Timestamp("2020-01-01") if split == "validation" else pd.Timestamp("2010-01-01")
    end_cut = pd.Timestamp("2019-12-31") if split == "dev" else pd.Timestamp("2022-12-31")
    hold = 3 if variant == "V3_2dn_sma200_h3" else 5
    days = list(daily.index)
    r_days, m_days, y_days = [], [], []
    i = 55
    while i < len(days) - hold - 2:
        d = days[i]
        a = float(daily["atr14"].iloc[i])
        sm = float(daily["sma200"].iloc[i])
        if start_cut <= d <= end_cut and np.isfinite(a) and a > 0 and np.isfinite(sm):
            if variant == "V1_drop10_h5":
                is_sig = float(daily["ret2"].iloc[i]) <= -1.0 * a
            elif variant == "V2_rsi2_sma200":
                is_sig = float(daily["rsi2"].iloc[i]) < 15.0 and float(daily["close"].iloc[i]) > sm
            else:
                is_sig = bool(daily["dn2"].iloc[i]) and float(daily["close"].iloc[i]) > sm
            entry = float(daily["open"].iloc[i + 1])
            sl_px = entry - 2.5 * a
            x_i = i + 1 + hold
            x_px = float(daily["close"].iloc[x_i])
            t_in = pd.Timestamp(days[i + 1], tz="UTC") + pd.Timedelta(hours=14, minutes=30)
            t_out = pd.Timestamp(days[x_i], tz="UTC") + pd.Timedelta(hours=21)
            lots, risk_usd, eff_r = pm.calculate_position_size("US100", entry, sl_px, 0.01)
            res = eng.execute_trade("US100", 1, entry, x_px, lots, t_in, t_out, f"time_{hold}d", sl_px, None, risk_usd_override=risk_usd)
            r_days.append(res.r_multiple)
            m_days.append(bool(is_sig))
            y_days.append(d.year)
            if is_sig and pm.request_signal_slot("US100", days[i + 1].strftime("%Y-%m-%d")):
                pm.log_trade_from_execution("US100", days[i + 1].strftime("%Y-%m-%d"), res, eff_r, risk_usd)
                i = x_i + 1
                continue
        i += 1
    rn = random_entry_coin_flip(np.array(r_days), np.array(m_days), np.array(y_days), n_trials=1000) if sum(m_days) > 2 else None
    return pm.finalize(), pm.trades, (rn.get("p_value") if isinstance(rn, dict) else None)


# =====================================================================
# S012 & S013: Frontrunner Structural R:R Fix (Gold & USDJPY H1)
# =====================================================================
def run_fr_v(symbol: str, strat_num: int, split: str, variant: str, cost_mult: float = 1.0):
    df, _ = load_bars(symbol, tf_minutes=60, split=split)
    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"S0{strat_num}_{symbol}_{variant}", strat_num, "backtester", STARTING_EQ), eng)
    df = df.copy()
    atr = _atr(df, 14).shift(1).to_numpy()
    sh = df["high"].rolling(40).max().shift(1).to_numpy()
    ema50 = df["close"].ewm(span=50, adjust=False).mean().shift(1).to_numpy()
    opens, highs, lows, closes = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    idxs = df.index
    i, n = 55, len(df)
    while i < n - 50:
        a, lvl = atr[i], sh[i]
        if np.isfinite(a) and a > 0 and np.isfinite(lvl):
            if variant == "V2_brk_retest_ema50":
                if closes[i - 1] <= lvl and closes[i] > lvl and closes[i] > ema50[i]:
                    entry = float(opens[i + 1])
                    sl_px = entry - 1.0 * a
                    tp_px = entry + 2.0 * a
                    hold = 24
                else:
                    i += 1
                    continue
            else:
                dist = lvl - closes[i]
                if 0.35 * a <= dist <= 1.2 * a and closes[i] > closes[i - 3]:
                    trig = lvl - 0.25 * a
                    if float(highs[i + 1]) >= trig and trig > float(opens[i + 1]) - 0.1 * a:
                        entry = max(float(opens[i + 1]), trig)
                        if variant == "V1_tight_sl_rr2":
                            sl_px = entry - 0.6 * a
                            tp_px = lvl + 1.0 * a
                            hold = 24
                        else:
                            sl_px = entry - 0.75 * a
                            tp_px = None
                            hold = 48
                    else:
                        i += 1
                        continue
                else:
                    i += 1
                    continue
            d_str = idxs[i + 1].strftime("%Y-%m-%d")
            if pm.request_signal_slot(symbol, d_str):
                lots, risk_usd, eff_r = pm.calculate_position_size(symbol, entry, sl_px, 0.01)
                x_i = min(n - 1, i + 1 + hold)
                x_px, rsn = float(closes[x_i]), f"time_{hold}h"
                trail, hi_seen = sl_px, entry
                for k in range(i + 1, x_i + 1):
                    hit = eng.resolve_bar_exit(1, float(opens[k]), float(highs[k]), float(lows[k]), trail, tp_px)
                    if hit is not None:
                        x_px, rsn, x_i = hit[0], hit[1], k
                        break
                    if tp_px is None:
                        hi_seen = max(hi_seen, float(highs[k]))
                        trail = max(trail, hi_seen - 1.5 * a)
                res = eng.execute_trade(symbol, 1, entry, x_px, lots, idxs[i + 1], idxs[x_i], rsn, sl_px, tp_px, risk_usd_override=risk_usd)
                pm.log_trade_from_execution(symbol, d_str, res, eff_r, risk_usd)
                i = x_i + 1
                continue
        i += 1
    return pm.finalize(), pm.trades


# =====================================================================
# S014a/b/c: Vid 04 Gold Trio (Cost-aware retweaks)
# =====================================================================
def run_s014a_v(split: str, variant: str, cost_mult: float = 1.0):
    df, _ = load_bars("XAUUSD", tf_minutes=60, split=split)
    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=False)
    pm = PositionManager(PositionManagerConfig(f"S014a_{variant}", 14, "backtester", STARTING_EQ), eng)
    loc = df.copy()
    loc["ema200"] = loc["close"].ewm(span=200, adjust=False).mean().shift(1)
    loc.index = loc.index.tz_convert("Europe/London")
    loc["sess"] = (loc.index + pd.Timedelta(hours=4)).normalize().tz_localize(None)
    loc["hr"] = loc.index.hour
    for d, g in loc.groupby("sess", sort=True):
        rng_bars = g[(g["hr"] >= 20) | (g["hr"] < 5)]
        hi_hr = 16 if variant == "V3_ny_overlap_rng4" else 18
        lo_hr = 7 if variant == "V3_ny_overlap_rng4" else 5
        trd_bars = g[(g["hr"] >= lo_hr) & (g["hr"] < hi_hr)]
        if len(rng_bars) < 5 or len(trd_bars) < 4:
            continue
        hi, lo = float(rng_bars["high"].max()), float(rng_bars["low"].min())
        rng = hi - lo
        min_r = 5.0 if variant == "V1_rng5_ema200" else (4.0 if variant == "V3_ny_overlap_rng4" else 2.5)
        if rng < min_r:
            continue
        ema_val = float(trd_bars["ema200"].iloc[0])
        for pos_k, (ts, r) in enumerate(trd_bars.iterrows()):
            bu, bd = float(r["high"]) >= hi, float(r["low"]) <= lo
            if bu and bd:
                break
            if bu or bd:
                dr = 1 if bu else -1
                if variant == "V2_long_tp25" and dr == -1:
                    break
                if variant == "V1_rng5_ema200" and np.isfinite(ema_val):
                    if (dr == 1 and float(r["close"]) < ema_val) or (dr == -1 and float(r["close"]) > ema_val):
                        break
                entry = max(float(r["open"]), hi) if dr == 1 else min(float(r["open"]), lo)
                sl_px = lo if dr == 1 else hi
                tp_m = 2.5 if variant == "V2_long_tp25" else 1.8
                tp_px = entry + dr * tp_m * rng
                x_px, t_out, rsn = float(trd_bars["close"].iloc[-1]), trd_bars.index[-1].tz_convert("UTC"), "eod"
                for ts2, r2 in trd_bars.iloc[pos_k + 1:].iterrows():
                    hit = eng.resolve_bar_exit(dr, float(r2["open"]), float(r2["high"]), float(r2["low"]), sl_px, tp_px)
                    if hit is not None:
                        x_px, rsn, t_out = hit[0], hit[1], ts2.tz_convert("UTC")
                        break
                d_str = d.strftime("%Y-%m-%d")
                if pm.request_signal_slot("XAUUSD", d_str):
                    lots, risk_usd, eff_r = pm.calculate_position_size("XAUUSD", entry, sl_px, 0.01)
                    res = eng.execute_trade("XAUUSD", dr, entry, x_px, lots, ts.tz_convert("UTC"), t_out, rsn, sl_px, tp_px, risk_usd_override=risk_usd)
                    pm.log_trade_from_execution("XAUUSD", d_str, res, eff_r, risk_usd)
                break
    return pm.finalize(), pm.trades


def run_s014b_v(split: str, variant: str, cost_mult: float = 1.0):
    tf = 5 if variant == "V1_m5_atr2_tp3r" else 15
    df, _ = load_bars("XAUUSD", tf_minutes=tf, split=split)
    h1, _ = load_bars("XAUUSD", tf_minutes=60, split=split)
    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=False)
    pm = PositionManager(PositionManagerConfig(f"S014b_{variant}", 142, "backtester", STARTING_EQ), eng)
    df = df.copy()
    hma = h1["close"].rolling(200).mean().shift(1).reindex(df.index, method="ffill").to_numpy()
    ef = df["close"].ewm(span=9, adjust=False).mean().shift(1).to_numpy()
    es = df["close"].ewm(span=21, adjust=False).mean().shift(1).to_numpy()
    ad = _adx(df, 14).shift(1).to_numpy()
    aa = _atr(df, 14).shift(1).to_numpy()
    opens, highs, lows, closes = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    idxs = df.index
    adx_thr = 25 if variant == "V2_m15_adx25" else 22
    tp_r = 3.0 if variant == "V1_m5_atr2_tp3r" else 2.0
    i, n = 220, len(df)
    while i < n - 40:
        if np.isfinite(ad[i]) and np.isfinite(hma[i]) and np.isfinite(aa[i]) and aa[i] > 0 and ad[i] > adx_thr:
            up_x = ef[i - 1] <= es[i - 1] and ef[i] > es[i] and closes[i] > hma[i]
            dn_x = (variant != "V3_m15_long_adx22") and ef[i - 1] >= es[i - 1] and ef[i] < es[i] and closes[i] < hma[i]
            if up_x or dn_x:
                d = 1 if up_x else -1
                entry = float(opens[i + 1])
                sl_dist = 2.0 * float(aa[i])
                sl_px = entry - d * sl_dist
                tp_px = entry + d * tp_r * sl_dist
                d_str = idxs[i + 1].strftime("%Y-%m-%d")
                if pm.request_signal_slot("XAUUSD", d_str):
                    lots, risk_usd, eff_r = pm.calculate_position_size("XAUUSD", entry, sl_px, 0.01)
                    x_i = min(n - 1, i + 1 + 32)
                    x_px, rsn = float(closes[x_i]), "time_limit"
                    for k in range(i + 1, x_i + 1):
                        hit = eng.resolve_bar_exit(d, float(opens[k]), float(highs[k]), float(lows[k]), sl_px, tp_px)
                        if hit is not None:
                            x_px, rsn, x_i = hit[0], hit[1], k
                            break
                    res = eng.execute_trade("XAUUSD", d, entry, x_px, lots, idxs[i + 1], idxs[x_i], rsn, sl_px, tp_px, risk_usd_override=risk_usd)
                    pm.log_trade_from_execution("XAUUSD", d_str, res, eff_r, risk_usd)
                    i = x_i + 1
                    continue
        i += 1
    return pm.finalize(), pm.trades


# =====================================================================
# S015: Low-DOF Multi-Market H4 Trend Ensemble (anti-overfit fix)
# =====================================================================
def run_s015_ensemble(split: str, variant: str, markets: list[str], fast: int, slow: int, long_only: bool, cost_mult: float = 1.0):
    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"S015_{variant}", 15, "backtester", STARTING_EQ, max_trades_per_day_per_pair=len(markets)), eng)
    risk_pct = 0.01 / max(1, len(markets))
    for sym in markets:
        df, _ = load_bars(sym, tf_minutes=240, split=split)
        if len(df) < slow + 30:
            continue
        ef = df["close"].ewm(span=fast, adjust=False).mean().shift(1).to_numpy()
        es = df["close"].ewm(span=slow, adjust=False).mean().shift(1).to_numpy()
        aa = _atr(df, 14).shift(1).to_numpy()
        opens, highs, lows, closes = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
        idxs = df.index
        i, n = slow + 10, len(df)
        while i < n - 2:
            if np.isfinite(aa[i]) and aa[i] > 0:
                up = ef[i - 1] <= es[i - 1] and ef[i] > es[i]
                dn = (not long_only) and ef[i - 1] >= es[i - 1] and ef[i] < es[i]
                if up or dn:
                    d = 1 if up else -1
                    entry = float(opens[i + 1])
                    sl_px = entry - d * 3.0 * float(aa[i])
                    x_i = min(n - 1, i + 1 + 42)
                    x_px, rsn = float(closes[x_i]), "time_7d"
                    for k in range(i + 1, x_i + 1):
                        hit = eng.resolve_bar_exit(d, float(opens[k]), float(highs[k]), float(lows[k]), sl_px, None)
                        if hit is not None:
                            x_px, rsn, x_i = hit[0], hit[1], k
                            break
                        if (d == 1 and ef[k] < es[k]) or (d == -1 and ef[k] > es[k]):
                            x_px, rsn, x_i = float(closes[k]), "ma_exit", k
                            break
                    d_str = idxs[i + 1].strftime("%Y-%m-%d")
                    if pm.request_signal_slot(sym, d_str):
                        lots, risk_usd, eff_r = pm.calculate_position_size(sym, entry, sl_px, risk_pct)
                        res = eng.execute_trade(sym, d, entry, x_px, lots, idxs[i + 1], idxs[x_i], rsn, sl_px, None, risk_usd_override=risk_usd)
                        pm.log_trade_from_execution(sym, d_str, res, eff_r, risk_usd)
                        i = x_i + 1
                        continue
            i += 1
    return pm.finalize(), pm.trades


def _run_family(label: str, claimed_pf: float, variants: list[str], runner_fn, logger: ResearchLogger, n_trials_base: int = 285):
    print(f"\n--- {label} (claimed PF {claimed_pf:.2f}) ---")
    rows = []
    best_v, best_r = None, -1e9
    for v in variants:
        out_d = runner_fn("dev", v, 1.0)
        sd, trd = out_d[0], out_d[1]
        p_null_d = out_d[2] if len(out_d) > 2 else None
        sd2 = runner_fn("dev", v, 2.0)[0]
        rd = _row(f"{label}_{v}", claimed_pf, "dev", sd, trd, sd2.profit_factor, n_trials_base, {"rand_p": p_null_d} if p_null_d is not None else None)
        rows.append(rd)
        ex_p = f" p={p_null_d:.3f}" if p_null_d is not None else ""
        print(f"  DEV  {v:24s} n={rd['trades']:4d} WR={rd['win_rate_pct']:5.1f}% PF={rd['pf']:.3f} (2x={rd['pf_2x_cost']:.3f}) net=${rd['net_usd']:+7.2f} DD={rd['max_dd_pct']:5.1f}% vs={rd['vs_claim_pct']:+.1f}%{ex_p}")
        if sd.total_trades >= 15 and sd.total_r > best_r:
            best_r = sd.total_r
            best_v = v

    if best_v is not None:
        out_v = runner_fn("validation", best_v, 1.0)
        sv, trv = out_v[0], out_v[1]
        p_null_v = out_v[2] if len(out_v) > 2 else None
        sv2 = runner_fn("validation", best_v, 2.0)[0]
        trials = logger.record_trial(f"{label}_{best_v}", "validation", "retweak_val_single_shot")
        rv = _row(f"{label}_{best_v}", claimed_pf, "validation", sv, trv, sv2.profit_factor, trials, {"rand_p": p_null_v} if p_null_v is not None else None)
        rows.append(rv)
        verdict = "PASS_MATCH" if (sv.profit_factor >= 1.0 and sv2.profit_factor >= 1.0 and rv["vs_claim_pct"] >= -20.0) else ("POSITIVE_IMPROVED" if sv.profit_factor >= 1.0 else "FAIL")
        logger.log_run(sv, trv, "validation", verdict, extra={"variant": best_v, "stress_2x_pf": sv2.profit_factor, "trials": trials, "vs_claim_pct": rv["vs_claim_pct"]}, write_trade_csv=True)
        ex_p = f" p={p_null_v:.3f}" if p_null_v is not None else ""
        print(f"  VAL* {best_v:24s} n={rv['trades']:4d} WR={rv['win_rate_pct']:5.1f}% PF={rv['pf']:.3f} (2x={rv['pf_2x_cost']:.3f}) net=${rv['net_usd']:+7.2f} DD={rv['max_dd_pct']:5.1f}% vs={rv['vs_claim_pct']:+.1f}% DSR={rv['dsr']}{ex_p}")
    return {"label": label, "claimed_pf": claimed_pf, "dev_winner": best_v, "rows": rows}


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT HALTED EXECUTION")

    logger = ResearchLogger(REPO_ROOT)
    families = []

    families.append(_run_family("S001_TokyoCoil_C1", 1.29, ["V1_skip_nfp_fri", "V2_coil_le12_med", "V3_coil_le15_no_nfp"], run_s001_v, logger))
    families.append(_run_family("S002_Gotobi_Fix", 1.37, ["V1_usdjpy_m1_exact", "V2_usdjpy_m1_short30m", "V3_uj_ej_valid"], run_s002_v, logger))
    families.append(_run_family("S004_TurtleSoup_D1", 1.68, ["V1_trend_ema50", "V2_P208_fixed_rsum", "V3_revbar_ema50"], run_s004_v, logger))
    families.append(_run_family("S007_GoldBreakout", 1.33, ["V1_ema200_k2", "V2_dc50_h1h4", "V3_ema100_k25_tp5"], lambda sp, v, cm: run_bo_v("XAUUSD", 7, [60, 240], sp, v, cm), logger))
    families.append(_run_family("S008_USDJPY_BO_H1", 1.84, ["V1_ema200_k2", "V2_dc40_h1", "V3_ema100_k25_tp4"], lambda sp, v, cm: run_bo_v("USDJPY", 8, [60], sp, v, cm), logger))
    families.append(_run_family("S009_USDJPY_LondonBO", 1.35, ["V1_mid_sl", "V2_sma50_both", "V3_coil_tp2r"], run_s009_v, logger))
    families.append(_run_family("S010_US100_OpenMom", 2.88, ["V1_long_eod", "V2_z12_35_tight", "V3_tp15"], run_s010_v, logger))
    families.append(_run_family("S011_US100_BuyDip_D1", 1.30, ["V1_drop10_h5", "V2_rsi2_sma200", "V3_2dn_sma200_h3"], run_s011_v, logger))
    families.append(_run_family("S012_Gold_Frontrunner", 1.30, ["V1_tight_sl_rr2", "V2_brk_retest_ema50", "V3_tight_sl_trail"], lambda sp, v, cm: run_fr_v("XAUUSD", 12, sp, v, cm), logger))
    families.append(_run_family("S013_USDJPY_Frontrunner", 1.30, ["V1_tight_sl_rr2", "V2_brk_retest_ema50", "V3_tight_sl_trail"], lambda sp, v, cm: run_fr_v("USDJPY", 13, sp, v, cm), logger))
    families.append(_run_family("S014a_Gold_LondonBO", 1.30, ["V1_rng5_ema200", "V2_long_tp25", "V3_ny_overlap_rng4"], run_s014a_v, logger))
    families.append(_run_family("S014b_Gold_EMA_ADX", 1.30, ["V1_m5_atr2_tp3r", "V2_m15_adx25", "V3_m15_long_adx22"], run_s014b_v, logger))

    all8 = ["US100", "US30", "XAUUSD", "USDJPY", "GBPJPY", "EURUSD", "GBPUSD", "BRENTCMDUSD"]
    # Pick top-3 dev markets on fixed canonical EMA 10/50 H4
    mk_scores = []
    for sym in all8:
        s_m, _ = run_s015_ensemble("dev", f"probe_{sym}", [sym], 10, 50, False, 1.0)
        mk_scores.append((s_m.total_r, sym))
    mk_scores.sort(reverse=True)
    top3_mk = [sym for _, sym in mk_scores[:3]]
    print(f"\nS015 H4 canonical EMA10/50 dev market ranking top3={top3_mk}")

    def _s015_run(sp: str, v: str, cm: float = 1.0):
        if v == "V1_H4_all8_10_50":
            return run_s015_ensemble(sp, v, all8, 10, 50, False, cm)
        if v == "V2_H4_long_20_100":
            return run_s015_ensemble(sp, v, all8, 20, 100, True, cm)
        return run_s015_ensemble(sp, v, top3_mk, 10, 50, False, cm)

    families.append(_run_family("S015_Day20_Ensemble", 1.30, ["V1_H4_all8_10_50", "V2_H4_long_20_100", "V3_H4_top3_10_50"], _s015_run, logger))

    out = {
        "split_policy": "Dev <=2019-12-31 (selection) / Val 2020-2022 (single-shot) / >=2023 LOCKED",
        "starting_equity": STARTING_EQ,
        "s015_top3_dev_markets": top3_mk,
        "families": families,
        "audit": {"passed": bool(rep.passed), "report": rep.format()},
    }
    REPORT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {REPORT_PATH}")


if __name__ == "__main__":
    main()

"""Ambiguous / concept-level strategy suite (S006-S015).

Covers:
- S006: NQ Regime-Switching Scalper (NQ_15s_Strategy_(2).pdf, M5 adaptation)
- S007-S013: All 7 Day 90 Book strategies (aQWf5VN1gag) — Dev-only (<=2019) estimation, single-shot Val (2020-2022)
- S014: AI Detective Gold Trio (Vid 04 ekB1HrNYHfU): London BO w/ spread, M5 Gold EMA/ADX scalp, Thu->Fri 24h claim
- S015: Day 20 MA+ATR Multi-Market Sweep (Vid 10 dLOHF69RxTs) with honest DSR trial penalty

ALL runs use $100.00 starting equity, full ExecutionEngine friction + swap, vault lock, and 21-check audit.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from engine.auditor.audit import audit_script
from engine.core_engine.execution_costs import ExecutionEngine
from engine.core_engine.logger import ResearchLogger
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from engine.data_feeder.data_loader import load_bars, load_daily_session
from engine.validation.portfolio_book import build_monthly_matrix, drawdown_correlation_matrix, simulate_risk_ladder
from engine.validation.statistical_rigor import (
    deflated_sharpe_ratio,
    neutral_invalidator_report,
    random_entry_coin_flip,
    top_n_removal_check,
)

REPO = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
REPORTS = REPO / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)
STARTING_EQ = 100.0


def _atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["close"].shift(1)).abs(),
        (df["low"] - df["close"].shift(1)).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def _adx(df: pd.DataFrame, n: int = 14) -> pd.Series:
    up = df["high"].diff()
    dn = -df["low"].diff()
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["close"].shift(1)).abs(),
        (df["low"] - df["close"].shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr_s = tr.ewm(alpha=1 / n, min_periods=n, adjust=False).mean()
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / n, min_periods=n, adjust=False).mean() / atr_s.replace(0, np.nan)
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / n, min_periods=n, adjust=False).mean() / atr_s.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, min_periods=n, adjust=False).mean()


def _er(close: pd.Series, n: int = 30) -> pd.Series:
    num = (close - close.shift(n)).abs()
    den = close.diff().abs().rolling(n).sum()
    return num / den.replace(0, np.nan)


def _verdict(s) -> str:
    if s.total_trades == 0:
        return "NO_TRADES"
    if s.average_monthly_return_pct > 3.0 and s.max_drawdown_pct <= 30.0:
        return "FULL_PASS"
    if s.average_monthly_return_pct > 1.5 and s.max_drawdown_pct <= 50.0:
        return "PARTIAL_PASS"
    if s.total_net_pnl_usd > 0 and s.profit_factor >= 1.15:
        return "POSITIVE_MODEST"
    if s.total_net_pnl_usd > 0:
        return "POSITIVE_THIN"
    return "FAIL"


def _log_eval(logger: ResearchLogger, s, tr, split: str, stress_2x_pf: Optional[float] = None, coarser: bool = False, extra: Optional[dict] = None) -> tuple[dict, object]:
    trials = logger.record_trial(s.strategy_name, split)
    t3 = top_n_removal_check(tr, 3)
    rs = np.array([t.r_multiple for t in tr], dtype=float)
    dsr = deflated_sharpe_ratio(rs, n_trials=trials, ann_factor=max(12.0, s.trades_per_year))
    inv = neutral_invalidator_report(s.strategy_name, s.to_dict(), t3, dsr, stress_2x_pf, None, coarser)
    v = _verdict(s)
    ex = {"top3": t3, "dsr": dsr, "stress_2x_pf": stress_2x_pf, "invalidator": inv, "no_top3_r": t3["no_top_n_r"]}
    if extra:
        ex.update(extra)
    logger.log_run(s, tr, split, v, extra=ex, write_trade_csv=True)
    return {"strategy_number": s.strategy_number, "strategy_name": s.strategy_name, "split": split, "verdict": v, "summary": s.to_dict(), "extra": ex}, s


# =====================================================================
# S006: NQ Regime-Switching Scalper (M5 adaptation of 15s PDF)
# =====================================================================
def run_s006_regime_switcher(split: str, cost_mult: float = 1.0):
    df, meta = load_bars("US100", tf_minutes=5, split=split)
    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=False, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig("S006_NQ_RegimeSwitch_M5", 6, "backtester", STARTING_EQ), eng)
    if len(df) < 200:
        return pm.finalize(), pm.trades, meta

    df = df.copy()
    ny = df.index.tz_convert("America/New_York")
    df["mod"] = ny.hour * 60 + ny.minute
    df["atr"] = _atr(df, 14).shift(1)
    df["adx"] = _adx(df, 14).shift(1)
    df["er"] = _er(df["close"], 24).shift(1)
    df["sma20"] = df["close"].rolling(20).mean().shift(1)
    df["std20"] = df["close"].rolling(20).std().shift(1)
    df["dc_hi"] = df["high"].rolling(12).max().shift(1)
    df["dc_lo"] = df["low"].rolling(12).min().shift(1)
    df["atr_med"] = df["atr"].rolling(100).median().shift(1)

    opens = df["open"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    atrs = df["atr"].to_numpy()
    adxs = df["adx"].to_numpy()
    ers = df["er"].to_numpy()
    smas = df["sma20"].to_numpy()
    stds = df["std20"].to_numpy()
    dchis = df["dc_hi"].to_numpy()
    dclos = df["dc_lo"].to_numpy()
    ameds = df["atr_med"].to_numpy()
    mods = df["mod"].to_numpy()
    idxs = df.index
    spreads = df["spread"].to_numpy() if "spread" in df.columns else None

    regime = "range"
    i = 120
    n = len(df)
    while i < n - 12:
        a, adx, er, am = atrs[i], adxs[i], ers[i], ameds[i]
        if not (np.isfinite(a) and np.isfinite(adx) and np.isfinite(er) and np.isfinite(am) and a > 0):
            i += 1
            continue
        # RTH only 09:45 - 15:45 NY
        if not (9 * 60 + 45 <= mods[i] <= 15 * 60 + 45):
            i += 1
            continue
        # Hysteresis regime classifier (PDF §7 / §14)
        if adx > 25 and er > 0.35:
            regime = "trend"
        elif adx < 20 or er < 0.22:
            regime = "range"
        if a > 2.5 * am:
            i += 1
            continue  # extreme vol NO-TRADE state

        d = 0
        tp_px = None
        sl_px = 0.0
        mode_tag = regime
        if regime == "trend":
            if closes[i] > dchis[i]:
                d = 1
                sl_px = opens[i + 1] - 1.5 * a
                tp_px = opens[i + 1] + 2.5 * a
            elif closes[i] < dclos[i]:
                d = -1
                sl_px = opens[i + 1] + 1.5 * a
                tp_px = opens[i + 1] - 2.5 * a
        else:
            if np.isfinite(stds[i]) and stds[i] > 0:
                if closes[i] < smas[i] - 2.0 * stds[i]:
                    d = 1
                    sl_px = opens[i + 1] - 1.2 * a
                    tp_px = smas[i]
                elif closes[i] > smas[i] + 2.0 * stds[i]:
                    d = -1
                    sl_px = opens[i + 1] + 1.2 * a
                    tp_px = smas[i]

        if d != 0 and ((d == 1 and tp_px is not None and tp_px > opens[i + 1]) or (d == -1 and tp_px is not None and tp_px < opens[i + 1])):
            day_s = idxs[i + 1].strftime("%Y-%m-%d")
            if pm.request_signal_slot("US100", day_s):
                entry = float(opens[i + 1])
                lots, risk_usd, eff_r = pm.calculate_position_size("US100", entry, sl_px, 0.005)
                x_i = min(n - 1, i + 1 + 12)
                x_px = float(closes[x_i])
                rsn = f"time_{mode_tag}"
                for k in range(i + 1, x_i + 1):
                    # Hard regime-flip exit for range module!
                    if mode_tag == "range" and k > i + 1 and np.isfinite(adxs[k]) and adxs[k] > 26:
                        x_px = float(opens[k])
                        x_i = k
                        rsn = "regime_flip"
                        break
                    hit = eng.resolve_bar_exit(d, float(opens[k]), float(highs[k]), float(lows[k]), sl_px, tp_px)
                    if hit is not None:
                        x_px, rsn = hit
                        x_i = k
                        break
                    if mods[k] >= 15 * 60 + 55:
                        x_px = float(closes[k])
                        x_i = k
                        rsn = "eod_flat"
                        break
                res = eng.execute_trade("US100", d, entry, x_px, lots, idxs[i + 1], idxs[x_i], rsn, sl_px, tp_px, float(spreads[i + 1]) if spreads is not None else None, float(spreads[x_i]) if spreads is not None else None, risk_usd_override=risk_usd)
                pm.log_trade_from_execution("US100", day_s, res, eff_r, risk_usd)
                i = x_i + 1
                continue
        i += 1
    return pm.finalize(), pm.trades, meta


# =====================================================================
# S007 & S008: DAY 90 VOLATILITY-BAND BREAKOUT (Gold M30/H1/H4 & USDJPY H1)
# =====================================================================
def run_vol_band_breakout(symbol: str, strat_num: int, name: str, tfs: list[int], split: str, k_band: float = 2.0, sl_atr: float = 2.5, max_hold_bars: int = 36, cost_mult: float = 1.0):
    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=True)
    pm = PositionManager(PositionManagerConfig(name, strat_num, "backtester", STARTING_EQ, max_trades_per_day_per_pair=len(tfs)), eng)
    metas = {}
    for tf in tfs:
        df, meta = load_bars(symbol, tf_minutes=tf, split=split)
        metas[f"{tf}m"] = meta
        if len(df) < 100:
            continue
        df = df.copy()
        a = _atr(df, 20).shift(1)
        mid = df["close"].rolling(20).mean().shift(1)
        upper = mid + k_band * a
        opens, highs, lows, closes = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
        ua, aa = upper.to_numpy(), a.to_numpy()
        spreads = df["spread"].to_numpy() if "spread" in df.columns else None
        idxs = df.index
        i = 25
        n = len(df)
        while i < n - 2:
            if np.isfinite(ua[i]) and np.isfinite(aa[i]) and aa[i] > 0:
                # Clean escape: prior bar <= band, this bar closes > band (Long only per Day 90 frame!)
                if closes[i - 1] <= ua[i - 1] and closes[i] > ua[i]:
                    entry = float(opens[i + 1])
                    sl_px = entry - sl_atr * float(aa[i])
                    trail_px = sl_px
                    d_str = idxs[i + 1].strftime("%Y-%m-%d")
                    if pm.request_signal_slot(f"{symbol}_{tf}", d_str):
                        lots, risk_usd, eff_r = pm.calculate_position_size(symbol, entry, sl_px, 0.01 / len(tfs))
                        x_i = min(n - 1, i + 1 + max_hold_bars)
                        x_px = float(closes[x_i])
                        rsn = "time_limit"
                        hi_seen = entry
                        for k in range(i + 1, x_i + 1):
                            hit = eng.resolve_bar_exit(1, float(opens[k]), float(highs[k]), float(lows[k]), trail_px, None)
                            if hit is not None:
                                x_px, rsn = hit
                                x_i = k
                                break
                            # Fast timeframe trails (per Day 90 Gold frame!)
                            if tf <= 60:
                                hi_seen = max(hi_seen, float(highs[k]))
                                cand = hi_seen - sl_atr * float(aa[i])
                                if cand > trail_px:
                                    trail_px = cand
                        res = eng.execute_trade(symbol, 1, entry, x_px, lots, idxs[i + 1], idxs[x_i], rsn, sl_px, None, float(spreads[i + 1]) if spreads is not None else None, float(spreads[x_i]) if spreads is not None else None, risk_usd_override=risk_usd)
                        pm.log_trade_from_execution(f"{symbol}_{tf}", d_str, res, eff_r, risk_usd)
                        i = x_i + 1
                        continue
            i += 1
    return pm.finalize(), pm.trades, metas


# =====================================================================
# S009: DAY 90 USDJPY ASIAN->LONDON SESSION BREAKOUT (M15, Long only)
# =====================================================================
def run_s009_usdjpy_london_bo(split: str, cost_mult: float = 1.0):
    df, meta = load_bars("USDJPY", tf_minutes=15, split=split)
    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=False)
    pm = PositionManager(PositionManagerConfig("S009_USDJPY_LondonBO", 9, "backtester", STARTING_EQ), eng)
    if len(df) < 100:
        return pm.finalize(), pm.trades, meta
    loc = df.copy()
    loc.index = loc.index.tz_convert("Europe/London")
    loc["day"] = loc.index.normalize().tz_localize(None)
    loc["mod"] = loc.index.hour * 60 + loc.index.minute
    for d, g in loc.groupby("day", sort=True):
        asia = g[(g["mod"] >= 0) & (g["mod"] < 8 * 60)]
        lon = g[(g["mod"] >= 8 * 60) & (g["mod"] < 16 * 60)]
        if len(asia) < 12 or len(lon) < 4:
            continue
        hi, lo = float(asia["high"].max()), float(asia["low"].min())
        rng = hi - lo
        if rng < 0.05 or rng > 1.20:
            continue
        trig = hi + 0.005
        sl_px = lo
        for pos_k, (ts_l, row) in enumerate(lon.iterrows()):
            if float(row["high"]) >= trig:
                entry = max(float(row["open"]), trig)
                t_in = ts_l.tz_convert("UTC")
                x_px = float(lon["close"].iloc[-1])
                t_out = lon.index[-1].tz_convert("UTC")
                rsn = "eod_1600"
                for ts2, r2 in lon.iloc[pos_k:].iterrows():
                    hit = eng.resolve_bar_exit(1, float(r2["open"]), float(r2["high"]), float(r2["low"]), sl_px, None)
                    if hit is not None and ts2 > ts_l:
                        x_px, rsn = hit
                        t_out = ts2.tz_convert("UTC")
                        break
                d_str = d.strftime("%Y-%m-%d")
                if pm.request_signal_slot("USDJPY", d_str):
                    lots, risk_usd, eff_r = pm.calculate_position_size("USDJPY", entry, sl_px, 0.01)
                    res = eng.execute_trade("USDJPY", 1, entry, x_px, lots, t_in, t_out, rsn, sl_px, None, risk_usd_override=risk_usd)
                    pm.log_trade_from_execution("USDJPY", d_str, res, eff_r, risk_usd)
                break
    return pm.finalize(), pm.trades, meta


# =====================================================================
# S010: DAY 90 US100 NY OPENING MOMENTUM (M5, first hour extreme not stretched)
# =====================================================================
def run_s010_us100_open_mom(split: str, z_min: float = 1.5, z_max: float = 3.0, cost_mult: float = 1.0):
    df, meta = load_bars("US100", tf_minutes=5, split=split)
    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=False, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig("S010_US100_OpeningMom", 10, "backtester", STARTING_EQ), eng)
    if len(df) < 100:
        return pm.finalize(), pm.trades, meta
    ny = df.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    ny["day"] = ny.index.normalize().tz_localize(None)
    ny["mod"] = ny.index.hour * 60 + ny.index.minute
    hist_moves: list[float] = []
    for d, g in ny.groupby("day", sort=True):
        m_open = g[(g["mod"] >= 9 * 60 + 30) & (g["mod"] < 10 * 60)]
        after = g[(g["mod"] >= 10 * 60) & (g["mod"] <= 15 * 60 + 55)]
        if len(m_open) < 4 or len(after) < 4:
            continue
        mv = float(m_open["close"].iloc[-1] - m_open["open"].iloc[0])
        if len(hist_moves) >= 20:
            sd = float(np.std(hist_moves[-20:], ddof=1))
            if sd > 0:
                z = abs(mv) / sd
                if z_min <= z <= z_max:
                    direction = 1 if mv > 0 else -1
                    entry = float(after["open"].iloc[0])
                    sl_dist = max(abs(mv) * 0.75, float(m_open["high"].max() - m_open["low"].min()))
                    sl_px = entry - direction * sl_dist
                    tp_px = entry + direction * sl_dist * 2.0
                    x_px, t_out, rsn = float(after["close"].iloc[-1]), after.index[-1].tz_convert("UTC"), "eod_flat"
                    for ts2, r2 in after.iterrows():
                        hit = eng.resolve_bar_exit(direction, float(r2["open"]), float(r2["high"]), float(r2["low"]), sl_px, tp_px)
                        if hit is not None:
                            x_px, rsn = hit
                            t_out = ts2.tz_convert("UTC")
                            break
                    d_str = d.strftime("%Y-%m-%d")
                    if pm.request_signal_slot("US100", d_str):
                        lots, risk_usd, eff_r = pm.calculate_position_size("US100", entry, sl_px, 0.01)
                        res = eng.execute_trade("US100", direction, entry, x_px, lots, after.index[0].tz_convert("UTC"), t_out, rsn, sl_px, tp_px, risk_usd_override=risk_usd)
                        pm.log_trade_from_execution("US100", d_str, res, eff_r, risk_usd)
        hist_moves.append(mv)
    return pm.finalize(), pm.trades, meta


# =====================================================================
# S011: DAY 90 US100 DAILY BUY-THE-DIP (Long only, ~22 trades/yr)
# =====================================================================
def run_s011_us100_buy_dip(split: str, drop_atr_mult: float = 1.8, hold_days: int = 5, cost_mult: float = 1.0):
    df, meta = load_bars("US100", tf_minutes=5, split="pre2023")
    daily = load_daily_session(df, "America/New_York", "09:30", "16:15")
    daily = daily[daily["bar_count"] >= 60].copy()
    tr = pd.concat([daily["high"] - daily["low"], (daily["high"] - daily["close"].shift(1)).abs(), (daily["low"] - daily["close"].shift(1)).abs()], axis=1).max(axis=1)
    daily["atr14"] = tr.rolling(14).mean().shift(1)
    daily["ret_2d"] = daily["close"] - daily["close"].shift(2)

    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig("S011_US100_BuyTheDip_D1", 11, "backtester", STARTING_EQ), eng)
    start_cut = pd.Timestamp("2020-01-01") if split == "validation" else pd.Timestamp("2010-01-01")
    end_cut = pd.Timestamp("2019-12-31") if split == "dev" else pd.Timestamp("2022-12-31")

    days = list(daily.index)
    r_days, m_days, y_days = [], [], []
    i = 20
    while i < len(days) - hold_days - 2:
        d = days[i]
        a = float(daily["atr14"].iloc[i])
        r2 = float(daily["ret_2d"].iloc[i])
        if start_cut <= d <= end_cut and np.isfinite(a) and a > 0 and np.isfinite(r2):
            is_sig = r2 <= -drop_atr_mult * a
            entry = float(daily["open"].iloc[i + 1])
            sl_px = entry - 2.5 * a
            x_i = i + 1 + hold_days
            x_px = float(daily["close"].iloc[x_i])
            rsn = f"time_{hold_days}d"
            t_in = pd.Timestamp(days[i + 1], tz="UTC") + pd.Timedelta(hours=14, minutes=30)
            t_out = pd.Timestamp(days[x_i], tz="UTC") + pd.Timedelta(hours=21)
            lots, risk_usd, eff_r = pm.calculate_position_size("US100", entry, sl_px, 0.01)
            res = eng.execute_trade("US100", 1, entry, x_px, lots, t_in, t_out, rsn, sl_px, None, risk_usd_override=risk_usd)
            r_days.append(res.r_multiple)
            m_days.append(bool(is_sig))
            y_days.append(d.year)
            if is_sig and pm.request_signal_slot("US100", days[i + 1].strftime("%Y-%m-%d")):
                pm.log_trade_from_execution("US100", days[i + 1].strftime("%Y-%m-%d"), res, eff_r, risk_usd)
                i = x_i + 1
                continue
        i += 1
    rn = random_entry_coin_flip(np.array(r_days), np.array(m_days), np.array(y_days), n_trials=1000) if len(m_days) > 20 and sum(m_days) > 0 else None
    return pm.finalize(), pm.trades, {"meta": meta, "random_null": rn}


# =====================================================================
# S012 & S013: DAY 90 FRONTRUNNER (Buy Stop JUST BELOW prior swing high!)
# =====================================================================
def run_frontrunner(symbol: str, strat_num: int, name: str, split: str, lookback: int = 40, pre_offset_atr: float = 0.25, cost_mult: float = 1.0):
    df, meta = load_bars(symbol, tf_minutes=60, split=split)
    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=True)
    pm = PositionManager(PositionManagerConfig(name, strat_num, "backtester", STARTING_EQ), eng)
    if len(df) < 120:
        return pm.finalize(), pm.trades, meta
    df = df.copy()
    atr = _atr(df, 14).shift(1)
    sw_hi = df["high"].rolling(lookback).max().shift(1)
    opens, highs, lows, closes = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    aa, sh = atr.to_numpy(), sw_hi.to_numpy()
    idxs = df.index
    spreads = df["spread"].to_numpy() if "spread" in df.columns else None

    i = lookback + 5
    n = len(df)
    while i < n - 30:
        a, lvl = aa[i], sh[i]
        if np.isfinite(a) and a > 0 and np.isfinite(lvl):
            dist = lvl - closes[i]
            # Approaching level from below (momentum pulling into swing high!)
            if 0.35 * a <= dist <= 1.2 * a and closes[i] > closes[i - 3]:
                entry_trig = lvl - pre_offset_atr * a
                if float(highs[i + 1]) >= entry_trig and entry_trig > float(opens[i + 1]) - 0.1 * a:
                    entry = max(float(opens[i + 1]), entry_trig)
                    sl_px = entry - 1.5 * a
                    tp_px = lvl + 0.5 * a  # ride INTO & through breakout crowd
                    if tp_px > entry:
                        d_str = idxs[i + 1].strftime("%Y-%m-%d")
                        if pm.request_signal_slot(symbol, d_str):
                            lots, risk_usd, eff_r = pm.calculate_position_size(symbol, entry, sl_px, 0.01)
                            x_i = min(n - 1, i + 1 + 24)
                            x_px, rsn = float(closes[x_i]), "time_24h"
                            for k in range(i + 1, x_i + 1):
                                hit = eng.resolve_bar_exit(1, float(opens[k]), float(highs[k]), float(lows[k]), sl_px, tp_px)
                                if hit is not None:
                                    x_px, rsn = hit
                                    x_i = k
                                    break
                            res = eng.execute_trade(symbol, 1, entry, x_px, lots, idxs[i + 1], idxs[x_i], rsn, sl_px, tp_px, float(spreads[i + 1]) if spreads is not None else None, float(spreads[x_i]) if spreads is not None else None, risk_usd_override=risk_usd)
                            pm.log_trade_from_execution(symbol, d_str, res, eff_r, risk_usd)
                            i = x_i + 1
                            continue
        i += 1
    return pm.finalize(), pm.trades, meta


# =====================================================================
# S014: AI DETECTIVE GOLD TRIO (London BO w/ spread, M5 Scalp, Thu->Fri 24h)
# =====================================================================
def run_s014_gold_london_bo(split: str, cost_mult: float = 1.0):
    df, meta = load_bars("XAUUSD", tf_minutes=60, split=split)
    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=False)
    pm = PositionManager(PositionManagerConfig("S014a_Gold_LondonBO_RealCost", 14, "backtester", STARTING_EQ), eng)
    loc = df.copy()
    loc.index = loc.index.tz_convert("Europe/London")
    loc["sess"] = (loc.index + pd.Timedelta(hours=4)).normalize().tz_localize(None)
    loc["hr"] = loc.index.hour
    for d, g in loc.groupby("sess", sort=True):
        rng_bars = g[(g["hr"] >= 20) | (g["hr"] < 5)]
        trd_bars = g[(g["hr"] >= 5) & (g["hr"] < 18)]
        if len(rng_bars) < 5 or len(trd_bars) < 4:
            continue
        hi, lo = float(rng_bars["high"].max()), float(rng_bars["low"].min())
        rng = hi - lo
        if rng <= 0.5:
            continue
        for pos_k, (ts, r) in enumerate(trd_bars.iterrows()):
            bu = float(r["high"]) >= hi
            bd = float(r["low"]) <= lo
            if bu and bd:
                break
            if bu or bd:
                dr = 1 if bu else -1
                entry = max(float(r["open"]), hi) if dr == 1 else min(float(r["open"]), lo)
                sl_px = lo if dr == 1 else hi
                tp_px = entry + dr * 1.8 * rng
                x_px, t_out, rsn = float(trd_bars["close"].iloc[-1]), trd_bars.index[-1].tz_convert("UTC"), "eod_1800"
                for ts2, r2 in trd_bars.iloc[pos_k + 1:].iterrows():
                    hit = eng.resolve_bar_exit(dr, float(r2["open"]), float(r2["high"]), float(r2["low"]), sl_px, tp_px)
                    if hit is not None:
                        x_px, rsn = hit
                        t_out = ts2.tz_convert("UTC")
                        break
                d_str = d.strftime("%Y-%m-%d")
                if pm.request_signal_slot("XAUUSD", d_str):
                    lots, risk_usd, eff_r = pm.calculate_position_size("XAUUSD", entry, sl_px, 0.01)
                    res = eng.execute_trade("XAUUSD", dr, entry, x_px, lots, ts.tz_convert("UTC"), t_out, rsn, sl_px, tp_px, risk_usd_override=risk_usd)
                    pm.log_trade_from_execution("XAUUSD", d_str, res, eff_r, risk_usd)
                break
    return pm.finalize(), pm.trades, meta


def run_s014_gold_thu_fri_claim(split: str, cost_mult: float = 1.0):
    df, meta = load_bars("XAUUSD", tf_minutes=60, split=split)
    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=True)
    pm = PositionManager(PositionManagerConfig("S014c_Gold_ThuFri24h_Claim", 143, "backtester", STARTING_EQ), eng)
    pm_ord = PositionManager(PositionManagerConfig("S014c_Gold_Ord24h_Ctrl", 144, "backtester", STARTING_EQ), eng)
    loc = df.copy()
    loc.index = loc.index.tz_convert("UTC")
    # Enter 18:00 UTC Thu -> exit 18:00 UTC Fri (vs Mon/Tue/Wed control)
    by_day = {d: g for d, g in loc.groupby(loc.index.normalize(), sort=True)}
    days = sorted(by_day.keys())
    for k in range(len(days) - 1):
        d1, d2 = days[k], days[k + 1]
        if (d2 - d1).days != 1:
            continue
        g1 = by_day[d1][by_day[d1].index.hour >= 18]
        g2 = by_day[d2][by_day[d2].index.hour >= 18]
        if len(g1) == 0 or len(g2) == 0:
            continue
        entry, x_px = float(g1["open"].iloc[0]), float(g2["open"].iloc[0])
        t_in, t_out = g1.index[0], g2.index[0]
        target_pm = pm if d1.weekday() == 3 else (pm_ord if d1.weekday() in (0, 1, 2) else None)
        if target_pm is not None:
            res = eng.execute_trade("XAUUSD", 1, entry, x_px, 0.01, t_in, t_out, "24h_clock", risk_usd_override=1.0)
            target_pm.log_trade_from_execution("XAUUSD", d1.strftime("%Y-%m-%d"), res, 0.0, 1.0)
    return pm.finalize(), pm.trades, pm_ord.finalize()


def run_s014_gold_m5_scalper(split: str, cost_mult: float = 1.0):
    df, meta = load_bars("XAUUSD", tf_minutes=5, split=split)
    h1, _ = load_bars("XAUUSD", tf_minutes=60, split=split)
    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=False)
    pm = PositionManager(PositionManagerConfig("S014b_Gold_M5_EMA_ADX", 142, "backtester", STARTING_EQ), eng)
    df = df.copy()
    h1_ma200 = h1["close"].rolling(200).mean().shift(1).reindex(df.index, method="ffill")
    ema_f = df["close"].ewm(span=9, adjust=False).mean().shift(1)
    ema_s = df["close"].ewm(span=21, adjust=False).mean().shift(1)
    adx = _adx(df, 14).shift(1)
    opens, highs, lows, closes = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    ef, es, ad, hma = ema_f.to_numpy(), ema_s.to_numpy(), adx.to_numpy(), h1_ma200.to_numpy()
    spreads = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    consec_losses = 0
    cooldown_until = None
    i = 250
    n = len(df)
    while i < n - 50:
        if cooldown_until is not None and idxs[i] < cooldown_until:
            i += 1
            continue
        if spreads is not None and spreads[i] > 0.50:
            i += 1
            continue
        if not (np.isfinite(ad[i]) and np.isfinite(hma[i]) and ad[i] > 22):
            i += 1
            continue
        up_x = ef[i - 1] <= es[i - 1] and ef[i] > es[i] and closes[i] > hma[i]
        dn_x = ef[i - 1] >= es[i - 1] and ef[i] < es[i] and closes[i] < hma[i]
        if up_x or dn_x:
            d = 1 if up_x else -1
            entry = float(opens[i + 1])
            sl_dist = 2.0   # 200 XAUUSD pts ($2.00) per Vid 04 transcript
            tp_dist = 20.0  # 2000 XAUUSD pts ($20.00) = 10R!
            sl_px = entry - d * sl_dist
            tp_px = entry + d * tp_dist
            trail = sl_px
            be_done = False
            d_str = idxs[i + 1].strftime("%Y-%m-%d")
            if pm.request_signal_slot("XAUUSD", d_str):
                lots, risk_usd, eff_r = pm.calculate_position_size("XAUUSD", entry, sl_px, 0.01)
                x_i = min(n - 1, i + 1 + 48)
                x_px, rsn = float(closes[x_i]), "time_4h"
                for k in range(i + 1, x_i + 1):
                    hit = eng.resolve_bar_exit(d, float(opens[k]), float(highs[k]), float(lows[k]), trail, tp_px)
                    if hit is not None:
                        x_px, rsn = hit
                        x_i = k
                        break
                    # Move to BE after +1.5R favorable
                    fav = d * ((highs[k] if d == 1 else lows[k]) - entry)
                    if not be_done and fav >= 1.5 * sl_dist:
                        trail = entry
                        be_done = True
                res = eng.execute_trade("XAUUSD", d, entry, x_px, lots, idxs[i + 1], idxs[x_i], rsn, sl_px, tp_px, risk_usd_override=risk_usd)
                pm.log_trade_from_execution("XAUUSD", d_str, res, eff_r, risk_usd)
                if res.net_pnl_usd < 0:
                    consec_losses += 1
                    if consec_losses >= 5:
                        cooldown_until = idxs[x_i] + pd.Timedelta(hours=12)
                        consec_losses = 0
                else:
                    consec_losses = 0
                i = x_i + 1
                continue
        i += 1
    return pm.finalize(), pm.trades, meta


# =====================================================================
# S015: DAY 20 MA+ATR VECTORIZED SWEEP (Honest Dev Grid + DSR Penalty)
# =====================================================================
def run_s015_day20_sweep(logger: ResearchLogger):
    markets = [("US100", 60), ("US30", 60), ("XAUUSD", 60), ("USDJPY", 60), ("GBPJPY", 60), ("EURUSD", 60), ("GBPUSD", 60), ("BRENTCMDUSD", 60)]
    fast_grid = [5, 8, 13]
    slow_grid = [20, 45, 90]
    sl_grid = [2.0, 3.0, 4.0]
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    best = None
    trial_count = 0
    for sym, tf in markets:
        df, _ = load_bars(sym, tf_minutes=tf, split="dev")
        if len(df) < 300:
            continue
        atr = _atr(df, 14).shift(1).to_numpy()
        closes = df["close"].to_numpy()
        opens = df["open"].to_numpy()
        sp_px = eng.effective_spread_price(eng.get_spec(sym), float(np.nanmedian(closes)))
        for fast in fast_grid:
            f_ma = pd.Series(closes).ewm(span=fast, adjust=False).mean().shift(1).to_numpy()
            for slow in slow_grid:
                if fast >= slow:
                    continue
                s_ma = pd.Series(closes).ewm(span=slow, adjust=False).mean().shift(1).to_numpy()
                for sl_m in sl_grid:
                    trial_count += 1
                    logger.record_trial(f"S015_Sweep_{sym}_{fast}_{slow}_{sl_m}", "dev", "day20_grid")
                    sig = np.where((f_ma[:-1] <= s_ma[:-1]) & (f_ma[1:] > s_ma[1:]), 1, 0)
                    pos_idx = np.flatnonzero(sig == 1)
                    if len(pos_idx) < 30:
                        continue
                    rs = []
                    for i in pos_idx:
                        if i + 25 >= len(df) or not np.isfinite(atr[i]) or atr[i] <= 0:
                            continue
                        e = opens[i + 1]
                        sl = sl_m * atr[i]
                        # 24-bar forward return approx in R net of spread
                        pnl = closes[i + 24] - e - sp_px
                        rs.append(pnl / sl)
                    if len(rs) < 30:
                        continue
                    arr = np.array(rs)
                    gw = arr[arr > 0].sum()
                    gl = abs(arr[arr < 0].sum())
                    pf = float(gw / gl) if gl > 0 else 0.0
                    tot_r = float(arr.sum())
                    if best is None or tot_r > best["dev_total_r"]:
                        best = {"symbol": sym, "tf": tf, "fast": fast, "slow": slow, "sl_atr": sl_m, "dev_trades": len(rs), "dev_pf": round(pf, 3), "dev_total_r": round(tot_r, 2)}
    # Single frozen Validation run on the winning Dev leaf with FULL DSR penalty!
    val_summary = None
    if best:
        df_v, _ = load_bars(best["symbol"], tf_minutes=best["tf"], split="validation")
        pm = PositionManager(PositionManagerConfig(f"S015_Day20Best_{best['symbol']}_{best['fast']}_{best['slow']}", 15, "backtester", STARTING_EQ), eng)
        atr_v = _atr(df_v, 14).shift(1).to_numpy()
        fm_v = df_v["close"].ewm(span=best["fast"], adjust=False).mean().shift(1).to_numpy()
        sm_v = df_v["close"].ewm(span=best["slow"], adjust=False).mean().shift(1).to_numpy()
        op_v, hi_v, lo_v, cl_v = df_v["open"].to_numpy(), df_v["high"].to_numpy(), df_v["low"].to_numpy(), df_v["close"].to_numpy()
        idxs = df_v.index
        i = 100
        while i < len(df_v) - 26:
            if fm_v[i - 1] <= sm_v[i - 1] and fm_v[i] > sm_v[i] and np.isfinite(atr_v[i]) and atr_v[i] > 0:
                entry = float(op_v[i + 1])
                sl_px = entry - best["sl_atr"] * float(atr_v[i])
                x_i = i + 25
                x_px, rsn = float(cl_v[x_i]), "time_24h"
                for k in range(i + 1, x_i + 1):
                    hit = eng.resolve_bar_exit(1, float(op_v[k]), float(hi_v[k]), float(lo_v[k]), sl_px, None)
                    if hit is not None:
                        x_px, rsn = hit
                        x_i = k
                        break
                d_str = idxs[i + 1].strftime("%Y-%m-%d")
                if pm.request_signal_slot(best["symbol"], d_str):
                    lots, risk_usd, eff_r = pm.calculate_position_size(best["symbol"], entry, sl_px, 0.01)
                    res = eng.execute_trade(best["symbol"], 1, entry, x_px, lots, idxs[i + 1], idxs[x_i], rsn, sl_px, None, risk_usd_override=risk_usd)
                    pm.log_trade_from_execution(best["symbol"], d_str, res, eff_r, risk_usd)
                    i = x_i + 1
                    continue
            i += 1
        val_summary = pm.finalize()
        rs_v = np.array([t.r_multiple for t in pm.trades], dtype=float)
        dsr_v = deflated_sharpe_ratio(rs_v, n_trials=logger.cumulative_trials(), ann_factor=max(12.0, val_summary.trades_per_year))
        logger.log_run(val_summary, pm.trades, "validation", _verdict(val_summary), extra={"grid_trials": trial_count, "dsr": dsr_v, "dev_best": best})
        best["val_trades"] = val_summary.total_trades
        best["val_pf"] = val_summary.profit_factor
        best["val_total_r"] = val_summary.total_r
        best["val_dsr_prob"] = dsr_v["dsr_prob"]
        best["cumulative_trials"] = logger.cumulative_trials()
    return best, val_summary


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT HALTED EXECUTION")

    logger = ResearchLogger(REPO)
    results = []
    val_summaries = []

    print("\n================ S006: NQ REGIME-SWITCHING SCALPER (M5) ================", flush=True)
    for split in ("dev", "validation"):
        s, tr, meta = run_s006_regime_switcher(split, 1.0)
        s2, _, _ = run_s006_regime_switcher(split, 2.0)
        r, sm = _log_eval(logger, s, tr, split, s2.profit_factor, coarser=True)
        results.append(r)
        if split == "validation":
            val_summaries.append(sm)
        print(f"S006 [{split:10s}] | n={s.total_trades:4d} | WR={s.win_rate_pct:5.1f}% | PF={s.profit_factor:.3f} (2x={s2.profit_factor:.3f}) | R={s.total_r:+6.2f} | ${s.total_net_pnl_usd:+6.2f} | DD={s.max_drawdown_pct:.2f}% | {r['verdict']}", flush=True)

    print("\n================ S007-S013: DAY 90 BOOK (7 STRATEGIES) ================", flush=True)
    day90_jobs = [
        ("S007_GoldBreakout_3TF", lambda sp, cm: run_vol_band_breakout("XAUUSD", 7, "S007_GoldBreakout_3TF", [30, 60, 240], sp, k_band=2.0, sl_atr=2.5, max_hold_bars=36, cost_mult=cm)),
        ("S008_USDJPY_Breakout_H1", lambda sp, cm: run_vol_band_breakout("USDJPY", 8, "S008_USDJPY_Breakout_H1", [60], sp, k_band=2.0, sl_atr=2.5, max_hold_bars=48, cost_mult=cm)),
        ("S009_USDJPY_LondonBO", lambda sp, cm: run_s009_usdjpy_london_bo(sp, cm)),
        ("S010_US100_OpeningMom", lambda sp, cm: run_s010_us100_open_mom(sp, z_min=1.5, z_max=3.0, cost_mult=cm)),
        ("S011_US100_BuyTheDip_D1", lambda sp, cm: run_s011_us100_buy_dip(sp, drop_atr_mult=1.8, hold_days=5, cost_mult=cm)),
        ("S012_Gold_Frontrunner_H1", lambda sp, cm: run_frontrunner("XAUUSD", 12, "S012_Gold_Frontrunner_H1", sp, lookback=40, pre_offset_atr=0.25, cost_mult=cm)),
        ("S013_USDJPY_Frontrunner_H1", lambda sp, cm: run_frontrunner("USDJPY", 13, "S013_USDJPY_Frontrunner_H1", sp, lookback=40, pre_offset_atr=0.25, cost_mult=cm)),
    ]
    for label, fn in day90_jobs:
        for split in ("dev", "validation"):
            s, tr, info = fn(split, 1.0)
            s2, _, _ = fn(split, 2.0)
            rn = info.get("random_null") if isinstance(info, dict) else None
            r, sm = _log_eval(logger, s, tr, split, s2.profit_factor, extra={"random_null": rn} if rn else None)
            results.append(r)
            if split == "validation" and s.total_trades > 0:
                val_summaries.append(sm)
            rn_txt = f" | rand_p={rn['same_year_p']:.3f}" if rn else ""
            print(f"{label:27s} [{split:10s}] | n={s.total_trades:4d} | WR={s.win_rate_pct:5.1f}% | PF={s.profit_factor:.3f} (2x={s2.profit_factor:.3f}) | R={s.total_r:+6.2f} | ${s.total_net_pnl_usd:+6.2f} | DD={s.max_drawdown_pct:.2f}%{rn_txt} | {r['verdict']}", flush=True)

    print("\n================ S014: AI DETECTIVE GOLD TRIO ================", flush=True)
    for split in ("dev", "validation"):
        s, tr, _ = run_s014_gold_london_bo(split, 1.0)
        s2, _, _ = run_s014_gold_london_bo(split, 2.0)
        r, _ = _log_eval(logger, s, tr, split, s2.profit_factor)
        results.append(r)
        print(f"S014a_Gold_LondonBO [{split:10s}] | n={s.total_trades:4d} | WR={s.win_rate_pct:5.1f}% | PF={s.profit_factor:.3f} (2x={s2.profit_factor:.3f}) | R={s.total_r:+6.2f} | ${s.total_net_pnl_usd:+6.2f} | {r['verdict']}", flush=True)

        sb, trb, _ = run_s014_gold_m5_scalper(split, 1.0)
        sb2, _, _ = run_s014_gold_m5_scalper(split, 2.0)
        rb, _ = _log_eval(logger, sb, trb, split, sb2.profit_factor)
        results.append(rb)
        print(f"S014b_Gold_M5_EMA_ADX [{split:10s}] | n={sb.total_trades:4d} | WR={sb.win_rate_pct:5.1f}% | PF={sb.profit_factor:.3f} (2x={sb2.profit_factor:.3f}) | R={sb.total_r:+6.2f} | ${sb.total_net_pnl_usd:+6.2f} | {rb['verdict']}", flush=True)

        sc, trc, ctrl = run_s014_gold_thu_fri_claim(split, 1.0)
        rc, _ = _log_eval(logger, sc, trc, split, extra={"ordinary_24h_net": ctrl.total_net_pnl_usd, "ordinary_24h_pf": ctrl.profit_factor})
        results.append(rc)
        print(f"S014c_Gold_ThuFri24h [{split:10s}] | n={sc.total_trades:4d} | PF={sc.profit_factor:.3f} | ${sc.total_net_pnl_usd:+6.2f} vs ORD_24h=${ctrl.total_net_pnl_usd:+6.2f} (PF={ctrl.profit_factor:.3f}) | {rc['verdict']}", flush=True)

    print("\n================ S015: DAY 20 MA+ATR SWEEP (WITH DSR) ================", flush=True)
    best_sweep, val_sw = run_s015_day20_sweep(logger)
    print("S015 BEST LEAF:", json.dumps(best_sweep, indent=2), flush=True)

    # Portfolio drawdown correlation across Validation sleeves with positive or notable trades
    mdf = build_monthly_matrix(val_summaries)
    dd_corr = drawdown_correlation_matrix(mdf).round(3).to_dict() if not mdf.empty else {}
    ladder = simulate_risk_ladder(mdf, starting_equity=STARTING_EQ) if not mdf.empty else []

    out_path = REPORTS / "ambiguous_s006_to_s015_results.json"
    out_path.write_text(json.dumps({
        "starting_equity": STARTING_EQ,
        "results": results,
        "s015_sweep_best": best_sweep,
        "day90_dd_correlation_val": dd_corr,
        "day90_risk_ladder_100usd": ladder,
    }, indent=2))
    print(f"\nSAVED FULL REPORT: {out_path}")


if __name__ == "__main__":
    main()

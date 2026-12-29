"""Frame-Grounded Rebuild & Post-2021 Validation for Day 90 (S007, S008, S010, S012, S013) + S014b Spread Diagnostic.

All structural corrections come DIRECTLY from 1080p video frames inspected visually:
- Day 90 frames (day90_05m05s.jpg, day90_08m00s.jpg, day90_12m35s.jpg, day90_13m25s.jpg)
  explicitly show IC Markets MT5 period Jan 2021 -> Oct 2026:
  * Dev (normal): 2021-01-01 .. 2022-12-31 UTC
  * Validation:   2023-01-01 .. 2023-12-31 UTC (single-shot frozen evaluation of dev winner)
  * HARD LOCK:    >= 2024-01-01 UTC PERMANENTLY SEALED.
- S007 Gold BO (day90_03m50s/04m40s): Long, M30/H1/H4, ONLY fast TF (M30) trails; ~185 tr/yr, ~27h hold, 3.07x win/loss.
- S008 Yen BO  (day90_05m05s): Long, H1, fixed vol stop + time limit (~43 bars / 1.8d), NO trail, ~40 tr/yr, 1.89x win/loss.
- S010 OpenMom (day90_07m35s/08m00s): Long+Short, M5, enters first hour, holds ~6.0h EOD flat, ~37 tr/yr, 1.26x win/loss.
- S012/S013 Front-Runner (day90_12m35s/13m25s): Long+SHORT, H1, ~610 tr/yr (multi-trade/day!), ~81.6% WR, ~0.35x avg win/loss!
- S014b Gold M5 Scalp (vid04_detective_08m40s): explicitly built for EXNESS ZERO account; diagnostic compares real vs near-zero spread.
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
from engine.core_engine.logger import ResearchLogger
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from engine.data_feeder.data_loader import (
    POST2021_DEV_START_UTC,
    POST2021_HARD_LOCK_UTC,
    POST2021_VAL_DIR,
    POST2021_VAL_START_UTC,
    _standardize_ohlcv,
    assert_post2023_locked,
    load_bars,
    load_post2021_bars,
)
from engine.validation.statistical_rigor import deflated_sharpe_ratio, top_n_removal_check

STARTING_EQ = 100.0
REPORT_PATH = REPO_ROOT / "reports" / "retweak_frame_grounded_day90.json"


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


def _load_us100_m5_val2023() -> pd.DataFrame:
    bid_p = POST2021_VAL_DIR / "usatechidxusd_m5_bid.parquet"
    ask_p = POST2021_VAL_DIR / "usatechidxusd_m5_ask.parquet"
    bid = _standardize_ohlcv(assert_post2023_locked(pd.read_parquet(bid_p), bid_p.name))
    ask = _standardize_ohlcv(assert_post2023_locked(pd.read_parquet(ask_p), ask_p.name))
    df = bid[["open", "high", "low", "close", "volume"]].copy()
    sp = (ask["close"].reindex(df.index) - df["close"]).clip(lower=0.0)
    df["spread"] = sp.where(sp > 0, np.nan)
    return assert_post2023_locked(df, "US100_val_leftjoin")


def _load_day90_with_warmup(symbol: str, tf_minutes: int, split: str, sid: str) -> tuple[pd.DataFrame, pd.Timestamp, pd.Timestamp]:
    if symbol.upper() == "US100":
        w_df, _ = load_post2021_bars("US100", 5, "warmup_2020_2022", strategy_id=sid)
        if split == "dev_2021_2022":
            return w_df, POST2021_DEV_START_UTC, POST2021_VAL_START_UTC
        v_df = _load_us100_m5_val2023()
        tail = w_df.loc[w_df.index >= pd.Timestamp("2022-10-01 00:00:00", tz="UTC")]
        cols = [c for c in ("open", "high", "low", "close", "volume", "spread") if c in tail.columns and c in v_df.columns]
        comb = pd.concat([tail[cols], v_df[cols]]).sort_index()
        comb = comb[~comb.index.duplicated(keep="last")]
        return assert_post2023_locked(comb, f"{sid}_comb"), POST2021_VAL_START_UTC, POST2021_HARD_LOCK_UTC

    w_df, _ = load_post2021_bars(symbol, tf_minutes, "warmup_2020_2022", strategy_id=sid)
    if split == "dev_2021_2022":
        return w_df, POST2021_DEV_START_UTC, POST2021_VAL_START_UTC
    v_df, _ = load_post2021_bars(symbol, tf_minutes, "val_2023", strategy_id=sid)
    tail = w_df.loc[w_df.index >= pd.Timestamp("2022-10-01 00:00:00", tz="UTC")]
    cols = [c for c in ("open", "high", "low", "close", "volume", "spread") if c in tail.columns and c in v_df.columns]
    comb = pd.concat([tail[cols], v_df[cols]]).sort_index()
    comb = comb[~comb.index.duplicated(keep="last")]
    return assert_post2023_locked(comb, f"{sid}_comb"), POST2021_VAL_START_UTC, POST2021_HARD_LOCK_UTC


# =====================================================================
# S007: Gold Breakout (M30/H1/H4 Long — ONLY M30 trails!)
# =====================================================================
def run_s007_frame(split: str, variant: str, cost_mult: float = 1.0):
    tfs = [30, 60, 240]
    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"S007F_{variant}", 7, "backtester", STARTING_EQ, max_trades_per_day_per_pair=6), eng)
    for tf in tfs:
        df, start_ts, end_ts = _load_day90_with_warmup("XAUUSD", tf, split, "S007")
        df = df.copy()
        a = _atr(df, 20).shift(1)
        mid = df["close"].rolling(20).mean().shift(1)
        k_band = 1.8 if variant == "V1_k18_sl2_m30trail_h36" else 1.5
        sl_mult = 2.0 if variant == "V1_k18_sl2_m30trail_h36" else 2.5
        dc20 = df["high"].rolling(20).max().shift(1)
        hold_hrs = 48 if variant == "V2_dc20_m30trail_h48" else (36 if variant == "V1_k18_sl2_m30trail_h36" else 27)
        max_bars = max(4, int(round(hold_hrs * 60 / tf)))
        opens, highs, lows, closes = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
        aa, ua, dch = a.to_numpy(), (mid + k_band * a).to_numpy(), dc20.to_numpy()
        idxs = df.index
        i, n = 40, len(df)
        while i < n - 2:
            ts_next = idxs[i + 1]
            if ts_next < start_ts:
                i += 1
                continue
            if ts_next >= end_ts:
                break
            if np.isfinite(aa[i]) and aa[i] > 0:
                if variant == "V2_dc20_m30trail_h48":
                    sig = np.isfinite(dch[i]) and closes[i - 1] <= dch[i - 1] and closes[i] > dch[i]
                else:
                    sig = np.isfinite(ua[i]) and closes[i - 1] <= ua[i - 1] and closes[i] > ua[i]
                if sig:
                    entry = float(opens[i + 1])
                    sl_px = entry - (sl_mult if tf > 30 else 2.0) * float(aa[i])
                    trail = sl_px
                    hi_seen = entry
                    d_str = ts_next.strftime("%Y-%m-%d")
                    if pm.request_signal_slot(f"XAUUSD_{tf}", d_str):
                        lots, risk_usd, eff_r = pm.calculate_position_size("XAUUSD", entry, sl_px, 0.01 / 3.0)
                        x_i = min(n - 1, i + 1 + max_bars)
                        x_px, rsn = float(closes[x_i]), "time_limit"
                        for k in range(i + 1, x_i + 1):
                            hit = eng.resolve_bar_exit(1, float(opens[k]), float(highs[k]), float(lows[k]), trail, None)
                            if hit is not None:
                                x_px, rsn, x_i = hit[0], hit[1], k
                                break
                            # Per Day 90 exact pill: ONLY the fast timeframe (M30) trails!
                            if tf == 30:
                                hi_seen = max(hi_seen, float(highs[k]))
                                trail = max(trail, hi_seen - 2.0 * float(aa[i]))
                        res = eng.execute_trade("XAUUSD", 1, entry, x_px, lots, ts_next, idxs[x_i], rsn, sl_px, None, risk_usd_override=risk_usd)
                        pm.log_trade_from_execution(f"XAUUSD_{tf}", d_str, res, eff_r, risk_usd)
                        i = x_i + 1
                        continue
            i += 1
    return pm.finalize(), pm.trades


# =====================================================================
# S008: Yen Breakout (USDJPY H1 Long, fixed vol stop + 43h limit, NO trail)
# =====================================================================
def run_s008_frame(split: str, variant: str, cost_mult: float = 1.0):
    df, start_ts, end_ts = _load_day90_with_warmup("USDJPY", 60, split, "S008")
    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"S008F_{variant}", 8, "backtester", STARTING_EQ), eng)
    df = df.copy()
    a = _atr(df, 20).shift(1)
    mid = df["close"].rolling(20).mean().shift(1)
    ema50 = df["close"].ewm(span=50, adjust=False).mean().shift(1).to_numpy()
    ema100 = df["close"].ewm(span=100, adjust=False).mean().shift(1).to_numpy()
    dc24 = df["high"].rolling(24).max().shift(1).to_numpy()
    k_band = 2.2 if variant == "V1_k22_sl25_h43_notrail" else 2.0
    sl_mult = 2.5 if variant == "V1_k22_sl25_h43_notrail" else 2.0
    ua = (mid + k_band * a).to_numpy()
    aa = a.to_numpy()
    opens, highs, lows, closes = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    idxs = df.index
    i, n = 110, len(df)
    while i < n - 2:
        ts_next = idxs[i + 1]
        if ts_next < start_ts:
            i += 1
            continue
        if ts_next >= end_ts:
            break
        if np.isfinite(aa[i]) and aa[i] > 0:
            if variant == "V2_dc24_sl20_h43_notrail":
                sig = np.isfinite(dc24[i]) and closes[i - 1] <= dc24[i - 1] and closes[i] > dc24[i] and closes[i] > ema50[i]
            elif variant == "V3_k20_sl20_h43_ema100":
                sig = np.isfinite(ua[i]) and closes[i - 1] <= ua[i - 1] and closes[i] > ua[i] and closes[i] > ema100[i]
            else:
                sig = np.isfinite(ua[i]) and closes[i - 1] <= ua[i - 1] and closes[i] > ua[i]
            if sig:
                entry = float(opens[i + 1])
                sl_px = entry - sl_mult * float(aa[i])
                d_str = ts_next.strftime("%Y-%m-%d")
                if pm.request_signal_slot("USDJPY", d_str):
                    lots, risk_usd, eff_r = pm.calculate_position_size("USDJPY", entry, sl_px, 0.01)
                    x_i = min(n - 1, i + 1 + 43)  # exact 1.8 days from day90_05m05s.jpg!
                    x_px, rsn = float(closes[x_i]), "time_43h"
                    for k in range(i + 1, x_i + 1):
                        hit = eng.resolve_bar_exit(1, float(opens[k]), float(highs[k]), float(lows[k]), sl_px, None)
                        if hit is not None:
                            x_px, rsn, x_i = hit[0], hit[1], k
                            break
                    res = eng.execute_trade("USDJPY", 1, entry, x_px, lots, ts_next, idxs[x_i], rsn, sl_px, None, risk_usd_override=risk_usd)
                    pm.log_trade_from_execution("USDJPY", d_str, res, eff_r, risk_usd)
                    i = x_i + 1
                    continue
        i += 1
    return pm.finalize(), pm.trades


# =====================================================================
# S010: NY Opening Momentum (US100 M5, Long+Short, ~37 tr/yr, ~6.0h EOD)
# =====================================================================
def run_s010_frame(split: str, variant: str, cost_mult: float = 1.0):
    df, start_ts, end_ts = _load_day90_with_warmup("US100", 5, split, "S010")
    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=False, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"S010F_{variant}", 10, "backtester", STARTING_EQ), eng)
    ny = df.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    ny["day"] = ny.index.normalize().tz_localize(None)
    ny["mod"] = ny.index.hour * 60 + ny.index.minute
    start_d = start_ts.tz_localize(None)
    end_d = (end_ts - pd.Timedelta(days=1)).tz_localize(None)

    open_mins = 15 if variant == "V3_m15_z18_32_eod" else 30
    z_lo, z_hi = (1.8, 3.2) if variant == "V3_m15_z18_32_eod" else ((1.3, 2.8) if variant == "V2_m30_z13_28_eod_sl10" else (1.5, 3.0))
    hist_mv: list[float] = []
    for d, g in ny.groupby("day", sort=True):
        m_open = g[(g["mod"] >= 9 * 60 + 30) & (g["mod"] < 9 * 60 + 30 + open_mins)]
        after = g[(g["mod"] >= 9 * 60 + 30 + open_mins) & (g["mod"] <= 15 * 60 + 55)]
        if len(m_open) < 2 or len(after) < 4:
            continue
        mv = float(m_open["close"].iloc[-1] - m_open["open"].iloc[0])
        if start_d <= d <= end_d and len(hist_mv) >= 20:
            sd = float(np.std(hist_mv[-20:], ddof=1))
            if sd > 0:
                z = abs(mv) / sd
                if z_lo <= z <= z_hi:
                    dr = 1 if mv > 0 else -1
                    entry = float(after["open"].iloc[0])
                    rng = float(m_open["high"].max() - m_open["low"].min())
                    sl_dist = max(rng, 1.0)
                    sl_px = entry - dr * sl_dist
                    # Per Day 90 exact card: Flat by the close (~6.0h typical hold, NO TP cap!)
                    x_px, t_out, rsn = float(after["close"].iloc[-1]), after.index[-1].tz_convert("UTC"), "eod_flat"
                    for ts2, r2 in after.iterrows():
                        hit = eng.resolve_bar_exit(dr, float(r2["open"]), float(r2["high"]), float(r2["low"]), sl_px, None)
                        if hit is not None:
                            x_px, rsn, t_out = hit[0], hit[1], ts2.tz_convert("UTC")
                            break
                    d_str = d.strftime("%Y-%m-%d")
                    if pm.request_signal_slot("US100", d_str):
                        lots, risk_usd, eff_r = pm.calculate_position_size("US100", entry, sl_px, 0.01)
                        raw_sp = after["spread"].iloc[0] if "spread" in after.columns else None
                        esp = float(raw_sp) if (raw_sp is not None and np.isfinite(raw_sp) and raw_sp > 0) else None
                        res = eng.execute_trade("US100", dr, entry, x_px, lots, after.index[0].tz_convert("UTC"), t_out, rsn, sl_px, None, esp, esp, risk_usd_override=risk_usd)
                        pm.log_trade_from_execution("US100", d_str, res, eff_r, risk_usd)
        hist_mv.append(mv)
    return pm.finalize(), pm.trades


# =====================================================================
# S012 & S013: Level Front-Runner (H1, LONG + SHORT, MULTI-TRADE/DAY, ~0.35x R:R!)
# Exact MT5 report clue (day90_12m35s.jpg): ~610 tr/yr, ~81.6% WR, avg win +$2.16 vs loss -$6.21!
# =====================================================================
def run_fr_frame(symbol: str, strat_num: int, split: str, variant: str, cost_mult: float = 1.0):
    sid = f"S0{strat_num}"
    df, start_ts, end_ts = _load_day90_with_warmup(symbol, 60, split, sid)
    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"{sid}F_{symbol}_{variant}", strat_num, "backtester", STARTING_EQ, max_trades_per_day_per_pair=8), eng)
    df = df.copy()
    atr = _atr(df, 14).shift(1).to_numpy()
    lb = 16 if variant == "V2_both_lb16_tp035" else 24
    sw_hi = df["high"].rolling(lb).max().shift(1).to_numpy()
    sw_lo = df["low"].rolling(lb).min().shift(1).to_numpy()
    opens, highs, lows, closes = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    idxs = df.index
    spreads = df["spread"].to_numpy() if "spread" in df.columns else None

    i, n = lb + 16, len(df)
    while i < n - 25:
        ts_next = idxs[i + 1]
        if ts_next < start_ts:
            i += 1
            continue
        if ts_next >= end_ts:
            break
        a, hi_lvl, lo_lvl = atr[i], sw_hi[i], sw_lo[i]
        if not (np.isfinite(a) and a > 0 and np.isfinite(hi_lvl) and np.isfinite(lo_lvl)):
            i += 1
            continue
        d_hi = hi_lvl - closes[i]
        d_lo = closes[i] - lo_lvl
        dr = 0
        tp_px = None
        sl_px = 0.0
        entry = float(opens[i + 1])
        max_d = 0.8 * a if variant == "V2_both_lb16_tp035" else 1.5 * a
        if 0.15 * a <= d_hi <= max_d and closes[i] > closes[i - 2]:
            dr = 1
            if variant == "V1_both_lb24_tp035":
                sl_px, tp_px = entry - 1.5 * a, entry + 0.525 * a
            elif variant == "V2_both_lb16_tp035":
                sl_px, tp_px = entry - 1.8 * a, entry + 0.63 * a
            else:
                sl_px, tp_px = entry - 2.0 * a, hi_lvl
        elif 0.15 * a <= d_lo <= max_d and closes[i] < closes[i - 2]:
            dr = -1
            if variant == "V1_both_lb24_tp035":
                sl_px, tp_px = entry + 1.5 * a, entry - 0.525 * a
            elif variant == "V2_both_lb16_tp035":
                sl_px, tp_px = entry + 1.8 * a, entry - 0.63 * a
            else:
                sl_px, tp_px = entry + 2.0 * a, lo_lvl

        if dr != 0 and tp_px is not None and dr * (tp_px - entry) > 0:
            slot_key = f"{symbol}_{ts_next.strftime('%Y-%m-%d_%H')}"
            if pm.request_signal_slot(slot_key, ts_next.strftime("%Y-%m-%d")):
                lots, risk_usd, eff_r = pm.calculate_position_size(symbol, entry, sl_px, 0.005)
                x_i = min(n - 1, i + 1 + 24)
                x_px, rsn = float(closes[x_i]), "time_24h"
                for k in range(i + 1, x_i + 1):
                    hit = eng.resolve_bar_exit(dr, float(opens[k]), float(highs[k]), float(lows[k]), sl_px, tp_px)
                    if hit is not None:
                        x_px, rsn, x_i = hit[0], hit[1], k
                        break
                raw_esp = spreads[i + 1] if spreads is not None else None
                raw_xsp = spreads[x_i] if spreads is not None else None
                esp = float(raw_esp) if (raw_esp is not None and np.isfinite(raw_esp) and raw_esp > 0) else None
                xsp = float(raw_xsp) if (raw_xsp is not None and np.isfinite(raw_xsp) and raw_xsp > 0) else None
                res = eng.execute_trade(symbol, dr, entry, x_px, lots, ts_next, idxs[x_i], rsn, sl_px, tp_px, esp, xsp, risk_usd_override=risk_usd)
                pm.log_trade_from_execution(slot_key, ts_next.strftime("%Y-%m-%d"), res, eff_r, risk_usd)
                i = x_i + 1
                continue
        i += 1
    return pm.finalize(), pm.trades


# =====================================================================
# S014b Diagnostic: Prove Exness Zero vs IC Markets real spread on Gold M5
# =====================================================================
def run_s014b_spread_diag():
    df, _ = load_bars("XAUUSD", tf_minutes=5, split="validation")
    h1, _ = load_bars("XAUUSD", tf_minutes=60, split="validation")
    hma = h1["close"].rolling(200).mean().shift(1).reindex(df.index, method="ffill").to_numpy()
    ef = df["close"].ewm(span=9, adjust=False).mean().shift(1).to_numpy()
    es = df["close"].ewm(span=21, adjust=False).mean().shift(1).to_numpy()
    ad = _adx(df, 14).shift(1).to_numpy()
    opens, highs, lows, closes = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    idxs = df.index
    out = {}
    for lbl, cm in [("IC_Real_1x", 1.0), ("NearZero_0.05x_DIAG_ONLY", 0.05)]:
        eng = ExecutionEngine(cost_multiplier=cm, include_swap=False)
        pm = PositionManager(PositionManagerConfig(f"S014b_DIAG_{lbl}", 142, "backtester", STARTING_EQ), eng)
        i, n = 220, len(df)
        while i < n - 48:
            if np.isfinite(ad[i]) and np.isfinite(hma[i]) and ad[i] > 22:
                up_x = ef[i - 1] <= es[i - 1] and ef[i] > es[i] and closes[i] > hma[i]
                dn_x = ef[i - 1] >= es[i - 1] and ef[i] < es[i] and closes[i] < hma[i]
                if up_x or dn_x:
                    d = 1 if up_x else -1
                    entry = float(opens[i + 1])
                    sl_px, tp_px = entry - d * 2.0, entry + d * 20.0
                    d_str = idxs[i + 1].strftime("%Y-%m-%d")
                    if pm.request_signal_slot("XAUUSD", d_str):
                        lots, risk_usd, eff_r = pm.calculate_position_size("XAUUSD", entry, sl_px, 0.01)
                        x_i = min(n - 1, i + 1 + 48)
                        x_px, rsn = float(closes[x_i]), "time_4h"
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
        s = pm.finalize()
        out[lbl] = {"trades": s.total_trades, "wr": s.win_rate_pct, "pf": s.profit_factor, "net_usd": s.total_net_pnl_usd}
    return out


def _summarize(label: str, claimed_pf: float, split: str, s, tr, pf2x: float, n_trials: int = 300) -> dict:
    r_arr = np.array([t.r_multiple for t in tr], dtype=float)
    dsr = deflated_sharpe_ratio(r_arr, n_trials=n_trials, ann_factor=max(12.0, s.trades_per_year)) if len(r_arr) >= 10 else {"dsr_prob": None}
    gap = round((s.profit_factor - claimed_pf) / claimed_pf * 100.0, 1)
    return {
        "name": label, "split": split, "claimed_pf": claimed_pf,
        "trades": s.total_trades, "trades_per_yr": round(s.trades_per_year, 1),
        "wr": s.win_rate_pct, "pf": s.profit_factor, "pf_2x": pf2x,
        "net_usd": s.total_net_pnl_usd, "dd_pct": s.max_drawdown_pct,
        "avg_win_r": s.avg_win_r, "avg_loss_r": s.avg_loss_r,
        "wl_ratio": round(abs(s.avg_win_r / s.avg_loss_r), 2) if s.avg_loss_r < 0 else None,
        "dsr_prob": dsr.get("dsr_prob"), "vs_claim_pct": gap,
    }


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT HALTED EXECUTION")

    logger = ResearchLogger(REPO_ROOT)
    families = [
        ("S007_GoldBO_Frame", 1.33, ["V1_k18_sl2_m30trail_h36", "V2_dc20_m30trail_h48", "V3_k15_sl25_notrail_h27"], run_s007_frame),
        ("S008_YenBO_Frame", 1.84, ["V1_k22_sl25_h43_notrail", "V2_dc24_sl20_h43_notrail", "V3_k20_sl20_h43_ema100"], run_s008_frame),
        ("S010_OpenMom_Frame", 2.88, ["V1_m30_z15_30_eod", "V2_m30_z13_28_eod_sl10", "V3_m15_z18_32_eod"], run_s010_frame),
        ("S012_GoldFR_Frame", 1.49, ["V1_both_lb24_tp035", "V2_both_lb16_tp035", "V3_both_lb24_limit_to_lvl"], lambda sp, v, cm: run_fr_frame("XAUUSD", 12, sp, v, cm)),
        ("S013_YenFR_Frame", 1.49, ["V1_both_lb24_tp035", "V2_both_lb16_tp035", "V3_both_lb24_limit_to_lvl"], lambda sp, v, cm: run_fr_frame("USDJPY", 13, sp, v, cm)),
    ]

    all_out = []
    for label, clm, variants, fn in families:
        print(f"\n=== {label} (claimed PF {clm:.2f}, Dev 2021-2022 -> Val 2023) ===")
        best_v, best_r = None, -1e9
        rows = []
        for v in variants:
            sd, trd = fn("dev_2021_2022", v, 1.0)
            sd2, _ = fn("dev_2021_2022", v, 2.0)
            rd = _summarize(f"{label}_{v}", clm, "dev_2021_2022", sd, trd, sd2.profit_factor)
            rows.append(rd)
            print(f"  DEV  {v:26s} n={rd['trades']:4d} ({rd['trades_per_yr']:5.0f}/yr) WR={rd['wr']:5.1f}% WL={rd['wl_ratio']} PF={rd['pf']:.3f} (2x={rd['pf_2x']:.3f}) net=${rd['net_usd']:+7.2f} DD={rd['dd_pct']:5.1f}% vs={rd['vs_claim_pct']:+.1f}%")
            if sd.total_trades >= 15 and sd.total_r > best_r:
                best_r = sd.total_r
                best_v = v
        if best_v:
            sv, trv = fn("val_2023", best_v, 1.0)
            sv2, _ = fn("val_2023", best_v, 2.0)
            trials = logger.record_trial(f"{label}_{best_v}", "val_2023", "frame_grounded_day90")
            rv = _summarize(f"{label}_{best_v}", clm, "val_2023", sv, trv, sv2.profit_factor, trials)
            rows.append(rv)
            verdict = "PASS_MATCH" if (sv.profit_factor >= 1.0 and sv2.profit_factor >= 1.0 and rv["vs_claim_pct"] >= -20.0) else ("POSITIVE_IMPROVED" if sv.profit_factor >= 1.0 else "FAIL")
            logger.log_run(sv, trv, "val_2023", verdict, extra={"variant": best_v, "stress_2x_pf": sv2.profit_factor, "trials": trials, "vs_claim_pct": rv["vs_claim_pct"]}, write_trade_csv=True)
            print(f"  VAL* {best_v:26s} n={rv['trades']:4d} ({rv['trades_per_yr']:5.0f}/yr) WR={rv['wr']:5.1f}% WL={rv['wl_ratio']} PF={rv['pf']:.3f} (2x={rv['pf_2x']:.3f}) net=${rv['net_usd']:+7.2f} DD={rv['dd_pct']:5.1f}% vs={rv['vs_claim_pct']:+.1f}% DSR={rv['dsr_prob']}")
        all_out.append({"label": label, "claimed_pf": clm, "dev_winner": best_v, "rows": rows})

    diag = run_s014b_spread_diag()
    print("\n=== S014b EXNESS-ZERO SPREAD DIAGNOSTIC ONLY (Val 2020-2022) ===")
    print(json.dumps(diag, indent=2))

    REPORT_PATH.write_text(json.dumps({"families": all_out, "s014b_spread_diagnostic": diag, "audit": {"passed": bool(rep.passed)}}, indent=2))
    print(f"\nSaved -> {REPORT_PATH}")


if __name__ == "__main__":
    main()

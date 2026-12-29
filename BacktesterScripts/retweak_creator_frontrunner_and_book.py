"""Creator-Hint Rebuild: Front-Runners (S012/S013) + Gold BO (S007) + OpenMom (S010).

Exact creator text supplied by user (2026-12-28):
  "hey yeah! so the trailing starts wide, negative RR like 4:1,
   when price hits the swing it starts trailing to entry,
   then from there if price travels further it trails just below it"

Also grounded in Day 90 1080p frames:
- day90_10m55s.jpg: "obvious swing high left by the previous pullback" (causal fractal pivot!)
- day90_12m35s.jpg: USDJPY H1, Long+Short, ~610 tr/yr, 81.58% WR (Long 86.98%, Short 72.81%),
  avg win +2.16 vs avg loss -6.21 (0.35x WL), largest win +48.46 (22x avg win!), PF 1.49,
  max DD 3.48%, Sharpe 2.09, 2021.01.01 - 2026.10.05.
- day90_04m40s.jpg: Gold BO M30/H1/H4 Long, 185 tr/yr, 27h typical hold, 3.07x WL, 30% WR, PF 1.33.
- day90_07m35s/08m00s.jpg: NY OpenMom US100 M5 Long+Short, 37 tr/yr, 6.0h hold, 1.26x WL, PF 2.88.

Split policy:
- Dev (normal): 2021-01-01 .. 2022-12-31 UTC
- Validation:   2023-01-01 .. 2023-12-31 UTC (single-shot frozen exam on dev winner)
- HARD LOCK:    >= 2024-01-01 UTC PERMANENTLY SEALED & NEVER TOUCHED.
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
from engine.data_feeder.data_loader import (
    POST2021_DEV_START_UTC,
    POST2021_HARD_LOCK_UTC,
    POST2021_VAL_DIR,
    POST2021_VAL_START_UTC,
    _standardize_ohlcv,
    assert_post2023_locked,
    load_post2021_bars,
)
from engine.validation.statistical_rigor import deflated_sharpe_ratio

STARTING_EQ = 100.0
REPORT_PATH = REPO_ROOT / "reports" / "creator_frontrunner_and_book.json"


def _atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def _load_us100_m5_val2023() -> pd.DataFrame:
    bid_p = POST2021_VAL_DIR / "usatechidxusd_m5_bid.parquet"
    ask_p = POST2021_VAL_DIR / "usatechidxusd_m5_ask.parquet"
    bid = _standardize_ohlcv(assert_post2023_locked(pd.read_parquet(bid_p), bid_p.name))
    ask = _standardize_ohlcv(assert_post2023_locked(pd.read_parquet(ask_p), ask_p.name))
    df = bid[["open", "high", "low", "close", "volume"]].copy()
    sp = (ask["close"].reindex(df.index) - df["close"]).clip(lower=0.0)
    df["spread"] = sp.where(sp > 0, np.nan)
    return assert_post2023_locked(df, "US100_val_leftjoin")


def _load_with_warmup(symbol: str, tf_minutes: int, split: str, sid: str) -> tuple[pd.DataFrame, pd.Timestamp, pd.Timestamp]:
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


def _causal_pivots(highs: np.ndarray, lows: np.ndarray, left: int, right: int) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal pivot confirmation: bar c = i - right is confirmed ONLY at bar i."""
    n = len(highs)
    ph = np.full(n, np.nan)
    pl = np.full(n, np.nan)
    for i in range(left + right, n):
        c = i - right
        hc = highs[c]
        lc = lows[c]
        if np.all(hc >= highs[c - left : c]) and np.all(hc > highs[c + 1 : i + 1]):
            ph[i] = hc
        if np.all(lc <= lows[c - left : c]) and np.all(lc < lows[c + 1 : i + 1]):
            pl[i] = lc
    return ph, pl


def _stats_extra(tr) -> dict:
    longs = [t for t in tr if t.direction == 1]
    shorts = [t for t in tr if t.direction == -1]
    l_wr = round(100.0 * sum(1 for t in longs if t.net_pnl_usd > 0) / len(longs), 1) if longs else None
    s_wr = round(100.0 * sum(1 for t in shorts if t.net_pnl_usd > 0) / len(shorts), 1) if shorts else None
    wins = [t.net_pnl_usd for t in tr if t.net_pnl_usd > 0]
    losses = [t.net_pnl_usd for t in tr if t.net_pnl_usd < 0]
    # Max & avg consecutive wins
    streaks, cur = [], 0
    for t in tr:
        if t.net_pnl_usd > 0:
            cur += 1
        else:
            if cur > 0:
                streaks.append(cur)
            cur = 0
    if cur > 0:
        streaks.append(cur)
    return {
        "long_n": len(longs), "long_wr": l_wr,
        "short_n": len(shorts), "short_wr": s_wr,
        "max_consec_w": max(streaks) if streaks else 0,
        "avg_consec_w": round(float(np.mean(streaks)), 1) if streaks else 0.0,
        "largest_win_vs_avg": round(max(wins) / np.mean(wins), 1) if wins else 0.0,
        "largest_loss_usd": round(min(losses), 2) if losses else 0.0,
        "largest_win_usd": round(max(wins), 2) if wins else 0.0,
    }


# =====================================================================
# S012 & S013: CREATOR'S 3-STAGE WIDE-NEGATIVE-RR TRAILING FRONT-RUNNER
# =====================================================================
def run_fr_creator(symbol: str, strat_num: int, split: str, variant: str, cost_mult: float = 1.0):
    sid = f"S0{strat_num}"
    tf = 15 if variant == "F6_m15_p5_3_rr4_prevbar" else 60
    df, start_ts, end_ts = _load_with_warmup(symbol, tf, split, sid)
    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=True)
    # Creator report shows ~610 tr/yr on H1 (~2.4/day) -> allow multi-trade/day, 0.5% risk/trade
    pm = PositionManager(
        PositionManagerConfig(f"{sid}C_{symbol}_{variant}", strat_num, "backtester", STARTING_EQ, max_trades_per_day_per_pair=12),
        eng,
    )
    df = df.copy()
    atr = _atr(df, 14).shift(1).to_numpy()
    opens = df["open"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    idxs = df.index
    spreads = df["spread"].to_numpy() if "spread" in df.columns else None

    left, right = (3, 2) if "p3_2" in variant else (5, 3)
    ph, pl = _causal_pivots(highs, lows, left, right)

    # Track active un-swept swing highs / lows (max age 80 bars)
    active_hi: list[tuple[float, int]] = []  # (price, confirmed_idx)
    active_lo: list[tuple[float, int]] = []
    max_age = 120 if tf == 15 else 80
    max_hold = 192 if tf == 15 else 72

    i = max(left + right + 20, 40)
    n = len(df)
    while i < n - 3:
        if np.isfinite(ph[i]):
            active_hi.append((float(ph[i]), i))
        if np.isfinite(pl[i]):
            active_lo.append((float(pl[i]), i))
        # Prune swept or stale levels (causally up to bar i's close/high/low)
        active_hi = [(p, ci) for (p, ci) in active_hi if (i - ci) <= max_age and highs[i] < p]
        active_lo = [(p, ci) for (p, ci) in active_lo if (i - ci) <= max_age and lows[i] > p]

        ts_next = idxs[i + 1]
        if ts_next < start_ts:
            i += 1
            continue
        if ts_next >= end_ts:
            break
        a = float(atr[i])
        if not (np.isfinite(a) and a > 0):
            i += 1
            continue

        # Look for closest un-swept swing above/below current close within approaching zone
        c_now = float(closes[i])
        c_prev = float(closes[i - 2])
        dr = 0
        swing_lvl = 0.0
        pre_buf = (0.35 * a) if ("p3_2" in variant or "prevbar" in variant) else (0.30 * a)

        hi_cands = [(p - c_now, p) for (p, _) in active_hi if 0.35 * a <= (p - c_now) <= 1.8 * a]
        lo_cands = [(c_now - p, p) for (p, _) in active_lo if 0.35 * a <= (c_now - p) <= 1.8 * a]

        if hi_cands and c_now > c_prev:
            _, swing_lvl = min(hi_cands, key=lambda x: x[0])
            trig = swing_lvl - pre_buf
            if highs[i + 1] >= trig and opens[i + 1] < swing_lvl:
                dr = 1
                entry = max(float(opens[i + 1]), trig)
        elif lo_cands and c_now < c_prev:
            _, swing_lvl = min(lo_cands, key=lambda x: x[0])
            trig = swing_lvl + pre_buf
            if lows[i + 1] <= trig and opens[i + 1] > swing_lvl:
                dr = -1
                entry = min(float(opens[i + 1]), trig)

        if dr != 0:
            dist = dr * (swing_lvl - entry)
            if dist <= 0:
                i += 1
                continue
            # Stage 1: WIDE NEGATIVE RR (~4:1) per creator quote!
            if variant == "F5_p5_3_wide3atr_be_tight":
                sl_dist = 3.0 * a
            else:
                sl_dist = max(4.0 * dist, 1.0 * a)
            sl_px = entry - dr * sl_dist
            trail_px = sl_px
            hit_swing = False
            peak = entry

            d_str = ts_next.strftime("%Y-%m-%d")
            slot_key = f"{symbol}_{ts_next.strftime('%Y-%m-%d_%H_%M')}"
            if pm.request_signal_slot(slot_key, d_str):
                lots, risk_usd, eff_r = pm.calculate_position_size(symbol, entry, sl_px, 0.005)
                x_i = min(n - 1, i + 1 + max_hold)
                x_px, rsn = float(closes[x_i]), "time_limit"
                for k in range(i + 1, x_i + 1):
                    # First check current protective stop (SL-first conservatism!)
                    if k > i + 1:
                        hit = eng.resolve_bar_exit(dr, float(opens[k]), float(highs[k]), float(lows[k]), trail_px, None)
                        if hit is not None:
                            x_px, rsn, x_i = hit[0], (rsn if hit[1] == "stop_loss" and hit_swing else hit[1]), k
                            break
                    else:
                        # On entry bar, only initial wide SL can hit before swing check
                        hit = eng.resolve_bar_exit(dr, float(opens[k]), float(highs[k]), float(lows[k]), sl_px, None)
                        if hit is not None:
                            x_px, rsn, x_i = hit[0], "stop_initial", k
                            break

                    # Update extreme favorably
                    fav_px = float(highs[k]) if dr == 1 else float(lows[k])
                    if dr * (fav_px - peak) > 0:
                        peak = fav_px

                    # Stage 2: When price hits the swing -> move stop to/near entry!
                    if not hit_swing and dr * (fav_px - swing_lvl) >= 0:
                        hit_swing = True
                        be_px = entry + dr * (0.02 * a)  # small buffer toward green
                        if dr * (be_px - trail_px) > 0:
                            trail_px = be_px
                        rsn = "be_swing_hit"

                    # Stage 3: Price travels further past swing -> trail JUST BELOW/ABOVE!
                    if hit_swing:
                        beyond = dr * (peak - swing_lvl)
                        if variant in ("F3_p5_3_rr4_be_prevbar", "F6_m15_p5_3_rr4_prevbar"):
                            if k > i + 1 and beyond > 0.1 * a:
                                cand = float(lows[k - 1]) if dr == 1 else float(highs[k - 1])
                                # Never trail looser than entry once past swing+0.15*a
                                if dr * (cand - trail_px) > 0:
                                    trail_px = cand
                                    rsn = "trail_prevbar"
                        elif variant == "F2_p3_2_rr4_be_tightDist":
                            if beyond > 0.05 * a:
                                cand = peak - dr * max(1.0 * dist, 0.25 * a)
                                if dr * (cand - trail_px) > 0:
                                    trail_px = cand
                                    rsn = "trail_dist"
                        elif variant == "F4_p5_3_rr4_gradual":
                            # Linear trail tightening from 0.5*a -> 0.2*a as price pushes beyond swing
                            t_w = 0.20 * a if beyond > 0.5 * a else 0.50 * a
                            cand = peak - dr * t_w
                            if dr * (cand - trail_px) > 0:
                                trail_px = cand
                                rsn = "trail_gradual"
                        elif variant == "F5_p5_3_wide3atr_be_tight":
                            if beyond > 0.1 * a:
                                cand = peak - dr * 0.40 * a
                                if dr * (cand - trail_px) > 0:
                                    trail_px = cand
                                    rsn = "trail_04atr"
                        else:  # F1_p5_3_rr4_be_tightATR
                            if beyond > 0.1 * a:
                                cand = peak - dr * 0.50 * a
                                if dr * (cand - trail_px) > 0:
                                    trail_px = cand
                                    rsn = "trail_05atr"

                # Consume traded swing level so we don't re-enter same level immediately
                if dr == 1:
                    active_hi = [(p, ci) for (p, ci) in active_hi if p != swing_lvl]
                else:
                    active_lo = [(p, ci) for (p, ci) in active_lo if p != swing_lvl]

                raw_esp = spreads[i + 1] if spreads is not None else None
                raw_xsp = spreads[x_i] if spreads is not None else None
                esp = float(raw_esp) if (raw_esp is not None and np.isfinite(raw_esp) and raw_esp > 0) else None
                xsp = float(raw_xsp) if (raw_xsp is not None and np.isfinite(raw_xsp) and raw_xsp > 0) else None
                res = eng.execute_trade(symbol, dr, entry, x_px, lots, ts_next, idxs[x_i], rsn, sl_px, None, esp, xsp, risk_usd_override=risk_usd)
                pm.log_trade_from_execution(slot_key, d_str, res, eff_r, risk_usd)
                i = x_i + 1
                continue
        i += 1
    return pm.finalize(), pm.trades


# =====================================================================
# S007: Gold Breakout (target 3.07x WL, ~30% WR, ~185 tr/yr, M30 trails only)
# =====================================================================
def run_s007_deep(split: str, variant: str, cost_mult: float = 1.0):
    tfs = [30, 60, 240]
    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"S007D_{variant}", 7, "backtester", STARTING_EQ, max_trades_per_day_per_pair=6), eng)
    for tf in tfs:
        df, start_ts, end_ts = _load_with_warmup("XAUUSD", tf, split, "S007")
        df = df.copy()
        a = _atr(df, 20).shift(1)
        mid = df["close"].rolling(20).mean().shift(1)
        dc20 = df["high"].rolling(20).max().shift(1)
        sl_m = 1.5 if variant == "G2_k20_sl15_h120" else 1.8
        hold_hrs = 120 if variant == "G2_k20_sl15_h120" else (96 if variant == "G3_dc20_sl18_h96" else 72)
        max_bars = max(4, int(round(hold_hrs * 60 / tf)))
        opens, highs, lows, closes = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
        aa, ua, dch = a.to_numpy(), (mid + 2.0 * a).to_numpy(), dc20.to_numpy()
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
                if variant == "G3_dc20_sl18_h96":
                    sig = np.isfinite(dch[i]) and closes[i - 1] <= dch[i - 1] and closes[i] > dch[i]
                else:
                    sig = np.isfinite(ua[i]) and closes[i - 1] <= ua[i - 1] and closes[i] > ua[i]
                if sig:
                    entry = float(opens[i + 1])
                    sl_px = entry - sl_m * float(aa[i])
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
                            if tf == 30:
                                hi_seen = max(hi_seen, float(highs[k]))
                                trail = max(trail, hi_seen - sl_m * float(aa[i]))
                        res = eng.execute_trade("XAUUSD", 1, entry, x_px, lots, ts_next, idxs[x_i], rsn, sl_px, None, risk_usd_override=risk_usd)
                        pm.log_trade_from_execution(f"XAUUSD_{tf}", d_str, res, eff_r, risk_usd)
                        i = x_i + 1
                        continue
            i += 1
    return pm.finalize(), pm.trades


# =====================================================================
# S010: NY Opening Momentum (body efficiency / gap alignment / 20m burst)
# =====================================================================
def run_s010_deep(split: str, variant: str, cost_mult: float = 1.0):
    df, start_ts, end_ts = _load_with_warmup("US100", 5, split, "S010")
    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=False, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"S010D_{variant}", 10, "backtester", STARTING_EQ), eng)
    ny = df.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    ny["day"] = ny.index.normalize().tz_localize(None)
    ny["mod"] = ny.index.hour * 60 + ny.index.minute
    start_d = start_ts.tz_localize(None)
    end_d = (end_ts - pd.Timedelta(days=1)).tz_localize(None)

    open_mins = 20 if variant == "M3_m20_z15_30_eod" else 30
    hist_mv: list[float] = []
    prev_rth_close: Optional[float] = None
    for d, g in ny.groupby("day", sort=True):
        m_open = g[(g["mod"] >= 9 * 60 + 30) & (g["mod"] < 9 * 60 + 30 + open_mins)]
        after = g[(g["mod"] >= 9 * 60 + 30 + open_mins) & (g["mod"] <= 15 * 60 + 55)]
        if len(m_open) < 2 or len(after) < 4:
            continue
        op0 = float(m_open["open"].iloc[0])
        mv = float(m_open["close"].iloc[-1] - op0)
        rng = float(m_open["high"].max() - m_open["low"].min())
        if start_d <= d <= end_d and len(hist_mv) >= 20 and rng > 0:
            sd = float(np.std(hist_mv[-20:], ddof=1))
            if sd > 0:
                z = abs(mv) / sd
                take = False
                if variant == "M1_body070_z12_30_eod":
                    take = (1.2 <= z <= 3.0) and (abs(mv) / rng >= 0.70)
                elif variant == "M2_gap_aligned_z12_30":
                    gap = (op0 - prev_rth_close) if prev_rth_close is not None else 0.0
                    take = (1.2 <= z <= 3.0) and (mv * gap > 0)
                else:
                    take = (1.5 <= z <= 3.0)
                if take:
                    dr = 1 if mv > 0 else -1
                    entry = float(after["open"].iloc[0])
                    sl_px = entry - dr * max(rng, 1.0)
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
        prev_rth_close = float(after["close"].iloc[-1])
    return pm.finalize(), pm.trades


def _summarize(name: str, clm: float, split: str, s, tr, pf2x: float, n_trials: int = 320) -> dict:
    r_arr = np.array([t.r_multiple for t in tr], dtype=float)
    dsr = deflated_sharpe_ratio(r_arr, n_trials=n_trials, ann_factor=max(12.0, s.trades_per_year)) if len(r_arr) >= 10 else {"dsr_prob": None}
    ex = _stats_extra(tr)
    return {
        "name": name, "split": split, "claimed_pf": clm,
        "trades": s.total_trades, "trades_per_yr": round(s.trades_per_year, 1),
        "wr": s.win_rate_pct, "pf": s.profit_factor, "pf_2x": pf2x,
        "net_usd": s.total_net_pnl_usd, "dd_pct": s.max_drawdown_pct,
        "wl_ratio": round(abs(s.avg_win_r / s.avg_loss_r), 2) if s.avg_loss_r < 0 else None,
        "dsr_prob": dsr.get("dsr_prob"),
        "vs_claim_pct": round((s.profit_factor - clm) / clm * 100.0, 1),
        **ex,
    }


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT HALTED EXECUTION")

    logger = ResearchLogger(REPO_ROOT)
    fr_vars = [
        "F1_p5_3_rr4_be_tightATR",
        "F2_p3_2_rr4_be_tightDist",
        "F3_p5_3_rr4_be_prevbar",
        "F4_p5_3_rr4_gradual",
        "F5_p5_3_wide3atr_be_tight",
        "F6_m15_p5_3_rr4_prevbar",
    ]
    families = [
        ("S012_GoldFR_Creator", 1.49, fr_vars, lambda sp, v, cm: run_fr_creator("XAUUSD", 12, sp, v, cm)),
        ("S013_YenFR_Creator", 1.49, fr_vars, lambda sp, v, cm: run_fr_creator("USDJPY", 13, sp, v, cm)),
        ("S007_GoldBO_Deep", 1.33, ["G1_k20_sl18_h72", "G2_k20_sl15_h120", "G3_dc20_sl18_h96"], run_s007_deep),
        ("S010_OpenMom_Deep", 2.88, ["M1_body070_z12_30_eod", "M2_gap_aligned_z12_30", "M3_m20_z15_30_eod"], run_s010_deep),
    ]

    all_out = []
    for label, clm, variants, fn in families:
        print(f"\n=== {label} (claimed PF {clm:.2f}, Dev 2021-2022 -> Val 2023) ===", flush=True)
        rows = []
        best_v, best_r = None, -1e9
        for v in variants:
            sd, trd = fn("dev_2021_2022", v, 1.0)
            sd2, _ = fn("dev_2021_2022", v, 2.0)
            rd = _summarize(f"{label}_{v}", clm, "dev_2021_2022", sd, trd, sd2.profit_factor)
            rows.append(rd)
            print(f"  DEV  {v:26s} n={rd['trades']:4d} ({rd['trades_per_yr']:4.0f}/yr) WR={rd['wr']:5.1f}% (L={rd['long_wr']}/S={rd['short_wr']}) WL={rd['wl_ratio']} PF={rd['pf']:.3f} (2x={rd['pf_2x']:.3f}) net=${rd['net_usd']:+7.2f} DD={rd['dd_pct']:5.1f}% maxW={rd['max_consec_w']} bigW={rd['largest_win_vs_avg']}x vs={rd['vs_claim_pct']:+.1f}%", flush=True)
            if sd.total_trades >= 15 and sd.total_r > best_r:
                best_r = sd.total_r
                best_v = v

        # Validate dev winner single-shot on 2023
        if best_v:
            sv, trv = fn("val_2023", best_v, 1.0)
            sv2, _ = fn("val_2023", best_v, 2.0)
            trials = logger.record_trial(f"{label}_{best_v}", "val_2023", "creator_hint_rebuild")
            rv = _summarize(f"{label}_{best_v}", clm, "val_2023", sv, trv, sv2.profit_factor, trials)
            rows.append(rv)
            verdict = "PASS_MATCH" if (sv.profit_factor >= 1.0 and sv2.profit_factor >= 1.0 and rv["vs_claim_pct"] >= -20.0) else ("POSITIVE_IMPROVED" if sv.profit_factor >= 1.0 else "FAIL")
            logger.log_run(sv, trv, "val_2023", verdict, extra={"variant": best_v, "stress_2x_pf": sv2.profit_factor, "trials": trials, "vs_claim_pct": rv["vs_claim_pct"]}, write_trade_csv=True)
            print(f"  VAL* {best_v:26s} n={rv['trades']:4d} ({rv['trades_per_yr']:4.0f}/yr) WR={rv['wr']:5.1f}% (L={rv['long_wr']}/S={rv['short_wr']}) WL={rv['wl_ratio']} PF={rv['pf']:.3f} (2x={rv['pf_2x']:.3f}) net=${rv['net_usd']:+7.2f} DD={rv['dd_pct']:5.1f}% maxW={rv['max_consec_w']} bigW={rv['largest_win_vs_avg']}x vs={rv['vs_claim_pct']:+.1f}% DSR={rv['dsr_prob']}", flush=True)
        all_out.append({"label": label, "claimed_pf": clm, "dev_winner": best_v, "rows": rows})

    REPORT_PATH.write_text(json.dumps({"families": all_out, "audit": {"passed": bool(rep.passed)}}, indent=2))
    print(f"\nSaved -> {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()

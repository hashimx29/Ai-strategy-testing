"""Exact Live Signal Evaluators for All 12 Audited CHAMPION_V6 Sleeves.

Every formula, lookback, threshold, timezone, SL/TP distance, hold duration, and
static $10k risk weight is ported verbatim from the audited CHAMPION_V6 backtest
(commit 74ad146). All evaluations operate strictly on CLOSED bars (zero lookahead).
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from ..market_data import MarketDataCache
from ..time_utils import add_trading_bars_utc, next_session_open_after_bar_utc, next_trading_day_open_utc
from .base import SleeveMeta, SleeveSignal, calc_atr_sma, calc_d1_features, calc_global_risk_z5


# Exact locked CHAMPION_V6 sleeve registry (Magic 6101 .. 6112)
SLEEVE_REGISTRY: dict[str, SleeveMeta] = {
    "D90_2_Yen_BO": SleeveMeta(
        name="D90_2_Yen_BO", magic_offset=1, symbol="USDJPY", timeframe_min=120,
        age_bucket="swing", risk_usd_on_10k=60.0 * 0.700950, hold_overnight=True, calmar_priority=1.45,
    ),
    "D90_3_Lon_BO_r30": SleeveMeta(
        name="D90_3_Lon_BO_r30", magic_offset=2, symbol="USDJPY", timeframe_min=1,
        age_bucket="intraday", risk_usd_on_10k=100.0 * 0.278900, hold_overnight=False, calmar_priority=1.10,
    ),
    "S003_Apollo_NQ": SleeveMeta(
        name="S003_Apollo_NQ", magic_offset=3, symbol="US100", timeframe_min=5,
        age_bucket="intraday", risk_usd_on_10k=10000.0 * 0.235950, sizing_mode="notional_usd",
        hold_overnight=True, calmar_priority=2.10,
    ),
    "D90_5_NQ_Dip": SleeveMeta(
        name="D90_5_NQ_Dip", magic_offset=4, symbol="US100", timeframe_min=1440,
        age_bucket="daily", risk_usd_on_10k=100.0 * 0.438450, hold_overnight=True, calmar_priority=1.80,
    ),
    "D90_1_Gold_BO_H14": SleeveMeta(
        name="D90_1_Gold_BO_H14", magic_offset=5, symbol="XAUUSD", timeframe_min=240,
        age_bucket="swing", risk_usd_on_10k=100.0 * 0.412050, hold_overnight=True, calmar_priority=1.65,
    ),
    "ROFF_AU_L_z125_h5": SleeveMeta(
        name="ROFF_AU_L_z125_h5", magic_offset=6, symbol="XAUUSD", timeframe_min=1440,
        age_bucket="daily", risk_usd_on_10k=1.0 * 108.290000, hold_overnight=True, calmar_priority=1.75,
    ),
    "H0_RISK_S_BR_2d": SleeveMeta(
        name="H0_RISK_S_BR_2d", magic_offset=7, symbol="BRENT", timeframe_min=15,
        age_bucket="swing", risk_usd_on_10k=1.0 * 82.363900, hold_overnight=False, calmar_priority=1.35,
    ),
    "STR_YJ_U30_1d": SleeveMeta(
        name="STR_YJ_U30_1d", magic_offset=8, symbol="US30", timeframe_min=15,
        age_bucket="swing", risk_usd_on_10k=100.0 * 0.892900, hold_overnight=False, calmar_priority=1.50,
    ),
    "BB_H2_US100": SleeveMeta(
        name="BB_H2_US100", magic_offset=9, symbol="US100", timeframe_min=120,
        age_bucket="swing", risk_usd_on_10k=100.0 * 0.210600, hold_overnight=True, calmar_priority=1.60,
    ),
    "BB_H4_US100": SleeveMeta(
        name="BB_H4_US100", magic_offset=10, symbol="US100", timeframe_min=240,
        age_bucket="swing", risk_usd_on_10k=100.0 * 0.204825, hold_overnight=True, calmar_priority=1.55,
    ),
    "IBS_L_XAUUSD_1d": SleeveMeta(
        name="IBS_L_XAUUSD_1d", magic_offset=11, symbol="XAUUSD", timeframe_min=1440,
        age_bucket="daily", risk_usd_on_10k=100.0 * 1.389566, hold_overnight=False, calmar_priority=1.70,
    ),
    "IBS2_L_US100_1d": SleeveMeta(
        name="IBS2_L_US100_1d", magic_offset=12, symbol="US100", timeframe_min=1440,
        age_bucket="daily", risk_usd_on_10k=100.0 * 0.900950, hold_overnight=False, calmar_priority=1.85,
    ),
}


def _eval_bb_breakout(
    df: pd.DataFrame,
    meta: SleeveMeta,
    bb_std: float,
    sl_atr_mult: float,
    max_bars: int,
    require_ema200: bool = False,
) -> SleeveSignal | None:
    min_len = 205 if require_ema200 else 30
    if len(df) < min_len:
        return None
    a = calc_atr_sma(df, 20).shift(1)
    mid = df["close"].rolling(20).mean().shift(1)
    sd = df["close"].rolling(20).std(ddof=1).shift(1)
    ub = mid + bb_std * sd

    c_now = float(df["close"].iloc[-1])
    c_prev = float(df["close"].iloc[-2])
    u_now = float(ub.iloc[-1])
    u_prev = float(ub.iloc[-2])
    ai = float(a.iloc[-1])
    if not (np.isfinite(ai) and ai > 0 and np.isfinite(u_now) and np.isfinite(u_prev)):
        return None
    if require_ema200:
        ema200 = float(df["close"].ewm(span=200, adjust=False).mean().shift(1).iloc[-1])
        if not (np.isfinite(ema200) and c_now > ema200):
            return None
    if not (c_now > u_now and c_prev <= u_prev):
        return None

    bar_open = df.index[-1]
    bar_close = next_session_open_after_bar_utc(bar_open + pd.Timedelta(minutes=meta.timeframe_min))
    sl_dist = sl_atr_mult * ai
    sl_px = c_now - sl_dist
    exit_utc = add_trading_bars_utc(bar_close, meta.timeframe_min, max_bars)
    return SleeveSignal(
        sleeve=meta.name,
        magic_offset=meta.magic_offset,
        symbol=meta.symbol,
        direction=1,
        bar_open_utc=bar_open,
        bar_close_utc=bar_close,
        signal_price=c_now,
        sl_price=sl_px,
        tp_price=None,
        planned_rr=None,
        max_hold_exit_utc=exit_utc,
        risk_usd_on_10k=meta.risk_usd_on_10k,
        sizing_mode=meta.sizing_mode,
        age_bucket=meta.age_bucket,
        hold_overnight=meta.hold_overnight,
        anchor_sl_to_fill=True,
        sl_distance=sl_dist,
        note=f"BB(20,{bb_std}) cross close={c_now:.4f}>ub={u_now:.4f}",
    )


def eval_d90_2_yen_bo(cache: MarketDataCache, now_utc: pd.Timestamp) -> SleeveSignal | None:
    return _eval_bb_breakout(cache.get_closed("USDJPY", 120), SLEEVE_REGISTRY["D90_2_Yen_BO"], 3.6, 2.5, 36, False)


def eval_bb_h2_us100(cache: MarketDataCache, now_utc: pd.Timestamp) -> SleeveSignal | None:
    return _eval_bb_breakout(cache.get_closed("US100", 120), SLEEVE_REGISTRY["BB_H2_US100"], 3.6, 1.5, 72, False)


def eval_bb_h4_us100(cache: MarketDataCache, now_utc: pd.Timestamp) -> SleeveSignal | None:
    return _eval_bb_breakout(cache.get_closed("US100", 240), SLEEVE_REGISTRY["BB_H4_US100"], 3.6, 1.5, 72, False)


def eval_d90_1_gold_bo_h14(cache: MarketDataCache, now_utc: pd.Timestamp) -> SleeveSignal | None:
    return _eval_bb_breakout(cache.get_closed("XAUUSD", 240), SLEEVE_REGISTRY["D90_1_Gold_BO_H14"], 3.2, 1.6, 84, True)


def eval_d90_3_lon_bo_r30(cache: MarketDataCache, now_utc: pd.Timestamp) -> SleeveSignal | None:
    """Exact 1-minute London Breakout (Europe/London 00-08 Asia range, 08-19 London session)."""
    meta = SLEEVE_REGISTRY["D90_3_Lon_BO_r30"]
    m1 = cache.get_closed("USDJPY", 1)
    d1 = cache.get_weekday_daily("USDJPY")
    if len(m1) < 120 or len(d1) < 20:
        return None

    prev_c = d1["close"].shift(1)
    tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - prev_c).abs(), (d1["low"] - prev_c).abs()], axis=1).max(axis=1)
    da = float(tr.rolling(14).mean().iloc[-1])
    if not (np.isfinite(da) and da > 0):
        return None

    loc = m1.copy()
    loc.index = loc.index.tz_convert("Europe/London")
    today_lon = loc.index[-1].normalize()
    g = loc[loc.index.normalize() == today_lon]
    mod = g.index.hour * 60 + g.index.minute
    asia = g[(mod >= 0) & (mod < 8 * 60)]
    lon = g[(mod >= 8 * 60) & (mod < 19 * 60)]
    if len(asia) < 60 or len(lon) == 0:
        return None

    hi, lo = float(asia["high"].max()), float(asia["low"].min())
    rng = hi - lo
    if not (0.30 <= rng <= 0.90) or rng > 0.60 * da:
        return None

    trig = hi + 0.15 * rng
    sl_px = hi - 0.50 * rng
    hits = np.flatnonzero(lon["high"].to_numpy() >= trig)
    if len(hits) == 0 or int(hits[0]) != len(lon) - 1:
        return None

    bar_open = lon.index[-1].tz_convert("UTC")
    bar_close = bar_open + pd.Timedelta(minutes=1)
    if bar_open.hour in (10, 11) or bar_open.hour >= 14:
        return None

    entry_ref = max(float(lon["open"].iloc[-1]), trig)
    eod_lon = (today_lon + pd.Timedelta(hours=18, minutes=59)).tz_convert("UTC")
    return SleeveSignal(
        sleeve=meta.name,
        magic_offset=meta.magic_offset,
        symbol=meta.symbol,
        direction=1,
        bar_open_utc=bar_open,
        bar_close_utc=bar_close,
        signal_price=entry_ref,
        sl_price=sl_px,
        tp_price=None,
        planned_rr=None,
        max_hold_exit_utc=eod_lon,
        risk_usd_on_10k=meta.risk_usd_on_10k,
        sizing_mode=meta.sizing_mode,
        age_bucket=meta.age_bucket,
        hold_overnight=False,
        anchor_sl_to_fill=False,  # Fixed range-based stop level
        sl_distance=max(0.0, entry_ref - sl_px),
        note=f"LonBO trig={trig:.3f} rng={rng:.3f}",
    )


def _s003_rth_daily_stats(cache: MarketDataCache) -> tuple[pd.DataFrame, pd.DataFrame, float, float, float, bool, bool] | None:
    """Compute exact S003 Apollo NY RTH (09:30-16:15 America/New_York) daily bars, c1, c2, and EMA(10) TR."""
    m5 = cache.get_closed("US100", 5)
    if len(m5) < 30:
        return None
    ny = m5.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    rth = ny.between_time("09:30", "16:15", inclusive="both").copy()
    if rth.empty:
        return None
    rth["day"] = rth.index.normalize().tz_localize(None)
    today_ny = rth["day"].iloc[-1]
    prev_rth = rth[rth["day"] < today_ny]
    daily = prev_rth.groupby("day").agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), n=("close", "count")
    )
    daily = daily[daily["n"] >= 60].copy()

    if len(daily) >= 3:
        tr = pd.concat(
            [daily["high"] - daily["low"], (daily["high"] - daily["close"].shift(1)).abs(), (daily["low"] - daily["close"].shift(1)).abs()],
            axis=1,
        ).max(axis=1)
        nd = float(tr.ewm(alpha=1.0 / 10.0, adjust=False).mean().iloc[-1])
        c1 = float(daily["close"].iloc[-1])
        c2 = float(daily["close"].iloc[-2])
    else:
        # Fallback to completed D1 bars only if broker M5 history is too short
        d1 = cache.get_weekday_daily("US100")
        if len(d1) < 15:
            return None
        tr = pd.concat(
            [d1["high"] - d1["low"], (d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()],
            axis=1,
        ).max(axis=1)
        nd = float(tr.ewm(alpha=1.0 / 10.0, adjust=False).mean().iloc[-1])
        c1 = float(d1["close"].iloc[-1])
        c2 = float(d1["close"].iloc[-2])

    if not (np.isfinite(nd) and nd > 0 and np.isfinite(c1) and np.isfinite(c2)):
        return None
    g_today = rth[rth["day"] == today_ny]
    return g_today, daily, nd, c1, c2, (c1 < c2), (c1 > c2)


def calc_s003_green_reversal_level(cache: MarketDataCache) -> float | None:
    """Return S003's green-day reversal exit level (`c1 - 0.54 * nd`) if prior NY RTH day was green."""
    st = _s003_rth_daily_stats(cache)
    if st is None:
        return None
    _, _, nd, c1, _, _, is_green = st
    return (c1 - 0.54 * nd) if is_green else None


def eval_s003_apollo_nq(cache: MarketDataCache, now_utc: pd.Timestamp) -> SleeveSignal | None:
    """Exact S003 Apollo Long (US100 M5 NY RTH 09:30-16:15, EMA10 TR breakout after red day)."""
    meta = SLEEVE_REGISTRY["S003_Apollo_NQ"]
    st = _s003_rth_daily_stats(cache)
    if st is None:
        return None
    g, _, nd, c1, _, is_red, _ = st
    if not is_red or g.empty:
        return None

    lvl = c1 + 0.54 * nd
    hits = np.flatnonzero(g["high"].to_numpy() >= lvl)
    if len(hits) == 0 or int(hits[0]) != len(g) - 1:
        return None

    bar_open = g.index[-1].tz_convert("UTC")
    bar_close = bar_open + pd.Timedelta(minutes=5)
    entry_ref = max(float(g["open"].iloc[-1]), lvl)
    sl_dist = 2.60 * nd
    sl_px = entry_ref - sl_dist
    tp_px = entry_ref + 2.45 * nd
    return SleeveSignal(
        sleeve=meta.name,
        magic_offset=meta.magic_offset,
        symbol=meta.symbol,
        direction=1,
        bar_open_utc=bar_open,
        bar_close_utc=bar_close,
        signal_price=entry_ref,
        sl_price=sl_px,
        tp_price=tp_px,
        planned_rr=round(2.45 / 2.60, 4),
        max_hold_exit_utc=None,
        risk_usd_on_10k=meta.risk_usd_on_10k,
        sizing_mode="notional_usd",
        age_bucket=meta.age_bucket,
        hold_overnight=True,
        anchor_sl_to_fill=True,
        sl_distance=sl_dist,
        note=f"Apollo lvl={lvl:.2f} nd={nd:.2f}",
        extra={"nd": nd, "c1": c1},
    )


def eval_d90_5_nq_dip(cache: MarketDataCache, now_utc: pd.Timestamp) -> SleeveSignal | None:
    meta = SLEEVE_REGISTRY["D90_5_NQ_Dip"]
    d1 = cache.get_weekday_daily("US100")
    if len(d1) < 25:
        return None
    a = calc_atr_sma(d1, 14).shift(1)
    ai = float(a.iloc[-1])
    c_now = float(d1["close"].iloc[-1])
    c_prev = float(d1["close"].iloc[-2])
    if not (np.isfinite(ai) and ai > 0 and (c_now - c_prev) <= -0.9 * ai):
        return None
    bar_open = pd.Timestamp(d1.index[-1], tz="UTC")
    bar_close = next_trading_day_open_utc(bar_open)
    sl_dist = 4.0 * ai
    exit_utc = add_trading_bars_utc(bar_close, 1440, 6)  # Exact 6 weekday bars
    return SleeveSignal(
        sleeve=meta.name, magic_offset=meta.magic_offset, symbol=meta.symbol, direction=1,
        bar_open_utc=bar_open, bar_close_utc=bar_close, signal_price=c_now,
        sl_price=c_now - sl_dist, tp_price=None, planned_rr=None, max_hold_exit_utc=exit_utc,
        risk_usd_on_10k=meta.risk_usd_on_10k, sizing_mode="risk_usd",
        age_bucket=meta.age_bucket, hold_overnight=True,
        anchor_sl_to_fill=True, sl_distance=sl_dist,
        note=f"NQ Dip dC={c_now - c_prev:.2f} <= -0.9*ATR({ai:.2f})",
    )


def eval_roff_au_l(cache: MarketDataCache, now_utc: pd.Timestamp) -> SleeveSignal | None:
    meta = SLEEVE_REGISTRY["ROFF_AU_L_z125_h5"]
    d1_au = cache.get_weekday_daily("XAUUSD")
    d1_us1 = cache.get_weekday_daily("US100")
    d1_us3 = cache.get_weekday_daily("US30")
    d1_br = cache.get_weekday_daily("BRENT")
    if len(d1_au) < 70 or len(d1_us1) < 70:
        return None
    f_au = calc_d1_features(d1_au)
    z5 = calc_global_risk_z5(d1_us1, d1_us3, d1_br, d1_au.index)
    atr = float(f_au["atr"].iloc[-1])
    zv = float(z5.iloc[-1])
    if not (np.isfinite(atr) and atr > 0 and np.isfinite(zv) and zv <= -1.25):
        return None
    c_now = float(d1_au["close"].iloc[-1])
    bar_open = pd.Timestamp(d1_au.index[-1], tz="UTC")
    bar_close = next_trading_day_open_utc(bar_open)
    sl_dist = 2.5 * atr
    exit_utc = add_trading_bars_utc(bar_close, 1440, 5)  # Exact 5 weekday bars
    return SleeveSignal(
        sleeve=meta.name, magic_offset=meta.magic_offset, symbol=meta.symbol, direction=1,
        bar_open_utc=bar_open, bar_close_utc=bar_close, signal_price=c_now,
        sl_price=c_now - sl_dist, tp_price=None, planned_rr=None, max_hold_exit_utc=exit_utc,
        risk_usd_on_10k=meta.risk_usd_on_10k, sizing_mode="risk_usd",
        age_bucket=meta.age_bucket, hold_overnight=True,
        anchor_sl_to_fill=True, sl_distance=sl_dist,
        note=f"RiskOff Gold z5={zv:.2f} <= -1.25",
    )


def eval_h0_risk_s_br(cache: MarketDataCache, now_utc: pd.Timestamp) -> SleeveSignal | None:
    """Short BRENT at 07:00 UTC session open for 2 days after global z5 <= -1.25."""
    meta = SLEEVE_REGISTRY["H0_RISK_S_BR_2d"]
    if not (now_utc.hour == 7 and now_utc.minute < 10):
        return None
    d1_br = cache.get_weekday_daily("BRENT")
    d1_us1 = cache.get_weekday_daily("US100")
    d1_us3 = cache.get_weekday_daily("US30")
    if len(d1_br) < 70 or len(d1_us1) < 70:
        return None
    f_br = calc_d1_features(d1_br)
    z5 = calc_global_risk_z5(d1_us1, d1_us3, d1_br, d1_br.index)
    fire_idx = None
    for lag in (-1, -2):
        zv = float(z5.iloc[lag])
        if np.isfinite(zv) and zv <= -1.25:
            fire_idx = lag
            break
    if fire_idx is None:
        return None
    atr = float(f_br["atr"].iloc[fire_idx])
    if not (np.isfinite(atr) and atr > 0):
        return None
    m15 = cache.get_closed("BRENT", 15)
    ref_px = float(m15["close"].iloc[-1]) if not m15.empty else float(d1_br["close"].iloc[-1])
    bar_open = now_utc.normalize() + pd.Timedelta(hours=7)
    sl_dist = 1.25 * atr
    eod_utc = now_utc.normalize() + pd.Timedelta(hours=20, minutes=45)
    return SleeveSignal(
        sleeve=meta.name, magic_offset=meta.magic_offset, symbol=meta.symbol, direction=-1,
        bar_open_utc=bar_open, bar_close_utc=bar_open, signal_price=ref_px,
        sl_price=ref_px + sl_dist, tp_price=None, planned_rr=None, max_hold_exit_utc=eod_utc,
        risk_usd_on_10k=meta.risk_usd_on_10k, sizing_mode="risk_usd",
        age_bucket=meta.age_bucket, hold_overnight=False,
        anchor_sl_to_fill=True, sl_distance=sl_dist,
        note=f"RiskOff Brent Short z5={float(z5.iloc[fire_idx]):.2f}",
    )


def eval_str_yj_u30(cache: MarketDataCache, now_utc: pd.Timestamp) -> SleeveSignal | None:
    """Long US30 at NY RTH open (09:30 NY) when prior day US100 chg_atr <= -0.75 & USDJPY <= -0.50."""
    meta = SLEEVE_REGISTRY["STR_YJ_U30_1d"]
    now_ny = now_utc.tz_convert("America/New_York")
    if not (now_ny.hour == 9 and 30 <= now_ny.minute < 40):
        return None
    d1_u30 = cache.get_weekday_daily("US30")
    d1_us1 = cache.get_weekday_daily("US100")
    d1_yj = cache.get_weekday_daily("USDJPY")
    if len(d1_u30) < 205 or len(d1_us1) < 20 or len(d1_yj) < 20:
        return None
    f_u30 = calc_d1_features(d1_u30)
    f_us1 = calc_d1_features(d1_us1).reindex(d1_u30.index)
    f_yj = calc_d1_features(d1_yj).reindex(d1_u30.index)
    atr = float(f_u30["atr"].iloc[-1])
    zu = float(f_us1["chg_atr"].iloc[-1])
    zy = float(f_yj["chg_atr"].iloc[-1])
    if not (np.isfinite(atr) and atr > 0 and np.isfinite(zu) and np.isfinite(zy) and zu <= -0.75 and zy <= -0.50):
        return None
    m15 = cache.get_closed("US30", 15)
    ref_px = float(m15["close"].iloc[-1]) if not m15.empty else float(d1_u30["close"].iloc[-1])
    bar_open = now_ny.normalize() + pd.Timedelta(hours=9, minutes=30)
    bar_open_utc = bar_open.tz_convert("UTC")
    eod_utc = (now_ny.normalize() + pd.Timedelta(hours=15, minutes=55)).tz_convert("UTC")
    sl_dist = 1.25 * atr
    return SleeveSignal(
        sleeve=meta.name, magic_offset=meta.magic_offset, symbol=meta.symbol, direction=1,
        bar_open_utc=bar_open_utc, bar_close_utc=bar_open_utc, signal_price=ref_px,
        sl_price=ref_px - sl_dist, tp_price=None, planned_rr=None, max_hold_exit_utc=eod_utc,
        risk_usd_on_10k=meta.risk_usd_on_10k, sizing_mode="risk_usd",
        age_bucket=meta.age_bucket, hold_overnight=False,
        anchor_sl_to_fill=True, sl_distance=sl_dist,
        note=f"Stress US30 zu={zu:.2f} zy={zy:.2f}",
    )


def eval_ibs_l_xauusd(cache: MarketDataCache, now_utc: pd.Timestamp) -> SleeveSignal | None:
    """Long XAUUSD at 00:00 UTC matching w180 `_run_ibs_eod` exactly:
    checks bar `iloc[-2]` (backtest `shift(1)` at `i` entering at `o[i+1]`) IBS < 0.20 & C > SMA200;
    exits at 23:55 UTC same day."""
    meta = SLEEVE_REGISTRY["IBS_L_XAUUSD_1d"]
    d1 = cache.get_weekday_daily("XAUUSD")
    if len(d1) < 206:
        return None
    rng = (d1["high"] - d1["low"]).replace(0.0, np.nan)
    ibs = ((d1["close"] - d1["low"]) / rng).iloc[-2]
    sma200 = d1["close"].rolling(200).mean().iloc[-2]
    c_sig = float(d1["close"].iloc[-2])
    ai = float(calc_atr_sma(d1, 14).iloc[-2])
    if not (np.isfinite(ai) and ai > 0 and np.isfinite(ibs) and np.isfinite(sma200)):
        return None
    if not (float(ibs) < 0.20 and c_sig > float(sma200)):
        return None
    c_ref = float(d1["close"].iloc[-1])
    bar_open = pd.Timestamp(d1.index[-1], tz="UTC")
    bar_close = next_trading_day_open_utc(bar_open)
    exit_utc = bar_close + pd.Timedelta(hours=23, minutes=55)
    sl_dist = 3.0 * ai
    return SleeveSignal(
        sleeve=meta.name, magic_offset=meta.magic_offset, symbol=meta.symbol, direction=1,
        bar_open_utc=bar_open, bar_close_utc=bar_close, signal_price=c_ref,
        sl_price=c_ref - sl_dist, tp_price=None, planned_rr=None, max_hold_exit_utc=exit_utc,
        risk_usd_on_10k=meta.risk_usd_on_10k, sizing_mode="risk_usd",
        age_bucket=meta.age_bucket, hold_overnight=False,
        anchor_sl_to_fill=True, sl_distance=sl_dist,
        note=f"IBS Gold(t-2)={float(ibs):.3f}<0.20 & C>SMA200",
    )


def eval_ibs2_l_us100(cache: MarketDataCache, now_utc: pd.Timestamp) -> SleeveSignal | None:
    """Long US100 at 00:00 UTC matching w201 `_run_mr_eod` (`ibs2 < 0.25 & C > SMA200`); exit 23:55 UTC."""
    meta = SLEEVE_REGISTRY["IBS2_L_US100_1d"]
    d1 = cache.get_weekday_daily("US100")
    if len(d1) < 205:
        return None
    rng = (d1["high"] - d1["low"]).replace(0.0, np.nan)
    ibs = (d1["close"] - d1["low"]) / rng
    ibs2 = ibs.rolling(2).mean().iloc[-1]
    sma200 = d1["close"].rolling(200).mean().iloc[-1]
    c_prev = float(d1["close"].iloc[-1])
    ai = float(calc_atr_sma(d1, 14).iloc[-1])
    if not (np.isfinite(ai) and ai > 0 and np.isfinite(ibs2) and np.isfinite(sma200)):
        return None
    if not (float(ibs2) < 0.25 and c_prev > float(sma200)):
        return None
    bar_open = pd.Timestamp(d1.index[-1], tz="UTC")
    bar_close = next_trading_day_open_utc(bar_open)
    exit_utc = bar_close + pd.Timedelta(hours=23, minutes=55)
    sl_dist = 3.0 * ai
    return SleeveSignal(
        sleeve=meta.name, magic_offset=meta.magic_offset, symbol=meta.symbol, direction=1,
        bar_open_utc=bar_open, bar_close_utc=bar_close, signal_price=c_prev,
        sl_price=c_prev - sl_dist, tp_price=None, planned_rr=None, max_hold_exit_utc=exit_utc,
        risk_usd_on_10k=meta.risk_usd_on_10k, sizing_mode="risk_usd",
        age_bucket=meta.age_bucket, hold_overnight=False,
        anchor_sl_to_fill=True, sl_distance=sl_dist,
        note=f"IBS2 US100={float(ibs2):.3f}<0.25 & C>SMA200",
    )


EVALUATORS: dict[str, Callable[[MarketDataCache, pd.Timestamp], SleeveSignal | None]] = {
    "D90_2_Yen_BO": eval_d90_2_yen_bo,
    "D90_3_Lon_BO_r30": eval_d90_3_lon_bo_r30,
    "S003_Apollo_NQ": eval_s003_apollo_nq,
    "D90_5_NQ_Dip": eval_d90_5_nq_dip,
    "D90_1_Gold_BO_H14": eval_d90_1_gold_bo_h14,
    "ROFF_AU_L_z125_h5": eval_roff_au_l,
    "H0_RISK_S_BR_2d": eval_h0_risk_s_br,
    "STR_YJ_U30_1d": eval_str_yj_u30,
    "BB_H2_US100": eval_bb_h2_us100,
    "BB_H4_US100": eval_bb_h4_us100,
    "IBS_L_XAUUSD_1d": eval_ibs_l_xauusd,
    "IBS2_L_US100_1d": eval_ibs2_l_us100,
}


def scan_all_sleeves(cache: MarketDataCache, now_utc: pd.Timestamp) -> list[SleeveSignal]:
    """Run all 12 CHAMPION_V6 evaluators on current closed bars and return active signals."""
    signals: list[SleeveSignal] = []
    for fn in EVALUATORS.values():
        sig = fn(cache, now_utc)
        if sig is not None:
            signals.append(sig)
    return signals

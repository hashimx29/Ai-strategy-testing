"""Causal Ex-Ante Market-Regime Filters ("Why / How / When" per Strategy).

Every indicator returned by this module is STRICTLY CAUSAL (shifted by 1 completed
daily bar: day `t` only sees information available at day `t-1` close).

Designed around textbook, non-curve-fitted market-state concepts:
  1. Secular Trend Gate  (Faber 2007 / Moskowitz et al.): Close_{t-1} > SMA(N)_{t-1}
  2. Volatility State    (ATR% / rolling 252d percentile): avoid dead cost-eaten markets
                         and extreme gap-risk shocks
  3. Trend Efficiency    (Kaufman ER(20)): distinguish directional trends vs whipsaw chop
  4. Supply-Shock Guard  (Commodity short safety): avoid shorting oil into violent surges
  5. Cross-Asset Health  (Composite regime score across assets for portfolio-level scaling)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _to_daily_ohlc(df_intraday: pd.DataFrame) -> pd.DataFrame:
    """Resample intraday UTC OHLC bars to completed weekday daily bars (tz-naive)."""
    d = df_intraday.resample("1D", label="left", closed="left").agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
    ).dropna(subset=["open", "high", "low", "close"])
    d.index = d.index.tz_convert(None).normalize() if d.index.tz is not None else d.index.normalize()
    d = d[d.index.dayofweek < 5]
    return d


def compute_asset_regime(df_intraday: pd.DataFrame, target_idx: pd.DatetimeIndex) -> pd.DataFrame:
    """Compute strictly causal (lagged t-1) market-regime features aligned to `target_idx`.

    Columns returned (all known BEFORE day `t` open):
      - close_prev    : prior completed daily close
      - sma50, sma100, sma200 : lagged moving averages
      - above_sma50, above_sma100, above_sma200 : bool trend gates
      - sma50_rising  : SMA50_{t-1} > SMA50_{t-11} (trend slope)
      - atr14         : lagged 14-day Wilder/simple ATR
      - atr_pct       : atr14 / close_prev
      - atr_pctile    : rolling 252d percentile rank of atr_pct (0..1)
      - er20          : Kaufman Efficiency Ratio over 20 completed days (0..1)
      - ret20         : 20-day trailing return (close_{t-1}/close_{t-21} - 1)
      - ret60         : 60-day trailing return
    """
    d = _to_daily_ohlc(df_intraday)
    c = d["close"]
    h = d["high"]
    l = d["low"]
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr14 = tr.rolling(14, min_periods=10).mean()
    atr_pct = atr14 / c.replace(0.0, np.nan)

    # Shift everything by 1 completed day so day t only sees t-1 close
    sma50 = c.rolling(50, min_periods=30).mean()
    sma100 = c.rolling(100, min_periods=50).mean()
    sma200 = c.rolling(200, min_periods=80).mean()

    # Rolling 252d percentile rank of atr_pct (min 60 days so early history works causally)
    atr_pctile = atr_pct.rolling(252, min_periods=60).rank(pct=True)

    # Kaufman Efficiency Ratio (20d): |net change| / sum(|daily changes|)
    net20 = (c - c.shift(20)).abs()
    path20 = c.diff().abs().rolling(20, min_periods=15).sum().replace(0.0, np.nan)
    er20 = (net20 / path20).clip(0.0, 1.0)

    # Volatility term structure: short vs medium ATR (>1 expanding/shock, <1 compressing/coiling)
    atr5 = tr.rolling(5, min_periods=4).mean()
    atr20 = tr.rolling(20, min_periods=14).mean()
    atr_ratio = atr5 / atr20.replace(0.0, np.nan)

    # Pullback depth from 20-day high (in ATR14 units) & distance from SMA200 (in ATR14 units)
    hh20 = h.rolling(20, min_periods=10).max()
    dd20_atr = (hh20 - c) / atr14.replace(0.0, np.nan)
    dist_sma200_atr = (c - sma200) / atr14.replace(0.0, np.nan)

    # Prior completed day range relative to ATR14 (<0.7 narrow coil, >1.3 wide expansion)
    prev_range_over_atr = (h - l) / atr14.replace(0.0, np.nan)

    # Standard 14-day ADX (trend strength, direction-agnostic)
    up_move = h.diff()
    dn_move = -l.diff()
    plus_dm = pd.Series(np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0), index=d.index)
    minus_dm = pd.Series(np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0), index=d.index)
    tr_s = tr.rolling(14, min_periods=10).mean().replace(0.0, np.nan)
    plus_di = 100.0 * (plus_dm.rolling(14, min_periods=10).mean() / tr_s)
    minus_di = 100.0 * (minus_dm.rolling(14, min_periods=10).mean() / tr_s)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    adx14 = dx.rolling(14, min_periods=10).mean()

    feat = pd.DataFrame(
        {
            "close_prev": c.shift(1),
            "sma50": sma50.shift(1),
            "sma100": sma100.shift(1),
            "sma200": sma200.shift(1),
            "above_sma50": (c > sma50).shift(1),
            "above_sma100": (c > sma100).shift(1),
            "above_sma200": (c > sma200).shift(1),
            "sma50_rising": (sma50 > sma50.shift(10)).shift(1),
            "sma50_above_sma200": (sma50 > sma200).shift(1),
            "atr14": atr14.shift(1),
            "atr_pct": atr_pct.shift(1),
            "atr_pctile": atr_pctile.shift(1),
            "atr_ratio": atr_ratio.shift(1),
            "er20": er20.shift(1),
            "adx14": adx14.shift(1),
            "dd20_atr": dd20_atr.shift(1),
            "dist_sma200_atr": dist_sma200_atr.shift(1),
            "prev_range_over_atr": prev_range_over_atr.shift(1),
            "ret20": (c / c.shift(20) - 1.0).shift(1),
            "ret60": (c / c.shift(60) - 1.0).shift(1),
        },
        index=d.index,
    )
    # Forward-fill onto calendar daily index (weekends/holidays carry last completed close)
    feat = feat.reindex(target_idx, method="ffill")
    return feat


def gate_mult(cond_favorable: pd.Series, fav_mult: float = 1.0, unfav_mult: float = 0.0, default_mult: float = 1.0) -> pd.Series:
    """Convert boolean causal Series (with NaN during warmup) into a clean multiplier Series."""
    out = pd.Series(default_mult, index=cond_favorable.index, dtype=float)
    valid = cond_favorable.notna()
    out.loc[valid] = np.where(cond_favorable.loc[valid].astype(bool), fav_mult, unfav_mult)
    return out

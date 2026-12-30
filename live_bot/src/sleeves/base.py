"""Common data structures and exact backtest indicator math for CHAMPION_V6 sleeves."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SleeveMeta:
    name: str
    magic_offset: int          # Added to config.bot.magic_base (6100 + offset -> 6101..6112)
    symbol: str                # Canonical symbol: USDJPY, US100, XAUUSD, US30, BRENT
    timeframe_min: int         # Signal evaluation timeframe in minutes
    age_bucket: Literal["intraday", "swing", "daily"]
    risk_usd_on_10k: float     # Exact static dollar risk on $10,000 account (or notional if sizing_mode="notional")
    sizing_mode: Literal["risk_usd", "notional_usd"] = "risk_usd"
    hold_overnight: bool = True
    calmar_priority: float = 1.0  # Standalone Calmar used only if opposite_direction_mode == "calmar_priority"


@dataclass(frozen=True)
class SleeveSignal:
    sleeve: str
    magic_offset: int
    symbol: str
    direction: int             # +1 buy, -1 sell
    bar_open_utc: pd.Timestamp
    bar_close_utc: pd.Timestamp
    signal_price: float        # Signal bar close / trigger level used for price-drift check
    sl_price: float
    tp_price: float | None
    planned_rr: float | None
    max_hold_exit_utc: pd.Timestamp | None
    risk_usd_on_10k: float
    sizing_mode: Literal["risk_usd", "notional_usd"]
    age_bucket: Literal["intraday", "swing", "daily"]
    hold_overnight: bool
    anchor_sl_to_fill: bool = False  # If True, live execution sets sl = fill_px - dir * sl_distance
    sl_distance: float = 0.0         # Exact ATR/range stop distance from entry price
    note: str = ""
    extra: dict = field(default_factory=dict)


def calc_atr_sma(df: pd.DataFrame, period: int) -> pd.Series:
    """Simple-moving-average True Range (exact match to backtest `_atr`)."""
    prev_c = df["close"].shift(1)
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev_c).abs(), (df["low"] - prev_c).abs()],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period).mean()


def calc_d1_features(d1: pd.DataFrame) -> pd.DataFrame:
    """Exact match to `val_blind_wf_v2_2022_2023._d1` daily features."""
    out = d1[["open", "high", "low", "close"]].copy()
    prev_c = out["close"].shift(1)
    tr = pd.concat(
        [out["high"] - out["low"], (out["high"] - prev_c).abs(), (out["low"] - prev_c).abs()],
        axis=1,
    ).max(axis=1)
    out["atr"] = tr.rolling(14).mean()
    out["ret1"] = out["close"].pct_change(1)
    out["ret5"] = out["close"].pct_change(5)
    out["rv60"] = out["ret1"].rolling(60).std(ddof=1)
    out["sma50"] = out["close"].rolling(50).mean()
    out["sma200"] = out["close"].rolling(200).mean()
    out["chg_atr"] = (out["close"] - prev_c) / out["atr"].replace(0.0, np.nan)
    return out


def calc_global_risk_z5(d1_us100: pd.DataFrame, d1_us30: pd.DataFrame, d1_brent: pd.DataFrame, idx: pd.DatetimeIndex) -> pd.Series:
    """Exact match to `val_blind_wf_v2_2022_2023._global_risk` z5 score."""
    parts = []
    for d in (d1_us100, d1_us30, d1_brent):
        if d.empty:
            continue
        f = calc_d1_features(d)
        z = f["ret5"] / (f["rv60"] * np.sqrt(5.0)).replace(0.0, np.nan)
        parts.append(z.reindex(idx))
    if not parts:
        return pd.Series(np.nan, index=idx)
    return pd.concat(parts, axis=1).mean(axis=1)

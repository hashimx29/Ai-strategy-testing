"""Bounded Low-RAM Market Data Cache (UTC-aligned M1/M5/M15/H2/H4/D1 bars).

Designed for 2-3 GB RAM Windows machines:
  - Strictly caps bar buffers per (symbol, timeframe) to minimum warmup length.
  - Excludes currently forming (incomplete) bar from signal evaluation to guarantee
    100% causal closed-bar parity with the CHAMPION_V6 backtest.
"""

from __future__ import annotations

import gc
from typing import Dict

import pandas as pd

from .mt5_gateway import MT5GatewayProtocol
from .symbol_resolver import ResolvedSymbol


# Minimum closed bars needed per timeframe for exact CHAMPION_V6 indicator parity
BAR_LIMITS: dict[int, int] = {
    1: 1600,     # ~1.1 days of M1 for D90_3_Lon_BO_r30 (Asia range + London session)
    5: 4500,     # ~20 trading days of M5 for S003_Apollo_NQ exact NY RTH (09:30-16:15) EMA(10) TR
    15: 600,     # ~6 days of M15 for BRENT & US30 session opens
    120: 150,    # 150 H2 bars for BB(20, 3.6) + ATR(20)
    240: 350,    # 350 H4 bars for D90_1_Gold_BO_H14 EMA(200) + BB(20, 3.2) & BB_H4_US100
    1440: 360,   # 360 D1 bars (~260+ weekday bars) for SMA200 + full 252d ATR percentile + ER20
}


def resample_ohlc_utc(df: pd.DataFrame, tf_min: int) -> pd.DataFrame:
    """Bit-exact UTC resampling matching BacktesterScripts/w76 `_resamp`."""
    if df.empty:
        return df.copy()
    agg = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
        "spread": "median",
    }
    cols = {k: v for k, v in agg.items() if k in df.columns}
    rule = "1D" if tf_min == 1440 else f"{tf_min}min"
    out = df.resample(rule, label="left", closed="left").agg(cols).dropna(subset=["open", "high", "low", "close"])
    return out


class MarketDataCache:
    """Maintains bounded, UTC-aligned closed-bar DataFrames for all 5 instruments."""

    def __init__(self, gw: MT5GatewayProtocol, resolved_symbols: dict[str, ResolvedSymbol]):
        self.gw = gw
        self.symbols = resolved_symbols
        self._cache: Dict[tuple[str, int], pd.DataFrame] = {}
        self._last_fetch_utc: Dict[tuple[str, int], pd.Timestamp] = {}

    def refresh(self, canonical: str, tf_min: int, now_utc: pd.Timestamp) -> pd.DataFrame:
        """Fetch latest bars from MT5, drop currently forming bar, trim to BAR_LIMITS."""
        res = self.symbols[canonical]
        cap = BAR_LIMITS.get(tf_min, 300)
        # Fetch cap + 2 so dropping the incomplete forming bar still leaves >= cap closed bars
        df = self.gw.copy_rates_from_pos(res.broker_symbol, tf_min, cap + 2)
        if df.empty:
            return df

        bar_delta = pd.Timedelta(minutes=tf_min)
        # Drop any currently forming bar(s) at the tail (bar_open + tf_min > now_utc)
        closed = df[df.index + bar_delta <= now_utc]
        if closed.empty and len(df) > 1:
            # Fallback if broker server clock has a small DST skew: MT5 copy_rates_from_pos(0, N)
            # always places the currently forming bar at iloc[-1], so iloc[:-1] are strictly closed.
            closed = df.iloc[:-1]
        if len(closed) > cap:
            closed = closed.iloc[-cap:].copy()

        self._cache[(canonical, tf_min)] = closed
        self._last_fetch_utc[(canonical, tf_min)] = now_utc
        return closed

    def get_closed(self, canonical: str, tf_min: int) -> pd.DataFrame:
        return self._cache.get((canonical, tf_min), pd.DataFrame())

    def get_weekday_daily(self, canonical: str) -> pd.DataFrame:
        """Return completed UTC weekday daily bars (tz-naive date index) matching backtest.

        Shifts by +6h before `.normalize()` so UTC+1/UTC+2/UTC+3 broker D1 bars
        (which open at 21:00-23:00 UTC the evening before) map cleanly to their exact
        calendar trading day instead of shifting Monday onto Sunday and getting dropped.
        """
        d1 = self.get_closed(canonical, 1440)
        if d1.empty:
            return d1
        out = d1.copy()
        idx = out.index.tz_convert("UTC") if out.index.tz is not None else out.index.tz_localize("UTC")
        out.index = (idx + pd.Timedelta(hours=6)).tz_convert(None).normalize()
        out = out[out.index.day_of_week < 5]
        return out[~out.index.duplicated(keep="last")].sort_index()

    def refresh_all_for_cycle(self, now_utc: pd.Timestamp, include_daily: bool = False) -> None:
        """Refresh intraday timeframes needed for the current poll cycle."""
        self.refresh("USDJPY", 1, now_utc)
        self.refresh("USDJPY", 120, now_utc)
        self.refresh("US100", 5, now_utc)
        self.refresh("US100", 120, now_utc)
        self.refresh("US100", 240, now_utc)
        self.refresh("XAUUSD", 240, now_utc)
        self.refresh("BRENT", 15, now_utc)
        self.refresh("US30", 15, now_utc)
        if include_daily or not self._cache.get(("US100", 1440), pd.DataFrame()).shape[0]:
            for sym in ("USDJPY", "US100", "XAUUSD", "US30", "BRENT"):
                self.refresh(sym, 1440, now_utc)
            gc.collect()

    def check_feed_freshness(self, canonical: str, now_utc: pd.Timestamp, max_stale_sec: float) -> tuple[bool, float]:
        """Return (is_fresh, tick_age_sec)."""
        res = self.symbols[canonical]
        tick = self.gw.get_tick(res.broker_symbol)
        if tick is None:
            return False, float("inf")
        age = max(0.0, (now_utc - tick.time_utc).total_seconds())
        return age <= max_stale_sec, age

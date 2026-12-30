"""Exact Live Causal Port of CHAMPION_V6 RegimeRiskEngine.

Matches `engine/core_engine/risk_engine.py` (`UnifiedRegimeRiskConfig.champion_v6()`)
and `engine/core_engine/regime_filters.py` (`compute_asset_regime`) bit-for-bit:
  - Strictly causal: computed solely from COMPLETED UTC weekday daily bars (up to t-1).
  - Trend gate: above_sma200 -> hostile_mult = 0.00x (step aside in bear markets) for
    S003_Apollo_NQ, D90_5_NQ_Dip, D90_1_Gold_BO_H14, D90_2_Yen_BO.
  - NQ vol regime (S003, D90_5): atr_pctile >= 0.75 -> 0.25x; < 0.50 & bull -> 1.50x.
  - Gold panic vol guard (D90_1_Gold_BO_H14): atr_pctile >= 0.75 -> 0.25x.
  - BB coiled ER(20) regime (D90_2, BB_H2_US100, BB_H4_US100):
    er20 < 0.20 -> 1.50x; US100 er20 >= 0.50 -> 0.50x.
  - Portfolio DD throttle tiers frozen at entry: ((4.0%, 0.50x), (8.0%, 0.25x)),
    hysteresis = 0.75%.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class AssetRegimeState:
    symbol: str
    close_prev: float
    above_sma200: bool | None
    atr_pctile: float | None
    er20: float | None


def compute_live_asset_regime(d1_closed: pd.DataFrame, symbol: str) -> AssetRegimeState:
    """Compute causal regime features from completed UTC weekday daily bars."""
    if d1_closed.empty or len(d1_closed) < 20:
        return AssetRegimeState(symbol, np.nan, None, None, None)

    c = d1_closed["close"]
    h = d1_closed["high"]
    l = d1_closed["low"]
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr14 = tr.rolling(14, min_periods=10).mean()
    atr_pct = atr14 / c.replace(0.0, np.nan)

    sma200 = c.rolling(200, min_periods=80).mean()
    atr_pctile = atr_pct.rolling(252, min_periods=60).rank(pct=True)

    net20 = (c - c.shift(20)).abs()
    path20 = c.diff().abs().rolling(20, min_periods=15).sum().replace(0.0, np.nan)
    er20 = (net20 / path20).clip(0.0, 1.0)

    c_last = float(c.iloc[-1])
    s200_last = float(sma200.iloc[-1]) if pd.notna(sma200.iloc[-1]) else np.nan
    atrp_last = float(atr_pctile.iloc[-1]) if pd.notna(atr_pctile.iloc[-1]) else np.nan
    er_last = float(er20.iloc[-1]) if pd.notna(er20.iloc[-1]) else np.nan

    return AssetRegimeState(
        symbol=symbol,
        close_prev=c_last,
        above_sma200=(c_last > s200_last) if np.isfinite(s200_last) else None,
        atr_pctile=atrp_last if np.isfinite(atrp_last) else None,
        er20=er_last if np.isfinite(er_last) else None,
    )


class LiveRegimeRiskEngine:
    """Exact CHAMPION_V6 causal multiplier calculator with stateful DD tier hysteresis."""

    TREND_LONG_ASSET = {
        "S003_Apollo_NQ": "US100",
        "D90_5_NQ_Dip": "US100",
        "D90_1_Gold_BO_H14": "XAUUSD",
        "D90_2_Yen_BO": "USDJPY",
    }
    BB_ASSET_MAP = {
        "D90_2_Yen_BO": "USDJPY",
        "BB_H2_US100": "US100",
        "BB_H4_US100": "US100",
    }
    DD_TIERS: tuple[tuple[float, float], ...] = ((4.0, 0.50), (8.0, 0.25))
    DD_HYSTERESIS_PCT: float = 0.75

    def __init__(self, initial_dd_tier_idx: int = -1):
        self.dd_tier_idx: int = initial_dd_tier_idx

    def update_dd_tier(self, closed_dd_pct: float) -> float:
        """Update portfolio DD throttle tier with exact 0.75% hysteresis and return multiplier."""
        new_idx = self.dd_tier_idx
        for k, (thr, _) in enumerate(self.DD_TIERS):
            if closed_dd_pct >= thr:
                new_idx = max(new_idx, k)
        while new_idx >= 0 and closed_dd_pct < self.DD_TIERS[new_idx][0] - self.DD_HYSTERESIS_PCT:
            new_idx -= 1
        self.dd_tier_idx = new_idx
        return 1.0 if self.dd_tier_idx < 0 else self.DD_TIERS[self.dd_tier_idx][1]

    def sleeve_market_multiplier(
        self,
        sleeve: str,
        regimes: dict[str, AssetRegimeState],
        entry_utc: pd.Timestamp | None = None,
    ) -> float:
        """Compute exact CHAMPION_V6 ex-ante market-regime multiplier for a sleeve."""
        mult = 1.0

        # 1. Secular trend gate (close > SMA200)
        if sleeve in self.TREND_LONG_ASSET:
            r = regimes.get(self.TREND_LONG_ASSET[sleeve])
            if r is not None and r.above_sma200 is False:
                mult = 0.0

        # 2. NQ vol regime (S003_Apollo_NQ, D90_5_NQ_Dip)
        if sleeve in ("S003_Apollo_NQ", "D90_5_NQ_Dip"):
            r = regimes.get("US100")
            if r is not None and r.atr_pctile is not None:
                if r.atr_pctile >= 0.75:
                    mult *= 0.25
                elif r.atr_pctile < 0.50 and (r.above_sma200 is None or r.above_sma200):
                    mult *= 1.50

        # 3. BB(3.6) coiled ER(20) breakout scaling + US100 overextension guard
        if sleeve in self.BB_ASSET_MAP:
            r = regimes.get(self.BB_ASSET_MAP[sleeve])
            if r is not None and r.er20 is not None:
                if r.er20 < 0.20:
                    mult *= 1.50
                elif r.er20 >= 0.50 and sleeve in ("BB_H2_US100", "BB_H4_US100"):
                    mult *= 0.50

        # 4. Gold panic-vol guard
        if sleeve == "D90_1_Gold_BO_H14":
            r = regimes.get("XAUUSD")
            if r is not None and r.atr_pctile is not None and r.atr_pctile >= 0.75:
                mult *= 0.25

        # 5. London Breakout active UTC hours (07-09, 12-13 UTC)
        if sleeve == "D90_3_Lon_BO_r30" and entry_utc is not None:
            h = entry_utc.tz_convert("UTC").hour if entry_utc.tzinfo else entry_utc.hour
            if h in (10, 11) or h >= 14:
                mult = 0.0

        return float(mult)

    def total_multiplier(
        self,
        sleeve: str,
        regimes: dict[str, AssetRegimeState],
        closed_dd_pct: float,
        entry_utc: pd.Timestamp | None = None,
    ) -> float:
        m = self.sleeve_market_multiplier(sleeve, regimes, entry_utc)
        if m <= 0.0:
            return 0.0
        dd_m = self.update_dd_tier(closed_dd_pct)
        return float(m * dd_m)

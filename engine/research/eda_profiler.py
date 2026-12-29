"""Day 16 Exploratory Data Analysis (EDA) module — strictly Dev (<= 2019-12-31) only!

Measures:
- Intraday U-shape volatility ratio (open vs midday)
- Volatility clustering (lag-1 and lag-5 ACF of |returns|)
- Directional drift (annualized return % & % green days — flags long-biased indices)
- Trend vs range persistence (Kaufman Efficiency Ratio distribution + lag-1 return autocorr)
- Median spread in bps / pips (when bid/ask data present)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from engine.data_feeder.data_loader import DEV_END_UTC, assert_vault_locked


def profile_instrument(df: pd.DataFrame, symbol: str, tz: str = "America/New_York") -> dict:
    df = assert_vault_locked(df, f"eda:{symbol}")
    if len(df) == 0:
        return {"symbol": symbol, "rows": 0}
    if df.index.max() > DEV_END_UTC:
        raise RuntimeError(f"EDA_GUARD: {symbol} contains post-2019 data; EDA is strictly Dev (<=2019) only!")

    r = np.log(df["close"] / df["close"].shift(1)).dropna()
    abs_r = r.abs()
    vol_acf1 = float(abs_r.autocorr(lag=1)) if len(abs_r) > 10 else 0.0
    vol_acf5 = float(abs_r.autocorr(lag=5)) if len(abs_r) > 10 else 0.0
    ret_acf1 = float(r.autocorr(lag=1)) if len(r) > 10 else 0.0

    # Kaufman ER over 20 bars
    er_num = (df["close"] - df["close"].shift(20)).abs()
    er_den = df["close"].diff().abs().rolling(20).sum()
    er = (er_num / er_den.replace(0, np.nan)).dropna()
    pct_range_regime = float((er < 0.30).mean() * 100.0) if len(er) else 0.0
    median_er = float(er.median()) if len(er) else 0.0

    # Intraday U-shape (NY hour)
    local = df.copy()
    local.index = local.index.tz_convert(tz)
    local["range_pct"] = (local["high"] - local["low"]) / local["close"] * 10000.0  # bps
    by_hr = local.groupby(local.index.hour)["range_pct"].median()
    # Open (9 or 10 NY) vs midday (12 or 13 NY)
    open_vol = float(by_hr.reindex([9, 10]).mean()) if len(by_hr) else 0.0
    mid_vol = float(by_hr.reindex([12, 13]).mean()) if len(by_hr) else 0.0
    u_ratio = float(open_vol / mid_vol) if mid_vol > 0 else 0.0

    # Annualized drift from daily close
    daily_c = df["close"].resample("1D").last().dropna()
    dr = daily_c.pct_change().dropna()
    ann_drift_pct = float(dr.mean() * 252 * 100.0) if len(dr) else 0.0
    pct_green = float((dr > 0).mean() * 100.0) if len(dr) else 0.0

    # Typical spread (bps)
    med_spread_bps = float((df["spread"] / df["close"] * 10000.0).median()) if "spread" in df.columns else None

    return {
        "symbol": symbol.upper(),
        "rows": len(df),
        "start_utc": df.index.min().date().isoformat(),
        "end_utc": df.index.max().date().isoformat(),
        "ann_drift_pct": round(ann_drift_pct, 2),
        "pct_green_days": round(pct_green, 1),
        "vol_acf1": round(vol_acf1, 3),
        "vol_acf5": round(vol_acf5, 3),
        "ret_acf1": round(ret_acf1, 4),
        "median_er20": round(median_er, 3),
        "pct_range_er_lt_03": round(pct_range_regime, 1),
        "open_to_midday_vol_ratio": round(u_ratio, 2),
        "median_spread_bps": round(med_spread_bps, 2) if med_spread_bps is not None else None,
        "behavior_tag": "RANGE_PRONE" if pct_range_regime > 60 else "TREND_LEANING",
    }

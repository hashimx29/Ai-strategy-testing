"""Timezone, DST-Aware Display (PKT / Local), and Trading-Bar Calendar Utilities.

Clock separation architecture:
  1. Broker Server Time : Dynamically measured from MT5 active symbol ticks (recalibrated
                          every 15 min so broker DST shifts UTC+2 <-> UTC+3 are automatic).
                          Used ONLY for MT5 bar/deal timestamp conversion & prop-firm DD resets.
  2. Internal UTC Clock : Used for ALL strategy signals, closed-bar alignment, rollover blackout,
                          and NY/London session conversions (via IANA ZoneInfo DST rules).
  3. Local Display Time : Configurable `bot.display_timezone` (default "Asia/Karachi" = PKT).
                          Used for terminal dashboard clock, event log timestamps, and human-readable
                          local columns in trades.csv & cashflows.csv.
"""

from __future__ import annotations

from datetime import datetime, timezone, tzinfo
from zoneinfo import ZoneInfo

import pandas as pd


def resolve_display_tz(tz_name: str = "Asia/Karachi") -> tuple[tzinfo, str]:
    """Return (tzinfo, short_label) for the configured display timezone."""
    name = (tz_name or "Asia/Karachi").strip()
    if name.lower() == "local":
        local_tz = datetime.now().astimezone().tzinfo or timezone.utc
        lbl = datetime.now(local_tz).tzname() or "LOCAL"
        return local_tz, lbl
    try:
        zi = ZoneInfo(name)
        lbl = datetime.now(zi).tzname() or name
        return zi, lbl
    except Exception:
        return timezone.utc, "UTC"


def format_local_ts(ts_utc: pd.Timestamp | datetime, tz: tzinfo) -> str:
    """Format a UTC timestamp into clean local display string (YYYY-MM-DD HH:MM:SS)."""
    if isinstance(ts_utc, pd.Timestamp):
        dt = ts_utc.tz_convert(tz) if ts_utc.tzinfo else ts_utc.tz_localize("UTC").tz_convert(tz)
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    if ts_utc.tzinfo is None:
        ts_utc = ts_utc.replace(tzinfo=timezone.utc)
    return ts_utc.astimezone(tz).strftime("%Y-%m-%d %H:%M:%S")


def format_offset_str(offset_sec: int) -> str:
    """Format integer seconds offset as 'UTC+02:00' or 'UTC-05:00'."""
    sign = "+" if offset_sec >= 0 else "-"
    abs_s = abs(int(offset_sec))
    h, rem = divmod(abs_s, 3600)
    m = rem // 60
    return f"UTC{sign}{h:02d}:{m:02d}"


def add_trading_bars_utc(start_utc: pd.Timestamp, tf_min: int, num_bars: int) -> pd.Timestamp:
    """Advance `start_utc` by `num_bars` trading bars of length `tf_min`, skipping
    FX/CFD weekend closures (Friday 22:00 UTC -> Sunday 22:00 UTC)."""
    cur = start_utc if start_utc.tzinfo else start_utc.tz_localize("UTC")
    if tf_min >= 1440:
        # Advance weekday (Mon-Fri) daily bars
        days_left = int(num_bars)
        while days_left > 0:
            cur += pd.Timedelta(days=1)
            if cur.day_of_week < 5:
                days_left -= 1
        return cur

    mins_left = int(tf_min * num_bars)
    step = pd.Timedelta(minutes=min(tf_min, 60))
    step_m = int(step.total_seconds() // 60)
    while mins_left > 0:
        cur += step
        wd = cur.day_of_week
        hr = cur.hour
        # Skip weekend closure: Fri >= 22:00, all Saturday, Sun < 22:00
        if (wd == 4 and hr >= 22) or wd == 5 or (wd == 6 and hr < 22):
            continue
        mins_left -= step_m
    return cur


def next_trading_day_open_utc(bar_open_utc: pd.Timestamp) -> pd.Timestamp:
    """Return the next weekday 00:00 UTC trading open after a completed D1 bar.
    Mon-Thu -> next day 00:00 UTC; Friday -> Monday 00:00 UTC (never Saturday)."""
    ts = bar_open_utc if bar_open_utc.tzinfo else bar_open_utc.tz_localize("UTC")
    nxt = ts.normalize() + pd.Timedelta(days=1)
    while nxt.day_of_week >= 5:
        nxt += pd.Timedelta(days=1)
    return nxt


def next_session_open_after_bar_utc(bar_close_utc: pd.Timestamp) -> pd.Timestamp:
    """If an intraday/swing bar closes into the weekend closure (Fri >= 21:50 UTC .. Sun < 22:00 UTC),
    advance its effective tradable open to Sunday 22:00 UTC so Monday/Sunday-open signals are not falsely stale."""
    ts = bar_close_utc if bar_close_utc.tzinfo else bar_close_utc.tz_localize("UTC")
    wd = ts.day_of_week
    mins = ts.hour * 60 + ts.minute
    if (wd == 4 and mins >= 21 * 60 + 50) or wd == 5 or (wd == 6 and mins < 22 * 60):
        # Advance to Sunday 22:00 UTC
        days_to_sun = (6 - wd) % 7
        return (ts.normalize() + pd.Timedelta(days=days_to_sun, hours=22))
    return ts


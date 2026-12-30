"""4-Layer Past-Signal Prevention & Live Microstructure Guards.

Guarantees the bot NEVER enters on yesterday's / stale signals:
  1. Startup watermark: signals from bars closed before bot startup are rejected.
  2. Persistent SQLite signal_id deduplication: a signal can never fire twice across restarts.
  3. Strict bar-close freshness window (3m intraday / 5m swing / 7m daily).
  4. Price-drift guard: rejects if live price moved > max_entry_drift_sl_pct of SL distance.

Microstructure guards (empirically backtested on CHAMPION_V6):
  - Rollover blackout (default 21:50-22:15 UTC; improved Calmar 5.13 -> 5.17).
  - Spread-to-SL ratio guard (default <= 15% of SL distance).
  - Optional median spread cap (off by default).
  - Stale tick guard.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import pandas as pd

from .config_schema import SignalGuardsSection
from .mt5_gateway import TickSnapshot
from .sleeves.base import SleeveSignal


def compute_signal_id(sig: SleeveSignal) -> str:
    raw = f"{sig.sleeve}|{sig.bar_open_utc.isoformat()}|{sig.direction}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _parse_hhmm(hhmm: str) -> int:
    h, m = hhmm.strip().split(":")
    return int(h) * 60 + int(m)


@dataclass(frozen=True)
class GuardVerdict:
    allowed: bool
    signal_id: str
    code: str
    reason: str


class SignalGuard:
    """Evaluates freshness, deduplication, drift, rollover, spread, and feed staleness."""

    def __init__(self, cfg: SignalGuardsSection, startup_utc: pd.Timestamp):
        self.cfg = cfg
        self.startup_utc = startup_utc
        self._roll_start_m = _parse_hhmm(cfg.rollover_start_utc)
        self._roll_end_m = _parse_hhmm(cfg.rollover_end_utc)

    def _max_age_sec(self, bucket: str) -> int:
        if bucket == "intraday":
            return self.cfg.max_age_sec_intraday
        if bucket == "swing":
            return self.cfg.max_age_sec_swing
        return self.cfg.max_age_sec_daily

    def in_rollover_blackout(self, now_utc: pd.Timestamp) -> bool:
        if not self.cfg.rollover_blackout_enabled:
            return False
        mins = now_utc.hour * 60 + now_utc.minute
        if self._roll_start_m <= self._roll_end_m:
            return self._roll_start_m <= mins <= self._roll_end_m
        return mins >= self._roll_start_m or mins <= self._roll_end_m

    def check(
        self,
        sig: SleeveSignal,
        now_utc: pd.Timestamp,
        tick: TickSnapshot | None,
        already_processed_fn,
        median_spread: float | None = None,
    ) -> GuardVerdict:
        sid = compute_signal_id(sig)

        # 1. Persistent deduplication
        if already_processed_fn(sid):
            return GuardVerdict(False, sid, "DUPLICATE", "Signal already consumed/skipped in SQLite")

        # 2. Startup watermark (never enter on historical bars closed before bot booted)
        if sig.bar_close_utc < self.startup_utc:
            return GuardVerdict(
                False, sid, "PRE_STARTUP",
                f"Signal bar closed {sig.bar_close_utc.isoformat()} before bot start {self.startup_utc.isoformat()}",
            )

        # 3. Strict time-freshness window
        age_sec = (now_utc - sig.bar_close_utc).total_seconds()
        max_age = self._max_age_sec(sig.age_bucket)
        if age_sec > max_age:
            return GuardVerdict(False, sid, "MISSED_STALE", f"Signal age {age_sec:.0f}s > max {max_age}s")

        # 4. Rollover blackout (21:50-22:15 UTC)
        if self.in_rollover_blackout(now_utc):
            return GuardVerdict(
                False, sid, "ROLLOVER_BLACKOUT",
                f"In rollover blackout {self.cfg.rollover_start_utc}-{self.cfg.rollover_end_utc} UTC",
            )

        # 5. Live tick presence & staleness
        if tick is None:
            return GuardVerdict(False, sid, "NO_TICK", f"No live tick available for {sig.symbol}")
        tick_age = max(0.0, (now_utc - tick.time_utc).total_seconds())
        if tick_age > self.cfg.stale_tick_sec:
            return GuardVerdict(False, sid, "STALE_FEED", f"Tick stale ({tick_age:.1f}s > {self.cfg.stale_tick_sec:.0f}s)")

        # 6. Price-drift guard (% of SL distance)
        live_entry = tick.ask if sig.direction == 1 else tick.bid
        sl_dist = abs(sig.signal_price - sig.sl_price)
        if sl_dist > 0:
            drift = abs(live_entry - sig.signal_price)
            drift_pct = (drift / sl_dist) * 100.0
            if drift_pct > self.cfg.max_entry_drift_sl_pct:
                return GuardVerdict(
                    False, sid, "MISSED_DRIFT",
                    f"Price drifted {drift_pct:.1f}% of SL (limit {self.cfg.max_entry_drift_sl_pct:.1f}%)",
                )

            # 7. Spread-to-SL ratio guard
            if self.cfg.max_spread_to_sl_pct > 0:
                sp_pct = (tick.spread / sl_dist) * 100.0
                if sp_pct > self.cfg.max_spread_to_sl_pct:
                    return GuardVerdict(
                        False, sid, "SPREAD_TOO_WIDE_SL",
                        f"Live spread {tick.spread:.5f} is {sp_pct:.1f}% of SL (max {self.cfg.max_spread_to_sl_pct:.1f}%)",
                    )

        # 8. Optional median-spread multiplier guard (disabled by default)
        if self.cfg.max_spread_median_mult is not None and median_spread and median_spread > 0:
            if tick.spread > self.cfg.max_spread_median_mult * median_spread:
                return GuardVerdict(
                    False, sid, "SPREAD_MEDIAN_CAP",
                    f"Spread {tick.spread:.5f} > {self.cfg.max_spread_median_mult}x median {median_spread:.5f}",
                )

        return GuardVerdict(True, sid, "OK", "Passed all signal & microstructure guards")

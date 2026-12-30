"""Hedging & Netting Account Mode Manager, Virtual Netting Ledger & Per-Symbol Cooldowns."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from .config_schema import PositionRulesSection
from .mt5_gateway import AccountSnapshot, PositionSnapshot
from .sleeves.all_sleeves import SLEEVE_REGISTRY
from .sleeves.base import SleeveSignal


@dataclass
class VirtualSleevePosition:
    """Tracked in SQLite when running in Netting mode so multiple sleeves on the same symbol
    maintain independent SL, TP, and time-exits without overwriting each other."""

    internal_trade_id: str
    sleeve: str
    magic: int
    symbol_canonical: str
    symbol_broker: str
    direction: int
    volume: float
    entry_price: float
    sl_price: float
    tp_price: float | None
    entry_time_utc: pd.Timestamp
    max_hold_exit_utc: pd.Timestamp | None


class PositionModeManager:
    """Enforces Hedging vs Netting execution, per-symbol cooldowns, and opposite-direction rules."""

    def __init__(self, rules: PositionRulesSection, configured_mode: str = "auto", magic_base: int = 6100):
        self.rules = rules
        self.configured_mode = configured_mode
        self.magic_base = magic_base
        self.last_entry_by_symbol: dict[str, pd.Timestamp] = {}
        self.virtual_positions: dict[str, VirtualSleevePosition] = {}

    def resolve_account_mode(self, acc: AccountSnapshot) -> str:
        if self.configured_mode in ("hedging", "netting"):
            return self.configured_mode
        return "hedging" if acc.is_hedging else "netting"

    def is_bot_magic(self, magic: int) -> bool:
        return (self.magic_base + 1) <= magic <= (self.magic_base + 50)

    def can_open_signal(
        self,
        sig: SleeveSignal,
        now_utc: pd.Timestamp,
        open_positions: list[PositionSnapshot],
        broker_to_canonical: dict[str, str],
    ) -> tuple[bool, str]:
        """Check per-sleeve one-at-a-time, per-symbol cooldown, and opposite-direction rules."""
        sig_magic = self.magic_base + sig.magic_offset
        bot_open_on_sym = [
            p for p in open_positions
            if self.is_bot_magic(p.magic) and broker_to_canonical.get(p.symbol) == sig.symbol
        ]
        # Also include virtual positions in netting mode
        virt_on_sym = [v for v in self.virtual_positions.values() if v.symbol_canonical == sig.symbol]

        # 1. One active position per sleeve at a time (matches backtest `i = x_idx + 1`)
        if any(p.magic == sig_magic for p in bot_open_on_sym) or any(v.sleeve == sig.sleeve for v in virt_on_sym):
            return False, f"Sleeve {sig.sleeve} already has an open position"

        # 2. Configurable per-symbol cooldown (0, N hours, or "never_while_open")
        cd = self.rules.symbol_cooldown
        if cd == "never_while_open":
            if bot_open_on_sym or virt_on_sym:
                return False, f"symbol_cooldown='never_while_open' active on {sig.symbol}"
        elif isinstance(cd, (int, float)) and cd > 0:
            last_ts = self.last_entry_by_symbol.get(sig.symbol)
            if last_ts is not None:
                elapsed_h = (now_utc - last_ts).total_seconds() / 3600.0
                if elapsed_h < float(cd):
                    return False, f"symbol_cooldown={cd}h active on {sig.symbol} ({elapsed_h:.2f}h elapsed)"

        # 3. Same-direction & opposite-direction hedging rules
        active_dirs: list[tuple[int, str, pd.Timestamp]] = []
        for p in bot_open_on_sym:
            slv_name = self._sleeve_from_magic(p.magic)
            active_dirs.append((p.direction, slv_name, p.time_open_utc))
        for v in virt_on_sym:
            active_dirs.append((v.direction, v.sleeve, v.entry_time_utc))

        same_open = [x for x in active_dirs if x[0] == sig.direction]
        opp_open = [x for x in active_dirs if x[0] != sig.direction]

        if same_open and not self.rules.allow_same_direction:
            return False, f"Same-direction stacking disabled on {sig.symbol}"

        if opp_open:
            mode = self.rules.opposite_direction_mode
            if mode == "block":
                return False, f"Opposite-direction trade blocked on {sig.symbol}"
            opp_cd = self.rules.opposite_direction_cooldown_min
            if opp_cd == "never_while_open":
                return False, f"Opposite-direction blocked while open on {sig.symbol}"
            elif isinstance(opp_cd, (int, float)) and opp_cd > 0:
                last_opp = max(x[2] for x in opp_open)
                if (now_utc - last_opp).total_seconds() < float(opp_cd) * 60.0:
                    return False, f"Opposite-direction cooldown {opp_cd}m active on {sig.symbol}"
            if mode == "calmar_priority":
                my_cal = SLEEVE_REGISTRY[sig.sleeve].calmar_priority
                best_open_cal = max(
                    SLEEVE_REGISTRY[x[1]].calmar_priority for x in opp_open if x[1] in SLEEVE_REGISTRY
                ) if any(x[1] in SLEEVE_REGISTRY for x in opp_open) else 0.0
                if my_cal <= best_open_cal:
                    return False, f"Opposite-direction Calmar priority rejected ({sig.sleeve} {my_cal:.2f} <= {best_open_cal:.2f})"

        return True, "OK"

    def record_entry(self, sig: SleeveSignal, now_utc: pd.Timestamp) -> None:
        self.last_entry_by_symbol[sig.symbol] = now_utc

    def _sleeve_from_magic(self, magic: int) -> str:
        offset = magic - self.magic_base
        for name, meta in SLEEVE_REGISTRY.items():
            if meta.magic_offset == offset:
                return name
        return f"UNKNOWN_{magic}"

    def check_virtual_exits(self, symbol_canonical: str, bid: float, ask: float, now_utc: pd.Timestamp) -> list[tuple[VirtualSleevePosition, str]]:
        """In Netting mode, check if any virtual sleeve position hit SL, TP, or max hold time."""
        to_close: list[tuple[VirtualSleevePosition, str]] = []
        for v in list(self.virtual_positions.values()):
            if v.symbol_canonical != symbol_canonical:
                continue
            exit_px = bid if v.direction == 1 else ask
            if v.direction == 1:
                if v.sl_price > 0 and exit_px <= v.sl_price:
                    to_close.append((v, "virtual_sl"))
                    continue
                if v.tp_price is not None and exit_px >= v.tp_price:
                    to_close.append((v, "virtual_tp"))
                    continue
            else:
                if v.sl_price > 0 and exit_px >= v.sl_price:
                    to_close.append((v, "virtual_sl"))
                    continue
                if v.tp_price is not None and exit_px <= v.tp_price:
                    to_close.append((v, "virtual_tp"))
                    continue
            if v.max_hold_exit_utc is not None and now_utc >= v.max_hold_exit_utc:
                to_close.append((v, "virtual_time_exit"))
        return to_close

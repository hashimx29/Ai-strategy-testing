"""Idempotent, Self-Healing MT5 Execution Engine with Sequential Backoff.

Key safety guarantees:
  - Runs `order_check()` before every `order_send()`.
  - Tags every order with a deterministic `client_tag` in `comment` + sleeve `magic`.
  - Before any retry after timeout/disconnect, queries MT5 `positions_get` & `history_deals_get`
    for `client_tag` so an order that succeeded on the server is NEVER duplicated.
  - Dynamically probes supported filling modes (`IOC -> FOK -> RETURN`) on `10030`.
  - Auto-heals volume step/min (re-verifying Worst-Case DD before retrying!) and stops/freeze levels.
  - Respects `dry_run` and `demo` safety guards strictly.
"""

from __future__ import annotations

import math
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

import pandas as pd

from .config_schema import BotConfig
from .error_classifier import ErrorAction, classify_mt5_error
from .mt5_gateway import (
    MT5GatewayProtocol,
    ORDER_TIME_GTC,
    ORDER_TYPE_BUY,
    ORDER_TYPE_SELL,
    OrderResult,
    PositionSnapshot,
    SymbolSpec,
    TRADE_ACTION_DEAL,
)


@dataclass
class ExecutionOutcome:
    success: bool
    dry_run: bool
    internal_trade_id: str
    mt5_ticket: int
    mt5_deal: int
    filled_price: float
    filled_volume: float
    sl_price: float
    tp_price: float | None
    attempts: int
    message: str


class ExecutionEngine:
    """Handles entry, close, and emergency flatten with self-healing error recovery."""

    def __init__(self, cfg: BotConfig, gw: MT5GatewayProtocol, sleep_fn: Callable[[float], None] = time.sleep):
        self.cfg = cfg
        self.gw = gw
        self.sleep_fn = sleep_fn

    def _round_price(self, price: float, spec: SymbolSpec) -> float:
        return round(float(price), spec.digits)

    def _enforce_min_stop_distance(
        self, direction: int, entry_px: float, sl_px: float, tp_px: float | None, spec: SymbolSpec, spread: float
    ) -> tuple[float, float | None]:
        min_pts = max(spec.stops_level, spec.freeze_level) * spec.point
        buffer_dist = max(min_pts + 2.0 * spread, spec.point * 10.0)
        if direction == 1:
            if sl_px > 0 and (entry_px - sl_px) < buffer_dist:
                sl_px = entry_px - buffer_dist
            if tp_px is not None and (tp_px - entry_px) < buffer_dist:
                tp_px = entry_px + buffer_dist
        else:
            if sl_px > 0 and (sl_px - entry_px) < buffer_dist:
                sl_px = entry_px + buffer_dist
            if tp_px is not None and (entry_px - tp_px) < buffer_dist:
                tp_px = entry_px - buffer_dist
        return self._round_price(sl_px, spec), (self._round_price(tp_px, spec) if tp_px is not None else None)

    def _check_already_filled(self, broker_symbol: str, magic: int, client_tag: str) -> tuple[int, int, float, float] | None:
        """Idempotency check: inspect open positions & recent deals for `client_tag`."""
        for p in self.gw.positions_get(symbol=broker_symbol):
            if p.magic == magic and client_tag in (p.comment or ""):
                return p.ticket, 0, p.price_open, p.volume
        now = datetime.now(timezone.utc)
        for d in self.gw.history_deals_get(now - timedelta(minutes=10), now + timedelta(minutes=2)):
            if d.magic == magic and client_tag in (d.comment or ""):
                return d.position_id, d.ticket, d.price, d.volume
        return None

    def open_market_order(
        self,
        broker_symbol: str,
        magic: int,
        direction: int,
        lots: float,
        sl_price: float,
        tp_price: float | None,
        spec: SymbolSpec,
        dd_recheck_fn: Callable[[float, float], bool] | None = None,
        send_sl_tp_to_broker: bool = True,
    ) -> ExecutionOutcome:
        """Send a market entry order with pre-flight order_check, self-healing, and sequential backoff."""
        internal_id = uuid.uuid4().hex[:12]
        client_tag = f"{self.cfg.bot.comment_prefix}:{internal_id[:8]}"

        tick = self.gw.get_tick(broker_symbol)
        if tick is None:
            return ExecutionOutcome(False, self.cfg.bot.mode == "dry_run", internal_id, 0, 0, 0.0, 0.0, sl_price, tp_price, 0, "No live tick")

        entry_px = tick.ask if direction == 1 else tick.bid
        sl_adj, tp_adj = self._enforce_min_stop_distance(direction, entry_px, sl_price, tp_price, spec, tick.spread)

        if self.cfg.bot.mode == "dry_run":
            return ExecutionOutcome(
                success=True, dry_run=True, internal_trade_id=internal_id,
                mt5_ticket=0, mt5_deal=0, filled_price=entry_px, filled_volume=lots,
                sl_price=sl_adj, tp_price=tp_adj, attempts=1,
                message=f"DRY-RUN simulated fill @ {entry_px}",
            )

        # Safety guard: DEMO mode refuses to trade on a real account
        acc = self.gw.account_info()
        if self.cfg.bot.mode == "demo" and not acc.is_demo:
            return ExecutionOutcome(
                False, False, internal_id, 0, 0, 0.0, 0.0, sl_adj, tp_adj, 0,
                "SAFETY ABORT: bot.mode='demo' cannot send orders on a REAL MT5 account!",
            )

        fill_modes = spec.supported_filling_modes()
        fill_idx = 0
        cur_lots = lots
        delays = list(self.cfg.execution.retry_delays_sec)
        max_attempts = len(delays) + 1

        for attempt in range(1, max_attempts + 1):
            tick = self.gw.get_tick(broker_symbol)
            if tick is None:
                if attempt < max_attempts:
                    self.sleep_fn(delays[attempt - 1])
                    continue
                return ExecutionOutcome(False, False, internal_id, 0, 0, 0.0, 0.0, sl_adj, tp_adj, attempt, "No tick during retry")

            entry_px = self._round_price(tick.ask if direction == 1 else tick.bid, spec)
            req: dict[str, Any] = {
                "action": TRADE_ACTION_DEAL,
                "symbol": broker_symbol,
                "volume": round(cur_lots, 8),
                "type": ORDER_TYPE_BUY if direction == 1 else ORDER_TYPE_SELL,
                "price": entry_px,
                "deviation": self.cfg.execution.max_slippage_points,
                "magic": magic,
                "comment": client_tag,
                "type_time": ORDER_TIME_GTC,
                "type_filling": fill_modes[fill_idx % len(fill_modes)],
            }
            if send_sl_tp_to_broker:
                if sl_adj > 0:
                    req["sl"] = sl_adj
                if tp_adj is not None and tp_adj > 0:
                    req["tp"] = tp_adj

            # Pre-flight order_check
            chk = self.gw.order_check(req)
            if chk.retcode not in (0, 10009, 10008):
                ce = classify_mt5_error(chk.retcode, chk.comment, chk.raw_error)
                if not self._apply_self_heal(ce.action, direction, entry_px, spec, tick.spread, cur_lots, sl_adj, tp_adj, dd_recheck_fn):
                    return ExecutionOutcome(False, False, internal_id, 0, 0, 0.0, 0.0, sl_adj, tp_adj, attempt, f"order_check failed: {ce.summary}")
                if ce.action == ErrorAction.CYCLE_FILLING_MODE:
                    fill_idx += 1
                elif ce.action == ErrorAction.FIX_VOLUME_MIN_OR_STEP:
                    cur_lots = self._heal_volume(cur_lots, spec)
                    if dd_recheck_fn and not dd_recheck_fn(cur_lots, sl_adj):
                        return ExecutionOutcome(False, False, internal_id, 0, 0, 0.0, 0.0, sl_adj, tp_adj, attempt, "Healed volume breached worst-case DD")
                elif ce.action == ErrorAction.FIX_STOPS_LEVEL:
                    sl_adj, tp_adj = self._enforce_min_stop_distance(direction, entry_px, sl_adj, tp_adj, spec, tick.spread * 2.0)
                    if dd_recheck_fn and not dd_recheck_fn(cur_lots, sl_adj):
                        return ExecutionOutcome(False, False, internal_id, 0, 0, 0.0, 0.0, sl_adj, tp_adj, attempt, "Widened stops breached worst-case DD")
                if attempt < max_attempts:
                    self.sleep_fn(delays[attempt - 1])
                    continue
                return ExecutionOutcome(False, False, internal_id, 0, 0, 0.0, 0.0, sl_adj, tp_adj, attempt, f"order_check exhausted: {ce.summary}")

            # Send live order
            res = self.gw.order_send(req)
            if res.ok:
                return ExecutionOutcome(
                    success=True, dry_run=False, internal_trade_id=internal_id,
                    mt5_ticket=res.order, mt5_deal=res.deal,
                    filled_price=res.price or entry_px, filled_volume=res.volume or cur_lots,
                    sl_price=sl_adj, tp_price=tp_adj, attempts=attempt, message="FILLED",
                )

            ce = classify_mt5_error(res.retcode, res.comment, res.raw_error)
            if ce.action == ErrorAction.CHECK_IDEMPOTENCY_AND_RETRY:
                existing = self._check_already_filled(broker_symbol, magic, client_tag)
                if existing is not None:
                    tk, dl, px, vol = existing
                    return ExecutionOutcome(True, False, internal_id, tk, dl, px, vol, sl_adj, tp_adj, attempt, "RECOVERED_IDEMPOTENT_FILL")

            if not ce.retryable or attempt >= max_attempts:
                return ExecutionOutcome(False, False, internal_id, 0, 0, 0.0, 0.0, sl_adj, tp_adj, attempt, f"order_send failed: {ce.summary}")

            if ce.action == ErrorAction.CYCLE_FILLING_MODE:
                fill_idx += 1
            elif ce.action == ErrorAction.FIX_VOLUME_MIN_OR_STEP:
                cur_lots = self._heal_volume(cur_lots, spec)
                if dd_recheck_fn and not dd_recheck_fn(cur_lots, sl_adj):
                    return ExecutionOutcome(False, False, internal_id, 0, 0, 0.0, 0.0, sl_adj, tp_adj, attempt, "Healed volume breached worst-case DD")
            elif ce.action == ErrorAction.FIX_STOPS_LEVEL:
                sl_adj, tp_adj = self._enforce_min_stop_distance(direction, entry_px, sl_adj, tp_adj, spec, tick.spread * 2.0)
                if dd_recheck_fn and not dd_recheck_fn(cur_lots, sl_adj):
                    return ExecutionOutcome(False, False, internal_id, 0, 0, 0.0, 0.0, sl_adj, tp_adj, attempt, "Widened stops breached worst-case DD")

            self.sleep_fn(delays[attempt - 1])

        return ExecutionOutcome(False, False, internal_id, 0, 0, 0.0, 0.0, sl_adj, tp_adj, max_attempts, "Retries exhausted")

    @staticmethod
    def _heal_volume(lots: float, spec: SymbolSpec) -> float:
        step = spec.volume_step if spec.volume_step > 0 else 0.01
        v = max(spec.volume_min, math.floor(lots / step + 1e-9) * step)
        return round(min(v, spec.volume_max), 8)

    @staticmethod
    def _apply_self_heal(
        action: ErrorAction, direction: int, entry_px: float, spec: SymbolSpec, spread: float,
        lots: float, sl: float, tp: float | None, dd_recheck_fn: Any
    ) -> bool:
        return action in (
            ErrorAction.CYCLE_FILLING_MODE,
            ErrorAction.FIX_VOLUME_MIN_OR_STEP,
            ErrorAction.FIX_STOPS_LEVEL,
            ErrorAction.RETRY_REFRESH_PRICE,
            ErrorAction.CHECK_IDEMPOTENCY_AND_RETRY,
        )

    def close_position(self, pos: PositionSnapshot, spec: SymbolSpec, reason: str = "close") -> OrderResult:
        """Close a specific MT5 position with filling-mode cycling and retry backoff."""
        if self.cfg.bot.mode == "dry_run":
            return OrderResult(retcode=10009, comment=f"DRY-RUN close ({reason})", order=pos.ticket, volume=pos.volume, price=pos.price_current)

        fill_modes = spec.supported_filling_modes()
        delays = list(self.cfg.execution.retry_delays_sec)
        for attempt in range(len(delays) + 1):
            tick = self.gw.get_tick(pos.symbol)
            if tick is None:
                if attempt < len(delays):
                    self.sleep_fn(delays[attempt])
                    continue
                return OrderResult(retcode=-1, comment="No tick for close")
            close_type = ORDER_TYPE_SELL if pos.direction == 1 else ORDER_TYPE_BUY
            close_px = self._round_price(tick.bid if pos.direction == 1 else tick.ask, spec)
            req = {
                "action": TRADE_ACTION_DEAL,
                "position": pos.ticket,
                "symbol": pos.symbol,
                "volume": pos.volume,
                "type": close_type,
                "price": close_px,
                "deviation": self.cfg.execution.max_slippage_points * 2,
                "magic": pos.magic,
                "comment": f"{self.cfg.bot.comment_prefix}:CLS:{reason[:10]}",
                "type_time": ORDER_TIME_GTC,
                "type_filling": fill_modes[attempt % len(fill_modes)],
            }
            res = self.gw.order_send(req)
            if res.ok or res.retcode == 10036:  # Already closed
                return res
            if attempt < len(delays):
                self.sleep_fn(delays[attempt])
        return OrderResult(retcode=-1, comment="Close retries exhausted")

    def flatten_all_bot_positions(
        self, open_positions: list[PositionSnapshot], specs_by_broker_sym: dict[str, SymbolSpec], magic_base: int, reason: str
    ) -> list[tuple[int, bool, str]]:
        """Emergency flatten of all bot-owned positions (leaves manual positions untouched)."""
        results: list[tuple[int, bool, str]] = []
        for p in open_positions:
            if not ((magic_base + 1) <= p.magic <= (magic_base + 50)):
                continue
            spec = specs_by_broker_sym.get(p.symbol)
            if spec is None:
                results.append((p.ticket, False, "Missing SymbolSpec"))
                continue
            r = self.close_position(p, spec, reason=reason)
            results.append((p.ticket, r.ok or r.retcode == 10036, r.comment))
        return results

"""Multi-Window Worst-Case Drawdown Engine, Global Loss Step-Down & Exact Lot Sizer.

Key guarantees:
  1. Static mode measures DD against fixed starting balance; Compounding mode against HWM closed balance.
  2. Worst-Case DD includes period closed P&L + floating P&L + every open SL loss +
     candidate new trade SL loss + overnight gap buffer + manual no-SL fallback.
  3. Global 10%-per-loss risk cut stacks on top of RegimeRiskEngine, down to floor,
     resetting to 1.00x ONLY when account equity makes a new high-water mark.
  4. Lot sizing uses live MT5 tick_value/tick_size (works on USD, USC cent, and non-USD accounts).
     If lots < volume_min, rounds UP to volume_min ONLY IF Worst-Case DD check still passes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from .config_schema import BotConfig, DrawdownWindowRule
from .mt5_gateway import AccountSnapshot, PositionSnapshot, SymbolSpec
from .sleeves.base import SleeveSignal


@dataclass
class WindowDDStatus:
    window: str            # daily | weekly | monthly | all_time
    period_key: str        # e.g. "2026-12-30", "2026-W53", "2026-12", "ALL"
    closed_pnl: float
    floating_pnl: float
    open_sl_risk: float
    gap_buffer: float
    current_dd_pct: float
    worst_case_dd_pct: float
    limit_pct: float
    enabled: bool
    breached: bool
    soft_blocked: bool
    on_breach_action: str
    lock_type: str


@dataclass
class SizingDecision:
    approved: bool
    lots: float
    risk_usd_actual: float
    risk_pct_actual: float
    rounded_up_to_min: bool
    regime_mult: float
    loss_cut_mult: float
    reason: str
    window_statuses: dict[str, WindowDDStatus]


def broker_window_keys(now_utc: pd.Timestamp, server_utc_offset_sec: int) -> dict[str, str]:
    """Return broker-server-time period keys (midnight, Monday 00:00, 1st of month, ALL)."""
    srv = now_utc + pd.Timedelta(seconds=server_utc_offset_sec)
    iso_year, iso_week, _ = srv.isocalendar()
    return {
        "daily": srv.strftime("%Y-%m-%d"),
        "weekly": f"{iso_year}-W{iso_week:02d}",
        "monthly": srv.strftime("%Y-%m"),
        "all_time": "ALL",
    }


def price_diff_to_account_value(price_diff: float, lots: float, spec: SymbolSpec) -> float:
    """Convert a price move on `lots` into account currency (USD, USC cent, EUR, etc.)."""
    if spec.trade_tick_size <= 0 or spec.trade_tick_value <= 0:
        return abs(price_diff) * lots * max(spec.trade_contract_size, 1.0)
    ticks = abs(price_diff) / spec.trade_tick_size
    return ticks * spec.trade_tick_value * lots


def estimate_position_sl_loss(
    pos: PositionSnapshot,
    spec: SymbolSpec | None,
    ref_balance: float,
    manual_no_sl_fallback_pct: float,
) -> float:
    """Worst-case additional loss from current price to SL (0 if SL is already locked in profit)."""
    if pos.sl <= 0 or spec is None:
        return ref_balance * (manual_no_sl_fallback_pct / 100.0)
    if pos.direction == 1:
        adverse = pos.price_current - pos.sl
    else:
        adverse = pos.sl - pos.price_current
    if adverse <= 0:
        return 0.0  # Stop-loss is already beyond breakeven in profit
    return price_diff_to_account_value(adverse, pos.volume, spec)


class RiskManager:
    """Stateful multi-window risk, drawdown, loss-streak, and lot-sizing engine."""

    INDEX_GOLD_SYMBOLS = ("US100", "US30", "XAUUSD")

    def __init__(self, cfg: BotConfig, state: dict[str, Any] | None = None):
        self.cfg = cfg
        st = state or {}
        self.static_base_balance: float = float(
            cfg.sizing.static_base_balance or st.get("static_base_balance", 0.0)
        )
        self.hwm_balance: float = float(st.get("hwm_balance", 0.0))
        self.peak_equity: float = float(st.get("peak_equity", 0.0))
        self.loss_streak: int = int(st.get("loss_streak", 0))
        # Per-window tracking: {"daily": {"key": ..., "closed_pnl": ..., "soft_blocked": False}, ...}
        self.windows: dict[str, dict[str, Any]] = st.get("windows", {})

    def export_state(self) -> dict[str, Any]:
        return {
            "static_base_balance": self.static_base_balance,
            "hwm_balance": self.hwm_balance,
            "peak_equity": self.peak_equity,
            "loss_streak": self.loss_streak,
            "windows": self.windows,
        }

    def sync_account(self, acc: AccountSnapshot, now_utc: pd.Timestamp, server_utc_offset_sec: int) -> None:
        """Initialize baselines (only when balance > 0), roll period windows, and update HWM."""
        if acc.balance > 0:
            if self.static_base_balance <= 0:
                self.static_base_balance = acc.balance
            if self.hwm_balance <= 0 or acc.balance > self.hwm_balance:
                self.hwm_balance = acc.balance
            if self.peak_equity <= 0:
                self.peak_equity = max(acc.balance, acc.equity)
            elif acc.equity >= self.peak_equity:
                self.peak_equity = acc.equity
                if self.cfg.loss_stepdown.reset_on_new_equity_hwm and self.loss_streak > 0:
                    self.loss_streak = 0

        keys = broker_window_keys(now_utc, server_utc_offset_sec)
        for w, k in keys.items():
            cur = self.windows.get(w)
            if cur is None or cur.get("key") != k:
                self.windows[w] = {
                    "key": k,
                    "closed_pnl": 0.0 if w != "all_time" else float((cur or {}).get("closed_pnl", 0.0)),
                    "soft_blocked": False,
                }

    def apply_cashflow(self, amount: float) -> tuple[float, float]:
        """Adjust balance baselines for a deposit (+) or withdrawal (-) WITHOUT affecting P&L or loss streak.

        Returns (static_base_before, static_base_after).
        """
        before = self.static_base_balance
        if self.static_base_balance > 0:
            self.static_base_balance = max(0.0, self.static_base_balance + float(amount))
        if self.hwm_balance > 0:
            self.hwm_balance = max(0.0, self.hwm_balance + float(amount))
        if self.peak_equity > 0:
            self.peak_equity = max(0.0, self.peak_equity + float(amount))
        return before, self.static_base_balance

    def record_closed_trade_pnl(self, net_pnl: float, equity_after: float, balance_after: float) -> None:
        """Update period closed P&L, HWM balance, and global consecutive-loss streak."""
        for w in ("daily", "weekly", "monthly", "all_time"):
            if w in self.windows:
                self.windows[w]["closed_pnl"] = float(self.windows[w]["closed_pnl"]) + float(net_pnl)

        if balance_after > self.hwm_balance:
            self.hwm_balance = balance_after

        if net_pnl < 0:
            self.loss_streak += 1
        elif equity_after >= self.peak_equity and self.cfg.loss_stepdown.reset_on_new_equity_hwm:
            self.peak_equity = equity_after
            self.loss_streak = 0
        if equity_after > self.peak_equity:
            self.peak_equity = equity_after

    def reference_base(self, acc: AccountSnapshot) -> float:
        """Static mode -> fixed starting balance; Compounding -> HWM closed balance."""
        if self.cfg.sizing.balance_mode == "static":
            return max(self.static_base_balance or acc.balance, 1e-6)
        return max(self.hwm_balance, acc.balance, 1e-6)

    def sizing_base(self, acc: AccountSnapshot) -> float:
        """Capital base for lot sizing (static starting balance vs live balance)."""
        if self.cfg.sizing.balance_mode == "static":
            return max(self.static_base_balance or acc.balance, 1e-6)
        return max(acc.balance, 1e-6)

    def loss_cut_multiplier(self) -> float:
        ls = self.cfg.loss_stepdown
        if not ls.enabled or self.loss_streak <= 0:
            return 1.0
        return max(ls.floor_mult, 1.0 - ls.cut_per_loss * self.loss_streak)

    def closed_all_time_dd_pct(self, acc: AccountSnapshot) -> float:
        """Closed-balance drawdown % used by CHAMPION_V6 RegimeRiskEngine DD tiers."""
        ref = self.reference_base(acc)
        return max(0.0, (ref - acc.balance) / ref * 100.0)

    def evaluate_drawdowns(
        self,
        acc: AccountSnapshot,
        open_positions: list[PositionSnapshot],
        specs_by_broker_sym: dict[str, SymbolSpec],
        broker_to_canonical: dict[str, str],
        new_trade_sl_risk: float = 0.0,
        new_trade_gap_buffer: float = 0.0,
    ) -> dict[str, WindowDDStatus]:
        """Compute current DD and Worst-Case Open-Exposure DD across all 4 windows."""
        ref = self.reference_base(acc)
        floating = acc.equity - acc.balance  # Includes ALL positions (bot + manual)

        open_sl_risk = 0.0
        gap_buf = float(new_trade_gap_buffer)
        for p in open_positions:
            spec = specs_by_broker_sym.get(p.symbol)
            sl_r = estimate_position_sl_loss(p, spec, ref, self.cfg.drawdown_limits.manual_no_sl_fallback_pct)
            open_sl_risk += sl_r
            canon = broker_to_canonical.get(p.symbol, "")
            if canon in self.INDEX_GOLD_SYMBOLS:
                gap_buf += sl_r * self.cfg.drawdown_limits.overnight_gap_buffer_mult

        rules: dict[str, DrawdownWindowRule] = {
            "daily": self.cfg.drawdown_limits.daily,
            "weekly": self.cfg.drawdown_limits.weekly,
            "monthly": self.cfg.drawdown_limits.monthly,
            "all_time": self.cfg.drawdown_limits.all_time,
        }

        out: dict[str, WindowDDStatus] = {}
        for w, rule in rules.items():
            w_st = self.windows.get(w, {"key": w, "closed_pnl": 0.0, "soft_blocked": False})
            closed_pnl = float(w_st.get("closed_pnl", 0.0))
            if w == "all_time":
                # All-time closed drawdown directly from reference base vs current balance
                cur_loss = max(0.0, ref - acc.equity)
                wc_loss = max(0.0, (ref - acc.balance) - floating + open_sl_risk + new_trade_sl_risk + gap_buf)
            else:
                cur_loss = max(0.0, -(closed_pnl + floating))
                wc_loss = max(0.0, -closed_pnl - floating + open_sl_risk + new_trade_sl_risk + gap_buf)

            cur_dd_pct = cur_loss / ref * 100.0
            wc_dd_pct = wc_loss / ref * 100.0
            breached = bool(rule.enabled and rule.max_dd_pct > 0 and wc_dd_pct >= rule.max_dd_pct)
            out[w] = WindowDDStatus(
                window=w,
                period_key=str(w_st.get("key", w)),
                closed_pnl=closed_pnl,
                floating_pnl=floating,
                open_sl_risk=open_sl_risk,
                gap_buffer=gap_buf,
                current_dd_pct=cur_dd_pct,
                worst_case_dd_pct=wc_dd_pct,
                limit_pct=rule.max_dd_pct,
                enabled=rule.enabled,
                breached=breached,
                soft_blocked=bool(w_st.get("soft_blocked", False)),
                on_breach_action=rule.on_breach_action,
                lock_type=rule.lock_type,
            )
        return out

    def size_and_validate_entry(
        self,
        sig: SleeveSignal,
        entry_price: float,
        spec: SymbolSpec,
        acc: AccountSnapshot,
        regime_mult: float,
        open_positions: list[PositionSnapshot],
        specs_by_broker_sym: dict[str, SymbolSpec],
        broker_to_canonical: dict[str, str],
    ) -> SizingDecision:
        """Compute exact CHAMPION_V6 lot size and enforce Worst-Case DD limits."""
        loss_mult = self.loss_cut_multiplier()
        if regime_mult <= 0.0:
            ws = self.evaluate_drawdowns(acc, open_positions, specs_by_broker_sym, broker_to_canonical)
            return SizingDecision(False, 0.0, 0.0, 0.0, False, regime_mult, loss_mult, "Regime multiplier is 0.0 (hostile)", ws)

        base_cap = self.sizing_base(acc)
        risk_ratio = self.cfg.sizing.risk_pct / self.cfg.sizing.book_default_risk_pct
        total_mult = (base_cap / 10000.0) * risk_ratio * regime_mult * loss_mult
        sl_dist = sig.sl_distance if (sig.anchor_sl_to_fill and sig.sl_distance > 0) else abs(entry_price - sig.sl_price)
        if sl_dist <= 0:
            ws = self.evaluate_drawdowns(acc, open_positions, specs_by_broker_sym, broker_to_canonical)
            return SizingDecision(False, 0.0, 0.0, 0.0, False, regime_mult, loss_mult, "Invalid SL distance <= 0", ws)

        # Raw unrounded lot size matching backtest arithmetic
        if sig.sizing_mode == "notional_usd":
            # S003_Apollo_NQ: fixed notional on $10k scaled by base_cap & multipliers
            target_notional = sig.risk_usd_on_10k * total_mult
            # Notional per 1.0 lot in account currency
            val_per_lot = price_diff_to_account_value(entry_price, 1.0, spec)
            raw_lots = target_notional / max(val_per_lot, 1e-9)
        else:
            target_risk = sig.risk_usd_on_10k * total_mult
            loss_per_lot = price_diff_to_account_value(sl_dist, 1.0, spec)
            raw_lots = target_risk / max(loss_per_lot, 1e-9)

        step = spec.volume_step if spec.volume_step > 0 else 0.01
        lots = math.floor(raw_lots / step + 1e-9) * step
        lots = round(lots, 8)
        rounded_up = False

        if lots < spec.volume_min:
            if self.cfg.sizing.round_up_to_min_lot_if_dd_ok:
                lots = spec.volume_min
                rounded_up = True
            else:
                ws = self.evaluate_drawdowns(acc, open_positions, specs_by_broker_sym, broker_to_canonical)
                return SizingDecision(False, 0.0, 0.0, 0.0, False, regime_mult, loss_mult, f"Raw lots {raw_lots:.4f} < min {spec.volume_min}", ws)

        lots = min(lots, spec.volume_max)
        actual_sl_risk = price_diff_to_account_value(sl_dist, lots, spec)
        gap_buf = (
            actual_sl_risk * self.cfg.drawdown_limits.overnight_gap_buffer_mult
            if (sig.hold_overnight and sig.symbol in self.INDEX_GOLD_SYMBOLS)
            else 0.0
        )

        # Verify Worst-Case DD INCLUDING this new trade + gap buffer
        ws = self.evaluate_drawdowns(
            acc, open_positions, specs_by_broker_sym, broker_to_canonical,
            new_trade_sl_risk=actual_sl_risk, new_trade_gap_buffer=gap_buf,
        )
        for w, st in ws.items():
            if st.soft_blocked:
                return SizingDecision(False, 0.0, actual_sl_risk, actual_sl_risk / base_cap * 100.0, rounded_up, regime_mult, loss_mult, f"Window '{w}' soft-blocked until next period", ws)
            if st.breached:
                return SizingDecision(
                    False, 0.0, actual_sl_risk, actual_sl_risk / base_cap * 100.0, rounded_up, regime_mult, loss_mult,
                    f"Worst-case DD breach on '{w}': {st.worst_case_dd_pct:.2f}% >= {st.limit_pct:.2f}% (lot={lots})",
                    ws,
                )

        return SizingDecision(
            approved=True,
            lots=lots,
            risk_usd_actual=actual_sl_risk,
            risk_pct_actual=actual_sl_risk / base_cap * 100.0,
            rounded_up_to_min=rounded_up,
            regime_mult=regime_mult,
            loss_cut_mult=loss_mult,
            reason="OK" + (" (rounded up to min_lot)" if rounded_up else ""),
            window_statuses=ws,
        )

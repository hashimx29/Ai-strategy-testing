"""Tests for RiskManager (worst-case DD, static/compounding, loss step-down, min-lot round-up),
HardLockManager, and PositionModeManager (Hedging, Netting, Cooldown, Calmar priority)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

BOT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BOT_ROOT))

from src.config_schema import BotConfig
from src.lock_manager import HardLockManager
from src.mt5_gateway import (
    ACCOUNT_MARGIN_MODE_RETAIL_HEDGING,
    ACCOUNT_MARGIN_MODE_RETAIL_NETTING,
    ACCOUNT_TRADE_MODE_DEMO,
    PositionSnapshot,
    SYMBOL_TRADE_MODE_FULL,
    SymbolSpec,
    AccountSnapshot,
)
from src.position_mode import PositionModeManager, VirtualSleevePosition
from src.risk_manager import RiskManager
from src.sleeves.base import SleeveSignal


def _acc(balance=10000.0, equity=10000.0, currency="USD", hedging=True) -> AccountSnapshot:
    return AccountSnapshot(
        login=12345, server="Demo", currency=currency, balance=balance, equity=equity,
        profit=equity - balance, margin_free=equity, trade_mode=ACCOUNT_TRADE_MODE_DEMO,
        margin_mode=ACCOUNT_MARGIN_MODE_RETAIL_HEDGING if hedging else ACCOUNT_MARGIN_MODE_RETAIL_NETTING,
        leverage=100, is_cent=(currency == "USC"),
    )


def _spec(sym="XAUUSD", tick_val=1.0, tick_sz=0.01, vmin=0.01, vstep=0.01) -> SymbolSpec:
    return SymbolSpec(
        broker_symbol=sym, description="Gold", digits=2, point=0.01,
        trade_contract_size=100.0, trade_tick_value=tick_val, trade_tick_size=tick_sz,
        volume_min=vmin, volume_max=100.0, volume_step=vstep,
        stops_level=10, freeze_level=5, filling_mode=3,
        trade_mode=SYMBOL_TRADE_MODE_FULL, currency_profit="USD", currency_base="XAU",
    )


def _sig(sleeve="D90_1_Gold_BO_H14", sym="XAUUSD", offset=5, direction=1, entry=2500.0, sl=2450.0, risk_10k=41.205, overnight=True):
    now = pd.Timestamp("2026-06-15 08:00:00", tz="UTC")
    return SleeveSignal(
        sleeve=sleeve, magic_offset=offset, symbol=sym, direction=direction,
        bar_open_utc=now - pd.Timedelta(hours=4), bar_close_utc=now,
        signal_price=entry, sl_price=sl, tp_price=None, planned_rr=None,
        max_hold_exit_utc=now + pd.Timedelta(days=14), risk_usd_on_10k=risk_10k,
        sizing_mode="risk_usd", age_bucket="swing", hold_overnight=overnight,
    )


def test_worst_case_dd_includes_open_sl_gap_buffer_and_manual_trades():
    cfg = BotConfig()
    cfg.drawdown_limits.daily.max_dd_pct = 3.0
    cfg.drawdown_limits.overnight_gap_buffer_mult = 0.50
    cfg.drawdown_limits.manual_no_sl_fallback_pct = 2.0

    rm = RiskManager(cfg)
    now = pd.Timestamp("2026-06-15 10:00:00", tz="UTC")
    acc = _acc(balance=10000.0, equity=9950.0)
    rm.sync_account(acc, now, 0)

    # One open manual position with NO SL -> assumed 2.0% ($200) risk + $50 floating = 2.5%
    manual_pos = PositionSnapshot(
        ticket=999, symbol="XAUUSD", magic=0, direction=1, volume=0.10,
        price_open=2500.0, price_current=2495.0, sl=0.0, tp=0.0, profit=-50.0, swap=0.0,
        time_open_utc=now, comment="manual",
    )
    dd = rm.evaluate_drawdowns(acc, [manual_pos], {"XAUUSD": _spec()}, {"XAUUSD": "XAUUSD"})
    # Floating (-50) + manual SL fallback (200) + 0.5x gap buffer on XAUUSD (100) = $350 = 3.5% >= 3.0%
    assert dd["daily"].breached is True
    assert round(dd["daily"].worst_case_dd_pct, 2) == 3.50


def test_loss_stepdown_and_hwm_reset():
    cfg = BotConfig()
    rm = RiskManager(cfg)
    now = pd.Timestamp("2026-06-15 10:00:00", tz="UTC")
    rm.sync_account(_acc(10000.0, 10000.0), now, 0)

    assert rm.loss_cut_multiplier() == 1.0
    for i in range(1, 8):
        rm.record_closed_trade_pnl(-50.0, 10000.0 - 50 * i, 10000.0 - 50 * i)
    # 7 losses -> capped at floor 0.40
    assert rm.loss_cut_multiplier() == 0.40

    # A winning trade that does NOT make a new equity HWM does NOT reset streak
    rm.record_closed_trade_pnl(100.0, 9750.0, 9750.0)
    assert rm.loss_cut_multiplier() == 0.40

    # New equity high resets streak to 0 -> 1.00x
    rm.record_closed_trade_pnl(300.0, 10050.0, 10050.0)
    assert rm.loss_cut_multiplier() == 1.00


def test_min_lot_round_up_only_when_worst_case_dd_passes():
    cfg = BotConfig()
    cfg.drawdown_limits.daily.max_dd_pct = 3.0
    cfg.sizing.round_up_to_min_lot_if_dd_ok = True
    rm = RiskManager(cfg)
    now = pd.Timestamp("2026-06-15 10:00:00", tz="UTC")

    # Tiny $100 account: raw lots < 0.01; 0.01 lot with $50 SL move = $50 risk = 50% DD -> MUST BE REJECTED
    acc_tiny = _acc(100.0, 100.0)
    rm.sync_account(acc_tiny, now, 0)
    dec_bad = rm.size_and_validate_entry(_sig(), 2500.0, _spec(), acc_tiny, 1.0, [], {"XAUUSD": _spec()}, {"XAUUSD": "XAUUSD"})
    assert dec_bad.approved is False
    assert "Worst-case DD breach" in dec_bad.reason

    # $10,000 account with very small target risk ($10) -> raw lots < 0.01 -> rounds up to 0.01 ($50 risk + $25 buf = 0.75% < 3%) -> APPROVED
    rm2 = RiskManager(cfg)
    acc_10k = _acc(10000.0, 10000.0)
    rm2.sync_account(acc_10k, now, 0)
    dec_ok = rm2.size_and_validate_entry(_sig(risk_10k=10.0), 2500.0, _spec(), acc_10k, 1.0, [], {"XAUUSD": _spec()}, {"XAUUSD": "XAUUSD"})
    assert dec_ok.approved is True
    assert dec_ok.rounded_up_to_min is True
    assert dec_ok.lots == 0.01


def test_hard_lock_file_persistence(tmp_path: Path):
    lm = HardLockManager(tmp_path / "locks")
    assert not lm.is_locked()
    lp = lm.engage_hard_lock("all_time", 12.4, 12.0, 8800.0, 8760.0, "flatten_all")
    assert lp.exists()
    assert lm.is_locked()
    data = lm.read_lock()
    assert data["window"] == "all_time"
    assert "sha256" in data


def test_position_modes_cooldown_and_virtual_netting():
    cfg = BotConfig()
    cfg.position_rules.symbol_cooldown = 2  # 2 hours
    pm = PositionModeManager(cfg.position_rules, configured_mode="auto", magic_base=6100)
    assert pm.resolve_account_mode(_acc(hedging=True)) == "hedging"
    assert pm.resolve_account_mode(_acc(hedging=False)) == "netting"

    t0 = pd.Timestamp("2026-06-15 10:00:00", tz="UTC")
    s1 = _sig(sleeve="D90_1_Gold_BO_H14", offset=5)
    s2 = _sig(sleeve="IBS_L_XAUUSD_1d", offset=11)
    pm.record_entry(s1, t0)

    ok_1h, _ = pm.can_open_signal(s2, t0 + pd.Timedelta(hours=1), [], {"XAUUSD": "XAUUSD"})
    assert ok_1h is False  # Blocked by 2h cooldown
    ok_3h, _ = pm.can_open_signal(s2, t0 + pd.Timedelta(hours=3), [], {"XAUUSD": "XAUUSD"})
    assert ok_3h is True

    # Test virtual netting SL exit
    pm.virtual_positions["v1"] = VirtualSleevePosition(
        "v1", "D90_1_Gold_BO_H14", 6105, "XAUUSD", "XAUUSD", 1, 0.05, 2500.0, 2450.0, None, t0, None
    )
    exits = pm.check_virtual_exits("XAUUSD", bid=2449.0, ask=2449.5, now_utc=t0 + pd.Timedelta(hours=1))
    assert len(exits) == 1 and exits[0][1] == "virtual_sl"

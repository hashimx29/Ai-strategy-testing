"""Tests for 4-stage multi-broker SymbolResolver and MT5 retcode + keyword ErrorClassifier."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

BOT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BOT_ROOT))

from src.error_classifier import ErrorAction, classify_mt5_error
from src.mt5_gateway import SYMBOL_TRADE_MODE_FULL, SymbolSpec, TickSnapshot
from src.symbol_resolver import SymbolResolutionError, SymbolResolver


class _SymMockGW:
    def __init__(self, specs: list[SymbolSpec], ticks: dict[str, float]):
        self._specs = specs
        self._ticks = ticks

    def list_symbols(self):
        return self._specs

    def ensure_symbol_selected(self, s):
        return True

    def get_tick(self, s):
        if s not in self._ticks:
            return None
        b = self._ticks[s]
        return TickSnapshot(s, pd.Timestamp.now(tz="UTC"), b, b + 0.01)


def _spec(name: str, desc: str = "") -> SymbolSpec:
    return SymbolSpec(
        broker_symbol=name, description=desc, digits=2, point=0.01,
        trade_contract_size=1.0, trade_tick_value=0.01, trade_tick_size=0.01,
        volume_min=0.01, volume_max=100.0, volume_step=0.01,
        stops_level=10, freeze_level=5, filling_mode=3,
        trade_mode=SYMBOL_TRADE_MODE_FULL, currency_profit="USD", currency_base="USD",
    )


def test_symbol_resolver_multi_broker_suffixes():
    specs = [
        _spec("EURUSD.r", "Euro vs US Dollar"),
        _spec("USDJPY.r", "US Dollar vs Japanese Yen"),
        _spec("USTEC.r", "US Tech 100 Cash"),
        _spec("GOLD.r", "Spot Gold vs USD"),
        _spec("XAUEUR.r", "Gold vs Euro"),
        _spec("US30Cash.r", "Dow Jones 30"),
        _spec("USOIL.r", "WTI Crude Oil"),
        _spec("UKOIL.r", "Brent Crude Oil"),
    ]
    ticks = {
        "USDJPY.r": 152.5, "USTEC.r": 21500.0, "GOLD.r": 2750.0,
        "US30Cash.r": 43000.0, "UKOIL.r": 74.5,
    }
    res = SymbolResolver(BOT_ROOT / "config" / "symbol_aliases.yaml").resolve_all(_SymMockGW(specs, ticks))
    assert res["USDJPY"].broker_symbol == "USDJPY.r"
    assert res["US100"].broker_symbol == "USTEC.r"
    assert res["XAUUSD"].broker_symbol == "GOLD.r"
    assert res["US30"].broker_symbol == "US30Cash.r"
    assert res["BRENT"].broker_symbol == "UKOIL.r"
    assert all(r.sanity_ok for r in res.values())


def test_symbol_resolver_rejects_wti_for_brent():
    specs = [_spec("USDJPY"), _spec("NAS100"), _spec("XAUUSD"), _spec("US30"), _spec("USOIL", "WTI West Texas Crude")]
    with pytest.raises(SymbolResolutionError):
        SymbolResolver(BOT_ROOT / "config" / "symbol_aliases.yaml").resolve_all(_SymMockGW(specs, {}))


def test_error_classifier_retcodes_and_mutated_keywords():
    assert classify_mt5_error(10030, "Unsupported filling").action == ErrorAction.CYCLE_FILLING_MODE
    assert classify_mt5_error(10014, "Invalid volume").action == ErrorAction.FIX_VOLUME_MIN_OR_STEP
    assert classify_mt5_error(10016, "Invalid stops").action == ErrorAction.FIX_STOPS_LEVEL
    assert classify_mt5_error(10012, "Timeout").action == ErrorAction.CHECK_IDEMPOTENCY_AND_RETRY
    assert classify_mt5_error(10027, "Client disables AT").action == ErrorAction.ABORT_AUTOTRADING_OFF
    # Mutated / unknown retcode keyword extraction
    assert classify_mt5_error(-1, "Order rejected: minimum lot size not met").action == ErrorAction.FIX_VOLUME_MIN_OR_STEP
    assert classify_mt5_error(0, "Broker error: SL too close to freeze level").action == ErrorAction.FIX_STOPS_LEVEL
    assert classify_mt5_error(-99, "IOC fill mode unsupported on this instrument").action == ErrorAction.CYCLE_FILLING_MODE
    assert classify_mt5_error(-99, "Trade context busy / timed out").action == ErrorAction.CHECK_IDEMPOTENCY_AND_RETRY
    assert classify_mt5_error(-99, "Insufficient margin to open trade").action == ErrorAction.ABORT_NO_MONEY

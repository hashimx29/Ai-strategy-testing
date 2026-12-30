"""Comprehensive MT5 Return-Code & Keyword-Based Error Classifier for Self-Healing Execution.

Handles 35+ official MetaTrader 5 TRADE_RETCODE_* codes AND falls back to regex/keyword
extraction on broker-custom or mutated error text so the bot can automatically recover
from volume, stop-level, filling-mode, requote, price-change, and transient network errors.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class ErrorAction(str, Enum):
    SUCCESS = "SUCCESS"
    RETRY_REFRESH_PRICE = "RETRY_REFRESH_PRICE"
    CHECK_IDEMPOTENCY_AND_RETRY = "CHECK_IDEMPOTENCY_AND_RETRY"
    FIX_VOLUME_MIN_OR_STEP = "FIX_VOLUME_MIN_OR_STEP"
    FIX_STOPS_LEVEL = "FIX_STOPS_LEVEL"
    CYCLE_FILLING_MODE = "CYCLE_FILLING_MODE"
    ABORT_NO_MONEY = "ABORT_NO_MONEY"
    ABORT_MARKET_CLOSED = "ABORT_MARKET_CLOSED"
    ABORT_AUTOTRADING_OFF = "ABORT_AUTOTRADING_OFF"
    ABORT_FATAL = "ABORT_FATAL"


@dataclass(frozen=True)
class ClassifiedError:
    retcode: int
    category: str
    action: ErrorAction
    retryable: bool
    summary: str


# Official MetaTrader 5 Trade Server Return Codes (10004 .. 10046)
RETCODE_TABLE: dict[int, tuple[str, ErrorAction, bool, str]] = {
    10004: ("REQUOTE", ErrorAction.RETRY_REFRESH_PRICE, True, "Broker requote"),
    10006: ("REJECT", ErrorAction.RETRY_REFRESH_PRICE, True, "Request rejected by server"),
    10007: ("CANCEL", ErrorAction.ABORT_FATAL, False, "Request canceled by trader"),
    10008: ("PLACED", ErrorAction.SUCCESS, False, "Order placed"),
    10009: ("DONE", ErrorAction.SUCCESS, False, "Request completed"),
    10010: ("DONE_PARTIAL", ErrorAction.SUCCESS, False, "Only part of request completed"),
    10011: ("ERROR", ErrorAction.CHECK_IDEMPOTENCY_AND_RETRY, True, "Request processing error"),
    10012: ("TIMEOUT", ErrorAction.CHECK_IDEMPOTENCY_AND_RETRY, True, "Request canceled by timeout"),
    10013: ("INVALID", ErrorAction.ABORT_FATAL, False, "Invalid request structure"),
    10014: ("INVALID_VOLUME", ErrorAction.FIX_VOLUME_MIN_OR_STEP, True, "Invalid volume in request"),
    10015: ("INVALID_PRICE", ErrorAction.RETRY_REFRESH_PRICE, True, "Invalid price in request"),
    10016: ("INVALID_STOPS", ErrorAction.FIX_STOPS_LEVEL, True, "Invalid SL/TP stops level"),
    10017: ("TRADE_DISABLED", ErrorAction.ABORT_FATAL, False, "Trading disabled on symbol/account"),
    10018: ("MARKET_CLOSED", ErrorAction.ABORT_MARKET_CLOSED, False, "Market is closed"),
    10019: ("NO_MONEY", ErrorAction.ABORT_NO_MONEY, False, "Insufficient free margin / money"),
    10020: ("PRICE_CHANGED", ErrorAction.RETRY_REFRESH_PRICE, True, "Prices changed"),
    10021: ("PRICE_OFF", ErrorAction.RETRY_REFRESH_PRICE, True, "No quotes (off quotes) to process request"),
    10022: ("INVALID_EXPIRATION", ErrorAction.ABORT_FATAL, False, "Invalid order expiration date"),
    10023: ("ORDER_CHANGED", ErrorAction.CHECK_IDEMPOTENCY_AND_RETRY, True, "Order state changed"),
    10024: ("TOO_MANY_REQUESTS", ErrorAction.CHECK_IDEMPOTENCY_AND_RETRY, True, "Too frequent requests (rate limit)"),
    10025: ("NO_CHANGES", ErrorAction.SUCCESS, False, "No changes in request"),
    10026: ("SERVER_DISABLES_AT", ErrorAction.ABORT_AUTOTRADING_OFF, False, "Autotrading disabled by server"),
    10027: ("CLIENT_DISABLES_AT", ErrorAction.ABORT_AUTOTRADING_OFF, False, "Autotrading disabled by client terminal"),
    10028: ("LOCKED", ErrorAction.CHECK_IDEMPOTENCY_AND_RETRY, True, "Request locked for processing"),
    10029: ("FROZEN", ErrorAction.FIX_STOPS_LEVEL, True, "Order/position frozen near market"),
    10030: ("INVALID_FILL", ErrorAction.CYCLE_FILLING_MODE, True, "Unsupported order filling mode"),
    10031: ("CONNECTION", ErrorAction.CHECK_IDEMPOTENCY_AND_RETRY, True, "No connection with trade server"),
    10032: ("ONLY_REAL", ErrorAction.ABORT_FATAL, False, "Allowed only for live accounts"),
    10033: ("LIMIT_ORDERS", ErrorAction.ABORT_FATAL, False, "Pending order limit reached"),
    10034: ("LIMIT_VOLUME", ErrorAction.FIX_VOLUME_MIN_OR_STEP, True, "Symbol volume limit reached"),
    10035: ("INVALID_ORDER", ErrorAction.ABORT_FATAL, False, "Incorrect or prohibited order type"),
    10036: ("POSITION_CLOSED", ErrorAction.SUCCESS, False, "Position already closed"),
    10038: ("INVALID_CLOSE_VOLUME", ErrorAction.FIX_VOLUME_MIN_OR_STEP, True, "Close volume exceeds position volume"),
    10039: ("CLOSE_ORDER_EXIST", ErrorAction.SUCCESS, False, "Close order already exists"),
    10040: ("LIMIT_POSITIONS", ErrorAction.ABORT_FATAL, False, "Max open positions limit reached"),
    10041: ("REJECT_CANCEL", ErrorAction.ABORT_FATAL, False, "Pending order activation rejected"),
    10042: ("LONG_ONLY", ErrorAction.ABORT_FATAL, False, "Only long positions allowed"),
    10043: ("SHORT_ONLY", ErrorAction.ABORT_FATAL, False, "Only short positions allowed"),
    10044: ("CLOSE_ONLY", ErrorAction.ABORT_FATAL, False, "Only position closing allowed"),
    10045: ("FIFO_CLOSE", ErrorAction.ABORT_FATAL, False, "FIFO close rule violation"),
    10046: ("HEDGE_PROHIBITED", ErrorAction.ABORT_FATAL, False, "Hedging prohibited on account"),
}

# Keyword / regex fallback rules when retcode is unknown (-1, 0, custom) or broker wraps text
KEYWORD_RULES: list[tuple[re.Pattern[str], str, ErrorAction, bool, str]] = [
    (re.compile(r"fill(ing)?\s*mode|unsupported\s*fill|ioc|fok", re.I), "KW_FILLING", ErrorAction.CYCLE_FILLING_MODE, True, "Filling mode rejected"),
    (re.compile(r"min(imum)?\s*(lot|vol)|invalid\s*vol|vol(ume)?\s*(step|too\s*small|too\s*low|limit)", re.I), "KW_VOLUME", ErrorAction.FIX_VOLUME_MIN_OR_STEP, True, "Volume/lot constraint"),
    (re.compile(r"invalid\s*stop|stop\s*level|freeze\s*level|sl\s*too\s*close|tp\s*too\s*close|frozen", re.I), "KW_STOPS", ErrorAction.FIX_STOPS_LEVEL, True, "Stops/freeze distance violation"),
    (re.compile(r"requote|off\s*quotes|price\s*changed|invalid\s*price|slippage|no\s*quotes", re.I), "KW_PRICE", ErrorAction.RETRY_REFRESH_PRICE, True, "Price/quote moved"),
    (re.compile(r"timeout|timed\s*out|no\s*connection|disconnect|network|busy|too\s*many\s*request|context\s*busy|ipc", re.I), "KW_NETWORK", ErrorAction.CHECK_IDEMPOTENCY_AND_RETRY, True, "Transient network/IPC error"),
    (re.compile(r"not\s*enough\s*money|insufficient\s*(margin|fund|balance)|no\s*money", re.I), "KW_MONEY", ErrorAction.ABORT_NO_MONEY, False, "Insufficient margin"),
    (re.compile(r"market\s*(is\s*)?closed|trading\s*session|off\s*hours", re.I), "KW_CLOSED", ErrorAction.ABORT_MARKET_CLOSED, False, "Market closed"),
    (re.compile(r"auto\s*trad(ing|e)\s*disabled|algo\s*trad(ing|e)\s*disabled", re.I), "KW_AUTOTRADE", ErrorAction.ABORT_AUTOTRADING_OFF, False, "Algo trading disabled"),
]


def classify_mt5_error(retcode: int, comment: str = "", raw_error: str = "") -> ClassifiedError:
    """Classify an MT5 order_check/order_send result by retcode first, then keyword extraction."""
    if retcode in RETCODE_TABLE:
        cat, act, retry, desc = RETCODE_TABLE[retcode]
        return ClassifiedError(retcode, cat, act, retry, f"{desc} (retcode={retcode}, {comment})")

    combined = f"{comment} {raw_error}".strip()
    for pat, cat, act, retry, desc in KEYWORD_RULES:
        if pat.search(combined):
            return ClassifiedError(retcode, cat, act, retry, f"{desc} [keyword match: {combined[:120]}]")

    return ClassifiedError(retcode, "UNKNOWN", ErrorAction.ABORT_FATAL, False, f"Unclassified error (retcode={retcode}): {combined[:120]}")

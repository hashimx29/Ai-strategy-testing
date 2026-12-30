"""Attach-only MetaTrader 5 IPC gateway with clean interface for live & mock testing.

Zero passwords are stored on disk: connects to an already-open, logged-in MT5 terminal.
Also handles automatic broker-server-to-UTC clock offset calibration and reconnects.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Protocol

import numpy as np
import pandas as pd

try:
    import MetaTrader5 as mt5  # type: ignore
except ImportError:
    mt5 = None  # Linux/CI environment; MockMT5Gateway is used for tests


# Official MT5 constants mirrored so cross-platform unit tests never depend on MetaTrader5 wheel
TRADE_ACTION_DEAL = 1
TRADE_ACTION_SLTP = 6
ORDER_TYPE_BUY = 0
ORDER_TYPE_SELL = 1
ORDER_TIME_GTC = 0
ORDER_FILLING_FOK = 0
ORDER_FILLING_IOC = 1
ORDER_FILLING_RETURN = 2
SYMBOL_TRADE_MODE_FULL = 4
ACCOUNT_TRADE_MODE_DEMO = 0
ACCOUNT_TRADE_MODE_REAL = 2
ACCOUNT_MARGIN_MODE_RETAIL_NETTING = 0
ACCOUNT_MARGIN_MODE_EXCHANGE = 1
ACCOUNT_MARGIN_MODE_RETAIL_HEDGING = 2
TRADE_RETCODE_DONE = 10009
TRADE_RETCODE_DONE_PARTIAL = 10010
DEAL_TYPE_BALANCE = 2


@dataclass(frozen=True)
class AccountSnapshot:
    login: int
    server: str
    currency: str
    balance: float
    equity: float
    profit: float
    margin_free: float
    trade_mode: int       # 0=demo, 2=real
    margin_mode: int      # 0=netting, 2=hedging
    leverage: int
    is_cent: bool

    @property
    def is_hedging(self) -> bool:
        return self.margin_mode == ACCOUNT_MARGIN_MODE_RETAIL_HEDGING

    @property
    def is_demo(self) -> bool:
        return self.trade_mode == ACCOUNT_TRADE_MODE_DEMO

    @property
    def account_key(self) -> str:
        return f"{self.login}@{self.server}"


@dataclass(frozen=True)
class SymbolSpec:
    broker_symbol: str
    description: str
    digits: int
    point: float
    trade_contract_size: float
    trade_tick_value: float
    trade_tick_size: float
    volume_min: float
    volume_max: float
    volume_step: float
    stops_level: int
    freeze_level: int
    filling_mode: int     # bitmask: 1=FOK, 2=IOC, 4=BOC
    trade_mode: int
    currency_profit: str
    currency_base: str

    def supported_filling_modes(self) -> list[int]:
        """Return ordered list of MT5 ORDER_FILLING_* modes supported by this symbol."""
        modes: list[int] = []
        if self.filling_mode & 2:
            modes.append(ORDER_FILLING_IOC)
        if self.filling_mode & 1:
            modes.append(ORDER_FILLING_FOK)
        modes.append(ORDER_FILLING_RETURN)
        return modes


@dataclass(frozen=True)
class TickSnapshot:
    symbol: str
    time_utc: pd.Timestamp
    bid: float
    ask: float

    @property
    def spread(self) -> float:
        return max(0.0, self.ask - self.bid)


@dataclass(frozen=True)
class PositionSnapshot:
    ticket: int
    symbol: str
    magic: int
    direction: int       # +1 buy, -1 sell
    volume: float
    price_open: float
    price_current: float
    sl: float
    tp: float
    profit: float
    swap: float
    time_open_utc: pd.Timestamp
    comment: str


@dataclass(frozen=True)
class DealSnapshot:
    ticket: int
    order: int
    position_id: int
    symbol: str
    magic: int
    entry: int           # 0=IN, 1=OUT, 2=INOUT
    direction: int       # +1 buy, -1 sell
    volume: float
    price: float
    profit: float
    commission: float
    swap: float
    time_utc: pd.Timestamp
    comment: str
    deal_type: int = 0   # 0=BUY, 1=SELL, 2=BALANCE (deposit/withdrawal), etc.


@dataclass(frozen=True)
class OrderResult:
    retcode: int
    comment: str
    order: int = 0
    deal: int = 0
    volume: float = 0.0
    price: float = 0.0
    raw_error: str = ""

    @property
    def ok(self) -> bool:
        return self.retcode in (TRADE_RETCODE_DONE, TRADE_RETCODE_DONE_PARTIAL)


class MT5GatewayProtocol(Protocol):
    """Protocol implemented by both LiveMT5Gateway and MockMT5Gateway."""

    def connect(self) -> bool: ...
    def shutdown(self) -> None: ...
    def is_connected(self) -> bool: ...
    def server_utc_offset_sec(self) -> int: ...
    def account_info(self) -> AccountSnapshot: ...
    def list_symbols(self) -> list[SymbolSpec]: ...
    def symbol_info(self, broker_symbol: str) -> SymbolSpec | None: ...
    def ensure_symbol_selected(self, broker_symbol: str) -> bool: ...
    def get_tick(self, broker_symbol: str) -> TickSnapshot | None: ...
    def copy_rates_from_pos(self, broker_symbol: str, tf_min: int, count: int) -> pd.DataFrame: ...
    def positions_get(self, symbol: str | None = None) -> list[PositionSnapshot]: ...
    def history_deals_get(self, start_utc: datetime, end_utc: datetime) -> list[DealSnapshot]: ...
    def order_check(self, request: dict[str, Any]) -> OrderResult: ...
    def order_send(self, request: dict[str, Any]) -> OrderResult: ...


def _is_cent_currency(currency: str) -> bool:
    c = (currency or "").strip().upper()
    return c in ("USC", "USCENT", "EUC", "GBC", "CENT", "CENTS")


class LiveMT5Gateway:
    """Production MetaTrader 5 IPC wrapper (attach-only, zero credentials stored)."""

    TF_MAP = {
        1: "TIMEFRAME_M1",
        5: "TIMEFRAME_M5",
        15: "TIMEFRAME_M15",
        30: "TIMEFRAME_M30",
        60: "TIMEFRAME_H1",
        120: "TIMEFRAME_H2",
        240: "TIMEFRAME_H4",
        1440: "TIMEFRAME_D1",
    }

    def __init__(self, terminal_path: str = ""):
        self._terminal_path = terminal_path
        self._connected = False
        self._utc_offset_sec: int = 0
        self._last_latency_ms: float = 0.0

    @property
    def last_latency_ms(self) -> float:
        return self._last_latency_ms

    def connect(self) -> bool:
        if mt5 is None:
            raise RuntimeError("MetaTrader5 package is not installed (Windows Python 3.11+ required).")
        ok = mt5.initialize(path=self._terminal_path) if self._terminal_path else mt5.initialize()
        if not ok:
            self._connected = False
            return False
        ti = mt5.terminal_info()
        ai = mt5.account_info()
        if ti is None or ai is None:
            self._connected = False
            return False
        self._connected = True
        self._calibrate_utc_offset()
        return True

    def shutdown(self) -> None:
        if mt5 is not None and self._connected:
            mt5.shutdown()
        self._connected = False

    def is_connected(self) -> bool:
        if mt5 is None or not self._connected:
            return False
        t0 = time.perf_counter()
        ti = mt5.terminal_info()
        self._last_latency_ms = (time.perf_counter() - t0) * 1000.0
        return bool(ti is not None and getattr(ti, "connected", False))

    def calibrate_utc_offset(self, preferred_symbols: list[str] | None = None) -> int:
        """Dynamically measure broker server UTC offset directly from MT5 live quotes.

        - Prefers the bot's own resolved active symbols (USDJPY, XAUUSD, US100, US30, BRENT).
        - Takes the median of all fresh ticks within +-14h of system UTC, rounded to 15 min.
        - Automatically tracks broker DST shifts (e.g. UTC+2 <-> UTC+3) when called periodically.
        - Never assumes a hardcoded broker timezone and rejects stale/delisted symbols.
        """
        if mt5 is None:
            return self._utc_offset_sec
        now_utc = time.time()
        max_offset_sec = 14 * 3600
        diffs: list[float] = []

        # Pass 1: Check preferred active symbols first
        candidates: list[str] = list(preferred_symbols or [])
        if not candidates:
            candidates = [s.name for s in (mt5.symbols_get() or [])]

        for name in candidates:
            tick = mt5.symbol_info_tick(name)
            if tick is not None and tick.time > 0:
                raw_diff = float(tick.time) - now_utc
                if abs(raw_diff) <= max_offset_sec:
                    diffs.append(raw_diff)
                    if len(diffs) >= 5 and not preferred_symbols:
                        break

        # Pass 2: Fallback to latest M1 bar open time if ticks are temporarily quiet
        if not diffs and preferred_symbols:
            for name in preferred_symbols:
                rates = mt5.copy_rates_from_pos(name, mt5.TIMEFRAME_M1, 0, 1)
                if rates is not None and len(rates) > 0:
                    raw_diff = float(rates[0]["time"]) - now_utc
                    if abs(raw_diff) <= max_offset_sec:
                        diffs.append(raw_diff)

        if diffs:
            med_diff = float(np.median(diffs))
            self._utc_offset_sec = int(round(med_diff / 900.0) * 900)
        return self._utc_offset_sec

    def _calibrate_utc_offset(self) -> None:
        self.calibrate_utc_offset(preferred_symbols=None)

    def server_utc_offset_sec(self) -> int:
        return self._utc_offset_sec

    def _server_ts_to_utc(self, ts_sec: float) -> pd.Timestamp:
        return pd.Timestamp(ts_sec - self._utc_offset_sec, unit="s", tz="UTC")

    def account_info(self) -> AccountSnapshot:
        ai = mt5.account_info()
        if ai is None:
            raise ConnectionError(f"MT5 account_info() failed: {mt5.last_error()}")
        return AccountSnapshot(
            login=int(ai.login),
            server=str(ai.server),
            currency=str(ai.currency),
            balance=float(ai.balance),
            equity=float(ai.equity),
            profit=float(ai.profit),
            margin_free=float(ai.margin_free),
            trade_mode=int(ai.trade_mode),
            margin_mode=int(ai.margin_mode),
            leverage=int(ai.leverage),
            is_cent=_is_cent_currency(str(ai.currency)),
        )

    @staticmethod
    def _to_symbol_spec(s: Any) -> SymbolSpec:
        return SymbolSpec(
            broker_symbol=str(s.name),
            description=str(getattr(s, "description", "")),
            digits=int(s.digits),
            point=float(s.point),
            trade_contract_size=float(s.trade_contract_size),
            trade_tick_value=float(s.trade_tick_value),
            trade_tick_size=float(s.trade_tick_size),
            volume_min=float(s.volume_min),
            volume_max=float(s.volume_max),
            volume_step=float(s.volume_step),
            stops_level=int(getattr(s, "trade_stops_level", 0)),
            freeze_level=int(getattr(s, "trade_freeze_level", 0)),
            filling_mode=int(getattr(s, "filling_mode", 0)),
            trade_mode=int(getattr(s, "trade_mode", 0)),
            currency_profit=str(getattr(s, "currency_profit", "")),
            currency_base=str(getattr(s, "currency_base", "")),
        )

    def list_symbols(self) -> list[SymbolSpec]:
        syms = mt5.symbols_get() or []
        return [self._to_symbol_spec(s) for s in syms]

    def symbol_info(self, broker_symbol: str) -> SymbolSpec | None:
        s = mt5.symbol_info(broker_symbol)
        return self._to_symbol_spec(s) if s is not None else None

    def ensure_symbol_selected(self, broker_symbol: str) -> bool:
        return bool(mt5.symbol_select(broker_symbol, True))

    def get_tick(self, broker_symbol: str) -> TickSnapshot | None:
        t = mt5.symbol_info_tick(broker_symbol)
        if t is None or t.bid <= 0 or t.ask <= 0:
            return None
        return TickSnapshot(
            symbol=broker_symbol,
            time_utc=self._server_ts_to_utc(float(t.time)),
            bid=float(t.bid),
            ask=float(t.ask),
        )

    def copy_rates_from_pos(self, broker_symbol: str, tf_min: int, count: int) -> pd.DataFrame:
        tf_attr = self.TF_MAP.get(tf_min)
        if tf_attr is None:
            raise ValueError(f"Unsupported MT5 timeframe: {tf_min}m")
        tf_const = getattr(mt5, tf_attr)
        rates = mt5.copy_rates_from_pos(broker_symbol, tf_const, 0, int(count))
        if rates is None or len(rates) == 0:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume", "spread"])
        df = pd.DataFrame(rates)
        spec = self.symbol_info(broker_symbol)
        pt = spec.point if spec else 1e-5
        idx = pd.to_datetime(df["time"].astype(np.int64) - self._utc_offset_sec, unit="s", utc=True)
        out = pd.DataFrame(
            {
                "open": df["open"].astype(float).to_numpy(),
                "high": df["high"].astype(float).to_numpy(),
                "low": df["low"].astype(float).to_numpy(),
                "close": df["close"].astype(float).to_numpy(),
                "volume": df["tick_volume"].astype(float).to_numpy(),
                "spread": (df["spread"].astype(float) * pt).to_numpy(),
            },
            index=idx,
        )
        # Sanitize any inverted bars (high < low) just like audited CHAMPION_V6 backtest
        hi = out[["open", "high", "low", "close"]].max(axis=1)
        lo = out[["open", "high", "low", "close"]].min(axis=1)
        out["high"] = hi
        out["low"] = lo
        return out[~out.index.duplicated(keep="last")].sort_index()

    def positions_get(self, symbol: str | None = None) -> list[PositionSnapshot]:
        raw = mt5.positions_get(symbol=symbol) if symbol else mt5.positions_get()
        if not raw:
            return []
        out: list[PositionSnapshot] = []
        for p in raw:
            out.append(
                PositionSnapshot(
                    ticket=int(p.ticket),
                    symbol=str(p.symbol),
                    magic=int(p.magic),
                    direction=1 if int(p.type) == ORDER_TYPE_BUY else -1,
                    volume=float(p.volume),
                    price_open=float(p.price_open),
                    price_current=float(p.price_current),
                    sl=float(p.sl),
                    tp=float(p.tp),
                    profit=float(p.profit),
                    swap=float(getattr(p, "swap", 0.0)),
                    time_open_utc=self._server_ts_to_utc(float(p.time)),
                    comment=str(getattr(p, "comment", "")),
                )
            )
        return out

    def history_deals_get(self, start_utc: datetime, end_utc: datetime) -> list[DealSnapshot]:
        s_srv = datetime.fromtimestamp(start_utc.timestamp() + self._utc_offset_sec, tz=timezone.utc)
        e_srv = datetime.fromtimestamp(end_utc.timestamp() + self._utc_offset_sec, tz=timezone.utc)
        raw = mt5.history_deals_get(s_srv, e_srv)
        if not raw:
            return []
        out: list[DealSnapshot] = []
        for d in raw:
            out.append(
                DealSnapshot(
                    ticket=int(d.ticket),
                    order=int(d.order),
                    position_id=int(d.position_id),
                    symbol=str(d.symbol),
                    magic=int(d.magic),
                    entry=int(d.entry),
                    direction=1 if int(d.type) == ORDER_TYPE_BUY else -1,
                    volume=float(d.volume),
                    price=float(d.price),
                    profit=float(d.profit),
                    commission=float(getattr(d, "commission", 0.0)),
                    swap=float(getattr(d, "swap", 0.0)),
                    time_utc=self._server_ts_to_utc(float(d.time)),
                    comment=str(getattr(d, "comment", "")),
                    deal_type=int(getattr(d, "type", 0)),
                )
            )
        return out

    def order_check(self, request: dict[str, Any]) -> OrderResult:
        res = mt5.order_check(request)
        if res is None:
            return OrderResult(retcode=-1, comment="order_check returned None", raw_error=str(mt5.last_error()))
        return OrderResult(
            retcode=int(res.retcode),
            comment=str(getattr(res, "comment", "")),
            volume=float(getattr(res, "volume", 0.0)),
            price=float(getattr(res, "price", 0.0)),
        )

    def order_send(self, request: dict[str, Any]) -> OrderResult:
        res = mt5.order_send(request)
        if res is None:
            return OrderResult(retcode=-1, comment="order_send returned None", raw_error=str(mt5.last_error()))
        return OrderResult(
            retcode=int(res.retcode),
            comment=str(getattr(res, "comment", "")),
            order=int(getattr(res, "order", 0)),
            deal=int(getattr(res, "deal", 0)),
            volume=float(getattr(res, "volume", 0.0)),
            price=float(getattr(res, "price", 0.0)),
        )

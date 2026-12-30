"""Tests for 4-layer SignalGuard, Self-Healing Idempotent ExecutionEngine, and Atomic Storage/Backups."""

from __future__ import annotations

import csv
import sys
import zipfile
from pathlib import Path

import pandas as pd

BOT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BOT_ROOT))

from src.config_schema import BotConfig
from src.execution_engine import ExecutionEngine
from src.mt5_gateway import (
    ACCOUNT_MARGIN_MODE_RETAIL_HEDGING,
    ACCOUNT_TRADE_MODE_DEMO,
    ACCOUNT_TRADE_MODE_REAL,
    AccountSnapshot,
    OrderResult,
    PositionSnapshot,
    SYMBOL_TRADE_MODE_FULL,
    SymbolSpec,
    TickSnapshot,
)
from src.signal_guard import SignalGuard
from src.sleeves.base import SleeveSignal
from src.storage import TRADE_CSV_COLUMNS, TradeStorage


class _FaultyMockGW:
    def __init__(self, send_seq: list[OrderResult], is_demo: bool = True, existing_after_timeout: bool = False):
        self.send_seq = list(send_seq)
        self.is_demo = is_demo
        self.existing_after_timeout = existing_after_timeout
        self.sent_requests: list[dict] = []
        self._positions: list[PositionSnapshot] = []

    def account_info(self):
        return AccountSnapshot(1, "Srv", "USD", 10000, 10000, 0, 10000,
                               ACCOUNT_TRADE_MODE_DEMO if self.is_demo else ACCOUNT_TRADE_MODE_REAL,
                               ACCOUNT_MARGIN_MODE_RETAIL_HEDGING, 100, False)

    def get_tick(self, sym):
        return TickSnapshot(sym, pd.Timestamp.now(tz="UTC"), 2500.0, 2500.4)

    def order_check(self, req):
        return OrderResult(retcode=0, comment="OK")

    def order_send(self, req):
        self.sent_requests.append(dict(req))
        res = self.send_seq.pop(0)
        if res.retcode == 10012 and self.existing_after_timeout:
            self._positions.append(
                PositionSnapshot(
                    ticket=777001, symbol=req["symbol"], magic=req["magic"], direction=1,
                    volume=req["volume"], price_open=req["price"], price_current=req["price"],
                    sl=req.get("sl", 0.0), tp=req.get("tp", 0.0), profit=0.0, swap=0.0,
                    time_open_utc=pd.Timestamp.now(tz="UTC"), comment=req["comment"],
                )
            )
        return res

    def positions_get(self, symbol=None):
        return list(self._positions)

    def history_deals_get(self, s, e):
        return []


def _spec():
    return SymbolSpec(
        "XAUUSD", "Gold", 2, 0.01, 100.0, 1.0, 0.01, 0.01, 100.0, 0.01,
        10, 5, 3, SYMBOL_TRADE_MODE_FULL, "USD", "XAU",
    )


def test_signal_guard_blocks_prestartup_stale_drift_and_rollover():
    cfg = BotConfig()
    boot = pd.Timestamp("2026-06-15 10:00:00", tz="UTC")
    sg = SignalGuard(cfg.signal_guards, startup_utc=boot)

    # Pre-startup bar -> blocked
    old_sig = SleeveSignal("D90_1_Gold_BO_H14", 5, "XAUUSD", 1, boot - pd.Timedelta(hours=5), boot - pd.Timedelta(hours=1),
                           2500.0, 2450.0, None, None, None, 41.2, "risk_usd", "swing", True)
    tick = TickSnapshot("XAUUSD", boot + pd.Timedelta(seconds=10), 2500.0, 2500.4)
    assert sg.check(old_sig, boot + pd.Timedelta(seconds=10), tick, lambda _: False).code == "PRE_STARTUP"

    # Fresh bar but 10 minutes old -> MISSED_STALE
    fresh_sig = SleeveSignal("D90_1_Gold_BO_H14", 5, "XAUUSD", 1, boot, boot + pd.Timedelta(minutes=1),
                             2500.0, 2450.0, None, None, None, 41.2, "risk_usd", "swing", True)
    t_late = boot + pd.Timedelta(minutes=10)
    assert sg.check(fresh_sig, t_late, TickSnapshot("XAUUSD", t_late, 2500.0, 2500.4), lambda _: False).code == "MISSED_STALE"

    # Price drifted > 25% of SL ($50 * 0.25 = $12.50 -> +$20 drift) -> MISSED_DRIFT
    t_now = boot + pd.Timedelta(minutes=2)
    assert sg.check(fresh_sig, t_now, TickSnapshot("XAUUSD", t_now, 2519.6, 2520.0), lambda _: False).code == "MISSED_DRIFT"

    # Rollover blackout 22:00 UTC -> ROLLOVER_BLACKOUT
    t_roll = pd.Timestamp("2026-06-15 22:00:00", tz="UTC")
    roll_sig = SleeveSignal("D90_1_Gold_BO_H14", 5, "XAUUSD", 1, t_roll - pd.Timedelta(hours=4), t_roll,
                            2500.0, 2450.0, None, None, None, 41.2, "risk_usd", "swing", True)
    assert sg.check(roll_sig, t_roll + pd.Timedelta(seconds=5), TickSnapshot("XAUUSD", t_roll + pd.Timedelta(seconds=5), 2500.0, 2500.4), lambda _: False).code == "ROLLOVER_BLACKOUT"


def test_execution_self_healing_and_idempotent_timeout():
    cfg = BotConfig()
    cfg.bot.mode = "demo"

    # 1. Cycles filling mode on 10030 and succeeds on attempt 2
    gw1 = _FaultyMockGW([OrderResult(10030, "Unsupported filling"), OrderResult(10009, "Done", order=111, deal=222, volume=0.05, price=2500.4)])
    out1 = ExecutionEngine(cfg, gw1, sleep_fn=lambda _: None).open_market_order("XAUUSD", 6105, 1, 0.05, 2450.0, None, _spec())
    assert out1.success and out1.attempts == 2
    assert gw1.sent_requests[0]["type_filling"] != gw1.sent_requests[1]["type_filling"]

    # 2. Timeout (10012) where server actually filled -> idempotency check recovers WITHOUT sending a 2nd order!
    gw2 = _FaultyMockGW([OrderResult(10012, "Timeout")], existing_after_timeout=True)
    out2 = ExecutionEngine(cfg, gw2, sleep_fn=lambda _: None).open_market_order("XAUUSD", 6105, 1, 0.05, 2450.0, None, _spec())
    assert out2.success and out2.mt5_ticket == 777001 and len(gw2.sent_requests) == 1

    # 3. Safety abort: DEMO mode refuses REAL account
    gw3 = _FaultyMockGW([OrderResult(10009, "Done")], is_demo=False)
    out3 = ExecutionEngine(cfg, gw3, sleep_fn=lambda _: None).open_market_order("XAUUSD", 6105, 1, 0.05, 2450.0, None, _spec())
    assert not out3.success and "SAFETY ABORT" in out3.message and len(gw3.sent_requests) == 0


def test_atomic_storage_csv_columns_and_zip_backup(tmp_path: Path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("bot:\n  mode: dry_run\n", encoding="utf-8")
    st = TradeStorage(tmp_path / "data", tmp_path / "backups", tmp_path / "logs", config_path=cfg_file)
    st.insert_open_trade({
        "internal_trade_id": "t001", "mt5_ticket": 55501, "mt5_deal_in": 99001, "mt5_deal_out": 0,
        "magic": 6105, "sleeve": "D90_1_Gold_BO_H14", "symbol_canonical": "XAUUSD", "symbol_broker": "XAUUSD.r",
        "direction": 1, "status": "OPEN", "entry_date_utc": "2026-06-15", "entry_time_utc": "08:00:05",
        "entry_price": 2500.4, "sl_price": 2450.0, "tp_price": None, "planned_rr": None,
        "lot_size": 0.05, "risk_pct": 0.41, "risk_usd_planned": 41.2, "regime_mult": 1.0, "loss_cut_mult": 1.0,
        "account_mode": "hedging",
    })
    st.close_trade("t001", 99002, "2026-06-16", "12:00:00", 2540.4, 200.0, -3.5, -1.2, 195.3, "time_exit", 10195.3)

    with open(st.csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert tuple(rows[0].keys()) == TRADE_CSV_COLUMNS
    assert rows[0]["mt5_ticket"] == "55501"
    assert rows[0]["status"] == "CLOSED"
    assert float(rows[0]["net_pnl_usd"]) == 195.3

    st.record_cashflow("99999@Demo", 70001, 1000.0, "USD", "2026-06-15T00:00:00+00:00", "deposit", 10000.0, 11000.0)
    zp = st.create_zip_backup("test_daily", keep_count=2)
    assert zp.exists()
    with zipfile.ZipFile(zp) as zf:
        names = set(zf.namelist())
        assert "data/trades.db" in names and "data/trades.csv" in names and "data/cashflows.csv" in names and "config/config.yaml" in names
    st.close()


def test_periodic_daily_refresh_and_netting_reload_on_restart(tmp_path: Path):
    from src.bot_main import ChampionV6Bot

    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = cfg_dir / "config.yaml"
    cfg_path.write_text("bot:\n  mode: dry_run\n  account_mode: netting\n", encoding="utf-8")

    bot = ChampionV6Bot(base_dir=tmp_path, config_path=cfg_path, gw=_FaultyMockGW([]))

    # 1. Daily refresh: 30s interval in 00:00-00:15 UTC rollover window, 300s midday
    t0 = pd.Timestamp("2026-06-15 00:00:01", tz="UTC")
    assert bot._should_refresh_daily(t0) is True
    bot._last_daily_refresh_utc = t0
    assert bot._should_refresh_daily(t0 + pd.Timedelta(seconds=10)) is False
    assert bot._should_refresh_daily(t0 + pd.Timedelta(seconds=31)) is True

    t_mid = pd.Timestamp("2026-06-15 12:00:00", tz="UTC")
    bot._last_daily_refresh_utc = t_mid
    assert bot._should_refresh_daily(t_mid + pd.Timedelta(seconds=60)) is False
    assert bot._should_refresh_daily(t_mid + pd.Timedelta(seconds=301)) is True

    # 2. Netting virtual positions reload cleanly from SQLite on restart
    bot.storage.insert_open_trade({
        "account": "99999@Demo",
        "internal_trade_id": "net_t001",
        "mt5_ticket": 88801,
        "mt5_deal_in": 88801,
        "mt5_deal_out": 0,
        "magic": 6105,
        "sleeve": "D90_1_Gold_BO_H14",
        "symbol_canonical": "XAUUSD",
        "symbol_broker": "XAUUSD",
        "direction": 1,
        "status": "OPEN",
        "entry_date_utc": "2026-06-15",
        "entry_time_utc": "08:00:05",
        "entry_price": 2500.4,
        "sl_price": 2450.0,
        "tp_price": None,
        "planned_rr": None,
        "lot_size": 0.05,
        "risk_pct": 0.41,
        "risk_usd_planned": 41.2,
        "regime_mult": 1.0,
        "loss_cut_mult": 1.0,
        "account_mode": "netting",
        "max_hold_exit_utc": "2026-06-17T16:00:00+00:00",
    })
    bot._account_mode = "netting"
    bot._reload_netting_virtual_positions("99999@Demo")
    assert "net_t001" in bot.pos_mgr.virtual_positions
    vp = bot.pos_mgr.virtual_positions["net_t001"]
    assert vp.sleeve == "D90_1_Gold_BO_H14" and vp.sl_price == 2450.0 and vp.volume == 0.05
    bot.storage.close()


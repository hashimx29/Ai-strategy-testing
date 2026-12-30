"""CHAMPION_V6 Live MetaTrader 5 Trading Bot — Main Orchestrator Loop."""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import time
from datetime import datetime, timedelta, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path

import pandas as pd
from rich.live import Live

from .config_schema import BotConfig, load_config
from .execution_engine import ExecutionEngine
from .lock_manager import HardLockManager
from .market_data import MarketDataCache
from .mt5_gateway import DEAL_TYPE_BALANCE, LiveMT5Gateway, MT5GatewayProtocol
from .position_mode import PositionModeManager, VirtualSleevePosition
from .regime_engine import LiveRegimeRiskEngine, compute_live_asset_regime
from .risk_manager import RiskManager, price_diff_to_account_value
from .signal_guard import SignalGuard
from .sleeves import scan_all_sleeves
from .sleeves.all_sleeves import calc_s003_green_reversal_level
from .storage import TradeStorage
from .symbol_resolver import SymbolResolver
from .terminal_ui import DashboardState, render_dashboard
from .time_utils import format_local_ts, format_offset_str, resolve_display_tz

HARD_LOCK_EXIT_CODE = 42


def setup_logging(logs_dir: Path, max_mb: int, max_files: int) -> logging.Logger:
    logs_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("champion_v6_bot")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fh = RotatingFileHandler(
        logs_dir / "bot.log", maxBytes=max_mb * 1024 * 1024, backupCount=max_files, encoding="utf-8"
    )
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(fh)
    return logger


class ChampionV6Bot:
    """Production orchestrator connecting MT5, 12 CHAMPION_V6 sleeves, RiskManager, Storage, and UI."""

    def __init__(self, base_dir: Path, config_path: Path, gw: MT5GatewayProtocol | None = None):
        self.base_dir = base_dir
        self.config_path = config_path
        self.cfg, self.config_hash = load_config(config_path)

        self.logs_dir = base_dir / "logs"
        self.data_dir = base_dir / "data"
        self.locks_dir = base_dir / "locks"
        self.backups_dir = base_dir / "backups"
        self.aliases_path = base_dir / "config" / "symbol_aliases.yaml"

        self.logger = setup_logging(self.logs_dir, self.cfg.storage.max_log_mb, self.cfg.storage.max_log_files)
        self.lock_mgr = HardLockManager(self.locks_dir)
        self.storage = TradeStorage(self.data_dir, self.backups_dir, self.logs_dir, config_path=config_path)
        self.gw: MT5GatewayProtocol = gw or LiveMT5Gateway(terminal_path=self.cfg.bot.mt5_terminal_path)

        saved_state = self.storage.load_state()
        # Automatic backup before applying a changed config.yaml
        prev_hash = saved_state.get("config_hash")
        if prev_hash and prev_hash != self.config_hash:
            bp = self.storage.create_zip_backup("config_change", keep_count=self.cfg.storage.backup_keep_count)
            self.logger.info("Config changed; created backup %s", bp.name)

        self.startup_utc = pd.Timestamp.now(tz="UTC")
        self._active_account_key: str = str(saved_state.get("active_account_key", ""))
        self._account_states: dict[str, dict] = dict(saved_state.get("account_states", {}))
        init_acct_state = self._account_states.get(self._active_account_key, {}) if self._active_account_key else {}
        self.risk_mgr = RiskManager(self.cfg, state=init_acct_state.get("risk_state", saved_state.get("risk_state")))
        self.regime_eng = LiveRegimeRiskEngine(
            initial_dd_tier_idx=int(init_acct_state.get("dd_tier_idx", saved_state.get("dd_tier_idx", -1)))
        )
        self.pos_mgr = PositionModeManager(
            self.cfg.position_rules, configured_mode=self.cfg.bot.account_mode, magic_base=self.cfg.bot.magic_base
        )
        self.sig_guard = SignalGuard(self.cfg.signal_guards, startup_utc=self.startup_utc)
        self.exec_eng = ExecutionEngine(self.cfg, self.gw)

        self.display_tz, self.display_tz_label = resolve_display_tz(self.cfg.bot.display_timezone)
        self.ui = DashboardState(
            mode=self.cfg.bot.mode,
            balance_mode=self.cfg.sizing.balance_mode,
            display_tz=self.display_tz,
            display_tz_label=self.display_tz_label,
        )
        self._stop_requested = False
        self._last_backup_date: str = saved_state.get("last_backup_date", "")
        self._last_daily_refresh_utc: pd.Timestamp | None = None
        self._last_offset_cal_utc: pd.Timestamp | None = None
        self._resolved = {}
        self._specs_by_broker = {}
        self._broker_to_canon = {}
        self._cache: MarketDataCache | None = None
        self._account_mode: str = "hedging"

    def _seed_initial_cashflows(self, acc, now_utc: pd.Timestamp) -> None:
        """Record any existing MT5 balance deals as INITIAL_SEED so they are NEVER double-counted
        on top of the initial account balance."""
        now_dt = now_utc.to_pydatetime()
        deals = self.gw.history_deals_get(now_dt - timedelta(days=7), now_dt + timedelta(minutes=2))
        for d in deals:
            if d.deal_type != DEAL_TYPE_BALANCE or abs(d.profit) < 1e-9:
                continue
            if self.storage.is_cashflow_recorded(d.ticket):
                continue
            self.storage.record_cashflow(
                account=acc.account_key,
                mt5_deal_ticket=d.ticket,
                amount=d.profit,
                currency=acc.currency,
                time_utc=d.time_utc.isoformat(),
                comment=d.comment,
                base_before=acc.balance,
                base_after=acc.balance,
                cashflow_type="INITIAL_SEED",
                time_local=format_local_ts(d.time_utc, self.display_tz),
                display_tz=self.display_tz_label,
            )

    def _switch_account_if_needed(self, acc, now_utc: pd.Timestamp) -> None:
        """Detect MT5 account change (login@server) and swap to that account's isolated state."""
        key = acc.account_key
        if key == self._active_account_key:
            return
        if self._active_account_key:
            self._account_states[self._active_account_key] = {
                "risk_state": self.risk_mgr.export_state(),
                "dd_tier_idx": self.regime_eng.dd_tier_idx,
                "baseline_utc": self._account_states.get(self._active_account_key, {}).get("baseline_utc", now_utc.isoformat()),
            }
        prev = self._active_account_key
        self._active_account_key = key
        is_new_account = key not in self._account_states
        acct_st = self._account_states.get(key, {})
        self.risk_mgr = RiskManager(self.cfg, state=acct_st.get("risk_state"))
        self.regime_eng = LiveRegimeRiskEngine(initial_dd_tier_idx=int(acct_st.get("dd_tier_idx", -1)))

        if acc.balance > 0:
            # Guard against stale/corrupted state from an earlier double-counted initial deposit
            if self.storage.count_account_trades(key) == 0 and self.risk_mgr.static_base_balance > 0:
                if abs(self.risk_mgr.static_base_balance - acc.balance) / acc.balance > 0.25 and not self.cfg.sizing.static_base_balance:
                    self.risk_mgr.static_base_balance = acc.balance
                    self.risk_mgr.hwm_balance = acc.balance
                    self.risk_mgr.peak_equity = max(acc.balance, acc.equity)
            self.risk_mgr.sync_account(acc, now_utc, self.gw.server_utc_offset_sec())
            if is_new_account:
                self._account_states[key] = {
                    "risk_state": self.risk_mgr.export_state(),
                    "dd_tier_idx": self.regime_eng.dd_tier_idx,
                    "baseline_utc": now_utc.isoformat(),
                }
                self._seed_initial_cashflows(acc, now_utc)

        msg = f"Switched account: {prev or 'NONE'} -> {key} (base={self.risk_mgr.static_base_balance:.2f} {acc.currency})"
        self.ui.push_event("INFO", msg)
        self.logger.info(msg)

    def _reconcile_cashflows(self, acc, now_utc: pd.Timestamp) -> None:
        """Detect NEW MT5 deposits/withdrawals (DEAL_TYPE_BALANCE=2) after account baseline,
        log to DB/CSV, and adjust baselines without counting them as P&L."""
        now_dt = now_utc.to_pydatetime()
        deals = self.gw.history_deals_get(now_dt - timedelta(days=3), now_dt + timedelta(minutes=2))
        base_ts_str = self._account_states.get(acc.account_key, {}).get("baseline_utc")
        base_ts = pd.Timestamp(base_ts_str) if base_ts_str else None
        if base_ts is not None and base_ts.tzinfo is None:
            base_ts = base_ts.tz_localize("UTC")

        for d in deals:
            if d.deal_type != DEAL_TYPE_BALANCE or abs(d.profit) < 1e-9:
                continue
            if self.storage.is_cashflow_recorded(d.ticket):
                continue
            # If deal occurred at or before initial baseline snapshot, seed it without shifting base
            if base_ts is not None and d.time_utc <= base_ts:
                self.storage.record_cashflow(
                    account=acc.account_key, mt5_deal_ticket=d.ticket, amount=d.profit,
                    currency=acc.currency, time_utc=d.time_utc.isoformat(), comment=d.comment,
                    base_before=self.risk_mgr.static_base_balance, base_after=self.risk_mgr.static_base_balance,
                    cashflow_type="INITIAL_SEED",
                    time_local=format_local_ts(d.time_utc, self.display_tz),
                    display_tz=self.display_tz_label,
                )
                continue
            before, after = self.risk_mgr.apply_cashflow(d.profit)
            self.storage.record_cashflow(
                account=acc.account_key,
                mt5_deal_ticket=d.ticket,
                amount=d.profit,
                currency=acc.currency,
                time_utc=d.time_utc.isoformat(),
                comment=d.comment,
                base_before=before,
                base_after=after,
                time_local=format_local_ts(d.time_utc, self.display_tz),
                display_tz=self.display_tz_label,
            )
            kind = "DEPOSIT" if d.profit >= 0 else "WITHDRAWAL"
            self.ui.push_event("INFO", f"{kind} {d.profit:+.2f} {acc.currency} (base {before:.2f} -> {after:.2f})")
            self.logger.info("%s detected on %s: %.2f %s (base %.2f -> %.2f)", kind, acc.account_key, d.profit, acc.currency, before, after)

    def _reload_netting_virtual_positions(self, account_key: str) -> None:
        """Reload open Netting virtual sleeve positions from SQLite after restart or account switch."""
        self.pos_mgr.virtual_positions.clear()
        if self._account_mode != "netting":
            return
        for row in self.storage.get_open_trades(account=account_key):
            if str(row.get("account_mode", "")) != "netting":
                continue
            entry_ts_raw = f"{row['entry_date_utc']}T{row['entry_time_utc']}Z"
            entry_ts = pd.Timestamp(entry_ts_raw)
            if entry_ts.tzinfo is None:
                entry_ts = entry_ts.tz_localize("UTC")
            ex_str = row.get("max_hold_exit_utc") or ""
            ex_ts = pd.Timestamp(ex_str) if ex_str else None
            if ex_ts is not None and ex_ts.tzinfo is None:
                ex_ts = ex_ts.tz_localize("UTC")
            self.pos_mgr.virtual_positions[row["internal_trade_id"]] = VirtualSleevePosition(
                internal_trade_id=row["internal_trade_id"],
                sleeve=row["sleeve"],
                magic=int(row["magic"]),
                symbol_canonical=row["symbol_canonical"],
                symbol_broker=row["symbol_broker"],
                direction=int(row["direction"]),
                volume=float(row["lot_size"]),
                entry_price=float(row["entry_price"]),
                sl_price=float(row["sl_price"]),
                tp_price=float(row["tp_price"]) if row.get("tp_price") is not None else None,
                entry_time_utc=entry_ts,
                max_hold_exit_utc=ex_ts,
            )

    def _should_refresh_daily(self, now_utc: pd.Timestamp) -> bool:
        """Refresh D1 bars every 30s during daily rollover windows (00:00-00:15, 21:00-22:15 UTC)
        and every 5 minutes otherwise so a broker midnight bar delay never freezes D1 sleeves for 24h."""
        if self._last_daily_refresh_utc is None:
            return True
        age_sec = (now_utc - self._last_daily_refresh_utc).total_seconds()
        in_rollover_window = (
            (now_utc.hour == 0 and now_utc.minute < 15)
            or (now_utc.hour == 21)
            or (now_utc.hour == 22 and now_utc.minute < 15)
        )
        interval = 30.0 if in_rollover_window else 300.0
        return age_sec >= interval

    def _persist_state(self) -> None:
        if self._active_account_key:
            prev_base_utc = self._account_states.get(self._active_account_key, {}).get("baseline_utc", self.startup_utc.isoformat())
            self._account_states[self._active_account_key] = {
                "risk_state": self.risk_mgr.export_state(),
                "dd_tier_idx": self.regime_eng.dd_tier_idx,
                "baseline_utc": prev_base_utc,
            }
        self.storage.save_state(
            {
                "config_hash": self.config_hash,
                "active_account_key": self._active_account_key,
                "account_states": self._account_states,
                "dd_tier_idx": self.regime_eng.dd_tier_idx,
                "last_backup_date": self._last_backup_date,
                "risk_state": self.risk_mgr.export_state(),
            }
        )

    def startup(self) -> int | None:
        """Verify lock file, connect to MT5, resolve symbols, and warm up market data."""
        if self.lock_mgr.is_locked():
            info = self.lock_mgr.read_lock()
            self.logger.critical("REFUSING START: DD_HARD_LOCK.lock exists: %s", info)
            print(f"[HARD LOCK ACTIVE] Delete {self.lock_mgr.lock_path} manually to resume.\n{info}")
            return HARD_LOCK_EXIT_CODE

        if not self.gw.connect():
            raise ConnectionError("Failed to attach to running MT5 terminal. Open MT5 and log in first.")

        acc = self.gw.account_info()
        now_utc = pd.Timestamp.now(tz="UTC")
        self._switch_account_if_needed(acc, now_utc)
        self._account_mode = self.pos_mgr.resolve_account_mode(acc)
        self._reload_netting_virtual_positions(acc.account_key)
        self.ui.connected = True
        self.ui.account = acc
        self.ui.account_mode = self._account_mode

        resolver = SymbolResolver(self.aliases_path)
        self._resolved = resolver.resolve_all(
            self.gw,
            overrides=self.cfg.symbols.overrides,
            verify_price_bounds=self.cfg.execution.verify_dukascopy_price_sanity,
        )
        for canon, r in self._resolved.items():
            self._specs_by_broker[r.broker_symbol] = r.spec
            self._broker_to_canon[r.broker_symbol] = canon
            if not r.sanity_ok:
                self.ui.push_event("WARN", f"{canon}->{r.broker_symbol}: {r.sanity_note}")
                self.logger.warning("Sanity check warning for %s: %s", canon, r.sanity_note)

        # Calibrate broker server UTC offset directly from our resolved active symbols (auto-DST)
        self._recalibrate_broker_clock(now_utc, force=True)

        self._cache = MarketDataCache(self.gw, self._resolved)
        self._cache.refresh_all_for_cycle(now_utc, include_daily=True)
        self._last_daily_refresh_utc = now_utc
        if acc.balance > 0:
            self._reconcile_cashflows(acc, now_utc)
            self.risk_mgr.sync_account(acc, now_utc, self.gw.server_utc_offset_sec())
        self._persist_state()
        self.ui.push_event(
            "INFO",
            f"Connected ({acc.account_key} | {acc.currency} | {self._account_mode.upper()} | Broker {self.ui.broker_offset_str})",
        )
        return None

    def _recalibrate_broker_clock(self, now_utc: pd.Timestamp, force: bool = False) -> None:
        """Periodically re-measure broker UTC offset from active symbols to track DST shifts automatically."""
        if not force and self._last_offset_cal_utc is not None:
            if (now_utc - self._last_offset_cal_utc).total_seconds() < 900.0:
                return
        cal_fn = getattr(self.gw, "calibrate_utc_offset", None)
        if callable(cal_fn) and self._resolved:
            cal_fn(preferred_symbols=[r.broker_symbol for r in self._resolved.values()])
        self.ui.broker_offset_str = format_offset_str(self.gw.server_utc_offset_sec())
        self._last_offset_cal_utc = now_utc

    def _reconcile_closed_trades(self, acc, now_utc: pd.Timestamp) -> None:
        """Detect bot trades on the active account that closed via SL/TP on MT5 and log into SQLite + CSV."""
        open_db = self.storage.get_open_trades(account=acc.account_key)
        if not open_db:
            return
        live_tickets = {p.ticket for p in self.gw.positions_get()}
        now_dt = now_utc.to_pydatetime()
        deals = self.gw.history_deals_get(now_dt - timedelta(days=2), now_dt + timedelta(minutes=2))
        for row in open_db:
            tk = int(row["mt5_ticket"])
            if tk == 0 or tk in live_tickets:
                continue
            out_deals = [d for d in deals if d.position_id == tk and d.entry in (1, 2)]
            if out_deals:
                d = out_deals[-1]
                gross = float(d.profit)
                comm = float(d.commission)
                swap = float(d.swap)
                net = gross + comm + swap
                self.storage.close_trade(
                    internal_trade_id=row["internal_trade_id"],
                    mt5_deal_out=d.ticket,
                    exit_date_utc=d.time_utc.strftime("%Y-%m-%d"),
                    exit_time_utc=d.time_utc.strftime("%H:%M:%S"),
                    exit_price=d.price,
                    gross_pnl_usd=gross,
                    commission_usd=comm,
                    swap_usd=swap,
                    net_pnl_usd=net,
                    exit_reason="mt5_sl_tp_close",
                    account_balance_after=acc.balance,
                    exit_time_local=format_local_ts(d.time_utc, self.display_tz),
                )
                self.risk_mgr.record_closed_trade_pnl(net, acc.equity, acc.balance)
                self.ui.push_event("TRADE", f"CLOSED {row['sleeve']} #{tk} net={net:+.2f}")

    def _enforce_s003_green_exit(self, acc, now_utc: pd.Timestamp) -> None:
        """Exact S003_Apollo_NQ green-day reversal exit (`bid <= c1 - 0.54 * nd` on green days)."""
        if self._cache is None or "US100" not in self._resolved:
            return
        rev_lvl = calc_s003_green_reversal_level(self._cache)
        if rev_lvl is None:
            return
        s003_magic = self.cfg.bot.magic_base + 3
        us100_res = self._resolved["US100"]
        tick = self.gw.get_tick(us100_res.broker_symbol)
        if tick is None or tick.bid > rev_lvl:
            return
        for p in self.gw.positions_get(symbol=us100_res.broker_symbol):
            if p.magic == s003_magic and p.direction == 1:
                res = self.exec_eng.close_position(p, us100_res.spec, reason="s003_rev")
                if res.ok:
                    self.ui.push_event("TRADE", f"S003 GREEN-REV EXIT #{p.ticket} @ {res.price:.2f} (lvl={rev_lvl:.2f})")

    def _enforce_time_exits(self, acc, now_utc: pd.Timestamp) -> None:
        """Close open bot positions whose backtest max-hold / EOD exit timestamp has been reached."""
        open_db = self.storage.get_open_trades(account=acc.account_key)
        if not open_db:
            return
        live_by_tk = {p.ticket: p for p in self.gw.positions_get()}
        for row in open_db:
            ex_str = row.get("max_hold_exit_utc") or ""
            if not ex_str:
                continue
            ex_ts = pd.Timestamp(ex_str)
            if ex_ts.tzinfo is None:
                ex_ts = ex_ts.tz_localize("UTC")
            if now_utc < ex_ts:
                continue
            tk = int(row["mt5_ticket"])
            pos = live_by_tk.get(tk)
            if pos is None:
                continue
            spec = self._specs_by_broker.get(pos.symbol)
            if spec:
                res = self.exec_eng.close_position(pos, spec, reason="time_exit")
                if res.ok:
                    self.ui.push_event("TRADE", f"TIME EXIT {row['sleeve']} #{tk} @ {res.price}")

    def _enforce_virtual_netting_exits(self, acc, now_utc: pd.Timestamp) -> None:
        """In Netting mode, close individual virtual sleeve positions when their virtual SL/TP/time hits."""
        if self._account_mode != "netting" or not self.pos_mgr.virtual_positions:
            return
        for canon, r in self._resolved.items():
            tick = self.gw.get_tick(r.broker_symbol)
            if tick is None:
                continue
            exits = self.pos_mgr.check_virtual_exits(canon, tick.bid, tick.ask, now_utc)
            for vp, rsn in exits:
                # Send opposite netting delta order to close just this sleeve's volume
                out = self.exec_eng.open_market_order(
                    broker_symbol=vp.symbol_broker, magic=vp.magic, direction=-vp.direction,
                    lots=vp.volume, sl_price=0.0, tp_price=None, spec=r.spec, send_sl_tp_to_broker=False,
                )
                if out.success:
                    self.pos_mgr.virtual_positions.pop(vp.internal_trade_id, None)
                    pnl = price_diff_to_account_value(
                        (out.filled_price - vp.entry_price) * vp.direction, vp.volume, r.spec
                    ) * (1.0 if (out.filled_price - vp.entry_price) * vp.direction >= 0 else -1.0)
                    self.storage.close_trade(
                        vp.internal_trade_id, out.mt5_deal, now_utc.strftime("%Y-%m-%d"),
                        now_utc.strftime("%H:%M:%S"), out.filled_price, pnl, 0.0, 0.0, pnl, rsn, acc.balance,
                        exit_time_local=format_local_ts(now_utc, self.display_tz),
                    )
                    self.risk_mgr.record_closed_trade_pnl(pnl, acc.equity, acc.balance)
                    self.ui.push_event("TRADE", f"NETTING EXIT {vp.sleeve} ({rsn}) net={pnl:+.2f}")

    def run_single_cycle(self, now_utc: pd.Timestamp | None = None) -> int | None:
        """Execute one complete scan/risk/execution cycle. Returns exit code if hard-locked."""
        now_utc = now_utc or pd.Timestamp.now(tz="UTC")
        if self.lock_mgr.is_locked():
            self.ui.lock_status = "HARD LOCKED"
            return HARD_LOCK_EXIT_CODE

        if not self.gw.is_connected():
            self.ui.connected = False
            self.ui.push_event("WARN", "MT5 disconnected — attempting reconnect...")
            if not self.gw.connect():
                return None
            self.ui.connected = True
            self._recalibrate_broker_clock(now_utc, force=True)

        self.ui.latency_ms = getattr(self.gw, "last_latency_ms", 0.0)
        self._recalibrate_broker_clock(now_utc)
        acc = self.gw.account_info()
        self.ui.account = acc
        prev_acct_key = self._active_account_key
        self._switch_account_if_needed(acc, now_utc)
        self._account_mode = self.pos_mgr.resolve_account_mode(acc)
        if prev_acct_key != self._active_account_key:
            self._reload_netting_virtual_positions(acc.account_key)
        self.ui.account_mode = self._account_mode
        if acc.balance <= 0:
            self.ui.scan_stage = "Waiting for non-zero MT5 account balance..."
            self.ui.push_event("WARN", f"Account {acc.account_key} balance is {acc.balance:.2f} — pausing DD check & entries")
            return None
        self._reconcile_cashflows(acc, now_utc)
        self.risk_mgr.sync_account(acc, now_utc, self.gw.server_utc_offset_sec())
        self.ui.loss_streak = self.risk_mgr.loss_streak
        self.ui.loss_cut_mult = self.risk_mgr.loss_cut_multiplier()

        # Reconcile closed trades & enforce time/netting/S003 exits
        self.ui.scan_stage = "Reconciling positions..."
        self._reconcile_closed_trades(acc, now_utc)
        self._enforce_time_exits(acc, now_utc)
        self._enforce_s003_green_exit(acc, now_utc)
        self._enforce_virtual_netting_exits(acc, now_utc)
        open_positions = self.gw.positions_get()
        self.ui.open_positions = open_positions
        self.ui.open_meta_by_ticket = {int(r["mt5_ticket"]): r for r in self.storage.get_open_trades(account=acc.account_key)}
        self.ui.recent_closed = self.storage.get_recent_closed_trades(limit=6, account=acc.account_key)

        # Continuous Worst-Case DD check across all 4 windows
        self.ui.scan_stage = "Checking DD limits..."
        dd_map = self.risk_mgr.evaluate_drawdowns(acc, open_positions, self._specs_by_broker, self._broker_to_canon)
        self.ui.dd_windows = dd_map
        for w, st in dd_map.items():
            if st.breached:
                if st.on_breach_action == "flatten_all":
                    self.exec_eng.flatten_all_bot_positions(open_positions, self._specs_by_broker, self.cfg.bot.magic_base, f"dd_{w}")
                if st.lock_type == "hard":
                    self.lock_mgr.engage_hard_lock(
                        window=w, dd_pct=st.worst_case_dd_pct, limit_pct=st.limit_pct,
                        balance=acc.balance, equity=acc.equity, action_taken=st.on_breach_action,
                        extra={"account": acc.account_key},
                    )
                    self.storage.create_zip_backup(f"hard_lock_{w}", keep_count=self.cfg.storage.backup_keep_count)
                    self.ui.lock_status = f"HARD LOCK ({w.upper()})"
                    self.ui.push_event("ERROR", f"HARD DD LOCK on {w}: {st.worst_case_dd_pct:.2f}% >= {st.limit_pct:.2f}%")
                    self._persist_state()
                    return HARD_LOCK_EXIT_CODE
                else:
                    self.risk_mgr.windows[w]["soft_blocked"] = True
                    self.ui.push_event("WARN", f"SOFT DD BLOCK on {w}: {st.worst_case_dd_pct:.2f}% >= {st.limit_pct:.2f}%")

        # Refresh market data & causal daily regimes
        self.ui.scan_stage = "Scanning 12 CHAMPION_V6 sleeves..."
        assert self._cache is not None
        today_str = now_utc.strftime("%Y-%m-%d")
        need_daily = self._should_refresh_daily(now_utc)
        self._cache.refresh_all_for_cycle(now_utc, include_daily=need_daily)
        if need_daily:
            self._last_daily_refresh_utc = now_utc

        regimes = {
            sym: compute_live_asset_regime(self._cache.get_weekday_daily(sym), sym)
            for sym in ("USDJPY", "US100", "XAUUSD")
        }
        self.ui.regimes = regimes

        # Evaluate all 12 sleeves on strictly closed bars
        closed_dd = self.risk_mgr.closed_all_time_dd_pct(acc)
        signals = scan_all_sleeves(self._cache, now_utc)
        for sig in signals:
            res_sym = self._resolved[sig.symbol]
            tick = self.gw.get_tick(res_sym.broker_symbol)
            verdict = self.sig_guard.check(sig, now_utc, tick, self.storage.is_signal_recorded)
            if not verdict.allowed:
                if verdict.code in ("DUPLICATE", "PRE_STARTUP"):
                    continue
                if verdict.code in ("NO_TICK", "STALE_FEED", "SPREAD_TOO_WIDE_SL"):
                    # Transient microstructure block: log once (deduped) but DO NOT permanently kill signal
                    self.ui.push_event("WARN", f"WAIT {sig.sleeve}: {verdict.code} ({verdict.reason})")
                    continue
                self.storage.record_signal(verdict.signal_id, sig.sleeve, sig.symbol, sig.bar_open_utc.isoformat(), verdict.code, verdict.reason)
                self.ui.push_event("WARN", f"SKIP {sig.sleeve}: {verdict.code} ({verdict.reason})")
                continue

            ok_pos, pos_rsn = self.pos_mgr.can_open_signal(sig, now_utc, open_positions, self._broker_to_canon)
            if not ok_pos:
                self.storage.record_signal(verdict.signal_id, sig.sleeve, sig.symbol, sig.bar_open_utc.isoformat(), "POS_RULE_SKIP", pos_rsn)
                self.ui.push_event("WARN", f"SKIP {sig.sleeve}: {pos_rsn}")
                continue

            reg_m = self.regime_eng.total_multiplier(sig.sleeve, regimes, closed_dd, entry_utc=now_utc)
            assert tick is not None
            entry_px = tick.ask if sig.direction == 1 else tick.bid
            sizing = self.risk_mgr.size_and_validate_entry(
                sig, entry_px, res_sym.spec, acc, reg_m, open_positions, self._specs_by_broker, self._broker_to_canon
            )
            if not sizing.approved:
                self.storage.record_signal(verdict.signal_id, sig.sleeve, sig.symbol, sig.bar_open_utc.isoformat(), "RISK_SKIP", sizing.reason)
                self.ui.push_event("WARN", f"RISK SKIP {sig.sleeve}: {sizing.reason}")
                continue

            # DD recheck callback for self-healing volume/stop adjustments
            def _dd_recheck(new_lots: float, new_sl: float) -> bool:
                sl_r = price_diff_to_account_value(abs(entry_px - new_sl), new_lots, res_sym.spec)
                gb = sl_r * self.cfg.drawdown_limits.overnight_gap_buffer_mult if sig.hold_overnight else 0.0
                chk_dd = self.risk_mgr.evaluate_drawdowns(acc, open_positions, self._specs_by_broker, self._broker_to_canon, sl_r, gb)
                return not any(x.breached or x.soft_blocked for x in chk_dd.values())

            magic = self.cfg.bot.magic_base + sig.magic_offset
            live_sl_px = (entry_px - sig.direction * sig.sl_distance) if (sig.anchor_sl_to_fill and sig.sl_distance > 0) else sig.sl_price
            live_tp_px = (entry_px + sig.direction * abs(sig.tp_price - sig.signal_price)) if (sig.anchor_sl_to_fill and sig.tp_price is not None) else sig.tp_price
            outcome = self.exec_eng.open_market_order(
                broker_symbol=res_sym.broker_symbol,
                magic=magic,
                direction=sig.direction,
                lots=sizing.lots,
                sl_price=live_sl_px,
                tp_price=live_tp_px,
                spec=res_sym.spec,
                dd_recheck_fn=_dd_recheck,
                send_sl_tp_to_broker=(self._account_mode == "hedging"),
            )
            self.storage.record_signal(
                verdict.signal_id, sig.sleeve, sig.symbol, sig.bar_open_utc.isoformat(),
                "EXECUTED" if outcome.success else "EXEC_FAILED", outcome.message,
            )
            if outcome.success:
                self.pos_mgr.record_entry(sig, now_utc)
                if self._account_mode == "netting":
                    self.pos_mgr.virtual_positions[outcome.internal_trade_id] = VirtualSleevePosition(
                        internal_trade_id=outcome.internal_trade_id, sleeve=sig.sleeve, magic=magic,
                        symbol_canonical=sig.symbol, symbol_broker=res_sym.broker_symbol, direction=sig.direction,
                        volume=outcome.filled_volume, entry_price=outcome.filled_price,
                        sl_price=outcome.sl_price, tp_price=outcome.tp_price,
                        entry_time_utc=now_utc, max_hold_exit_utc=sig.max_hold_exit_utc,
                    )
                self.storage.insert_open_trade(
                    {
                        "account": acc.account_key,
                        "internal_trade_id": outcome.internal_trade_id,
                        "mt5_ticket": outcome.mt5_ticket,
                        "mt5_deal_in": outcome.mt5_deal,
                        "mt5_deal_out": 0,
                        "magic": magic,
                        "sleeve": sig.sleeve,
                        "symbol_canonical": sig.symbol,
                        "symbol_broker": res_sym.broker_symbol,
                        "direction": sig.direction,
                        "status": "OPEN",
                        "entry_time_local": format_local_ts(now_utc, self.display_tz),
                        "exit_time_local": "",
                        "display_tz": self.display_tz_label,
                        "broker_utc_offset": self.ui.broker_offset_str,
                        "entry_date_utc": now_utc.strftime("%Y-%m-%d"),
                        "entry_time_utc": now_utc.strftime("%H:%M:%S"),
                        "entry_price": outcome.filled_price,
                        "sl_price": outcome.sl_price,
                        "tp_price": outcome.tp_price,
                        "planned_rr": sig.planned_rr,
                        "lot_size": outcome.filled_volume,
                        "risk_pct": round(sizing.risk_pct_actual, 4),
                        "risk_usd_planned": round(sizing.risk_usd_actual, 2),
                        "regime_mult": round(sizing.regime_mult, 4),
                        "loss_cut_mult": round(sizing.loss_cut_mult, 4),
                        "account_mode": self._account_mode,
                        "max_hold_exit_utc": sig.max_hold_exit_utc.isoformat() if sig.max_hold_exit_utc else "",
                    }
                )
                self.ui.push_event(
                    "TRADE",
                    f"OPEN {sig.sleeve} {sig.symbol} {'BUY' if sig.direction == 1 else 'SELL'} "
                    f"{outcome.filled_volume:.2f}L @ {outcome.filled_price:.5g} (risk {sizing.risk_pct_actual:.2f}%)",
                )
                open_positions = self.gw.positions_get()
            else:
                self.ui.push_event("ERROR", f"EXEC FAIL {sig.sleeve}: {outcome.message}")

        # Daily automated ZIP backup
        if now_utc.hour == self.cfg.storage.backup_daily_utc_hour and today_str != self._last_backup_date:
            bp = self.storage.create_zip_backup("daily", keep_count=self.cfg.storage.backup_keep_count)
            self._last_backup_date = today_str
            self.ui.push_event("INFO", f"Daily backup created: {bp.name}")

        self.ui.last_scan_utc = datetime.now(timezone.utc)
        self.ui.scan_count += 1
        self.ui.scan_stage = "Idle (waiting next poll)"
        self._persist_state()
        return None

    def run_forever(self) -> int:
        def _sig_handler(signum, frame):
            self._stop_requested = True

        signal.signal(signal.SIGINT, _sig_handler)
        signal.signal(signal.SIGTERM, _sig_handler)

        try:
            code = self.startup()
            if code is not None:
                return code

            with Live(render_dashboard(self.ui, self.cfg.storage.memory_warning_mb), refresh_per_second=1, screen=True) as live:
                while not self._stop_requested:
                    exit_code = self.run_single_cycle()
                    live.update(render_dashboard(self.ui, self.cfg.storage.memory_warning_mb))
                    if exit_code is not None:
                        return exit_code
                    time.sleep(self.cfg.bot.poll_interval_sec)
        except Exception as exc:
            self.logger.exception("Unhandled fatal exception in ChampionV6Bot: %s", exc)
            print(f"\n[FATAL ERROR] {type(exc).__name__}: {exc}\nSee logs/bot.log for full traceback.", file=sys.stderr)
            return 1
        finally:
            self._persist_state()
            self.gw.shutdown()
            self.storage.close()
        return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="CHAMPION_V6 Live MetaTrader 5 Trading Bot")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config" / "config.yaml")
    args = parser.parse_args()
    base_dir = Path(__file__).resolve().parents[1]
    bot = ChampionV6Bot(base_dir=base_dir, config_path=args.config)
    return bot.run_forever()


if __name__ == "__main__":
    sys.exit(main())

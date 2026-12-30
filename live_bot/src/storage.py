"""Crash-Safe SQLite WAL Ledger, Atomic CSV Trade Mirror & Automated ZIP Backup Manager."""

from __future__ import annotations

import csv
import io
import json
import os
import sqlite3
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .lock_manager import atomic_write_bytes


TRADE_CSV_COLUMNS: tuple[str, ...] = (
    "account",
    "mt5_ticket",
    "mt5_deal_in",
    "mt5_deal_out",
    "internal_trade_id",
    "magic",
    "sleeve",
    "symbol_canonical",
    "symbol_broker",
    "direction",
    "status",
    "entry_time_local",
    "exit_time_local",
    "display_tz",
    "broker_utc_offset",
    "entry_date_utc",
    "entry_time_utc",
    "exit_date_utc",
    "exit_time_utc",
    "entry_price",
    "exit_price",
    "sl_price",
    "tp_price",
    "planned_rr",
    "realized_r",
    "lot_size",
    "risk_pct",
    "risk_usd_planned",
    "regime_mult",
    "loss_cut_mult",
    "gross_pnl_usd",
    "commission_usd",
    "swap_usd",
    "net_pnl_usd",
    "exit_reason",
    "account_balance_after",
    "account_mode",
)

CASHFLOW_CSV_COLUMNS: tuple[str, ...] = (
    "account",
    "mt5_deal_ticket",
    "cashflow_type",
    "amount",
    "currency",
    "time_local",
    "display_tz",
    "time_utc",
    "comment",
    "base_before",
    "base_after",
)


class TradeStorage:
    """Fast, low-RAM SQLite (WAL) + atomic CSV ledger + online ZIP backup system."""

    def __init__(self, data_dir: Path, backup_dir: Path, logs_dir: Path, config_path: Path | None = None):
        self.data_dir = data_dir
        self.backup_dir = backup_dir
        self.logs_dir = logs_dir
        self.config_path = config_path
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.backup_dir.mkdir(parents=True, exist_ok=True)

        self.db_path = self.data_dir / "trades.db"
        self.csv_path = self.data_dir / "trades.csv"
        self.cashflow_csv_path = self.data_dir / "cashflows.csv"
        self.state_path = self.data_dir / "state.json"

        self.conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=FULL;")
        self.conn.execute("PRAGMA temp_store=MEMORY;")
        self._init_schema()

    def close(self) -> None:
        self.conn.close()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS trades (
                internal_trade_id TEXT PRIMARY KEY,
                account TEXT DEFAULT '',
                mt5_ticket INTEGER DEFAULT 0,
                mt5_deal_in INTEGER DEFAULT 0,
                mt5_deal_out INTEGER DEFAULT 0,
                magic INTEGER NOT NULL,
                sleeve TEXT NOT NULL,
                symbol_canonical TEXT NOT NULL,
                symbol_broker TEXT NOT NULL,
                direction INTEGER NOT NULL,
                status TEXT NOT NULL,
                entry_time_local TEXT DEFAULT '',
                exit_time_local TEXT DEFAULT '',
                display_tz TEXT DEFAULT 'PKT',
                broker_utc_offset TEXT DEFAULT 'UTC+00:00',
                entry_date_utc TEXT NOT NULL,
                entry_time_utc TEXT NOT NULL,
                exit_date_utc TEXT DEFAULT '',
                exit_time_utc TEXT DEFAULT '',
                entry_price REAL NOT NULL,
                exit_price REAL DEFAULT 0.0,
                sl_price REAL NOT NULL,
                tp_price REAL,
                planned_rr REAL,
                realized_r REAL,
                lot_size REAL NOT NULL,
                risk_pct REAL NOT NULL,
                risk_usd_planned REAL NOT NULL,
                regime_mult REAL NOT NULL,
                loss_cut_mult REAL NOT NULL,
                gross_pnl_usd REAL DEFAULT 0.0,
                commission_usd REAL DEFAULT 0.0,
                swap_usd REAL DEFAULT 0.0,
                net_pnl_usd REAL DEFAULT 0.0,
                exit_reason TEXT DEFAULT '',
                account_balance_after REAL DEFAULT 0.0,
                account_mode TEXT DEFAULT 'hedging',
                max_hold_exit_utc TEXT DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS cashflows (
                mt5_deal_ticket INTEGER PRIMARY KEY,
                account TEXT NOT NULL,
                cashflow_type TEXT NOT NULL,
                amount REAL NOT NULL,
                currency TEXT DEFAULT '',
                time_local TEXT DEFAULT '',
                display_tz TEXT DEFAULT 'PKT',
                time_utc TEXT NOT NULL,
                comment TEXT DEFAULT '',
                base_before REAL DEFAULT 0.0,
                base_after REAL DEFAULT 0.0
            );

            CREATE TABLE IF NOT EXISTS signals (
                signal_id TEXT PRIMARY KEY,
                sleeve TEXT NOT NULL,
                symbol TEXT NOT NULL,
                bar_open_utc TEXT NOT NULL,
                status TEXT NOT NULL,
                reason TEXT DEFAULT '',
                recorded_at_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS kv_state (
                k TEXT PRIMARY KEY,
                v TEXT NOT NULL
            );
            """
        )
        # Auto-migrate older databases seamlessly
        t_cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(trades)").fetchall()}
        for col_name, col_def in (
            ("account", "TEXT DEFAULT ''"),
            ("entry_time_local", "TEXT DEFAULT ''"),
            ("exit_time_local", "TEXT DEFAULT ''"),
            ("display_tz", "TEXT DEFAULT 'PKT'"),
            ("broker_utc_offset", "TEXT DEFAULT 'UTC+00:00'"),
        ):
            if col_name not in t_cols:
                self.conn.execute(f"ALTER TABLE trades ADD COLUMN {col_name} {col_def}")
        c_cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(cashflows)").fetchall()}
        for col_name, col_def in (("time_local", "TEXT DEFAULT ''"), ("display_tz", "TEXT DEFAULT 'PKT'")):
            if col_name not in c_cols:
                self.conn.execute(f"ALTER TABLE cashflows ADD COLUMN {col_name} {col_def}")
        self.conn.commit()

    # --- Cashflow (Deposits / Withdrawals) Tracking ---
    def is_cashflow_recorded(self, mt5_deal_ticket: int) -> bool:
        row = self.conn.execute("SELECT 1 FROM cashflows WHERE mt5_deal_ticket = ?", (int(mt5_deal_ticket),)).fetchone()
        return row is not None

    def record_cashflow(
        self,
        account: str,
        mt5_deal_ticket: int,
        amount: float,
        currency: str,
        time_utc: str,
        comment: str,
        base_before: float,
        base_after: float,
        cashflow_type: str | None = None,
        time_local: str = "",
        display_tz: str = "PKT",
    ) -> None:
        cf_type = cashflow_type or ("DEPOSIT" if amount >= 0 else "WITHDRAWAL")
        self.conn.execute(
            """
            INSERT OR IGNORE INTO cashflows(
                mt5_deal_ticket, account, cashflow_type, amount, currency,
                time_local, display_tz, time_utc, comment, base_before, base_after
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                int(mt5_deal_ticket), account, cf_type, float(amount), currency,
                time_local, display_tz, time_utc, comment, float(base_before), float(base_after),
            ),
        )
        self.conn.commit()
        self.export_cashflows_csv_atomic()

    def count_account_trades(self, account: str) -> int:
        row = self.conn.execute("SELECT COUNT(*) AS n FROM trades WHERE account = ?", (account,)).fetchone()
        return int(row["n"]) if row else 0

    def export_cashflows_csv_atomic(self) -> None:
        rows = self.conn.execute(
            f"SELECT {','.join(CASHFLOW_CSV_COLUMNS)} FROM cashflows ORDER BY time_utc, mt5_deal_ticket"
        ).fetchall()
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(CASHFLOW_CSV_COLUMNS)
        for r in rows:
            writer.writerow([r[c] if r[c] is not None else "" for c in CASHFLOW_CSV_COLUMNS])
        atomic_write_bytes(self.cashflow_csv_path, buf.getvalue().encode("utf-8"))

    # --- Signal Deduplication ---
    def is_signal_recorded(self, signal_id: str) -> bool:
        row = self.conn.execute("SELECT 1 FROM signals WHERE signal_id = ?", (signal_id,)).fetchone()
        return row is not None

    def record_signal(self, signal_id: str, sleeve: str, symbol: str, bar_open_utc: str, status: str, reason: str = "") -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO signals(signal_id, sleeve, symbol, bar_open_utc, status, reason, recorded_at_utc) VALUES (?,?,?,?,?,?,?)",
            (signal_id, sleeve, symbol, bar_open_utc, status, reason, datetime.now(timezone.utc).isoformat()),
        )
        self.conn.commit()

    # --- Trade Ledger ---
    def insert_open_trade(self, rec: dict[str, Any]) -> None:
        cols = list(TRADE_CSV_COLUMNS) + ["max_hold_exit_utc"]
        str_cols = {
            "account", "status", "exit_reason", "account_mode",
            "entry_time_local", "exit_time_local", "display_tz", "broker_utc_offset",
        }
        vals = [rec.get(c, "" if (c.endswith("utc") or c in str_cols) else None) for c in cols]
        placeholders = ",".join("?" for _ in cols)
        self.conn.execute(f"INSERT OR REPLACE INTO trades({','.join(cols)}) VALUES ({placeholders})", vals)
        self.conn.commit()
        self.export_csv_atomic()

    def close_trade(
        self,
        internal_trade_id: str,
        mt5_deal_out: int,
        exit_date_utc: str,
        exit_time_utc: str,
        exit_price: float,
        gross_pnl_usd: float,
        commission_usd: float,
        swap_usd: float,
        net_pnl_usd: float,
        exit_reason: str,
        account_balance_after: float,
        exit_time_local: str = "",
    ) -> None:
        row = self.conn.execute("SELECT risk_usd_planned FROM trades WHERE internal_trade_id = ?", (internal_trade_id,)).fetchone()
        risk_u = float(row["risk_usd_planned"]) if (row and row["risk_usd_planned"]) else 0.0
        realized_r = round(net_pnl_usd / risk_u, 4) if risk_u > 1e-9 else None
        self.conn.execute(
            """
            UPDATE trades SET
                mt5_deal_out = ?, status = 'CLOSED',
                exit_time_local = ?, exit_date_utc = ?, exit_time_utc = ?, exit_price = ?,
                realized_r = ?, gross_pnl_usd = ?, commission_usd = ?,
                swap_usd = ?, net_pnl_usd = ?, exit_reason = ?,
                account_balance_after = ?
            WHERE internal_trade_id = ?
            """,
            (
                mt5_deal_out, exit_time_local, exit_date_utc, exit_time_utc, exit_price,
                realized_r, gross_pnl_usd, commission_usd, swap_usd,
                net_pnl_usd, exit_reason, account_balance_after, internal_trade_id,
            ),
        )
        self.conn.commit()
        self.export_csv_atomic()

    def get_open_trades(self, account: str | None = None) -> list[dict[str, Any]]:
        if account:
            rows = self.conn.execute(
                "SELECT * FROM trades WHERE status = 'OPEN' AND account = ? ORDER BY entry_date_utc, entry_time_utc",
                (account,),
            ).fetchall()
        else:
            rows = self.conn.execute("SELECT * FROM trades WHERE status = 'OPEN' ORDER BY entry_date_utc, entry_time_utc").fetchall()
        return [dict(r) for r in rows]

    def get_recent_closed_trades(self, limit: int = 8, account: str | None = None) -> list[dict[str, Any]]:
        if account:
            rows = self.conn.execute(
                "SELECT * FROM trades WHERE status = 'CLOSED' AND account = ? ORDER BY exit_date_utc DESC, exit_time_utc DESC LIMIT ?",
                (account, int(limit)),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM trades WHERE status = 'CLOSED' ORDER BY exit_date_utc DESC, exit_time_utc DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [dict(r) for r in rows]

    def export_csv_atomic(self) -> None:
        """Atomically mirror the entire SQLite trades table into data/trades.csv."""
        rows = self.conn.execute(
            f"SELECT {','.join(TRADE_CSV_COLUMNS)} FROM trades ORDER BY entry_date_utc, entry_time_utc"
        ).fetchall()
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(TRADE_CSV_COLUMNS)
        for r in rows:
            writer.writerow([r[c] if r[c] is not None else "" for c in TRADE_CSV_COLUMNS])
        atomic_write_bytes(self.csv_path, buf.getvalue().encode("utf-8"))

    # --- Atomic Runtime State ---
    def save_state(self, state: dict[str, Any]) -> None:
        raw = json.dumps(state, indent=2, sort_keys=True)
        self.conn.execute("INSERT OR REPLACE INTO kv_state(k, v) VALUES ('runtime_state', ?)", (raw,))
        self.conn.commit()
        atomic_write_bytes(self.state_path, raw.encode("utf-8"))

    def load_state(self) -> dict[str, Any]:
        row = self.conn.execute("SELECT v FROM kv_state WHERE k = 'runtime_state'").fetchone()
        if row:
            try:
                return json.loads(row["v"])
            except Exception:
                pass
        if self.state_path.exists():
            try:
                return json.loads(self.state_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {}

    # --- Online SQLite + ZIP Backups ---
    def create_zip_backup(self, reason: str = "daily", keep_count: int = 30) -> Path:
        """Create a consistent crash-safe ZIP archive of DB, CSV, state, config, and logs."""
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        safe_reason = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in reason)[:32]
        zip_path = self.backup_dir / f"backup_{ts}_{safe_reason}.zip"
        tmp_zip = zip_path.with_suffix(".zip.tmp")
        snap_db = self.backup_dir / f"_snap_{ts}.db"

        try:
            # Use SQLite Online Backup API so the snapshot is 100% consistent even mid-WAL
            dst = sqlite3.connect(str(snap_db))
            with dst:
                self.conn.backup(dst)
            dst.close()

            with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
                if snap_db.exists():
                    zf.write(snap_db, arcname="data/trades.db")
                if self.csv_path.exists():
                    zf.write(self.csv_path, arcname="data/trades.csv")
                if self.cashflow_csv_path.exists():
                    zf.write(self.cashflow_csv_path, arcname="data/cashflows.csv")
                if self.state_path.exists():
                    zf.write(self.state_path, arcname="data/state.json")
                if self.config_path and self.config_path.exists():
                    zf.write(self.config_path, arcname="config/config.yaml")
                if self.logs_dir.exists():
                    for lf in sorted(self.logs_dir.glob("*.log"))[-3:]:
                        zf.write(lf, arcname=f"logs/{lf.name}")

            os.replace(tmp_zip, zip_path)
        finally:
            if snap_db.exists():
                snap_db.unlink(missing_ok=True)
            if tmp_zip.exists():
                tmp_zip.unlink(missing_ok=True)

        # Rotate old backups keeping the newest `keep_count`
        archives = sorted(self.backup_dir.glob("backup_*.zip"))
        for old in archives[:-max(1, keep_count)]:
            old.unlink(missing_ok=True)

        return zip_path

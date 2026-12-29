"""Immutable append-only logging, SQLite DBs, JSON snapshots, and global dedup/DSR registry."""

from __future__ import annotations

import csv
import json
import sqlite3
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from engine.core_engine.position_manager import PerformanceSummary, TradeRecord

DEFAULT_REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")


class ResearchLogger:
    def __init__(self, repo_root: Path = DEFAULT_REPO_ROOT):
        self.repo_root = repo_root
        self.logs_dir = repo_root / "Logs"
        self.ps_dir = self.logs_dir / "prescreen"
        self.bt_dir = self.logs_dir / "backtester"
        self.trade_logs_dir = repo_root / "TradeLogs"
        self.briefs_dir = repo_root / "StrategyBriefs"
        for d in (self.ps_dir, self.bt_dir, self.trade_logs_dir, self.briefs_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.dedup_db = self.logs_dir / "PRETESTED_STRATEGY.db"
        self.ps_db = self.ps_dir / "prescreen_trades.db"
        self.bt_db = self.bt_dir / "backtester_trades.db"
        self._init_dbs()

    def _init_dbs(self) -> None:
        with sqlite3.connect(self.dedup_db) as con:
            con.execute("""
                CREATE TABLE IF NOT EXISTS tested_strategies (
                    strategy_name TEXT PRIMARY KEY,
                    strategy_number INTEGER,
                    first_seen_utc TEXT,
                    last_seen_utc TEXT,
                    times_seen INTEGER DEFAULT 1,
                    split_seen TEXT
                )
            """)
            con.execute("""
                CREATE TABLE IF NOT EXISTS trial_counter (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    strategy_name TEXT,
                    split TEXT,
                    ts_utc TEXT,
                    note TEXT
                )
            """)
        for db in (self.ps_db, self.bt_db):
            with sqlite3.connect(db) as con:
                con.execute("""
                    CREATE TABLE IF NOT EXISTS runs (
                        run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        strategy_name TEXT,
                        strategy_number INTEGER,
                        mode TEXT,
                        split TEXT,
                        ts_utc TEXT,
                        verdict TEXT,
                        summary_json TEXT,
                        extra_json TEXT
                    )
                """)
                con.execute("""
                    CREATE TABLE IF NOT EXISTS trades (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        run_id INTEGER,
                        trade_json TEXT,
                        FOREIGN KEY(run_id) REFERENCES runs(run_id)
                    )
                """)

    def record_trial(self, strategy_name: str, split: str, note: str = "") -> int:
        now = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.dedup_db) as con:
            con.execute(
                "INSERT INTO trial_counter (strategy_name, split, ts_utc, note) VALUES (?, ?, ?, ?)",
                (strategy_name, split, now, note),
            )
            cur = con.execute("SELECT COUNT(*) FROM trial_counter")
            return int(cur.fetchone()[0])

    def cumulative_trials(self) -> int:
        with sqlite3.connect(self.dedup_db) as con:
            return int(con.execute("SELECT COUNT(*) FROM trial_counter").fetchone()[0])

    def register_strategy(self, strategy_name: str, strategy_number: int, split: str) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.dedup_db) as con:
            row = con.execute(
                "SELECT times_seen FROM tested_strategies WHERE strategy_name = ?",
                (strategy_name,),
            ).fetchone()
            if row:
                new_cnt = int(row[0]) + 1
                con.execute(
                    "UPDATE tested_strategies SET times_seen=?, last_seen_utc=?, split_seen=? WHERE strategy_name=?",
                    (new_cnt, now, split, strategy_name),
                )
                return new_cnt
            con.execute(
                "INSERT INTO tested_strategies VALUES (?, ?, ?, ?, 1, ?)",
                (strategy_name, strategy_number, now, now, split),
            )
            return 1

    def has_seen_validation(self, family_prefix: str) -> bool:
        with sqlite3.connect(self.dedup_db) as con:
            row = con.execute(
                "SELECT COUNT(*) FROM tested_strategies WHERE strategy_name LIKE ? AND split_seen LIKE '%validation%'",
                (f"{family_prefix}%",),
            ).fetchone()
            return int(row[0]) > 0

    def write_brief(self, strategy_number: int, strategy_name: str, content: str) -> Path:
        safe = strategy_name.replace(" ", "_").replace("/", "_")
        path = self.briefs_dir / f"S{strategy_number:03d}_{safe}_brief.txt"
        if not path.exists():
            path.write_text(content)
        return path

    def _append_line(self, filename: str, text: str) -> None:
        path = self.repo_root / filename
        with path.open("a", encoding="utf-8") as f:
            f.write(text.rstrip() + "\n\n")

    def log_run(
        self,
        summary: PerformanceSummary,
        trades: list[TradeRecord],
        split: str,
        verdict: str,
        extra: Optional[dict] = None,
        write_trade_csv: bool = True,
    ) -> dict:
        now = datetime.now(timezone.utc).isoformat()
        is_bt = summary.mode == "backtester"
        db = self.bt_db if is_bt else self.ps_db
        json_dir = self.bt_dir if is_bt else self.ps_dir
        extra = extra or {}

        with sqlite3.connect(db) as con:
            cur = con.execute(
                "INSERT INTO runs (strategy_name, strategy_number, mode, split, ts_utc, verdict, summary_json, extra_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    summary.strategy_name,
                    summary.strategy_number,
                    summary.mode,
                    split,
                    now,
                    verdict,
                    json.dumps(summary.to_dict()),
                    json.dumps(extra),
                ),
            )
            run_id = int(cur.lastrowid)
            if trades:
                con.executemany(
                    "INSERT INTO trades (run_id, trade_json) VALUES (?, ?)",
                    [(run_id, json.dumps(asdict(t))) for t in trades],
                )
            con.commit()

        # JSON snapshot
        safe = summary.strategy_name.replace(" ", "_").replace("/", "_")
        snap_path = json_dir / f"S{summary.strategy_number:03d}_{safe}_{split}_run{run_id}.json"
        snap_path.write_text(json.dumps({
            "run_id": run_id,
            "ts_utc": now,
            "split": split,
            "verdict": verdict,
            "summary": summary.to_dict(),
            "extra": extra,
            "trades": [asdict(t) for t in trades],
        }, indent=2))

        # Backtest CSV trade log
        csv_path = None
        if is_bt and write_trade_csv and trades:
            csv_path = self.trade_logs_dir / f"S{summary.strategy_number:03d}_{safe}_{split}_run{run_id}.txt"
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(asdict(trades[0]).keys()))
                w.writeheader()
                for t in trades:
                    w.writerow(asdict(t))

        # Append-only root logs (NEVER overwrite)
        line = (
            f"[{now}] S{summary.strategy_number:03d} {summary.strategy_name} | mode={summary.mode} | "
            f"split={split} | verdict={verdict} | trades={summary.total_trades} | "
            f"WR={summary.win_rate_pct:.1f}% | PF={summary.profit_factor:.3f} | "
            f"totalR={summary.total_r:+.2f} | mo={summary.average_monthly_return_pct:+.2f}% | "
            f"maxDD={summary.max_drawdown_pct:.2f}% ({summary.max_drawdown_r:.2f}R) | "
            f"costs=${summary.total_costs_usd:,.2f} (swap=${summary.total_swap_usd:,.2f})"
        )
        if "z_score" in extra:
            line += f" | z={extra['z_score']:+.3f}"
        if "random_p" in extra:
            line += f" | rand_p={extra['random_p']:.4f}"
        if "no_top3_r" in extra:
            line += f" | noTop3R={extra['no_top3_r']:+.2f}"

        if is_bt:
            self._append_line("BACKTEST_log.txt", line)
            if "FULL_PASS" in verdict or "PARTIAL_PASS" in verdict:
                self._append_line("Backtest_passed.txt", line)
            else:
                self._append_line("Backtest_failed.txt", line)
        else:
            self._append_line("PRESCREENlogs.txt", line)
            if verdict == "FAIL" or verdict == "REJECT":
                self._append_line("prescreen_failed_logs.txt", line)

        self._append_line("STRATEGY_LOG.txt", line)
        self.register_strategy(summary.strategy_name, summary.strategy_number, split)
        return {"run_id": run_id, "json_path": str(snap_path), "csv_path": str(csv_path) if csv_path else None}

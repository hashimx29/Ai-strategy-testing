"""Hard Drawdown Lock Manager (atomic lock file requiring manual deletion)."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Crash-safe atomic write: write .tmp -> flush -> fsync -> os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class HardLockManager:
    """Manages locks/DD_HARD_LOCK.lock so the bot can NEVER auto-restart after a hard breach."""

    def __init__(self, lock_dir: Path):
        self.lock_dir = lock_dir
        self.lock_path = lock_dir / "DD_HARD_LOCK.lock"

    def is_locked(self) -> bool:
        return self.lock_path.exists()

    def read_lock(self) -> dict[str, Any] | None:
        if not self.lock_path.exists():
            return None
        try:
            return json.loads(self.lock_path.read_text(encoding="utf-8"))
        except Exception:
            return {"reason": "Corrupted lock file (still locked for safety)", "raw": self.lock_path.read_text(errors="replace")}

    def engage_hard_lock(
        self,
        window: str,
        dd_pct: float,
        limit_pct: float,
        balance: float,
        equity: float,
        action_taken: str,
        extra: dict[str, Any] | None = None,
    ) -> Path:
        payload: dict[str, Any] = {
            "locked_at_utc": datetime.now(timezone.utc).isoformat(),
            "window": window,
            "dd_pct": round(float(dd_pct), 4),
            "limit_pct": round(float(limit_pct), 4),
            "balance": round(float(balance), 2),
            "equity": round(float(equity), 2),
            "action_taken": action_taken,
            "instructions": "MANUAL INTERVENTION REQUIRED: Review account & logs, then delete this file to resume.",
        }
        if extra:
            payload["details"] = extra
        body = json.dumps(payload, indent=2, sort_keys=True)
        payload["sha256"] = hashlib.sha256(body.encode("utf-8")).hexdigest()
        atomic_write_bytes(self.lock_path, json.dumps(payload, indent=2).encode("utf-8"))
        return self.lock_path

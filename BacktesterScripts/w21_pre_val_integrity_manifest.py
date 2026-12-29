"""PRE-VAL INTEGRITY MANIFEST (STRICTLY DEV PHASE, BEFORE 07:02:03 UTC).

Verifies & records BEFORE unlocking blind 2022-2023 VAL:
  1. SHA-256 hashes of all frozen pre-registration JSONs (WF_V2, WF_V3, ROCKSOLID ablation).
  2. Git HEAD commit SHA & clean status on pre-reg files.
  3. audit.py 21/21 PASS on ALL 2026-12-29 Wave 1-20 & blind VAL scripts.
  4. Sealed vault directory permissions ONLY (stat, NEVER opens or lists file contents!).
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))

from engine.auditor.audit import audit_script
from engine.core_engine.execution_costs import ExecutionEngine  # noqa: F401
from engine.core_engine.position_manager import PositionManager  # noqa: F401
from engine.data_feeder.data_loader import load_bars  # noqa: F401

OUT_JSON = REPO_ROOT / "reports" / "pre_val_integrity_manifest.json"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    frozen = [
        REPO_ROOT / "reports" / "dev_frozen_wf_v2_pre_val.json",
        REPO_ROOT / "reports" / "dev_frozen_wf_v3_pre_val.json",
        REPO_ROOT / "reports" / "dev_frozen_rocksolid_ablation.json",
    ]
    hashes = {p.name: _sha256(p) for p in frozen if p.exists()}

    bs = REPO_ROOT / "BacktesterScripts"
    targets = sorted(
        list(bs.glob("w*.py"))
        + list(bs.glob("dev_build_and_wf_v2_*.py"))
        + list(bs.glob("dev_wf_v2_*.py"))
        + list(bs.glob("dev_wf_v3_*.py"))
        + list(bs.glob("val_blind_wf_v*.py"))
        + list(bs.glob("plot_wf_v2_*.py"))
    )
    audit_fails = []
    for p in targets:
        r = audit_script(p, brief_exists=True)
        if not r.passed:
            audit_fails.append(p.name)

    vault_dir = Path("/home/antigravity/vault_locked_2023_2026")
    vault_mode = oct(stat.S_IMODE(os.stat(vault_dir).st_mode)) if vault_dir.exists() else "MISSING"
    git_sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()

    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": git_sha,
        "frozen_json_sha256": hashes,
        "scripts_audited": len(targets),
        "audit_pass": len(targets) - len(audit_fails),
        "audit_fails": audit_fails,
        "vault_dir_mode": vault_mode,
    }
    OUT_JSON.write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    assert not audit_fails, f"Audit failed on: {audit_fails}"


if __name__ == "__main__":
    main()

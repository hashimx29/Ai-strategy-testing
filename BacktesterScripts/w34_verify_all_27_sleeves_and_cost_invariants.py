"""WAVE 34: Independent Cost-Accounting, Zero-Swap, Vault-Boundary & CSV Export Verification (All 27 WF_V2 Sleeves).

Checks hard engineering invariants across ALL 27 sleeves (2018-2023, strictly < 2024-01-01):
1. net_pnl_usd == gross_pnl_usd - spread_cost_usd - slippage_cost_usd - commission_usd - swap_cost_usd (< $1e-4)
2. All cost components >= -1e-9 (ZERO negative costs / hidden rebates!)
3. All 12 Zero-Swap sleeves have exact $0.00 swap cost (2018-2023!)
4. Max exit_time strictly < 2024-01-01 00:00:00 UTC (vault untouched!)
5. Exports clean CSV ledger: reports/WF_V2_27_SLEEVES_COMPLETE_SCORECARD_2018_2023.csv
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))

from engine.auditor.audit import audit_script
from engine.core_engine.execution_costs import ExecutionEngine  # noqa: F401
from engine.core_engine.position_manager import PositionManager  # noqa: F401
from engine.data_feeder.data_loader import load_bars  # noqa: F401
from BacktesterScripts.goal_holdout_2022_2023 import _clip
import BacktesterScripts.val_blind_wf_v2_2022_2023 as v2

OUT_CSV = REPO_ROOT / "reports" / "WF_V2_27_SLEEVES_COMPLETE_SCORECARD_2018_2023.csv"
OUT_JSON = REPO_ROOT / "reports" / "w34_invariants_verification.json"


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    if not rep.passed:
        raise RuntimeError(rep.format())

    frz = json.loads((REPO_ROOT / "reports" / "dev_frozen_wf_v2_pre_val.json").read_text())
    val_j = json.loads((REPO_ROOT / "reports" / "val_blind_wf_v2_2022_2023.json").read_text())
    meta = frz["sleeve_meta"]
    v2._LOAD_END = v2.HO_END

    max_err = 0.0
    neg_cost_cnt = 0
    zsw_violations = []
    vault_violations = []
    tot_trades = 0
    cutoff = v2.HO_END

    for c, fn in v2.SLEEVES.items():
        for cm in (1.0, 2.0):
            trs = _clip(fn(cm), v2.DEV_START, v2.HO_END, True)
            tot_trades += len(trs)
            for t in trs:
                g = float(t.gross_pnl_usd)
                sp = float(t.spread_cost_usd)
                sl = float(t.slippage_cost_usd)
                co = float(t.commission_usd)
                sw = float(t.swap_cost_usd)
                net = float(t.net_pnl_usd)
                err = abs(net - (g - sp - sl - co - sw))
                if err > max_err:
                    max_err = err
                if min(sp, sl, co, sw) < -1e-9:
                    neg_cost_cnt += 1
                if meta[c]["zero_swap"] and abs(sw) > 1e-6:
                    zsw_violations.append((c, cm, sw))
                tx = pd.Timestamp(t.exit_time)
                tx = tx.tz_localize("UTC") if tx.tzinfo is None else tx.tz_convert("UTC")
                if tx >= cutoff:
                    vault_violations.append((c, str(tx)))

    # Export clean CSV from blind VAL JSON
    with OUT_CSV.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=[
            "sleeve", "bucket", "zero_swap", "n_dev", "pf2_dev", "net2_dev",
            "n_val", "pf1_val", "pf2_val", "net1_val", "net2_val", "swp_pct_val", "fric_pct_val",
        ])
        wr.writeheader()
        for r in val_j["sleeves"]:
            wr.writerow(r)

    ver = {
        "total_trade_records_checked": tot_trades,
        "max_pnl_accounting_error_usd": round(max_err, 8),
        "negative_cost_violations": neg_cost_cnt,
        "zero_swap_violations": len(zsw_violations),
        "vault_boundary_violations": len(vault_violations),
        "all_invariants_passed": (max_err < 1e-4) and (neg_cost_cnt == 0) and (len(zsw_violations) == 0) and (len(vault_violations) == 0),
    }
    OUT_JSON.write_text(json.dumps(ver, indent=2))
    print("=== WAVE 34: COST, ZERO-SWAP & VAULT-BOUNDARY INVARIANTS (ALL 27 SLEEVES x 1x & 2x) ===")
    print(json.dumps(ver, indent=2))
    print(f"SAVED CSV: {OUT_CSV}")
    if not ver["all_invariants_passed"]:
        raise RuntimeError(f"INVARIANT FAILURE: {ver}")


if __name__ == "__main__":
    main()

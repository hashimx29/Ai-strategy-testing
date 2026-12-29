"""WAVE 50: Close #1 Gold BO 3TF Calmar (0.54 -> 0.82 [0.738, 0.902]) using Bollinger Bands + EMA200 on 2021-2026 (1x costs).

Strict HOLDOUT (2018-2020) is NEVER loaded.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))

from BacktesterScripts.w48_match_breakouts_calmar import run_gold_bo

OUT_JSON = REPO_ROOT / "reports" / "w50_match_gold_bo_exact.json"


def main() -> None:
    rows = []
    for lb, k, sl, b, tr, em in [
        (20, 3.0, 2.0, 72, 2.5, 200),
        (20, 3.0, 2.0, 84, 3.0, 200),
        (20, 3.2, 2.0, 60, 2.5, 200),
        (20, 3.2, 2.0, 72, 2.5, 200),
        (20, 3.2, 2.0, 84, 3.0, 200),
        (20, 3.2, 1.8, 72, 2.5, 200),
        (20, 3.4, 2.0, 72, 2.5, 200),
        (20, 3.4, 2.0, 84, 3.0, 200),
        (20, 3.0, 2.5, 72, 2.5, 200),
        (20, 3.2, 2.5, 72, 2.5, 200),
        (20, 3.0, 2.0, 60, 2.0, 200),
        (20, 3.2, 2.0, 60, 2.0, 200),
        (20, 3.0, 2.0, 60, 3.0, 200),
        (20, 3.2, 2.0, 60, 3.0, 200),
        (20, 3.1, 2.0, 72, 3.0, 200),
        (24, 3.0, 2.0, 72, 3.0, 200),
    ]:
        rows.append(run_gold_bo("bb", lb, k, sl, b, tr, em))

    target = 0.82
    print(f"=== GOLD BO (target Cal {target} [0.74-0.90]) ===")
    print(f"{'Label':<36} {'Tr/Yr':>5} {'Ret%':>7} {'DD%':>5} {'Cal':>5} {'PF':>5} {'WR%':>5} {'W/L':>5} {'H1/H2':>11}")
    for r in sorted(rows, key=lambda x: abs(x["calmar"] - target)):
        hit = " <= MATCH" if abs(r["calmar"] - target) <= 0.10 * target else ""
        print(f"{r['label']:<36} {r['tr_yr']:>5.1f} {r['ret_pct']:>+7.1f} {r['dd_pct']:>5.1f} {r['calmar']:>5.2f} {r['pf']:>5.2f} {r['wr']:>5.1f} {r['wl']:>5.2f} {r['h1_ret']:>+5.0f}/{r['h2_ret']:>+5.0f}{hit}")
    OUT_JSON.write_text(json.dumps({"period": "2021-2026", "rows": rows}, indent=2))
    print(f"SAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

"""WAVE 53c: Runner-trail Front-Runner test (trail=3-6 ATR) matching 'Largest win = 20x avg win' on Gold & Yen FR.

Strict HOLDOUT (2018-2020) is NEVER loaded. 1x normal costs ALWAYS ON.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))

from BacktesterScripts.w53_fr_intrabar_exec import run_fr_intrabar

OUT_JSON = REPO_ROOT / "reports" / "w53c_fr_runner_trail.json"


def main() -> None:
    tests = [
        ("XAU_sl5_a08_b06_t30_h240", "XAUUSD", 12, 5, 4, 2, 0.25, 5.0, 0.80, 0.60, 3.00, 240),
        ("XAU_sl5_a08_b06_t40_h240", "XAUUSD", 12, 5, 4, 2, 0.25, 5.0, 0.80, 0.60, 4.00, 240),
        ("XAU_sl5_a08_b06_t50_h336", "XAUUSD", 12, 5, 4, 2, 0.25, 5.0, 0.80, 0.60, 5.00, 336),
        ("XAU_sl5_a08_b05_t40_h336", "XAUUSD", 12, 5, 4, 2, 0.25, 5.0, 0.80, 0.50, 4.00, 336),
        ("XAU_sl6_a08_b05_t40_h336", "XAUUSD", 12, 5, 4, 2, 0.25, 6.0, 0.80, 0.50, 4.00, 336),
        ("XAU_sl6_a08_b06_t50_h336", "XAUUSD", 12, 5, 4, 2, 0.25, 6.0, 0.80, 0.60, 5.00, 336),
        ("XAU_sl5_a06_b04_t40_h336", "XAUUSD", 12, 5, 4, 2, 0.25, 5.0, 0.60, 0.40, 4.00, 336),
        ("UJ_sl5_a10_b08_t30_h240",  "USDJPY", 13, 15, 5, 3, 0.25, 5.0, 1.00, 0.80, 3.00, 240),
        ("UJ_sl5_a10_b08_t40_h240",  "USDJPY", 13, 15, 5, 3, 0.25, 5.0, 1.00, 0.80, 4.00, 240),
        ("UJ_sl5_a10_b08_t50_h336",  "USDJPY", 13, 15, 5, 3, 0.25, 5.0, 1.00, 0.80, 5.00, 336),
        ("UJ_sl5_a08_b05_t40_h336",  "USDJPY", 13, 15, 5, 3, 0.25, 5.0, 0.80, 0.50, 4.00, 336),
        ("UJ_sl6_a10_b08_t50_h336",  "USDJPY", 13, 15, 5, 3, 0.25, 6.0, 1.00, 0.80, 5.00, 336),
    ]
    rows = []
    print(f"{'Label':<26} {'Tr/Yr':>5} {'Ret%':>7} {'DD%':>5} {'Cal':>5} {'PF':>5} {'gPF':>5} {'WR%':>5} {'W/L':>5} {'H1/H2':>11}")
    for lbl, *args in tests:
        r = run_fr_intrabar(*args)
        r["label"] = lbl
        rows.append(r)
        print(f"{lbl:<26} {r['tr_yr']:>5.1f} {r['ret_pct']:>+7.1f} {r['dd_pct']:>5.1f} {r['calmar']:>5.2f} {r['pf']:>5.2f} {r['g_pf']:>5.2f} {r['wr']:>5.1f} {r['wl']:>5.2f} {r['h1_ret']:>+5.0f}/{r['h2_ret']:>+5.0f}")
    OUT_JSON.write_text(json.dumps(rows, indent=2))
    print(f"SAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

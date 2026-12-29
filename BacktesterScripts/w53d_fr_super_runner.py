"""WAVE 53d: Super-runner trail (trail=7..20 ATR, be_lock=0.6..0.8, max_h=336..480) on M5/M15 Front-Runners.

Strict HOLDOUT (2018-2020) is NEVER loaded. 1x normal costs ALWAYS ON.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))

from BacktesterScripts.w53_fr_intrabar_exec import run_fr_intrabar

OUT_JSON = REPO_ROOT / "reports" / "w53d_fr_super_runner.json"


def main() -> None:
    tests = [
        ("XAU_sl6_a08_b06_t7_h336",  "XAUUSD", 12, 5, 4, 2, 0.25, 6.0, 0.80, 0.60, 7.0,  336),
        ("XAU_sl6_a08_b06_t10_h336", "XAUUSD", 12, 5, 4, 2, 0.25, 6.0, 0.80, 0.60, 10.0, 336),
        ("XAU_sl6_a08_b06_t14_h480", "XAUUSD", 12, 5, 4, 2, 0.25, 6.0, 0.80, 0.60, 14.0, 480),
        ("XAU_sl6_a08_b06_t20_h480", "XAUUSD", 12, 5, 4, 2, 0.25, 6.0, 0.80, 0.60, 20.0, 480),
        ("XAU_sl6_a08_b08_t10_h480", "XAUUSD", 12, 5, 4, 2, 0.25, 6.0, 0.80, 0.80, 10.0, 480),
        ("XAU_sl5_a08_b06_t10_h480", "XAUUSD", 12, 5, 4, 2, 0.25, 5.0, 0.80, 0.60, 10.0, 480),
        ("UJ_sl5_a10_b08_t7_h336",   "USDJPY", 13, 15, 5, 3, 0.25, 5.0, 1.00, 0.80, 7.0,  336),
        ("UJ_sl5_a10_b08_t10_h336",  "USDJPY", 13, 15, 5, 3, 0.25, 5.0, 1.00, 0.80, 10.0, 336),
        ("UJ_sl5_a10_b08_t14_h480",  "USDJPY", 13, 15, 5, 3, 0.25, 5.0, 1.00, 0.80, 14.0, 480),
        ("UJ_sl6_a10_b08_t10_h480",  "USDJPY", 13, 15, 5, 3, 0.25, 6.0, 1.00, 0.80, 10.0, 480),
        ("UJ_sl6_a10_b08_t14_h480",  "USDJPY", 13, 15, 5, 3, 0.25, 6.0, 1.00, 0.80, 14.0, 480),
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

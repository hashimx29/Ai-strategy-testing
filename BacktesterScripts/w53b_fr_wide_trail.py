"""WAVE 53b: Wider intra-bar trail on M5/M15 Front-Runners (lifting W/L from 0.20 -> 0.35-0.46 at ~81% WR!).

Strict HOLDOUT (2018-2020) is NEVER loaded. 1x normal costs ALWAYS ON.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))

from BacktesterScripts.w53_fr_intrabar_exec import run_fr_intrabar

OUT_JSON = REPO_ROOT / "reports" / "w53b_fr_wide_trail.json"


def main() -> None:
    tests = [
        # (lbl, sym, sid, exec_tf, pl, pr, pre, sl, arm, be_lock, trail, max_h)
        ("XAU_sl5_a08_b06_t15", "XAUUSD", 12, 5, 4, 2, 0.25, 5.0, 0.80, 0.60, 1.50, 168),
        ("XAU_sl5_a08_b06_t20", "XAUUSD", 12, 5, 4, 2, 0.25, 5.0, 0.80, 0.60, 2.00, 200),
        ("XAU_sl5_a10_b08_t20", "XAUUSD", 12, 5, 4, 2, 0.25, 5.0, 1.00, 0.80, 2.00, 200),
        ("XAU_sl6_a10_b08_t20", "XAUUSD", 12, 5, 4, 2, 0.25, 6.0, 1.00, 0.80, 2.00, 240),
        ("XAU_sl5_a12_b08_t25", "XAUUSD", 12, 5, 4, 2, 0.25, 5.0, 1.20, 0.80, 2.50, 240),
        ("XAU_sl6_a12_b10_t25", "XAUUSD", 12, 5, 4, 2, 0.25, 6.0, 1.20, 1.00, 2.50, 240),
        ("UJ_sl5_a08_b06_t15",  "USDJPY", 13, 15, 5, 3, 0.25, 5.0, 0.80, 0.60, 1.50, 168),
        ("UJ_sl5_a10_b08_t20",  "USDJPY", 13, 15, 5, 3, 0.25, 5.0, 1.00, 0.80, 2.00, 200),
        ("UJ_sl6_a10_b08_t20",  "USDJPY", 13, 15, 5, 3, 0.25, 6.0, 1.00, 0.80, 2.00, 240),
        ("UJ_sl5_a12_b08_t25",  "USDJPY", 13, 15, 5, 3, 0.25, 5.0, 1.20, 0.80, 2.50, 240),
        ("UJ_sl6_a12_b10_t25",  "USDJPY", 13, 15, 5, 3, 0.25, 6.0, 1.20, 1.00, 2.50, 240),
    ]
    rows = []
    print(f"{'Label':<24} {'Tr/Yr':>5} {'Ret%':>7} {'DD%':>5} {'Cal':>5} {'PF':>5} {'gPF':>5} {'WR%':>5} {'W/L':>5} {'H1/H2':>11}")
    for lbl, *args in tests:
        r = run_fr_intrabar(*args)
        r["label"] = lbl
        rows.append(r)
        print(f"{lbl:<24} {r['tr_yr']:>5.1f} {r['ret_pct']:>+7.1f} {r['dd_pct']:>5.1f} {r['calmar']:>5.2f} {r['pf']:>5.2f} {r['g_pf']:>5.2f} {r['wr']:>5.1f} {r['wl']:>5.2f} {r['h1_ret']:>+5.0f}/{r['h2_ret']:>+5.0f}")
    OUT_JSON.write_text(json.dumps(rows, indent=2))
    print(f"SAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

"""WAVE 54: Ceiling check for #6 Gold FR (target Calmar 3.91) and #7 Yen FR (target Calmar 1.01) on 2021-2026 (1x costs).

Testing wide runner trails (14-24 ATR) + lower be_lock + max_h up to 720h.
Strict HOLDOUT (2018-2020) is NEVER loaded.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))

from BacktesterScripts.w53_fr_intrabar_exec import run_fr_intrabar

OUT_JSON = REPO_ROOT / "reports" / "w54_fr_ceiling.json"


def main() -> None:
    tests = [
        ("XAU_sl6_a08_b06_t14_h720",  "XAUUSD", 12, 5, 4, 2, 0.25, 6.0, 0.80, 0.60, 14.0, 720),
        ("XAU_sl6_a08_b04_t14_h720",  "XAUUSD", 12, 5, 4, 2, 0.25, 6.0, 0.80, 0.40, 14.0, 720),
        ("XAU_sl6_a08_b02_t14_h720",  "XAUUSD", 12, 5, 4, 2, 0.25, 6.0, 0.80, 0.20, 14.0, 720),
        ("XAU_sl6_a06_b04_t14_h720",  "XAUUSD", 12, 5, 4, 2, 0.25, 6.0, 0.60, 0.40, 14.0, 720),
        ("XAU_sl6_a06_b02_t18_h720",  "XAUUSD", 12, 5, 4, 2, 0.25, 6.0, 0.60, 0.20, 18.0, 720),
        ("XAU_sl6_a06_b04_t24_h720",  "XAUUSD", 12, 5, 4, 2, 0.25, 6.0, 0.60, 0.40, 24.0, 720),
        ("XAU_sl8_a08_b04_t18_h720",  "XAUUSD", 12, 5, 4, 2, 0.25, 8.0, 0.80, 0.40, 18.0, 720),
        ("UJ_sl5_a10_b04_t14_h720",   "USDJPY", 13, 15, 5, 3, 0.25, 5.0, 1.00, 0.40, 14.0, 720),
        ("UJ_sl5_a10_b02_t14_h720",   "USDJPY", 13, 15, 5, 3, 0.25, 5.0, 1.00, 0.20, 14.0, 720),
        ("UJ_sl5_a08_b03_t14_h720",   "USDJPY", 13, 15, 5, 3, 0.25, 5.0, 0.80, 0.30, 14.0, 720),
        ("UJ_sl6_a10_b04_t18_h720",   "USDJPY", 13, 15, 5, 3, 0.25, 6.0, 1.00, 0.40, 18.0, 720),
        ("UJ_sl8_a10_b04_t18_h720",   "USDJPY", 13, 15, 5, 3, 0.25, 8.0, 1.00, 0.40, 18.0, 720),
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

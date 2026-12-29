"""WAVE 61: Final plateau check for #4 NY OpenMom (2.94->2.99+), #6 Gold FR (2.54->3.52+), #7 Yen FR (0.66->0.91+)
on 2021-2026 (1x costs). Strict HOLDOUT (2018-2020) is NEVER loaded.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))

from BacktesterScripts.w53_fr_intrabar_exec import run_fr_intrabar

OUT_JSON = REPO_ROOT / "reports" / "w61_final_plateau_check.json"


def main() -> None:
    tests = [
        ("XAU_p136_sl6_a06_b04_t24_h720",  "XAUUSD", 12, 5,  13, 6, 0.25, 6.0, 0.60, 0.40, 24.0, 720),
        ("XAU_p136_sl6_a06_b04_t28_h960",  "XAUUSD", 12, 5,  13, 6, 0.25, 6.0, 0.60, 0.40, 28.0, 960),
        ("XAU_p136_sl6_a06_b04_t32_h960",  "XAUUSD", 12, 5,  13, 6, 0.25, 6.0, 0.60, 0.40, 32.0, 960),
        ("XAU_p136_sl6_a06_b04_t40_h1200", "XAUUSD", 12, 5,  13, 6, 0.25, 6.0, 0.60, 0.40, 40.0, 1200),
        ("XAU_p136_sl5_a06_b04_t24_h960",  "XAUUSD", 12, 5,  13, 6, 0.25, 5.0, 0.60, 0.40, 24.0, 960),
        ("XAU_p136_sl5_a06_b04_t30_h960",  "XAUUSD", 12, 5,  13, 6, 0.25, 5.0, 0.60, 0.40, 30.0, 960),
        ("UJ_p84_sl6_a10_b08_t22_h720",    "USDJPY", 13, 15,  8, 4, 0.25, 6.0, 1.00, 0.80, 22.0, 720),
        ("UJ_p84_sl6_a10_b08_t26_h720",    "USDJPY", 13, 15,  8, 4, 0.25, 6.0, 1.00, 0.80, 26.0, 720),
        ("UJ_p84_sl6_a10_b08_t30_h960",    "USDJPY", 13, 15,  8, 4, 0.25, 6.0, 1.00, 0.80, 30.0, 960),
        ("UJ_p84_sl6_a10_b08_t36_h960",    "USDJPY", 13, 15,  8, 4, 0.25, 6.0, 1.00, 0.80, 36.0, 960),
        ("UJ_p84_sl6_a10_b06_t26_h960",    "USDJPY", 13, 15,  8, 4, 0.25, 6.0, 1.00, 0.60, 26.0, 960),
        ("UJ_p84_sl6_a08_b06_t26_h960",    "USDJPY", 13, 15,  8, 4, 0.25, 6.0, 0.80, 0.60, 26.0, 960),
    ]
    rows = []
    print(f"{'Label':<32} {'Tr/Yr':>5} {'Ret%':>7} {'DD%':>5} {'Cal':>5} {'PF':>5} {'gPF':>5} {'WR%':>5} {'W/L':>5} {'H1/H2':>11}")
    for lbl, *args in tests:
        r = run_fr_intrabar(*args)
        r["label"] = lbl
        rows.append(r)
        tgt = 3.91 if lbl.startswith("XAU") else 1.01
        hit = " <= MATCH" if abs(r["calmar"] - tgt) <= 0.10 * tgt else ""
        print(f"{lbl:<32} {r['tr_yr']:>5.1f} {r['ret_pct']:>+7.1f} {r['dd_pct']:>5.1f} {r['calmar']:>5.2f} {r['pf']:>5.2f} {r['g_pf']:>5.2f} {r['wr']:>5.1f} {r['wl']:>5.2f} {r['h1_ret']:>+5.0f}/{r['h2_ret']:>+5.0f}{hit}")
    OUT_JSON.write_text(json.dumps(rows, indent=2))
    print(f"SAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

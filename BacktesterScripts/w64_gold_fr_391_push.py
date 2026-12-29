"""WAVE 64: Focused push on #6 Gold Front-Runner (2.54 -> 3.91 [3.52, 4.30]) using the shared FR engine (max_age=200, pre=0.25, app=1.5, mom=1).

Strict HOLDOUT (2018-01-01 .. 2020-12-31) is NEVER loaded. 1x normal costs ALWAYS ON.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))

from BacktesterScripts.w63_shared_fr_engine_tuning import FRMarketData, run_fast

OUT_JSON = REPO_ROOT / "reports" / "w64_gold_fr_push.json"


def main() -> None:
    xau = FRMarketData("XAUUSD", 5)
    tests = [
        # (label, pl, pr, age, pre, sl, arm, lock, trail, max_h)
        ("X_p136_sl6_a06_b04_t20_h720",  13, 6, 200, 0.25, 6.0, 0.60, 0.40, 20.0,  720),
        ("X_p136_sl6_a06_b04_t28_h960",  13, 6, 200, 0.25, 6.0, 0.60, 0.40, 28.0,  960),
        ("X_p136_sl6_a06_b04_t36_h960",  13, 6, 200, 0.25, 6.0, 0.60, 0.40, 36.0,  960),
        ("X_p136_sl6_a06_b04_t44_h1200", 13, 6, 200, 0.25, 6.0, 0.60, 0.40, 44.0, 1200),
        ("X_p136_sl6_a05_b03_t36_h960",  13, 6, 200, 0.25, 6.0, 0.50, 0.30, 36.0,  960),
        ("X_p136_sl6_a08_b06_t36_h960",  13, 6, 200, 0.25, 6.0, 0.80, 0.60, 36.0,  960),
        ("X_p136_sl6_a10_b08_t36_h960",  13, 6, 200, 0.25, 6.0, 1.00, 0.80, 36.0,  960),
        ("X_p126_sl6_a06_b04_t36_h960",  12, 6, 200, 0.25, 6.0, 0.60, 0.40, 36.0,  960),
        ("X_p146_sl6_a06_b04_t36_h960",  14, 6, 200, 0.25, 6.0, 0.60, 0.40, 36.0,  960),
        ("X_p135_sl6_a06_b04_t36_h960",  13, 5, 200, 0.25, 6.0, 0.60, 0.40, 36.0,  960),
        ("X_p137_sl6_a06_b04_t36_h960",  13, 7, 200, 0.25, 6.0, 0.60, 0.40, 36.0,  960),
        ("X_p136_sl5_a06_b04_t36_h960",  13, 6, 200, 0.25, 5.0, 0.60, 0.40, 36.0,  960),
    ]
    rows = []
    print("=== #6 GOLD FRONT-RUNNER (target Cal 3.91 [3.52-4.30], PF 1.98, DD 7.9%) ===")
    print(f"{'Label':<30} {'Tr/Yr':>5} {'Ret%':>7} {'DD%':>5} {'Cal':>5} {'PF':>5} {'gPF':>5} {'WR%':>5} {'W/L':>5} {'H1/H2':>11}")
    for lbl, pl, pr, age, pre, sl, am, bm, tm, mh in tests:
        r = run_fast(xau, 12, pl, pr, age, pre, sl, am, bm, tm, mh)
        r["label"] = lbl
        rows.append(r)
        hit = " <= MATCH" if abs(r["calmar"] - 3.91) <= 0.391 else ""
        print(f"{lbl:<30} {r['tr_yr']:>5.1f} {r['ret_pct']:>+7.1f} {r['dd_pct']:>5.1f} {r['calmar']:>5.2f} {r['pf']:>5.2f} {r['g_pf']:>5.2f} {r['wr']:>5.1f} {r['wl']:>5.2f} {r['h1_ret']:>+5.0f}/{r['h2_ret']:>+5.0f}{hit}")
    OUT_JSON.write_text(json.dumps(rows, indent=2))
    print(f"SAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

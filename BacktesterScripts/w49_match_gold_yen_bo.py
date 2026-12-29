"""WAVE 49: Focused push on #1 Gold BO (Calmar 0.82) and #2 Yen BO (Calmar 2.39) using Bollinger/Keltner + trend + hold tuning on 2021-2026 (1x costs).

Strict HOLDOUT (2018-2020) is NEVER loaded.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))

from BacktesterScripts.w48_match_breakouts_calmar import run_gold_bo, run_yen_bo

OUT_JSON = REPO_ROOT / "reports" / "w49_match_gold_yen_bo.json"


def main() -> None:
    gold = []
    for kind, lb, k, sl, b, tr, em in [
        ("keltner", 20, 2.5, 2.0, 48, 2.0, 100),
        ("keltner", 20, 2.5, 2.0, 60, 2.0, 100),
        ("keltner", 20, 2.5, 2.0, 48, 2.5, 200),
        ("keltner", 20, 2.5, 2.0, 60, 2.5, 200),
        ("keltner", 20, 2.8, 2.0, 48, 2.5, 200),
        ("keltner", 20, 2.8, 1.8, 60, 2.5, 200),
        ("keltner", 16, 2.5, 2.0, 48, 2.0, 200),
        ("keltner", 20, 2.6, 2.0, 54, 2.5, 200),
        ("bb",      20, 2.8, 2.0, 48, 2.5, 200),
        ("bb",      20, 3.0, 2.0, 60, 2.5, 200),
        ("bb",      20, 2.5, 2.0, 48, 2.0, 200),
        ("bb",      20, 2.5, 1.8, 60, 2.5, 200),
        ("bb",      20, 2.8, 2.0, 36, 2.0, 0),
        ("keltner", 20, 2.5, 2.0, 36, 2.0, 200),
    ]:
        gold.append(run_gold_bo(kind, lb, k, sl, b, tr, em))

    yen = []
    for kind, lb, k, sl, h, em in [
        ("bb", 20, 3.2, 2.5, 43, 0),
        ("bb", 20, 3.2, 2.5, 48, 0),
        ("bb", 20, 3.4, 2.5, 43, 0),
        ("bb", 20, 3.4, 2.5, 48, 0),
        ("bb", 20, 3.5, 2.5, 48, 0),
        ("bb", 20, 3.6, 2.5, 48, 0),
        ("bb", 20, 3.4, 2.0, 48, 0),
        ("bb", 20, 3.4, 3.0, 48, 0),
        ("bb", 20, 3.2, 2.5, 36, 0),
        ("bb", 20, 3.4, 2.5, 36, 0),
        ("bb", 20, 3.2, 2.5, 48, 100),
        ("bb", 20, 3.2, 2.5, 48, 200),
        ("bb", 20, 3.4, 2.5, 48, 200),
        ("bb", 16, 3.2, 2.5, 48, 0),
        ("bb", 20, 3.3, 2.5, 48, 0),
    ]:
        yen.append(run_yen_bo(kind, lb, k, sl, h, em))

    for title, rows, target in (("GOLD BO (target Cal 0.82 [0.74-0.90])", gold, 0.82), ("YEN BO (target Cal 2.39 [2.15-2.63])", yen, 2.39)):
        print(f"\n=== {title} ===")
        print(f"{'Label':<36} {'Tr/Yr':>5} {'Ret%':>7} {'DD%':>5} {'Cal':>5} {'PF':>5} {'WR%':>5} {'W/L':>5} {'H1/H2':>11}")
        for r in sorted(rows, key=lambda x: abs(x["calmar"] - target))[:8]:
            hit = " <= MATCH" if abs(r["calmar"] - target) <= 0.10 * target else ""
            print(f"{r['label']:<36} {r['tr_yr']:>5.1f} {r['ret_pct']:>+7.1f} {r['dd_pct']:>5.1f} {r['calmar']:>5.2f} {r['pf']:>5.2f} {r['wr']:>5.1f} {r['wl']:>5.2f} {r['h1_ret']:>+5.0f}/{r['h2_ret']:>+5.0f}{hit}")

    OUT_JSON.write_text(json.dumps({"period": "2021-2026", "gold": gold, "yen": yen}, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

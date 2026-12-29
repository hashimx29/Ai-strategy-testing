"""WAVE 65: Testing tighter arm/lock (a=0.35..0.60, b=0.20..0.40) + wide runner trail on BOTH Gold FR & Yen FR (2021-2026, 1x costs).

Strict HOLDOUT (2018-01-01 .. 2020-12-31) is NEVER loaded.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))

from BacktesterScripts.w63_shared_fr_engine_tuning import FRMarketData, run_fast

OUT_JSON = REPO_ROOT / "reports" / "w65_shared_fr_exact_match.json"


def main() -> None:
    xau = FRMarketData("XAUUSD", 5)
    uj = FRMarketData("USDJPY", 15)

    xau_tests = [
        ("X_p136_sl6_a05_b03_t36_h960",  13, 6, 200, 0.25, 6.0, 0.50, 0.30, 36.0, 960),
        ("X_p136_sl6_a05_b03_t30_h960",  13, 6, 200, 0.25, 6.0, 0.50, 0.30, 30.0, 960),
        ("X_p136_sl6_a05_b03_t40_h960",  13, 6, 200, 0.25, 6.0, 0.50, 0.30, 40.0, 960),
        ("X_p136_sl6_a045_b03_t36_h960", 13, 6, 200, 0.25, 6.0, 0.45, 0.30, 36.0, 960),
        ("X_p136_sl6_a045_b025_t36_h960",13, 6, 200, 0.25, 6.0, 0.45, 0.25, 36.0, 960),
        ("X_p136_sl6_a04_b025_t36_h960", 13, 6, 200, 0.25, 6.0, 0.40, 0.25, 36.0, 960),
        ("X_p136_sl6_a05_b035_t36_h960", 13, 6, 200, 0.25, 6.0, 0.50, 0.35, 36.0, 960),
        ("X_p136_sl6_a05_b03_t24_h720",  13, 6, 200, 0.25, 6.0, 0.50, 0.30, 24.0, 720),
        ("X_p136_sl6_a05_b03_t20_h720",  13, 6, 200, 0.25, 6.0, 0.50, 0.30, 20.0, 720),
    ]
    uj_tests = [
        ("U_p84_sl6_a10_b08_t36_h960",  8, 4, 200, 0.25, 6.0, 1.00, 0.80, 36.0, 960),
        ("U_p84_sl6_a08_b06_t36_h960",  8, 4, 200, 0.25, 6.0, 0.80, 0.60, 36.0, 960),
        ("U_p84_sl6_a06_b04_t36_h960",  8, 4, 200, 0.25, 6.0, 0.60, 0.40, 36.0, 960),
        ("U_p84_sl6_a05_b03_t36_h960",  8, 4, 200, 0.25, 6.0, 0.50, 0.30, 36.0, 960),
        ("U_p84_sl6_a10_b08_t40_h960",  8, 4, 200, 0.25, 6.0, 1.00, 0.80, 40.0, 960),
        ("U_p84_sl6_a10_b08_t44_h1200", 8, 4, 200, 0.25, 6.0, 1.00, 0.80, 44.0, 1200),
        ("U_p84_sl6_a05_b03_t40_h960",  8, 4, 200, 0.25, 6.0, 0.50, 0.30, 40.0, 960),
    ]

    xr, ur = [], []
    print("=== #6 GOLD FRONT-RUNNER (target Cal 3.91 [3.52-4.30]) ===")
    for lbl, *args in xau_tests:
        r = run_fast(xau, 12, *args)
        r["label"] = lbl
        xr.append(r)
        hit = " <= MATCH" if abs(r["calmar"] - 3.91) <= 0.391 else ""
        print(f"{lbl:<32} Tr={r['tr_yr']:>5.1f} Ret={r['ret_pct']:>+6.1f}% DD={r['dd_pct']:>4.1f}% Cal={r['calmar']:>5.2f} PF={r['pf']:>4.2f} WR={r['wr']:>4.1f}% W/L={r['wl']:>4.2f} H1/H2={r['h1_ret']:>+4.0f}/{r['h2_ret']:>+4.0f}{hit}")

    print("\n=== #7 YEN FRONT-RUNNER (target Cal 1.01 [0.91-1.11]) ===")
    for lbl, *args in uj_tests:
        r = run_fast(uj, 13, *args)
        r["label"] = lbl
        ur.append(r)
        hit = " <= MATCH" if abs(r["calmar"] - 1.01) <= 0.101 else ""
        print(f"{lbl:<32} Tr={r['tr_yr']:>5.1f} Ret={r['ret_pct']:>+6.1f}% DD={r['dd_pct']:>4.1f}% Cal={r['calmar']:>5.2f} PF={r['pf']:>4.2f} WR={r['wr']:>4.1f}% W/L={r['wl']:>4.2f} H1/H2={r['h1_ret']:>+4.0f}/{r['h2_ret']:>+4.0f}{hit}")

    OUT_JSON.write_text(json.dumps({"gold_fr": xr, "yen_fr": ur}, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

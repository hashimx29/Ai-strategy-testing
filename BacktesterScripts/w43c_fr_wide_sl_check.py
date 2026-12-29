"""WAVE 43c: Testing wide negative RR (SL=4-6 ATR, arm=0.4-0.8 ATR, max_h=120-200) on Front-Runners (2021-2026, 1x costs)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))

from BacktesterScripts.w43b_fr_video_sweep import run_fr

OUT_JSON = REPO_ROOT / "reports" / "w43c_fr_wide_sl_check.json"


def main() -> None:
    tests = [
        # (lbl, sym, sid, pl, pr, pre, sl, arm, be_lock, trail, max_h)
        ("XAU_p42_sl4_a06_be03_t06", "XAUUSD", 12, 4, 2, 0.25, 4.0, 0.60, 0.30, 0.60, 120),
        ("XAU_p42_sl5_a06_be03_t06", "XAUUSD", 12, 4, 2, 0.25, 5.0, 0.60, 0.30, 0.60, 168),
        ("XAU_p42_sl5_a05_be03_t06", "XAUUSD", 12, 4, 2, 0.25, 5.0, 0.50, 0.30, 0.60, 168),
        ("XAU_p42_sl6_a06_be035_t08","XAUUSD", 12, 4, 2, 0.25, 6.0, 0.60, 0.35, 0.80, 168),
        ("XAU_p42_sl5_a08_be045_t08","XAUUSD", 12, 4, 2, 0.25, 5.0, 0.80, 0.45, 0.80, 168),
        ("XAU_p42_sl4_a08_be045_t08","XAUUSD", 12, 4, 2, 0.25, 4.0, 0.80, 0.45, 0.80, 120),
        ("XAU_p42_sl5_a04_be025_t04","XAUUSD", 12, 4, 2, 0.25, 5.0, 0.40, 0.25, 0.40, 120),
        ("UJ_p53_sl4_a06_be03_t06",  "USDJPY", 13, 5, 3, 0.25, 4.0, 0.60, 0.30, 0.60, 120),
        ("UJ_p53_sl5_a06_be03_t06",  "USDJPY", 13, 5, 3, 0.25, 5.0, 0.60, 0.30, 0.60, 168),
        ("UJ_p53_sl5_a08_be045_t08", "USDJPY", 13, 5, 3, 0.25, 5.0, 0.80, 0.45, 0.80, 168),
        ("UJ_p53_sl6_a06_be035_t08", "USDJPY", 13, 5, 3, 0.25, 6.0, 0.60, 0.35, 0.80, 168),
        ("UJ_p42_sl5_a06_be035_t08", "USDJPY", 13, 4, 2, 0.25, 5.0, 0.60, 0.35, 0.80, 168),
    ]
    rows = []
    print(f"{'Label':<27} {'Tr/Yr':>6} {'Ret%':>8} {'PF':>5} {'gPF':>5} {'DD%':>6} {'WR%':>5} {'gWR%':>5} {'L/S WR':>11} {'W/L':>5}")
    for lbl, sym, sid, pl, pr, pre, sl, arm, bel, trm, mh in tests:
        r = run_fr(sym, sid, pl, pr, pre, sl, arm, bel, trm, mh)
        r["label"] = lbl
        rows.append(r)
        print(f"{lbl:<27} {r['tr_yr']:>6.1f} {r['ret_pct']:>+8.2f} {r['pf']:>5.2f} {r['g_pf']:>5.2f} {r['dd_pct']:>6.2f} {r['wr']:>5.1f} {r['g_wr']:>5.1f} {r['l_wr']:>4.1f}/{r['s_wr']:>4.1f} {r['wl']:>5.2f}")
    OUT_JSON.write_text(json.dumps({"period": "2021-01-01..2026-07-16", "rows": rows}, indent=2))
    print(f"SAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

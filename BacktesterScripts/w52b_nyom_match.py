"""WAVE 52b: Push #4 NY OpenMom (1.96 -> 3.32 [2.99, 3.65]) using OR-relative stop + body + BE lock on 2021-2026."""
from __future__ import annotations
import json, sys
from pathlib import Path
REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))
from BacktesterScripts.w52_match_nyom_exact import _prep, run_one

recs, ref = _prep()
rows = []
for m, zlo, zhi, bm, sv, ex, tp, be in [
    (15, 1.3, 2.8, 0.65, 0.8, 0.60, None, None),
    (15, 1.3, 2.8, 0.65, 1.0, 0.60, None, None),
    (15, 1.4, 2.8, 0.65, 0.8, 0.60, None, None),
    (15, 1.4, 2.8, 0.65, 0.9, 0.60, None, None),
    (15, 1.4, 2.8, 0.65, 1.0, 0.60, None, 0.8),
    (15, 1.4, 2.8, 0.65, 1.0, 0.60, None, 1.0),
    (15, 1.4, 2.8, 0.60, 1.0, 0.60, None, None),
    (15, 1.4, 2.8, 0.70, 1.0, 0.60, None, None),
    (15, 1.4, 2.8, 0.65, 1.0, 0.55, None, None),
    (15, 1.4, 2.8, 0.65, 1.0, 0.50, None, None),
    (15, 1.4, 3.0, 0.65, 1.0, 0.60, None, None),
    (15, 1.3, 3.0, 0.65, 1.0, 0.55, None, None),
    (15, 1.4, 2.8, 0.65, 0.7, 0.60, None, None),
    (15, 1.4, 2.8, 0.65, 0.6, 0.60, None, None),
    (15, 1.4, 2.8, 0.65, 1.0, 0.60, 3.0,  None),
    (15, 1.4, 2.8, 0.65, 1.0, 0.60, 2.5,  None),
]:
    rows.append(run_one(recs, ref, m, zlo, zhi, bm, "or", sv, ex, tp, be))

print(f"{'Label':<46} {'Tr/Yr':>5} {'Ret%':>6} {'DD%':>5} {'Cal':>5} {'PF':>5} {'WR%':>5} {'W/L':>5} {'H1/H2':>10}")
for r in sorted(rows, key=lambda x: -x["calmar"])[:12]:
    hit = " <= MATCH" if abs(r["calmar"] - 3.32) <= 0.332 else ""
    print(f"{r['label']:<46} {r['tr_yr']:>5.1f} {r['ret_pct']:>+6.1f} {r['dd_pct']:>5.1f} {r['calmar']:>5.2f} {r['pf']:>5.2f} {r['wr']:>5.1f} {r['wl']:>5.2f} {r['h1_ret']:>+4.0f}/{r['h2_ret']:>+4.0f}{hit}")
(REPO_ROOT / "reports" / "w52b_nyom_match.json").write_text(json.dumps(rows, indent=2))

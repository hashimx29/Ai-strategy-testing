"""WAVE 50b: Final tighten on #1 Gold BO 3TF (0.65 -> 0.82 [0.738, 0.902])."""
from __future__ import annotations
import json, sys
from pathlib import Path
REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))
from BacktesterScripts.w48_match_breakouts_calmar import run_gold_bo

rows = [run_gold_bo("bb", 20, k, sl, b, tr, 200) for k, sl, b, tr in [
    (3.2, 1.5, 72, 2.5), (3.2, 1.6, 72, 2.5), (3.2, 1.7, 72, 2.5),
    (3.3, 1.5, 72, 2.5), (3.3, 1.6, 72, 2.5), (3.3, 1.7, 72, 2.5),
    (3.4, 1.5, 72, 2.5), (3.4, 1.6, 72, 2.5), (3.4, 1.7, 72, 2.5),
    (3.2, 1.5, 84, 2.5), (3.2, 1.6, 84, 2.5), (3.2, 1.6, 96, 2.5),
]]
print(f"{'Label':<36} {'Tr/Yr':>5} {'Ret%':>7} {'DD%':>5} {'Cal':>5} {'PF':>5} {'WR%':>5} {'W/L':>5} {'H1/H2':>11}")
for r in sorted(rows, key=lambda x: abs(x["calmar"] - 0.82)):
    hit = " <= MATCH" if abs(r["calmar"] - 0.82) <= 0.082 else ""
    print(f"{r['label']:<36} {r['tr_yr']:>5.1f} {r['ret_pct']:>+7.1f} {r['dd_pct']:>5.1f} {r['calmar']:>5.2f} {r['pf']:>5.2f} {r['wr']:>5.1f} {r['wl']:>5.2f} {r['h1_ret']:>+5.0f}/{r['h2_ret']:>+5.0f}{hit}")
(REPO_ROOT / "reports" / "w50b_gold_bo_match.json").write_text(json.dumps(rows, indent=2))

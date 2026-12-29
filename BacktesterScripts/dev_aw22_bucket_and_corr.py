"""DEV-ONLY Pre-Registration Audit & Bucket Table for AW_MASTER_22__Crisis12 (2018-2021 Strictly!)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))

from engine.auditor.audit import audit_script
from engine.core_engine.execution_costs import ExecutionEngine  # noqa: F401
from engine.core_engine.position_manager import PositionManager  # noqa: F401
from engine.data_feeder.data_loader import load_bars  # noqa: F401
from BacktesterScripts.goal_holdout_2022_2023 import STARTING_EQ, _clip
from BacktesterScripts.step1b_exact_base6_replication_dev_2x import DEV_END, DEV_START, _daily, _dstats
from BacktesterScripts.dev_freeze_aw_master_20 import MASTER_META, _bucket_rp
from BacktesterScripts.lab_r16_ranaldo_and_usd_squeeze_dev_2x import r_usd_squeeze

OUT_JSON = REPO_ROOT / "reports" / "dev_aw22_prereg_audit.json"


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    if not rep.passed:
        raise RuntimeError(rep.format())

    m22 = dict(MASTER_META)
    m22["USDSQ_EU_S_5d"] = ("Crisis", "S", lambda cm: r_usd_squeeze("EURUSD", -1, 1.25, 5, cm))
    m22["USDSQ_UJ_L_5d"] = ("Crisis", "L", lambda cm: r_usd_squeeze("USDJPY", 1, 1.25, 5, cm))
    MASTER_META.update(m22)

    f22 = json.loads((REPO_ROOT / "reports" / "dev_frozen_aw_master_22_2018_2021.json").read_text())["portfolios"]["AW_MASTER_22__Crisis12"]
    cols, w, sc = f22["cols"], f22["weights"], f22["sc2_d"]
    d1 = pd.DataFrame({c: _daily(_clip(m22[c][2](1.0), DEV_START, DEV_END, True)) for c in cols})
    d2 = pd.DataFrame({c: _daily(_clip(m22[c][2](2.0), DEV_START, DEV_END, True)) for c in cols})

    print("=== AW_MASTER_22__Crisis12 DEV BUCKET P&L & COST DRAG (2018-2021, sc=1.06x) ===")
    bkts = {}
    for bkt in ("Equities", "StressRev", "Energy", "Gold", "FX", "Crisis"):
        ms = [c for c in cols if m22[c][0] == bkt]
        p1 = float((sum(d1[c] * w[c] for c in ms) * sc).sum())
        p2 = float((sum(d2[c] * w[c] for c in ms) * sc).sum())
        drag = (p1 - p2)
        bkts[bkt] = {"n": len(ms), "dev_1x": round(p1, 2), "dev_2x": round(p2, 2), "extra_cost_drag": round(drag, 2)}
        print(f"  {bkt:9s} ({len(ms)} slv): DEV 1x=${p1:+6.2f} | DEV 2x=${p2:+6.2f} | 2x-1x drag=${drag:5.2f}")

    # Pairwise DD corr + bucket perturbation
    dd_mat = {}
    for c in cols:
        eq = STARTING_EQ + d2[c].cumsum()
        pk = eq.cummax().clip(lower=STARTING_EQ)
        dd_mat[c] = (eq - pk) / pk
    dd_corr = pd.DataFrame(dd_mat).corr().to_numpy(dtype=float)
    adc = float(np.nanmean(dd_corr[np.triu_indices(len(cols), 1)]))
    print(f"  Avg pairwise DD-corr (22 sleeves): {adc:+.3f}")

    rng = np.random.default_rng(11)
    base_caps = np.array([0.24, 0.11, 0.20, 0.17, 0.16, 0.12])
    b_names = ["Equities", "StressRev", "Energy", "Gold", "FX", "Crisis"]
    mos, shs = [], []
    for _ in range(1000):
        jit = base_caps * rng.uniform(0.6, 1.4, size=6)
        wt = _bucket_rp(d2, cols, {b_names[i]: float(jit[i]) for i in range(6)})
        px = sum(d2[c] * wt[c] for c in cols) * sc
        sx = _dstats(px)
        mos.append(sx["mo"]); shs.append(sx["sh"])
    pert = {
        "mo_p10": round(float(np.percentile(mos, 10)), 2),
        "mo_med": round(float(np.median(mos)), 2),
        "mo_p90": round(float(np.percentile(mos, 90)), 2),
        "sh_p10": round(float(np.percentile(shs, 10)), 2),
        "sh_med": round(float(np.median(shs)), 2),
    }
    print(f"  Bucket Perturb (1000 draws ±40%): mo% p10={pert['mo_p10']} med={pert['mo_med']} p90={pert['mo_p90']} | Sh p10={pert['sh_p10']} med={pert['sh_med']}")
    OUT_JSON.write_text(json.dumps({"buckets_dev": bkts, "avg_dd_corr": round(adc, 3), "perturb": pert}, indent=2))
    print(f"SAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

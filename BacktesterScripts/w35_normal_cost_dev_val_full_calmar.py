"""WAVE 35: Normal-cost (1x) Dev / Val / Combined stats + Calmar for all frozen portfolios.

Pure reporting on already-frozen portfolios. NO re-tuning. Vault >= 2024 untouched (v2._LOAD_END = HO_END).
Calmar = annualised return % (simple, on fresh $100) / TRUE daily max DD %.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))

from engine.auditor.audit import audit_script
from engine.core_engine.execution_costs import ExecutionEngine  # noqa: F401
from engine.core_engine.position_manager import PositionManager  # noqa: F401
from engine.data_feeder.data_loader import load_bars  # noqa: F401
from engine.research.walk_forward import true_daily_drawdown_pct
from BacktesterScripts.goal_holdout_2022_2023 import _clip
import BacktesterScripts.val_blind_wf_v2_2022_2023 as v2
import BacktesterScripts.val_blind_wf_v3_2022_2023 as v3

OUT_JSON = REPO_ROOT / "reports" / "w35_normal_cost_dev_val_full_calmar.json"


def _stats(s: pd.Series) -> dict:
    yrs = len(s) / 365.25
    mo = yrs * 12.0
    tot = float(s.sum())
    dd = true_daily_drawdown_pct(s, v2.STARTING_EQ)
    ann = tot / yrs
    ms = s.resample("ME").sum()
    return {
        "monthly_pct": round(tot / mo, 2),
        "annual_pct": round(ann, 1),
        "max_dd_pct": round(dd, 2),
        "calmar": round(ann / dd, 2) if dd > 0 else 0.0,
        "months_pos_pct": round(float((ms > 0).mean() * 100.0), 1),
        "worst_month_pct": round(float(ms.min()), 2),
    }


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    if not rep.passed:
        raise RuntimeError(rep.format())

    v2._LOAD_END = v2.HO_END
    fns = dict(v2.SLEEVES)
    fns["OUTD_US30_s10_h1"] = lambda cm: v3.slv_outd_val("US30", cm, 1.0, 1)
    fns["OUTD_XAUUSD_s10_h2"] = lambda cm: v3.slv_outd_val("XAUUSD", cm, 1.0, 2)
    fns["OUTD_EURGBP_s10_h1"] = lambda cm: v3.slv_outd_val("EURGBP", cm, 1.0, 1)
    t1 = {c: _clip(fn(1.0), v2.DEV_START, v2.HO_END, True) for c, fn in fns.items()}

    fz = {
        "v2": json.loads((REPO_ROOT / "reports" / "dev_frozen_wf_v2_pre_val.json").read_text()),
        "v3": json.loads((REPO_ROOT / "reports" / "dev_frozen_wf_v3_pre_val.json").read_text()),
        "rs": json.loads((REPO_ROOT / "reports" / "dev_frozen_rocksolid_ablation.json").read_text()),
        "ch": json.loads((REPO_ROOT / "reports" / "dev_frozen_rs_cluster_half_ablation.json").read_text()),
    }
    ports = {}
    for k, d in fz["v2"]["ports_max_yrdd_995"].items():
        ports[k] = d["eff_mults"]
    for src in ("v3", "rs", "ch"):
        for k, d in fz[src]["portfolios"].items():
            ports[k] = d["eff_mults"]

    out = {}
    print(f"{'Portfolio':<20} | {'PERIOD':<5} {'Mo%':>6} {'Ann%':>6} {'MaxDD':>6} {'Calmar':>6} {'Mo+%':>5} {'WrstMo':>7}")
    for lbl, em in ports.items():
        s = sum(v2._daily(t1[c], v2.DAYS_FULL) * m for c, m in em.items())
        parts = {"DEV": s[s.index < v2.HO_START], "VAL": s[s.index >= v2.HO_START], "FULL": s}
        out[lbl] = {p: _stats(x) for p, x in parts.items()}
        for p in ("DEV", "VAL", "FULL"):
            r = out[lbl][p]
            print(f"{lbl:<20} | {p:<5} {r['monthly_pct']:>+6.2f} {r['annual_pct']:>+6.1f} {r['max_dd_pct']:>6.2f} {r['calmar']:>6.2f} {r['months_pos_pct']:>5.1f} {r['worst_month_pct']:>+7.2f}")
    for p in ("DEV", "VAL", "FULL"):
        top = sorted(out, key=lambda k: -out[k][p]["calmar"])[:3]
        print(f"BEST CALMAR {p}: " + " | ".join(f"{k} {out[k][p]['calmar']:.2f}" for k in top))
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"SAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

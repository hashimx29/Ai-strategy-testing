"""ONE-SHOT BLIND 2022-2023 VALIDATION: RS_CH Cluster-Deduplicated Ablation (RS_CH_IV_21, RS_CH_EW_21, RS_CH_ZSW_IV_14).

HARD UTC GUARD blocks running before UNLOCK_UTC = 2026-12-29 07:02:03Z!
Vault >= 2024-01-01 permanently sealed via _load_full_pre2024!
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))

from engine.auditor.audit import audit_script
from engine.core_engine.execution_costs import ExecutionEngine  # noqa: F401
from engine.core_engine.position_manager import PositionManager  # noqa: F401
from engine.data_feeder.data_loader import load_bars  # noqa: F401
from engine.research.walk_forward import cost_decomposition
from BacktesterScripts.goal_holdout_2022_2023 import _clip
import BacktesterScripts.val_blind_wf_v2_2022_2023 as v2
import BacktesterScripts.val_blind_wf_v3_2022_2023 as v3

FROZEN_CH = REPO_ROOT / "reports" / "dev_frozen_rs_cluster_half_ablation.json"
OUT_JSON = REPO_ROOT / "reports" / "val_blind_rs_ch_2022_2023.json"
UNLOCK_UTC = datetime(2026, 12, 29, 7, 2, 3, tzinfo=timezone.utc)
N_TRIALS = 1360


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    if not rep.passed:
        raise RuntimeError(rep.format())

    now_utc = datetime.now(timezone.utc)
    if now_utc < UNLOCK_UTC:
        raise RuntimeError(f"HARD GUARD: Locked until {UNLOCK_UTC.isoformat()} (now={now_utc.isoformat()})")

    frz = json.loads(FROZEN_CH.read_text())
    v2._LOAD_END = v2.HO_END
    fns = dict(v2.SLEEVES)
    fns["OUTD_US30_s10_h1"] = lambda cm: v3.slv_outd_val("US30", cm, 1.0, 1)
    fns["OUTD_XAUUSD_s10_h2"] = lambda cm: v3.slv_outd_val("XAUUSD", cm, 1.0, 2)
    fns["OUTD_EURGBP_s10_h1"] = lambda cm: v3.slv_outd_val("EURGBP", cm, 1.0, 1)

    t1 = {c: _clip(fn(1.0), v2.DEV_START, v2.HO_END, True) for c, fn in fns.items()}
    t2 = {c: _clip(fn(2.0), v2.DEV_START, v2.HO_END, True) for c, fn in fns.items()}

    out = {}
    print("\n=== RS_CH CLUSTER-DEDUPLICATED ABLATION: BLIND 2022-2023 VAL & FULL 6-YR (2018-2023) ===")
    for lbl, pinfo in frz["portfolios"].items():
        em = pinfo["eff_mults"]
        def _ps(tmap, idx, no_swp=False):
            return sum(v2._daily(tmap[c], idx, add_back_swap=no_swp) * mul for c, mul in em.items())
        h1 = v2._summ(_ps(t1, v2.DAYS_HO), N_TRIALS)
        h2 = v2._summ(_ps(t2, v2.DAYS_HO), N_TRIALS)
        f1 = v2._summ(_ps(t1, v2.DAYS_FULL), N_TRIALS)
        f2 = v2._summ(_ps(t2, v2.DAYS_FULL), N_TRIALS)
        h2_ns = v2._summ(_ps(t2, v2.DAYS_HO, True), N_TRIALS)
        swp = tf = g = 0.0
        for c, mul in em.items():
            dec = cost_decomposition(_clip(t1[c], v2.HO_START, v2.HO_END, True))
            g += dec["gross_usd"] * mul; swp += dec["swap_usd"] * mul; tf += dec["total_fric_usd"] * mul
        out[lbl] = {
            "ho_1x": h1, "ho_2x": h2, "full_1x": f1, "full_2x": f2, "ho_2x_noswap_diag": h2_ns,
            "val_cost_1x": {"gross": round(g, 2), "swap": round(swp, 2), "tot_fric": round(tf, 2), "swap_pct_fric": round(swp / max(tf, 1e-6) * 100.0, 1) if tf > 0 else 0.0},
        }
        print(f"  {lbl:<16}: HO1={h1['raw_m']:+.2f}%({h1['dDD']:.1f}%) HO2={h2['raw_m']:+.2f}%({h2['dDD']:.1f}%) 22/23={h2['yr_pnl']} | 6Y_1x ShM={f1['sh_med_m']:+.2f}% dDD={f1['dDD']:.1f}% ({f1['yp']}/6+) | 6Y_2x ShM={f2['sh_med_m']:+.2f}% dDD={f2['dDD']:.1f}% ({f2['yp']}/6+) | Swp={out[lbl]['val_cost_1x']['swap_pct_fric']:.1f}%")
    OUT_JSON.write_text(json.dumps({"unlocked_utc": now_utc.isoformat(), "portfolios": out}, indent=2))
    print(f"SAVED: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

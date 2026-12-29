"""WAVE 30: Strict DEV Torture, Cost Ladder, Drop-1-Market & Geometric Compounding for RS_CH_IV_21 & RS_CH_ZSW_IV_14.

STRICTLY < 2022-01-01! Zero peeking at 2022-2023! Vault >=2024 sealed!
"""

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
from engine.research.walk_forward import compute_normalized_return, true_daily_drawdown_pct
from BacktesterScripts.goal_holdout_2022_2023 import _clip
from BacktesterScripts.dev_build_and_wf_v2_2018_2021 import DAYS_DEV, DEV_END, DEV_START, SLEEVES, STARTING_EQ, _daily
from BacktesterScripts.dev_wf_v3_with_outd_freeze import OUTD_SLEEVES

OUT_JSON = REPO_ROOT / "reports" / "w30_rs_ch_torture_and_compounding_dev.json"


def _sim_geom(dser_pct: pd.Series, start_bal: float = 1000.0) -> dict:
    r = dser_pct.to_numpy(dtype=float) / 100.0
    eq = start_bal * np.cumprod(np.maximum(1.0 + r, 1e-6))
    pk = np.maximum.accumulate(np.insert(eq, 0, start_bal))[1:]
    dd = float(abs(((eq - pk) / np.maximum(pk, start_bal) * 100.0).min()))
    cagr = float(((max(eq[-1], 1e-6) / start_bal) ** (1.0 / 4.0) - 1.0) * 100.0)
    return {"mult": round(float(eq[-1] / start_bal), 2), "cagr_pct": round(cagr, 1), "g_dd_pct": round(dd, 2)}


def _bs_2yr(darr: np.ndarray, scale_edge: float = 1.0, n_sim: int = 10000, blk: int = 10) -> dict:
    rng = np.random.default_rng(30)
    n_src = len(darr); n_out = n_src // 2; n_blk = int(np.ceil(n_out / blk))
    adj = darr - float(darr.mean()) * (1.0 - scale_edge)
    mos, dds = np.empty(n_sim), np.empty(n_sim)
    for b in range(n_sim):
        starts = rng.integers(0, n_src - blk + 1, size=n_blk)
        sim = adj[np.concatenate([np.arange(s, s + blk) for s in starts])[:n_out]]
        eq = STARTING_EQ + np.cumsum(sim)
        pk = np.maximum.accumulate(np.insert(eq, 0, STARTING_EQ))[1:]
        mos[b] = sim.sum() / 24.0
        dds[b] = abs(((eq - pk) / np.maximum(pk, STARTING_EQ) * 100.0).min())
    return {
        "mo_p5": round(float(np.percentile(mos, 5)), 2),
        "mo_p50": round(float(np.percentile(mos, 50)), 2),
        "mo_p95": round(float(np.percentile(mos, 95)), 2),
        "p_pos": round(float((mos > 0).mean()), 4),
        "p_ge3": round(float((mos >= 3.0).mean()), 4),
        "p_dd_le10": round(float((dds <= 10.0).mean()), 4),
    }


def _drop_mkt(c: str, grp: str) -> bool:
    if grp == "US100": return "US100" in c
    if grp == "US30": return "US30" in c
    if grp == "GOLD": return ("XAUUSD" in c) or ("_AU_" in c)
    if grp == "BRENT": return ("BRENT" in c) or ("_BR_" in c)
    if grp == "FX": return any(k in c for k in ("EURGBP", "USDJPY", "_UJ_"))
    return False


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    if not rep.passed:
        raise RuntimeError(rep.format())

    frz = json.loads((REPO_ROOT / "reports" / "dev_frozen_rs_cluster_half_ablation.json").read_text())
    needed = sorted({c for p in frz["portfolios"].values() for c in p["eff_mults"]})
    fns = {c: (OUTD_SLEEVES[c] if c in OUTD_SLEEVES else SLEEVES[c][4]) for c in needed}

    dfs = {}
    for cm in (1.0, 2.0, 2.5, 3.0, 3.5):
        dfs[cm] = pd.DataFrame({c: _daily(_clip(fn(cm), DEV_START, DEV_END, True)) for c, fn in fns.items()}, index=DAYS_DEV)

    out = {}
    print("=== WAVE 30: RS_CH CLUSTER-DEDUP DEV TORTURE & GEOMETRIC COMPOUNDING (2018-2021) ===")
    for lbl in ("RS_CH_IV_21", "RS_CH_EW_21", "RS_CH_ZSW_IV_14"):
        em = frz["portfolios"][lbl]["eff_mults"]
        lad = {}
        for cm in (2.0, 2.5, 3.0, 3.5):
            s = sum(dfs[cm][c] * m for c, m in em.items())
            lad[f"{cm:.1f}x"] = compute_normalized_return(s, 3.0, STARTING_EQ, 0.70).shaved_above_median_mo_pct
        dm = {}
        for grp in ("US100", "US30", "GOLD", "BRENT", "FX"):
            s = sum(dfs[2.0][c] * m for c, m in em.items() if not _drop_mkt(c, grp))
            dm[f"no_{grp}"] = compute_normalized_return(s, 3.0, STARTING_EQ, 0.70).shaved_above_median_mo_pct
        p1 = sum(dfs[1.0][c] * m for c, m in em.items())
        p2 = sum(dfs[2.0][c] * m for c, m in em.items())
        gf2 = _sim_geom(p2)
        gc2 = _sim_geom(p2 * (6.50 / 9.95))
        gc1 = _sim_geom(p1 * (6.50 / 9.95))
        bs2_0 = _bs_2yr(p2.to_numpy(dtype=float), 1.0)
        bs2_50 = _bs_2yr(p2.to_numpy(dtype=float), 0.5)
        out[lbl] = {"ladder_shM": lad, "drop_mkt_shM": dm, "geom_full_2x": gf2, "geom_cons650_2x": gc2, "geom_cons650_1x": gc1, "bs_2yr_2x_dec0": bs2_0, "bs_2yr_2x_dec50": bs2_50}
        print(f"  {lbl:<16} | lad: {lad} | no_US100={dm['no_US100']:+.2f}% no_US30={dm['no_US30']:+.2f}%")
        print(f"    CONS 6.5%: 2x={gc2['mult']:.2f}x ({gc2['cagr_pct']:.1f}% CAGR, gDD={gc2['g_dd_pct']:.1f}%) | 1x={gc1['mult']:.2f}x ({gc1['cagr_pct']:.1f}% CAGR, gDD={gc1['g_dd_pct']:.1f}%)")
        print(f"    2yr BS 2x (dec50%): P5={bs2_50['mo_p5']:+.2f}% P50={bs2_50['mo_p50']:+.2f}% P95={bs2_50['mo_p95']:+.2f}% P(>0)={bs2_50['p_pos']*100:.1f}%")

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"SAVED: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

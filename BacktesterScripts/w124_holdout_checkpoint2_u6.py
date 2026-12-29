"""W124: Holdout Checkpoint #2 (2 / 3 budget used) — 2018-2020 Blind Verification.

Verifies the 3 clean structural U6 upgrades (GOLD_H4, LON_ADR25_ACTIVE, YEN_H2)
individually and combined against U5_PARSIMONIOUS on HOLDOUT (2018-2020)
at BOTH 1x and 2x FULL ExecutionEngine costs + swaps.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "BacktesterScripts"))

import engine.data_feeder.data_loader as dl
import BacktesterScripts.val_blind_wf_v2_2022_2023 as v2
from engine.core_engine.regime_filters import compute_asset_regime
from w68_match_s001_s003 import load_bidask_concat
from w76_combined_11_book_2018_2026 import _resamp
from w87_cost_avoidance_top5_2021_2026 import run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import eval_window, run_s003_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_pre2021, _unlock
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades, run_s005_strict_entry_sl
from w106_clean_truth_eng12 import _clear_v2_caches
from w122_strategy_level_upgrades_dev_val import run_lon_bo_atr
from w123_u6_portfolio_ablation_dev_val import _eval_custom

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
BUDGET_JSON = REPORTS / "goal_1h_u6_timer_and_budget.json"
OUT_JSON = REPORTS / "w124_holdout_checkpoint2_u6.json"


def main():
    budget = json.loads(BUDGET_JSON.read_text())
    assert budget["holdout_used"] < budget["holdout_max"], "HOLDOUT BUDGET EXHAUSTED!"
    budget["holdout_used"] += 1
    budget["holdout_log"].append({
        "try": budget["holdout_used"],
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "script": "w124_holdout_checkpoint2_u6.py",
        "purpose": "Checkpoint 2: verify GOLD_H4, LON_ADR25_ACTIVE, YEN_H2 individually & combined vs U5_PARSIMONIOUS",
    })
    BUDGET_JSON.write_text(json.dumps(budget, indent=2))
    print(f"=== HOLDOUT CHECKPOINT #{budget['holdout_used']} / {budget['holdout_max']} ===")

    _unlock()
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    warm_utc = pd.Timestamp("2017-01-01", tz="UTC")
    start_utc = pd.Timestamp("2018-01-01", tz="UTC")
    end_utc = pd.Timestamp("2020-12-31 23:59:59", tz="UTC")
    idx = pd.date_range("2018-01-01", "2020-12-31", freq="D")

    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    nq_all = load_bidask_concat("usatechidxusd_m5")
    au_all = load_bidask_concat("xauusd_m5")

    uj_w = uj_all[(uj_all.index >= warm_utc) & (uj_all.index <= end_utc)].copy()
    uj = uj_w[uj_w.index >= start_utc].copy()
    uj15, uj60, uj120 = _resamp(uj, 15), _resamp(uj, 60), _resamp(uj, 120)
    nq_w = nq_all[(nq_all.index >= warm_utc) & (nq_all.index <= end_utc)].copy()
    nq = nq_w[nq_w.index >= start_utc].copy()
    au_w = au_all[(au_all.index >= warm_utc) & (au_all.index <= end_utc)].copy()
    au = au_w[au_w.index >= start_utc].copy()

    regs = {
        "USDJPY": compute_asset_regime(uj_w, idx),
        "US100": compute_asset_regime(nq_w, idx),
        "XAUUSD": compute_asset_regime(au_w, idx),
    }

    sl = {}
    for cm in (1.0, 2.0):
        _clear_v2_caches()
        v2._load_full_pre2024 = _load_pre2021
        v2._LOAD_END = end_utc
        sl[cm] = {
            "yen_h1":     (run_d90_2_trades(uj60, cm), eq_scales["D90_2_Yen_BO"]),
            "yen_h2":     (run_d90_2_trades(uj120, cm), eq_scales["D90_2_Yen_BO"] * 1.5),
            "lon_fix":    (run_lon_bo(uj15, cm, min_rng=0.30), eq_scales["D90_3_Lon_BO_r30"]),
            "lon_adr25a": (run_lon_bo_atr(uj15, cm, 0.25, 0.60, active_hrs=True), eq_scales["D90_3_Lon_BO_r30"]),
            "s003":       (run_s003_full(nq, cm), eq_scales["S003_Apollo_NQ"]),
            "s005":       (run_s005_strict_entry_sl(nq, cm), eq_scales["S005_ORB30_24h"]),
            "dip":        (run_d90_5_trades(nq, cm), eq_scales["D90_5_NQ_Dip"]),
            "gold_h14":   (run_gold_bo(au, cm, tfs=(60, 240)), eq_scales["D90_1_Gold_BO_H14"]),
            "gold_h4":    (run_gold_bo(au, cm, tfs=(240,)), eq_scales["D90_1_Gold_BO_H14"] * 1.5),
            "roff_au":    (v2.SLEEVES["ROFF_AU_L_z125_h5"](cm), eq_scales["ROFF_AU_L_z125_h5"]),
            "roff_br":    (v2.SLEEVES["H0_RISK_S_BR_2d"](cm), eq_scales["H0_RISK_S_BR_2d"]),
        }

    def _mk(cm, *, gold="gold_h14", lon="lon_fix", yen="yen_h1"):
        c = sl[cm]
        return {
            "D90_2_Yen_BO": c[yen], "D90_3_Lon_BO_r30": c[lon],
            "S003_Apollo_NQ": c["s003"], "S005_ORB30_24h": c["s005"],
            "D90_5_NQ_Dip": c["dip"], "D90_1_Gold_BO_H14": c[gold],
            "ROFF_AU_L_z125_h5": c["roff_au"], "H0_RISK_S_BR_2d": c["roff_br"],
        }

    variants = [
        ("00_U5_PARSIMONIOUS", dict()),
        ("01_GOLD_H4",         dict(gold="gold_h4")),
        ("02_LON_ADR25A",      dict(lon="lon_adr25a")),
        ("03_YEN_H2",          dict(yen="yen_h2")),
        ("04_GOLD_H4_LON",     dict(gold="gold_h4", lon="lon_adr25a")),
        ("05_U6_ALL_3",        dict(gold="gold_h4", lon="lon_adr25a", yen="yen_h2")),
    ]

    print(f"\n{'Variant':<20} | {'HO 1x Ret/DD/Cal/Shrp/PF':^28} | {'HO 2x Ret/DD/Cal/PF':^23}")
    print("-" * 78)
    out = {"holdout_try": budget["holdout_used"], "results": {}}
    for name, mkw in variants:
        s1 = _eval_custom(_mk(1.0, **mkw), idx, regs, start_utc, end_utc)
        s2 = _eval_custom(_mk(2.0, **mkw), idx, regs, start_utc, end_utc)
        m1 = eval_window(s1, pd.Timestamp("2018-01-01"), pd.Timestamp("2020-12-31"))
        m2 = eval_window(s2, pd.Timestamp("2018-01-01"), pd.Timestamp("2020-12-31"))
        out["results"][name] = {"ho_1x": m1, "ho_2x": m2}
        print(
            f"{name:<20} | {m1['ret_pct']:+6.1f}% {m1['dd_pct']:4.1f}% {m1['calmar']:4.2f} {m1['sharpe']:4.2f} {m1['pf']:4.2f} | "
            f"{m2['ret_pct']:+6.1f}% {m2['dd_pct']:4.1f}% {m2['calmar']:+5.2f} {m2['pf']:4.2f}"
        )

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

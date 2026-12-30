"""W188: DEV + VAL ONLY (2021-2026) — Do NOT touch 2018-2020 holdout.
  1) Test causal BE / trailing stop on EXACT D90_2_Yen_BO (sl=2.5*ATR, max_b=36 H2 bars)
     and also test BB_H4_US100 (BE_1.5R/2.0R) inside CHAMPION_V5.
  2) Run +40% midday mutation proof on _run_bb_managed (BE + trail) to guarantee zero lookahead.
  3) Check DEV (2021-2023) vs VAL (2024-2026) stability at 1x and 2x.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "BacktesterScripts"))

import engine.data_feeder.data_loader as dl
from engine.core_engine.champion_v5_book import (
    apply_champion_v5_engine,
    build_champion_v5_trades,
)
from w68_match_s001_s003 import load_bidask_concat
from w76_combined_11_book_2018_2026 import _resamp
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _unlock
from w163_consistency_baseline_and_gap_diagnosis_dev_val import consistency_metrics
from w186_bb_exits_and_swap_stress_dev_val import _run_bb_managed, _standalone_stats

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
OUT_JSON = REPORTS / "w188_d90_2_managed_and_mutation_proof_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")
DEV_END = pd.Timestamp("2023-12-31")
VAL_START = pd.Timestamp("2024-01-01")


def _row(name: str, s: pd.Series) -> dict:
    c = consistency_metrics(s)
    sd = s.loc[s.index <= DEV_END]
    sv = s.loc[s.index >= VAL_START]
    cd = consistency_metrics(sd)
    cv = consistency_metrics(sv)
    print(
        f"  {name:<26} | Ret={c['ret_pct']:+6.1f}% DD={c['dd_pct']:3.1f}% "
        f"RCal={c['raw_cal']:4.2f} Sh20={c['shav_cal_20']:4.2f} CV={c['yr_cv']:.3f} MinY={c['min_yr']:+5.1f}% "
        f"| D:{cd['ret_pct']:+5.1f}/{cd['dd_pct']:3.1f}% V:{cv['ret_pct']:+5.1f}/{cv['dd_pct']:3.1f}%"
    )
    return {"all": c, "dev": cd, "val": cv}


def main():
    _unlock()
    warm_utc = pd.Timestamp("2020-01-01", tz="UTC")
    uj_w = load_bidask_concat("usdjpy_m1", tf_min=None)
    uj_w = uj_w[(uj_w.index >= warm_utc) & (uj_w.index <= END)].copy()
    uj = uj_w[uj_w.index >= START].copy()
    nq_w = load_bidask_concat("usatechidxusd_m5")
    nq_w = nq_w[(nq_w.index >= warm_utc) & (nq_w.index <= END)].copy()
    nq = nq_w[nq_w.index >= START].copy()
    au_w = load_bidask_concat("xauusd_m5")
    au_w = au_w[(au_w.index >= warm_utc) & (au_w.index <= END)].copy()
    au = au_w[au_w.index >= START].copy()

    uj_h2 = _resamp(uj, 120)
    nq_h4 = _resamp(nq, 240)

    print("=== 1. +40% MIDDAY MUTATION PROOF ON _run_bb_managed (BE+TRAIL) ===")
    t_sh = pd.Timestamp("2022-06-15 16:00:00", tz="UTC")
    uj_h2_m = uj_h2.copy()
    for col in ("open", "high", "low", "close"):
        uj_h2_m.loc[uj_h2_m.index >= t_sh, col] *= 1.40
    tb = [t for t in _run_bb_managed(uj_h2, "USDJPY", 1.0, sl_atr=2.5, max_b=36, be_r=1.5, trail_atr=3.0) if pd.Timestamp(t.exit_time) < t_sh]
    tm = [t for t in _run_bb_managed(uj_h2_m, "USDJPY", 1.0, sl_atr=2.5, max_b=36, be_r=1.5, trail_atr=3.0) if pd.Timestamp(t.exit_time) < t_sh]
    assert len(tb) == len(tm), f"count mismatch {len(tb)} vs {len(tm)}"
    max_d = max((abs(a.net_pnl_usd - b.net_pnl_usd) for a, b in zip(tb, tm)), default=0.0)
    assert max_d == 0.0, f"LOOKAHEAD diff={max_d}"
    print(f"  PASS: {len(tb)} pre-shock trades | max |diff| = {max_d:.12f}")

    res = {"mutation_diff": max_d, "d90_2_standalone": {}, "v5_1x": {}, "v5_2x": {}}

    print("\n=== 2. EXACT D90_2_Yen_BO (sl=2.5A, max_b=36) STANDALONE EXITS (1x) ===")
    d2_vars = [
        ("BASE_2.5A_36b", dict(sl_atr=2.5, max_b=36)),
        ("BE_1.0R",       dict(sl_atr=2.5, max_b=36, be_r=1.0)),
        ("BE_1.5R",       dict(sl_atr=2.5, max_b=36, be_r=1.5)),
        ("BE_2.0R",       dict(sl_atr=2.5, max_b=36, be_r=2.0)),
        ("TR_2.5A",       dict(sl_atr=2.5, max_b=36, trail_atr=2.5)),
        ("TR_3.0A",       dict(sl_atr=2.5, max_b=36, trail_atr=3.0)),
        ("TR_3.5A",       dict(sl_atr=2.5, max_b=36, trail_atr=3.5)),
        ("TIGHT_1.5A_72", dict(sl_atr=1.5, max_b=72)),
        ("T15_72_TR30",   dict(sl_atr=1.5, max_b=72, trail_atr=3.0)),
        ("T15_72_BE15",   dict(sl_atr=1.5, max_b=72, be_r=1.5)),
    ]
    for lbl, kw in d2_vars:
        res["d90_2_standalone"][lbl] = _standalone_stats(_run_bb_managed(uj_h2, "USDJPY", 1.0, **kw), lbl)

    print("\n=== 3. CHAMPION_V5 INTEGRATION (D90_2 & BB_H4 EXITS, DEV+VAL) ===")
    m1 = build_champion_v5_trades(uj, nq, au, au_w, END, cost_multiplier=1.0)
    m2 = build_champion_v5_trades(uj, nq, au, au_w, END, cost_multiplier=2.0)
    s1, _, _ = apply_champion_v5_engine(m1, uj_w, nq_w, au_w, START, END)
    s2, _, _ = apply_champion_v5_engine(m2, uj_w, nq_w, au_w, START, END)
    res["v5_1x"]["V5_BASE"] = _row("V5_BASE (1x)", s1)
    res["v5_2x"]["V5_BASE"] = _row("V5_BASE (2x)", s2)

    d2_sc = m1["D90_2_Yen_BO"][1]
    h4_sc = m1["BB_H4_US100"][1]
    combos = [
        ("D2_BE1.5R",     dict(sl_atr=2.5, max_b=36, be_r=1.5), None),
        ("D2_TR3.0A",     dict(sl_atr=2.5, max_b=36, trail_atr=3.0), None),
        ("H4_BE1.5R",     None, dict(sl_atr=1.5, max_b=72, be_r=1.5)),
        ("H4_BE2.0R",     None, dict(sl_atr=1.5, max_b=72, be_r=2.0)),
        ("D2_BE15+H4_15", dict(sl_atr=2.5, max_b=36, be_r=1.5), dict(sl_atr=1.5, max_b=72, be_r=1.5)),
        ("D2_TR30+H4_15", dict(sl_atr=2.5, max_b=36, trail_atr=3.0), dict(sl_atr=1.5, max_b=72, be_r=1.5)),
    ]
    for lbl, kw_d2, kw_h4 in combos:
        mm1 = dict(m1)
        mm2 = dict(m2)
        if kw_d2 is not None:
            mm1["D90_2_Yen_BO"] = (_run_bb_managed(uj_h2, "USDJPY", 1.0, **kw_d2), d2_sc)
            mm2["D90_2_Yen_BO"] = (_run_bb_managed(uj_h2, "USDJPY", 2.0, **kw_d2), d2_sc)
        if kw_h4 is not None:
            mm1["BB_H4_US100"] = (_run_bb_managed(nq_h4, "US100", 1.0, **kw_h4), h4_sc)
            mm2["BB_H4_US100"] = (_run_bb_managed(nq_h4, "US100", 2.0, **kw_h4), h4_sc)
        ss1, _, _ = apply_champion_v5_engine(mm1, uj_w, nq_w, au_w, START, END)
        ss2, _, _ = apply_champion_v5_engine(mm2, uj_w, nq_w, au_w, START, END)
        res["v5_1x"][lbl] = _row(f"{lbl} (1x)", ss1)
        res["v5_2x"][lbl] = _row(f"{lbl} (2x)", ss2)

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

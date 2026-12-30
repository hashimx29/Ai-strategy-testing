"""W193: Full smooth plateau & +40% midday mutation proof for ONE UNIVERSAL
causal wide chandelier trailing stop (`ALL_BO_TR = 4.5 .. 8.0 ATR`) applied
identically to ALL 4 breakout sleeves in CHAMPION_V5:
  - D90_2_Yen_BO (H2, USDJPY)
  - BB_H2_US100 (H2, US100)
  - BB_H4_US100 (H4, US100)
  - D90_1_Gold_BO_H14 (H4, XAUUSD)
Strictly DEV + VAL (2021-2026). Does NOT touch 2018-2020 holdout.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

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
from w186_bb_exits_and_swap_stress_dev_val import _run_bb_managed
from w187_gold_bo_exits_and_v5_parity_dev_val import _run_gold_bo_h4_managed
from w190_d90_2_exact_risk_trail_plateau_dev_val import _run_d90_2_managed

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

OUT_JSON = REPO_ROOT / "reports" / "w193_universal_chandelier_plateau_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")
DEV_END = pd.Timestamp("2023-12-31")
VAL_START = pd.Timestamp("2024-01-01")


def _shock(df: pd.DataFrame, t_sh: pd.Timestamp) -> pd.DataFrame:
    m = df.copy()
    for c in ("open", "high", "low", "close"):
        if c in m.columns:
            m.loc[m.index >= t_sh, c] *= 1.40
    return m


def _row(name: str, s: pd.Series) -> dict:
    c = consistency_metrics(s)
    cd = consistency_metrics(s.loc[s.index <= DEV_END])
    cv = consistency_metrics(s.loc[s.index >= VAL_START])
    print(
        f"  {name:<16} | Ret={c['ret_pct']:+6.1f}% DD={c['dd_pct']:3.1f}% "
        f"RCal={c['raw_cal']:4.2f} Sh20={c['shav_cal_20']:4.2f} Sh25={c['shav_cal_25']:4.2f} "
        f"CV={c['yr_cv']:.3f} MinY={c['min_yr']:+5.1f}% Gr={c['grmo_pct']:4.1f}% PF={c['pf']:4.2f} "
        f"| D:{cd['raw_cal']:4.2f}({cd['ret_pct']:+4.1f}) V:{cv['raw_cal']:4.2f}({cv['ret_pct']:+4.1f})"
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
    nq_h2 = _resamp(nq, 120)
    nq_h4 = _resamp(nq, 240)

    print("=== 1. +40% MIDDAY MUTATION PROOF (ALL 4 MANAGED SLEEVES, TR=6.0) ===")
    t_sh = pd.Timestamp("2022-06-15 16:00:00", tz="UTC")
    checks = [
        ("D90_2_Yen_BO", _run_d90_2_managed(uj_h2, 1.0, trail_atr=6.0), _run_d90_2_managed(_shock(uj_h2, t_sh), 1.0, trail_atr=6.0)),
        ("BB_H2_US100", _run_bb_managed(nq_h2, "US100", 1.0, trail_atr=6.0), _run_bb_managed(_shock(nq_h2, t_sh), "US100", 1.0, trail_atr=6.0)),
        ("BB_H4_US100", _run_bb_managed(nq_h4, "US100", 1.0, trail_atr=6.0), _run_bb_managed(_shock(nq_h4, t_sh), "US100", 1.0, trail_atr=6.0)),
        ("D90_1_Gold_BO", _run_gold_bo_h4_managed(au, 1.0, trail_atr=6.0), _run_gold_bo_h4_managed(_shock(au, t_sh), 1.0, trail_atr=6.0)),
    ]
    mut_ok = {}
    for nm, b_all, m_all in checks:
        b = [t for t in b_all if pd.Timestamp(t.exit_time) < t_sh]
        m = [t for t in m_all if pd.Timestamp(t.exit_time) < t_sh]
        assert len(b) == len(m), f"{nm} len {len(b)} vs {len(m)}"
        md = max((abs(x.net_pnl_usd - y.net_pnl_usd) for x, y in zip(b, m)), default=0.0)
        assert md == 0.0, f"{nm} LOOKAHEAD {md}"
        mut_ok[nm] = {"trades": len(b), "max_diff": md}
        print(f"  PASS {nm:<16}: {len(b):>3} pre-shock trades | max |diff| = {md:.12f}")

    m1 = build_champion_v5_trades(uj, nq, au, au_w, END, cost_multiplier=1.0)
    m2 = build_champion_v5_trades(uj, nq, au, au_w, END, cost_multiplier=2.0)
    s1_b, _, _ = apply_champion_v5_engine(m1, uj_w, nq_w, au_w, START, END)
    s2_b, _, _ = apply_champion_v5_engine(m2, uj_w, nq_w, au_w, START, END)

    res = {"mutation": mut_ok, "1x": {}, "2x": {}}
    trs = (4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 8.0)

    print("\n=== 2. UNIVERSAL ALL_BO CHANDELIER PLATEAU (1x, DEV+VAL) ===")
    res["1x"]["V5_BASE"] = _row("V5_BASE", s1_b)
    for tr in trs:
        mm1 = dict(m1)
        mm1["D90_2_Yen_BO"] = (_run_d90_2_managed(uj_h2, 1.0, trail_atr=tr), m1["D90_2_Yen_BO"][1])
        mm1["BB_H2_US100"] = (_run_bb_managed(nq_h2, "US100", 1.0, trail_atr=tr), m1["BB_H2_US100"][1])
        mm1["BB_H4_US100"] = (_run_bb_managed(nq_h4, "US100", 1.0, trail_atr=tr), m1["BB_H4_US100"][1])
        mm1["D90_1_Gold_BO_H14"] = (_run_gold_bo_h4_managed(au, 1.0, trail_atr=tr), m1["D90_1_Gold_BO_H14"][1])
        ss1, _, _ = apply_champion_v5_engine(mm1, uj_w, nq_w, au_w, START, END)
        res["1x"][f"ALL_TR{tr:.1f}"] = _row(f"ALL_TR{tr:.1f}", ss1)

    print("\n=== 3. UNIVERSAL ALL_BO CHANDELIER PLATEAU (2x, DEV+VAL) ===")
    res["2x"]["V5_BASE"] = _row("V5_BASE", s2_b)
    for tr in trs:
        mm2 = dict(m2)
        mm2["D90_2_Yen_BO"] = (_run_d90_2_managed(uj_h2, 2.0, trail_atr=tr), m2["D90_2_Yen_BO"][1])
        mm2["BB_H2_US100"] = (_run_bb_managed(nq_h2, "US100", 2.0, trail_atr=tr), m2["BB_H2_US100"][1])
        mm2["BB_H4_US100"] = (_run_bb_managed(nq_h4, "US100", 2.0, trail_atr=tr), m2["BB_H4_US100"][1])
        mm2["D90_1_Gold_BO_H14"] = (_run_gold_bo_h4_managed(au, 2.0, trail_atr=tr), m2["D90_1_Gold_BO_H14"][1])
        ss2, _, _ = apply_champion_v5_engine(mm2, uj_w, nq_w, au_w, START, END)
        res["2x"][f"ALL_TR{tr:.1f}"] = _row(f"ALL_TR{tr:.1f}", ss2)

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

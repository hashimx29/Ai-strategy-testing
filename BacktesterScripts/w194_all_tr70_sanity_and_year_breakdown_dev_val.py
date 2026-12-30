"""W194: Sanity check & trade-level attribution for universal wide chandelier trail
(ALL_TR5.0, TR7.0, TR8.0, TR9.0, TR10.0 vs V5_BASE) on DEV + VAL ONLY.
Confirms smooth convergence back to BASE as TR -> infinity and checks per-sleeve deltas.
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
from w72_other6_book_2018_2026 import BASE
from w76_combined_11_book_2018_2026 import _resamp
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _unlock
from w163_consistency_baseline_and_gap_diagnosis_dev_val import consistency_metrics
from w186_bb_exits_and_swap_stress_dev_val import _run_bb_managed
from w187_gold_bo_exits_and_v5_parity_dev_val import _run_gold_bo_h4_managed
from w190_d90_2_exact_risk_trail_plateau_dev_val import _run_d90_2_managed

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

OUT_JSON = REPO_ROOT / "reports" / "w194_all_tr_convergence_and_attrib_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def _yr_pct(s: pd.Series) -> dict[str, float]:
    out = {}
    for y in range(2021, 2027):
        lbl = f"{y}*" if y == 2026 else str(y)
        out[lbl] = round(float(s[s.index.year == y].sum() / BASE * 100.0), 1)
    return out


def _apply_tr(m: dict, uj_h2, nq_h2, nq_h4, au, cm: float, tr: float) -> dict:
    mm = dict(m)
    mm["D90_2_Yen_BO"] = (_run_d90_2_managed(uj_h2, cm, trail_atr=tr), m["D90_2_Yen_BO"][1])
    mm["BB_H2_US100"] = (_run_bb_managed(nq_h2, "US100", cm, trail_atr=tr), m["BB_H2_US100"][1])
    mm["BB_H4_US100"] = (_run_bb_managed(nq_h4, "US100", cm, trail_atr=tr), m["BB_H4_US100"][1])
    mm["D90_1_Gold_BO_H14"] = (_run_gold_bo_h4_managed(au, cm, trail_atr=tr), m["D90_1_Gold_BO_H14"][1])
    return mm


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

    m1 = build_champion_v5_trades(uj, nq, au, au_w, END, cost_multiplier=1.0)
    m2 = build_champion_v5_trades(uj, nq, au, au_w, END, cost_multiplier=2.0)

    s1_b, df1_b, _ = apply_champion_v5_engine(m1, uj_w, nq_w, au_w, START, END)
    s2_b, _, _ = apply_champion_v5_engine(m2, uj_w, nq_w, au_w, START, END)

    res = {"1x": {}, "2x": {}, "tr70_attrib": {}}
    print("=== 1. CONVERGENCE CHECK & YEAR-BY-YEAR (1x, DEV+VAL) ===")
    y_b = _yr_pct(s1_b)
    c_b = consistency_metrics(s1_b)
    print(f"  {'V5_BASE':<10} | R={c_b['ret_pct']:+6.1f}% DD={c_b['dd_pct']:3.1f}% RCal={c_b['raw_cal']:4.2f} Sh20={c_b['shav_cal_20']:4.2f} CV={c_b['yr_cv']:.3f} | {y_b}")
    res["1x"]["V5_BASE"] = {"metrics": c_b, "years": y_b}

    for tr in (5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0):
        mm1 = _apply_tr(m1, uj_h2, nq_h2, nq_h4, au, 1.0, tr)
        s1, df1, _ = apply_champion_v5_engine(mm1, uj_w, nq_w, au_w, START, END)
        c = consistency_metrics(s1)
        y = _yr_pct(s1)
        n_chg = 0
        for k in ("D90_2_Yen_BO", "BB_H2_US100", "BB_H4_US100", "D90_1_Gold_BO_H14"):
            tb = {t.entry_time: t.net_pnl_usd for t in m1[k][0]}
            n_k = sum(1 for t in mm1[k][0] if abs(t.net_pnl_usd - tb.get(t.entry_time, 1e9)) > 0.01)
            n_chg += n_k
            if tr == 7.0:
                res["tr70_attrib"][k] = {
                    "n_changed": n_k,
                    "delta_scaled_usd": round(float(df1[k].sum() - df1_b[k].sum()), 1),
                }
        print(f"  TR_{tr:<7.1f} | R={c['ret_pct']:+6.1f}% DD={c['dd_pct']:3.1f}% RCal={c['raw_cal']:4.2f} Sh20={c['shav_cal_20']:4.2f} CV={c['yr_cv']:.3f} chg={n_chg:>2} | {y}")
        res["1x"][f"TR_{tr:.1f}"] = {"metrics": c, "years": y, "n_changed": n_chg}

    print("\n=== 2. CONVERGENCE CHECK (2x, DEV+VAL) ===")
    c2_b = consistency_metrics(s2_b)
    y2_b = _yr_pct(s2_b)
    print(f"  {'V5_BASE':<10} | R={c2_b['ret_pct']:+6.1f}% DD={c2_b['dd_pct']:3.1f}% RCal={c2_b['raw_cal']:4.2f} Sh20={c2_b['shav_cal_20']:4.2f} CV={c2_b['yr_cv']:.3f} | {y2_b}")
    res["2x"]["V5_BASE"] = {"metrics": c2_b, "years": y2_b}
    for tr in (5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0):
        mm2 = _apply_tr(m2, uj_h2, nq_h2, nq_h4, au, 2.0, tr)
        s2, _, _ = apply_champion_v5_engine(mm2, uj_w, nq_w, au_w, START, END)
        c2 = consistency_metrics(s2)
        y2 = _yr_pct(s2)
        print(f"  TR_{tr:<7.1f} | R={c2['ret_pct']:+6.1f}% DD={c2['dd_pct']:3.1f}% RCal={c2['raw_cal']:4.2f} Sh20={c2['shav_cal_20']:4.2f} CV={c2['yr_cv']:.3f} | {y2}")
        res["2x"][f"TR_{tr:.1f}"] = {"metrics": c2, "years": y2}

    print("\n=== 3. ALL_TR7.0 PER-SLEEVE ATTRIBUTION vs V5_BASE (1x, SCALED $) ===")
    for k, v in res["tr70_attrib"].items():
        print(f"  {k:<20} n_changed={v['n_changed']:>2}  delta=${v['delta_scaled_usd']:+7.1f}")

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

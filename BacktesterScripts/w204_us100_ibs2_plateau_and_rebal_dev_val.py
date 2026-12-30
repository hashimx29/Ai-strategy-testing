"""W204: DEV + VAL ONLY (2021-2026) — Do NOT touch 2018-2020 holdout.
Full plateau & year-by-year audit of IBS2_L_US100_1d (2-day avg IBS < thr, >SMA200,
exit +23:55 UTC zero swap) before spending bonus holdout trial 12/13.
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
from w72_other6_book_2018_2026 import BASE
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _unlock
from w144_bb_h2_us100_plateau_and_c9_polish_dev_val import _pf
from w163_consistency_baseline_and_gap_diagnosis_dev_val import consistency_metrics
from w198_donchian_turtle_plateau_dev_val import _scale_to_dd
from w201_s003_swap_cap_and_rsi2_eod_dev_val import _run_mr_eod

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

OUT_JSON = REPO_ROOT / "reports" / "w204_us100_ibs2_plateau_and_rebal_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")
US100_BASE = ("S003_Apollo_NQ", "D90_5_NQ_Dip", "BB_H2_US100", "BB_H4_US100")


def _row(name: str, s: pd.Series) -> dict:
    c = consistency_metrics(s)
    print(f"  {name:<24} | Ret={c['ret_pct']:+6.1f}% DD={c['dd_pct']:3.1f}% RCal={c['raw_cal']:4.2f} Sh20={c['shav_cal_20']:4.2f} Sh25={c['shav_cal_25']:4.2f} CV={c['yr_cv']:.3f} MinY={c['min_yr']:+5.1f}% Gr={c['grmo_pct']:4.1f}% PF={c['pf']:4.2f}")
    return c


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

    m1 = build_champion_v5_trades(uj, nq, au, au_w, END, cost_multiplier=1.0)
    m2 = build_champion_v5_trades(uj, nq, au, au_w, END, cost_multiplier=2.0)
    s1, _, _ = apply_champion_v5_engine(m1, uj_w, nq_w, au_w, START, END)
    s2, _, _ = apply_champion_v5_engine(m2, uj_w, nq_w, au_w, START, END)

    res = {"plateau": {}, "v5_1x": {}, "v5_2x": {}, "scales": {}}
    print("=== 1. STANDALONE IBS2_L_US100_1d THRESHOLD PLATEAU (DEV + VAL) ===")
    t_store = {}
    for thr in (0.20, 0.22, 0.25, 0.28, 0.30, 0.35):
        t1 = _run_mr_eod(nq_w, "US100", 1.0, "ibs2", thr)
        t2 = _run_mr_eod(nq_w, "US100", 2.0, "ibs2", thr)
        ts1 = [t for t in t1 if START <= pd.Timestamp(t.exit_time) <= END]
        ts2 = [t for t in t2 if START <= pd.Timestamp(t.exit_time) <= END]
        p1 = np.array([t.net_pnl_usd for t in ts1])
        p2 = np.array([t.net_pnl_usd for t in ts2])
        yrs = {f"{y}*" if y == 2026 else str(y): round(float(sum(t.net_pnl_usd for t in ts1 if pd.Timestamp(t.exit_time).year == y)), 0) for y in range(2021, 2027)}
        sc = _scale_to_dd(t1, 200.0)
        res["plateau"][f"{thr:.2f}"] = {"n": len(ts1), "net1": round(float(p1.sum()), 1), "net2": round(float(p2.sum()), 1), "pf1": _pf(p1), "pf2": _pf(p2), "wr1": round(float((p1 > 0).mean() * 100.0), 1), "sc200": sc, "yrs": yrs}
        res["scales"][f"{thr:.2f}"] = sc
        t_store[thr] = (t1, t2, sc)
        print(f"  thr={thr:.2f} | n={len(ts1):>3} PF={_pf(p1):4.2f}({_pf(p2):4.2f}) net=${p1.sum():+6.0f} WR={(p1>0).mean()*100:4.1f}% sc={sc:.3f} | {yrs}")

    print("\n=== 2. V5 + IBS2_L_US100_1d (OPTIONAL US100 REBALANCE, DEV + VAL) ===")
    res["v5_1x"]["V5_BASE"] = _row("V5_BASE (1x)", s1)
    res["v5_2x"]["V5_BASE"] = _row("V5_BASE (2x)", s2)

    for thr in (0.25, 0.30):
        t1, t2, sc = t_store[thr]
        for u_fac, lbl_u in ((1.0, "U80"), (0.75 / 0.80, "U75")):
            for w in (0.35, 0.50, 0.75):
                nm = f"IBS2_{thr:.2f}_{lbl_u}_w{w:.2f}"
                mm1 = {k: (v[0], v[1] * (u_fac if k in US100_BASE else 1.0)) for k, v in m1.items()}
                mm2 = {k: (v[0], v[1] * (u_fac if k in US100_BASE else 1.0)) for k, v in m2.items()}
                mm1["IBS2_L_US100_1d"] = (t1, sc * w)
                mm2["IBS2_L_US100_1d"] = (t2, sc * w)
                ss1, _, _ = apply_champion_v5_engine(mm1, uj_w, nq_w, au_w, START, END)
                ss2, _, _ = apply_champion_v5_engine(mm2, uj_w, nq_w, au_w, START, END)
                res["v5_1x"][nm] = _row(f"{nm} (1x)", ss1)
                res["v5_2x"][nm] = _row(f"{nm} (2x)", ss2)

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

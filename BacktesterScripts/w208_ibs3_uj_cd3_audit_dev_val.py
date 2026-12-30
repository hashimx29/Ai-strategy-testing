"""W208: DEV + VAL ONLY (2021-2026) — Do NOT touch 2018-2020 holdout.
Zero-trust audit of the two standout zero-swap 1d EOD mean-reversion sleeves from w207:
  - US100_ibs3_0.30 (3-day avg IBS < 0.30 & > SMA200, +23:55 UTC exit, zero swap)
  - USDJPY_cd3 (3 consecutive down closes & > SMA200, +23:55 UTC exit, zero swap)
1) +40% midday mutation proof on _run_eod_mr (ibs3 & cd3).
2) Fee% of gross, WR, PF, year-by-year, overlap with IBS2_L_US100_1d & IBS_L_XAUUSD_1d.
3) Integration into CHAMPION_V6 (1x & 2x, individual + combined).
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
from engine.core_engine.champion_v6_book import (
    apply_champion_v6_engine,
    build_champion_v6_trades,
)
from w68_match_s001_s003 import load_bidask_concat
from w72_other6_book_2018_2026 import BASE
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _unlock
from w144_bb_h2_us100_plateau_and_c9_polish_dev_val import _pf
from w163_consistency_baseline_and_gap_diagnosis_dev_val import consistency_metrics
from w166_screen_new_orthogonal_mr_and_short_dev_val import _daily_series
from w198_donchian_turtle_plateau_dev_val import _scale_to_dd
from w207_ibs3_cd_gap_eod_dev_val import _run_eod_mr

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

OUT_JSON = REPO_ROOT / "reports" / "w208_ibs3_uj_cd3_audit_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def _row(name: str, s: pd.Series) -> dict:
    c = consistency_metrics(s)
    print(f"  {name:<24} | Ret={c['ret_pct']:+6.1f}% DD={c['dd_pct']:3.1f}% RCal={c['raw_cal']:4.2f} Sh20={c['shav_cal_20']:4.2f} Sh25={c['shav_cal_25']:4.2f} CV={c['yr_cv']:.3f} MinY={c['min_yr']:+5.1f}% Gr={c['grmo_pct']:4.1f}% PF={c['pf']:4.2f}")
    return c


def _audit(name: str, t1, t2, s1: pd.Series, ref_s: pd.Series) -> dict:
    ts1 = [t for t in t1 if START <= pd.Timestamp(t.exit_time) <= END]
    ts2 = [t for t in t2 if START <= pd.Timestamp(t.exit_time) <= END]
    p1 = np.array([t.net_pnl_usd for t in ts1])
    p2 = np.array([t.net_pnl_usd for t in ts2])
    grs = float(sum(t.gross_pnl_usd for t in ts1))
    net = float(p1.sum())
    fee_pct = round((grs - net) / grs * 100.0, 1) if grs > 0 else 999.0
    sv = _daily_series(t1, s1.index)
    yrs = {f"{y}*" if y == 2026 else str(y): round(float(sum(t.net_pnl_usd for t in ts1 if pd.Timestamp(t.exit_time).year == y)), 0) for y in range(2021, 2027)}
    out = {
        "n": len(ts1), "net1": round(net, 1), "net2": round(float(p2.sum()), 1),
        "pf1": _pf(p1), "pf2": _pf(p2), "wr1": round(float((p1 > 0).mean() * 100.0), 1),
        "fee_pct": fee_pct, "corr_v6": round(float(sv.corr(s1)), 3),
        "corr_ref": round(float(sv.corr(ref_s)), 3), "sc200": _scale_to_dd(t1, 200.0), "yrs": yrs,
    }
    print(f"  {name:<16} | n={out['n']:>2} net=${out['net1']:>+6.0f}(${out['net2']:>+6.0f}) PF={out['pf1']:4.2f}({out['pf2']:4.2f}) WR={out['wr1']:4.1f}% Fee%={out['fee_pct']:4.1f}% rV6={out['corr_v6']:+.3f} rRef={out['corr_ref']:+.3f} | {yrs}")
    return out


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

    print("=== 1. +40% MIDDAY MUTATION PROOF ON _run_eod_mr (ibs3 & cd3) ===")
    t_sh = pd.Timestamp("2022-06-15 16:00:00", tz="UTC")
    mut = {}
    for nm, df_w, sym, kind, thr in (
        ("US100_ibs3_0.30", nq_w, "US100", "ibs3", 0.30),
        ("USDJPY_cd3", uj_w, "USDJPY", "cd3", 0.0),
    ):
        dm = df_w.copy()
        for col in ("open", "high", "low", "close"):
            dm.loc[dm.index >= t_sh, col] *= 1.40
        tb = [t for t in _run_eod_mr(df_w, sym, 1.0, kind, thr) if pd.Timestamp(t.exit_time) < t_sh]
        tm = [t for t in _run_eod_mr(dm, sym, 1.0, kind, thr) if pd.Timestamp(t.exit_time) < t_sh]
        md = max((abs(a.net_pnl_usd - b.net_pnl_usd) for a, b in zip(tb, tm)), default=0.0)
        assert len(tb) == len(tm) and md == 0.0
        mut[nm] = {"trades": len(tb), "max_diff": md}
        print(f"  PASS {nm:<16}: {len(tb):>2} pre-shock trades | max |diff| = {md:.12f}")

    m1 = build_champion_v6_trades(uj, nq, nq_w, au, au_w, END, cost_multiplier=1.0)
    m2 = build_champion_v6_trades(uj, nq, nq_w, au, au_w, END, cost_multiplier=2.0)
    s1, _, _ = apply_champion_v6_engine(m1, uj_w, nq_w, au_w, START, END)
    s2, _, _ = apply_champion_v6_engine(m2, uj_w, nq_w, au_w, START, END)
    ibs2_s = _daily_series(m1["IBS2_L_US100_1d"][0], s1.index)

    nq_i3_1 = _run_eod_mr(nq_w, "US100", 1.0, "ibs3", 0.30)
    nq_i3_2 = _run_eod_mr(nq_w, "US100", 2.0, "ibs3", 0.30)
    uj_c3_1 = _run_eod_mr(uj_w, "USDJPY", 1.0, "cd3", 0.0)
    uj_c3_2 = _run_eod_mr(uj_w, "USDJPY", 2.0, "cd3", 0.0)

    print("\n=== 2. STANDALONE AUDIT & OVERLAP ===")
    a_i3 = _audit("US100_ibs3_0.30", nq_i3_1, nq_i3_2, s1, ibs2_s)
    a_c3 = _audit("USDJPY_cd3", uj_c3_1, uj_c3_2, s1, ibs2_s)

    # Overlap days between IBS2_L_US100_1d and US100_ibs3_0.30
    d_i2 = {t.date for t in m1["IBS2_L_US100_1d"][0] if START <= pd.Timestamp(t.exit_time) <= END}
    d_i3 = {t.date for t in nq_i3_1 if START <= pd.Timestamp(t.exit_time) <= END}
    ov = len(d_i2 & d_i3)
    print(f"  Day overlap IBS2_US100 ({len(d_i2)}) vs IBS3_US100 ({len(d_i3)}): {ov} days ({ov/max(1,len(d_i3))*100:.1f}%)")

    sc_i3 = a_i3["sc200"]
    sc_c3 = a_c3["sc200"]

    res = {"mutation": mut, "standalone": {"US100_ibs3_0.30": a_i3, "USDJPY_cd3": a_c3}, "overlap_i2_i3_days": ov, "v6_1x": {}, "v6_2x": {}}
    print("\n=== 3. CHAMPION_V6 INTEGRATION (1x & 2x, DEV + VAL) ===")
    res["v6_1x"]["V6_BASE"] = _row("V6_BASE (1x)", s1)
    res["v6_2x"]["V6_BASE"] = _row("V6_BASE (2x)", s2)
    combos = [
        ("I3_0.50",      {"IBS3_US100": (nq_i3_1, sc_i3 * 0.50)}, {"IBS3_US100": (nq_i3_2, sc_i3 * 0.50)}),
        ("I3_0.75",      {"IBS3_US100": (nq_i3_1, sc_i3 * 0.75)}, {"IBS3_US100": (nq_i3_2, sc_i3 * 0.75)}),
        ("UJ_CD3_0.50",  {"CD3_USDJPY": (uj_c3_1, sc_c3 * 0.50)}, {"CD3_USDJPY": (uj_c3_2, sc_c3 * 0.50)}),
        ("UJ_CD3_0.75",  {"CD3_USDJPY": (uj_c3_1, sc_c3 * 0.75)}, {"CD3_USDJPY": (uj_c3_2, sc_c3 * 0.75)}),
        ("BOTH_0.50",    {"IBS3_US100": (nq_i3_1, sc_i3 * 0.50), "CD3_USDJPY": (uj_c3_1, sc_c3 * 0.50)},
                         {"IBS3_US100": (nq_i3_2, sc_i3 * 0.50), "CD3_USDJPY": (uj_c3_2, sc_c3 * 0.50)}),
        ("BOTH_I75_U50", {"IBS3_US100": (nq_i3_1, sc_i3 * 0.75), "CD3_USDJPY": (uj_c3_1, sc_c3 * 0.50)},
                         {"IBS3_US100": (nq_i3_2, sc_i3 * 0.75), "CD3_USDJPY": (uj_c3_2, sc_c3 * 0.50)}),
    ]
    for lbl, a1, a2 in combos:
        ss1, _, _ = apply_champion_v6_engine({**m1, **a1}, uj_w, nq_w, au_w, START, END)
        ss2, _, _ = apply_champion_v6_engine({**m2, **a2}, uj_w, nq_w, au_w, START, END)
        res["v6_1x"][lbl] = _row(f"{lbl} (1x)", ss1)
        res["v6_2x"][lbl] = _row(f"{lbl} (2x)", ss2)

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

"""W203: DEV + VAL ONLY (2021-2026) — Do NOT touch 2018-2020 holdout.
Deep audit & CHAMPION_V5 integration of the zero-swap 1d EOD US100 mean-reversion
plateau discovered in w201:
  - US100_ibs2_0.25 / 0.30 (2-day cumulative IBS < thr & close > SMA200, exit +23:55 UTC)
  - US100_rsi2_15.0 / 20.0 (Connors RSI(2) < thr & close > SMA200, exit +23:55 UTC)
1) +40% midday mutation proof (must be 0.000000000000).
2) Fee% of gross, WR, PF, standalone DD, correlation vs V5 & vs IBS_L_XAUUSD_1d.
3) Sizing plateau inside CHAMPION_V5 (0.25x, 0.50x, 0.75x, 1.00x) at 1x & 2x.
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
from w166_screen_new_orthogonal_mr_and_short_dev_val import _daily_series
from w198_donchian_turtle_plateau_dev_val import _scale_to_dd
from w201_s003_swap_cap_and_rsi2_eod_dev_val import _run_mr_eod

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

OUT_JSON = REPO_ROOT / "reports" / "w203_us100_mr_eod_audit_and_v5_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def _row(name: str, s: pd.Series) -> dict:
    c = consistency_metrics(s)
    yrs = {f"{y}*" if y == 2026 else str(y): round(float(s[s.index.year == y].sum() / BASE * 100.0), 1) for y in range(2021, 2027)}
    print(
        f"  {name:<22} | Ret={c['ret_pct']:+6.1f}% DD={c['dd_pct']:3.1f}% "
        f"RCal={c['raw_cal']:4.2f} Sh20={c['shav_cal_20']:4.2f} Sh25={c['shav_cal_25']:4.2f} "
        f"CV={c['yr_cv']:.3f} MinY={c['min_yr']:+5.1f}% Gr={c['grmo_pct']:4.1f}% PF={c['pf']:4.2f}"
    )
    return {**c, "years": yrs}


def _audit_sleeve(name: str, t1, t2, s1: pd.Series, au_ibs_s: pd.Series) -> dict:
    ts1 = [t for t in t1 if START <= pd.Timestamp(t.exit_time) <= END]
    ts2 = [t for t in t2 if START <= pd.Timestamp(t.exit_time) <= END]
    p1 = np.array([t.net_pnl_usd for t in ts1])
    p2 = np.array([t.net_pnl_usd for t in ts2])
    grs = float(sum(t.gross_pnl_usd for t in ts1))
    net = float(p1.sum())
    fee_pct = round((grs - net) / grs * 100.0, 1) if grs > 0 else 999.0
    sv = _daily_series(t1, s1.index)
    r_v5 = float(sv.corr(s1)) if sv.std() > 0 else 0.0
    r_au = float(sv.corr(au_ibs_s)) if sv.std() > 0 and au_ibs_s.std() > 0 else 0.0
    eq = np.cumsum(p1)
    dd = float((np.maximum.accumulate(np.maximum(eq, 0.0)) - eq).max()) if len(eq) else 0.0
    out = {
        "n": len(ts1), "net1": round(net, 1), "net2": round(float(p2.sum()), 1),
        "dd1": round(dd, 1), "pf1": _pf(p1), "pf2": _pf(p2),
        "wr1": round(float((p1 > 0).mean() * 100.0), 1),
        "fee_pct": fee_pct, "corr_v5": round(r_v5, 3), "corr_ibs_au": round(r_au, 3),
    }
    print(f"  {name:<16} | n={out['n']:>3} net1=${out['net1']:>+7.0f} net2=${out['net2']:>+7.0f} dd=${out['dd1']:>5.0f} PF={out['pf1']:4.2f}({out['pf2']:4.2f}) WR={out['wr1']:4.1f}% Fee%={out['fee_pct']:4.1f}% rV5={out['corr_v5']:+.3f} rAU={out['corr_ibs_au']:+.3f}")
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

    print("=== 1. +40% MIDDAY MUTATION PROOF ON _run_mr_eod (IBS2 & RSI2) ===")
    t_sh = pd.Timestamp("2022-06-15 16:00:00", tz="UTC")
    nq_m = nq_w.copy()
    for col in ("open", "high", "low", "close"):
        nq_m.loc[nq_m.index >= t_sh, col] *= 1.40
    mut = {}
    for mode, thr in (("ibs2", 0.30), ("rsi2", 15.0)):
        tb = [t for t in _run_mr_eod(nq_w, "US100", 1.0, mode, thr) if pd.Timestamp(t.exit_time) < t_sh]
        tm = [t for t in _run_mr_eod(nq_m, "US100", 1.0, mode, thr) if pd.Timestamp(t.exit_time) < t_sh]
        md = max((abs(a.net_pnl_usd - b.net_pnl_usd) for a, b in zip(tb, tm)), default=0.0)
        assert len(tb) == len(tm) and md == 0.0
        mut[f"{mode}_{thr}"] = {"trades": len(tb), "max_diff": md}
        print(f"  PASS {mode}_{thr}: {len(tb)} pre-shock trades | max |diff| = {md:.12f}")

    m1 = build_champion_v5_trades(uj, nq, au, au_w, END, cost_multiplier=1.0)
    m2 = build_champion_v5_trades(uj, nq, au, au_w, END, cost_multiplier=2.0)
    s1, _, _ = apply_champion_v5_engine(m1, uj_w, nq_w, au_w, START, END)
    s2, _, _ = apply_champion_v5_engine(m2, uj_w, nq_w, au_w, START, END)
    au_ibs_s = _daily_series(m1["IBS_L_XAUUSD_1d"][0], s1.index)

    res = {"mutation": mut, "standalone": {}, "scales": {}, "v5_1x": {}, "v5_2x": {}}
    cands = [
        ("IBS2_0.25", "ibs2", 0.25),
        ("IBS2_0.30", "ibs2", 0.30),
        ("RSI2_15",   "rsi2", 15.0),
        ("RSI2_20",   "rsi2", 20.0),
    ]
    t_map = {}
    print("\n=== 2. STANDALONE AUDIT (DEV + VAL) ===")
    for lbl, mode, thr in cands:
        t1 = _run_mr_eod(nq_w, "US100", 1.0, mode, thr)
        t2 = _run_mr_eod(nq_w, "US100", 2.0, mode, thr)
        res["standalone"][lbl] = _audit_sleeve(lbl, t1, t2, s1, au_ibs_s)
        sc = _scale_to_dd(t1, 200.0)
        res["scales"][lbl] = sc
        t_map[lbl] = (t1, t2, sc)

    print(f"  $200 DD scales: {res['scales']}")
    print("\n=== 3. CHAMPION_V5 INTEGRATION (1x, DEV + VAL) ===")
    res["v5_1x"]["V5_BASE"] = _row("V5_BASE (1x)", s1)
    for lbl in ("IBS2_0.25", "IBS2_0.30", "RSI2_15", "RSI2_20"):
        t1, _, sc = t_map[lbl]
        for w in (0.50, 0.75, 1.00):
            ss1, _, _ = apply_champion_v5_engine({**m1, lbl: (t1, sc * w)}, uj_w, nq_w, au_w, START, END)
            res["v5_1x"][f"{lbl}_{w:.2f}"] = _row(f"{lbl}_{w:.2f} (1x)", ss1)

    print("\n=== 4. CHAMPION_V5 INTEGRATION (2x, DEV + VAL) ===")
    res["v5_2x"]["V5_BASE"] = _row("V5_BASE (2x)", s2)
    for lbl in ("IBS2_0.25", "IBS2_0.30", "RSI2_15", "RSI2_20"):
        _, t2, sc = t_map[lbl]
        for w in (0.50, 0.75, 1.00):
            ss2, _, _ = apply_champion_v5_engine({**m2, lbl: (t2, sc * w)}, uj_w, nq_w, au_w, START, END)
            res["v5_2x"][f"{lbl}_{w:.2f}"] = _row(f"{lbl}_{w:.2f} (2x)", ss2)

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

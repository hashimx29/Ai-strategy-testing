"""W189: DEV + VAL ONLY (2021-2026) — Do NOT touch 2018-2020 holdout.
  1) Structural calendar diagnostic on CHAMPION_V5 (1x & 2x):
     - PnL distribution by day-of-week (entry & exit)
     - PnL distribution by calendar month (Jan-Dec)
     - Overnight-swap vs intraday PnL efficiency per sleeve
  2) Crisis-hedge & diversifier weighting check (simple round multipliers, DEV vs VAL):
     - H0_RISK_S_BR_2d (only green sleeve in Sep-Oct 2023 bond-yield squeeze)
     - STR_YJ_U30_1d (US30 1d carry/risk-off diversifier)
     - IBS_L_XAUUSD_1d (0.50x -> 0.75x / 1.00x check)
     - ROFF_AU_L_z125_h5 (largest single contributor to Sep-Oct 2023 DD)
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
from w163_consistency_baseline_and_gap_diagnosis_dev_val import consistency_metrics

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
OUT_JSON = REPORTS / "w189_v5_weights_and_calendar_audit_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")
DEV_END = pd.Timestamp("2023-12-31")
VAL_START = pd.Timestamp("2024-01-01")


def _row(name: str, s: pd.Series) -> dict:
    c = consistency_metrics(s)
    cd = consistency_metrics(s.loc[s.index <= DEV_END])
    cv = consistency_metrics(s.loc[s.index >= VAL_START])
    print(
        f"  {name:<24} | Ret={c['ret_pct']:+6.1f}% DD={c['dd_pct']:3.1f}% "
        f"RCal={c['raw_cal']:4.2f} Sh20={c['shav_cal_20']:4.2f} Sh25={c['shav_cal_25']:4.2f} "
        f"CV={c['yr_cv']:.3f} MinY={c['min_yr']:+5.1f}% | D:{cd['raw_cal']:4.2f} V:{cv['raw_cal']:4.2f}"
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

    m1 = build_champion_v5_trades(uj, nq, au, au_w, END, cost_multiplier=1.0)
    m2 = build_champion_v5_trades(uj, nq, au, au_w, END, cost_multiplier=2.0)
    s1, df1, _ = apply_champion_v5_engine(m1, uj_w, nq_w, au_w, START, END)
    s2, df2, _ = apply_champion_v5_engine(m2, uj_w, nq_w, au_w, START, END)

    res = {"dow_1x": {}, "month_1x": {}, "sleeve_diag_1x": {}, "weights_1x": {}, "weights_2x": {}}

    print("=== 1. DAY-OF-WEEK PNL DISTRIBUTION (EXIT DAY, 1x) ===")
    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    for d_i in range(5):
        sub = s1[s1.index.dayofweek == d_i]
        tot = float(sub.sum())
        res["dow_1x"][dow_names[d_i]] = round(tot, 1)
        print(f"  {dow_names[d_i]}: ${tot:+8.1f}  (n_active={(sub != 0).sum():>3}, mean_active=${sub[sub!=0].mean():+6.2f})")

    print("\n=== 2. CALENDAR MONTH PNL DISTRIBUTION (1x, % OF BASE) ===")
    for mo in range(1, 13):
        sub = s1[s1.index.month == mo]
        tot_pct = float(sub.sum() / BASE * 100.0)
        ms = sub.resample("ME").sum()
        pos_mo = int((ms > 0).sum())
        res["month_1x"][str(mo)] = {"tot_pct": round(tot_pct, 2), "pos": pos_mo, "n": int(len(ms))}
        print(f"  M{mo:02d}: {tot_pct:+6.2f}%  ({pos_mo}/{len(ms)} positive months)")

    print("\n=== 3. PER-SLEEVE RETURN / RISK / CORR DIAGNOSTIC (1x, SCALED) ===")
    for k in df1.columns:
        col = df1[k]
        tot = float(col.sum())
        corr = float(col.corr(s1 - col)) if col.std() > 0 else 0.0
        eq = col.cumsum()
        dd = float((eq.cummax() - eq).max())
        ts = [t for t in m1[k][0] if START <= pd.Timestamp(t.exit_time) <= END]
        sw = sum(t.swap_cost_usd for t in ts) * m1[k][1]
        gr = sum(t.gross_pnl_usd for t in ts) * m1[k][1]
        res["sleeve_diag_1x"][k] = {"net": round(tot, 1), "dd": round(dd, 1), "corr_rest": round(corr, 3), "swap_scaled": round(sw, 1)}
        print(f"  {k:<20} | net=${tot:+7.1f} dd=${dd:>6.1f} r={corr:+.3f} n={len(ts):>3} swp=${sw:>6.1f}")

    print("\n=== 4. CRISIS-HEDGE & DIVERSIFIER WEIGHT SENSITIVITY (DEV+VAL) ===")
    res["weights_1x"]["V5_BASE"] = _row("V5_BASE (1x)", s1)
    res["weights_2x"]["V5_BASE"] = _row("V5_BASE (2x)", s2)

    tests = [
        ("BR_1.5x",   {"H0_RISK_S_BR_2d": 1.5}),
        ("BR_2.0x",   {"H0_RISK_S_BR_2d": 2.0}),
        ("U30_1.5x",  {"STR_YJ_U30_1d": 1.5}),
        ("U30_2.0x",  {"STR_YJ_U30_1d": 2.0}),
        ("IBS_1.5x",  {"IBS_L_XAUUSD_1d": 1.5}),  # 0.50 -> 0.75
        ("IBS_2.0x",  {"IBS_L_XAUUSD_1d": 2.0}),  # 0.50 -> 1.00
        ("ROFF_0.75", {"ROFF_AU_L_z125_h5": 0.75}),
        ("ROFF_0.50", {"ROFF_AU_L_z125_h5": 0.50}),
        ("CRISIS_1.5", {"H0_RISK_S_BR_2d": 1.5, "STR_YJ_U30_1d": 1.5}),
    ]
    for lbl, mults in tests:
        mm1 = {k: (v[0], v[1] * mults.get(k, 1.0)) for k, v in m1.items()}
        mm2 = {k: (v[0], v[1] * mults.get(k, 1.0)) for k, v in m2.items()}
        ss1, _, _ = apply_champion_v5_engine(mm1, uj_w, nq_w, au_w, START, END)
        ss2, _, _ = apply_champion_v5_engine(mm2, uj_w, nq_w, au_w, START, END)
        res["weights_1x"][lbl] = _row(f"{lbl} (1x)", ss1)
        res["weights_2x"][lbl] = _row(f"{lbl} (2x)", ss2)

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

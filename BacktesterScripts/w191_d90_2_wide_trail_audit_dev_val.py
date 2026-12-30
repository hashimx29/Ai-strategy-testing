"""W191: Anti-overfit audit of wide trailing stops on D90_2_Yen_BO (DEV+VAL only).
Checks whether D2_TR4.0A is a genuine smooth plateau or 1-trade noise!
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
from w190_d90_2_exact_risk_trail_plateau_dev_val import _run_d90_2_managed

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

OUT_JSON = REPO_ROOT / "reports" / "w191_d90_2_wide_trail_audit_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def _row(name: str, s: pd.Series, n_tr: int = 0) -> dict:
    c = consistency_metrics(s)
    print(
        f"  {name:<16} n_trail={n_tr:>2} | Ret={c['ret_pct']:+6.1f}% DD={c['dd_pct']:3.1f}% "
        f"RCal={c['raw_cal']:4.2f} Sh20={c['shav_cal_20']:4.2f} Sh25={c['shav_cal_25']:4.2f} "
        f"CV={c['yr_cv']:.3f} MinY={c['min_yr']:+5.1f}%"
    )
    return {"n_trail": n_tr, **c}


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

    m1 = build_champion_v5_trades(uj, nq, au, au_w, END, cost_multiplier=1.0)
    m2 = build_champion_v5_trades(uj, nq, au, au_w, END, cost_multiplier=2.0)
    d2_sc = m1["D90_2_Yen_BO"][1]

    s1_b, _, _ = apply_champion_v5_engine(m1, uj_w, nq_w, au_w, START, END)
    s2_b, _, _ = apply_champion_v5_engine(m2, uj_w, nq_w, au_w, START, END)

    res = {"1x": {}, "2x": {}, "tr40_changed_trades": []}
    print("=== WIDE TRAIL PLATEAU ON D90_2_Yen_BO (1x) ===")
    res["1x"]["BASE"] = _row("BASE (1x)", s1_b, 0)
    t_base = {(t.entry_time): t for t in m1["D90_2_Yen_BO"][0]}
    for tr in (3.5, 4.0, 4.5, 5.0, 5.5):
        ts1 = _run_d90_2_managed(uj_h2, 1.0, trail_atr=tr)
        n_tr = sum(1 for t in ts1 if t.exit_reason == "trail_sl")
        mm1 = dict(m1)
        mm1["D90_2_Yen_BO"] = (ts1, d2_sc)
        ss1, _, _ = apply_champion_v5_engine(mm1, uj_w, nq_w, au_w, START, END)
        res["1x"][f"TR_{tr:.1f}"] = _row(f"TR_{tr:.1f} (1x)", ss1, n_tr)
        if tr == 4.0:
            for t in ts1:
                tb = t_base.get(t.entry_time)
                if tb and abs(t.net_pnl_usd - tb.net_pnl_usd) > 0.01:
                    res["tr40_changed_trades"].append({
                        "entry": t.entry_time, "exit": t.exit_time,
                        "rsn": t.exit_reason, "base_pnl": round(tb.net_pnl_usd, 1),
                        "tr40_pnl": round(t.net_pnl_usd, 1),
                        "delta": round(t.net_pnl_usd - tb.net_pnl_usd, 1),
                    })

    print("\n=== WIDE TRAIL PLATEAU ON D90_2_Yen_BO (2x) ===")
    res["2x"]["BASE"] = _row("BASE (2x)", s2_b, 0)
    for tr in (3.5, 4.0, 4.5, 5.0, 5.5):
        ts2 = _run_d90_2_managed(uj_h2, 2.0, trail_atr=tr)
        n_tr = sum(1 for t in ts2 if t.exit_reason == "trail_sl")
        mm2 = dict(m2)
        mm2["D90_2_Yen_BO"] = (ts2, d2_sc)
        ss2, _, _ = apply_champion_v5_engine(mm2, uj_w, nq_w, au_w, START, END)
        res["2x"][f"TR_{tr:.1f}"] = _row(f"TR_{tr:.1f} (2x)", ss2, n_tr)

    print(f"\n=== TR_4.0 CHANGED TRADES vs BASE ({len(res['tr40_changed_trades'])}) ===")
    for ch in res["tr40_changed_trades"][:15]:
        print(" ", ch)

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

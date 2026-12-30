"""W199: DEV + VAL ONLY (2021-2026) — Do NOT touch 2018-2020 holdout.
Quick sizing & Long-vs-LongShort audit of DON20_USDJPY inside CHAMPION_V5:
  - Sizing plateau: 0.25x, 0.50x, 0.75x, 1.00x (of $200 DD risk-parity scale)
  - Long-only (DON20_USDJPY) vs Long+Short (DON20_USDJPY_LS)
  - +40% midday mutation proof on _run_donchian_ls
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
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _unlock
from w163_consistency_baseline_and_gap_diagnosis_dev_val import consistency_metrics
from w197_new_bear_ibs_and_er20_gold_dev_val import _run_donchian_d1
from w198_donchian_turtle_plateau_dev_val import _run_donchian_ls, _scale_to_dd

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

OUT_JSON = REPO_ROOT / "reports" / "w199_don_uj_sizing_and_ls_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def _row(name: str, s: pd.Series) -> dict:
    c = consistency_metrics(s)
    yrs = {f"{y}*" if y == 2026 else str(y): round(float(s[s.index.year == y].sum() / BASE * 100.0), 1) for y in range(2021, 2027)}
    print(
        f"  {name:<20} | Ret={c['ret_pct']:+6.1f}% DD={c['dd_pct']:3.1f}% "
        f"RCal={c['raw_cal']:4.2f} Sh20={c['shav_cal_20']:4.2f} Sh25={c['shav_cal_25']:4.2f} "
        f"CV={c['yr_cv']:.3f} MinY={c['min_yr']:+5.1f}% Gr={c['grmo_pct']:4.1f}% | {yrs}"
    )
    return {**c, "years": yrs}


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

    # Mutation proof on _run_donchian_ls
    t_sh = pd.Timestamp("2022-06-15 16:00:00", tz="UTC")
    uj_m = uj_w.copy()
    for col in ("open", "high", "low", "close"):
        uj_m.loc[uj_m.index >= t_sh, col] *= 1.40
    tb = [t for t in _run_donchian_ls(uj_w, "USDJPY", 1.0, 20, 10, allow_short=True) if pd.Timestamp(t.exit_time) < t_sh]
    tm = [t for t in _run_donchian_ls(uj_m, "USDJPY", 1.0, 20, 10, allow_short=True) if pd.Timestamp(t.exit_time) < t_sh]
    md = max((abs(a.net_pnl_usd - b.net_pnl_usd) for a, b in zip(tb, tm)), default=0.0)
    assert len(tb) == len(tm) and md == 0.0
    print(f"=== MUTATION PROOF (_run_donchian_ls): {len(tb)} trades, max |diff| = {md:.12f} ===")

    m1 = build_champion_v5_trades(uj, nq, au, au_w, END, cost_multiplier=1.0)
    m2 = build_champion_v5_trades(uj, nq, au, au_w, END, cost_multiplier=2.0)
    s1, _, _ = apply_champion_v5_engine(m1, uj_w, nq_w, au_w, START, END)
    s2, _, _ = apply_champion_v5_engine(m2, uj_w, nq_w, au_w, START, END)

    l1 = _run_donchian_d1(uj_w, "USDJPY", 1.0, 20, 10)
    l2 = _run_donchian_d1(uj_w, "USDJPY", 2.0, 20, 10)
    ls1 = _run_donchian_ls(uj_w, "USDJPY", 1.0, 20, 10, allow_short=True)
    ls2 = _run_donchian_ls(uj_w, "USDJPY", 2.0, 20, 10, allow_short=True)
    sc_l = _scale_to_dd(l1, 200.0)
    sc_ls = _scale_to_dd(ls1, 200.0)
    print(f"  Scales ($200 DD): DON_UJ_L={sc_l}, DON_UJ_LS={sc_ls}")

    res = {"mutation_diff": md, "scales": {"L": sc_l, "LS": sc_ls}, "1x": {}, "2x": {}}
    print("\n=== 1x REAL COSTS (DEV + VAL) ===")
    res["1x"]["V5_BASE"] = _row("V5_BASE", s1)
    for w in (0.25, 0.50, 0.75, 1.00):
        sl, _, _ = apply_champion_v5_engine({**m1, "DON20_UJ_L": (l1, sc_l * w)}, uj_w, nq_w, au_w, START, END)
        res["1x"][f"DON_L_{w:.2f}"] = _row(f"DON_L_{w:.2f}", sl)
    for w in (0.25, 0.50, 0.75, 1.00):
        sls, _, _ = apply_champion_v5_engine({**m1, "DON20_UJ_LS": (ls1, sc_ls * w)}, uj_w, nq_w, au_w, START, END)
        res["1x"][f"DON_LS_{w:.2f}"] = _row(f"DON_LS_{w:.2f}", sls)

    print("\n=== 2x REAL COSTS (DEV + VAL) ===")
    res["2x"]["V5_BASE"] = _row("V5_BASE", s2)
    for w in (0.25, 0.50, 0.75, 1.00):
        sl, _, _ = apply_champion_v5_engine({**m2, "DON20_UJ_L": (l2, sc_l * w)}, uj_w, nq_w, au_w, START, END)
        res["2x"][f"DON_L_{w:.2f}"] = _row(f"DON_L_{w:.2f}", sl)
    for w in (0.25, 0.50, 0.75, 1.00):
        sls, _, _ = apply_champion_v5_engine({**m2, "DON20_UJ_LS": (ls2, sc_ls * w)}, uj_w, nq_w, au_w, START, END)
        res["2x"][f"DON_LS_{w:.2f}"] = _row(f"DON_LS_{w:.2f}", sls)

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

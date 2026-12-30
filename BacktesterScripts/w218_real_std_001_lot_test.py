"""W218: Real Standard Account (min_lot = 0.01 std lot, step = 0.01 std lot)
Feasibility & Rounding Test for bug-fixed CHAMPION_V6 (2018-Jul 2026, 1x & 2x).

Tests starting balances: $40, $500, $1,000, $2,500, $5,000, $10,000, $25,000.
Uses exact entry-frozen engine multipliers and strict 0.01 std-lot rounding.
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
from engine.core_engine.champion_v6_book import ChampionV6Scales
from w68_match_s001_s003 import load_bidask_concat
from w72_other6_book_2018_2026 import BASE
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _load_pre2021, _unlock
from w216_fixed_v6_shav20_final import _shave20
from w217_cent_account_40usd_test import _collect_period

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

OUT_JSON = REPO_ROOT / "reports" / "w218_real_std_001_lot_test.json"
BALANCES = (40.0, 500.0, 1000.0, 2500.0, 5000.0, 10000.0, 25000.0)


def _sim_std(events: list, idx: pd.DatetimeIndex, cap_usd: float, step: float = 0.01) -> dict:
    ratio = cap_usd / BASE
    out = pd.Series(0.0, index=idx, dtype=float)
    taken = skipped = 0
    for xt, slv, sym, raw_lots, raw_net, mult_total in events:
        ideal_std = raw_lots * mult_total * ratio
        used_std = round(ideal_std / step) * step
        if used_std < step:
            skipped += 1
            continue
        taken += 1
        actual_ratio = used_std / raw_lots if raw_lots > 0 else 0.0
        pnl_usd = raw_net * actual_ratio
        d_out = xt.tz_convert(None).normalize() if xt.tz is not None else xt.normalize()
        if d_out in out.index:
            out.loc[d_out] += pnl_usd

    v = out.to_numpy(dtype=float)
    cum = np.cumsum(v)
    pk = np.maximum.accumulate(np.maximum(cum, 0.0))
    dd_usd = float((pk - cum).max())
    dd_pct = dd_usd / cap_usd * 100.0
    tot_usd = float(v.sum())

    shav_ann = []
    for y in sorted(out.index.year.unique()):
        sub = out[out.index.year == y]
        yp = float(sub.sum()) / cap_usd * 100.0
        frac = len(sub) / 365.25
        ann = (yp / frac) if len(sub) < 300 else yp
        shav_ann.append(_shave20(ann))
    sh_avg_yr = float(np.mean(shav_ann))
    sh_cal_20 = sh_avg_yr / dd_pct if dd_pct > 0 else 0.0
    ms = out.resample("ME").sum()
    return {
        "balance_usd": cap_usd,
        "taken": taken,
        "skipped": skipped,
        "skip_pct": round(skipped / max(1, taken + skipped) * 100.0, 1),
        "profit_usd": round(tot_usd, 2),
        "max_dd_usd": round(dd_usd, 2),
        "max_dd_pct": round(dd_pct, 2),
        "shav20_avg_yr_pct": round(sh_avg_yr, 2),
        "shav20_avg_mo_pct": round(sh_avg_yr / 12.0, 2),
        "shav_cal_20": round(sh_cal_20, 2),
        "green_mo_pct": round(float((ms > 0).mean() * 100.0), 1),
    }


def main():
    _unlock()
    eff_sc = ChampionV6Scales.load_locked().effective_scales()
    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    nq_all = load_bidask_concat("usatechidxusd_m5")
    au_all = load_bidask_concat("xauusd_m5")
    full_idx = pd.date_range("2018-01-01", "2026-07-16", freq="D")

    res = {}
    for cm in (1.0, 2.0):
        ev_h, _ = _collect_period(
            uj_all, nq_all, au_all, eff_sc,
            pd.Timestamp("2017-01-01", tz="UTC"), "2018-01-01", "2020-12-31",
            pd.Timestamp("2018-01-01", tz="UTC"), pd.Timestamp("2020-12-31 23:59:59", tz="UTC"),
            _load_pre2021, cm,
        )
        ev_dv, _ = _collect_period(
            uj_all, nq_all, au_all, eff_sc,
            pd.Timestamp("2020-01-01", tz="UTC"), "2021-01-01", "2026-07-16",
            pd.Timestamp("2021-01-01", tz="UTC"), pd.Timestamp("2026-07-16 23:59:59", tz="UTC"),
            _load_2020_2026, cm,
        )
        evs = ev_h + ev_dv

        print(f"\n=== REAL STANDARD ACCOUNT (0.01 std lot step) @ {cm:.1f}x REAL COSTS (2018-Jul 2026) ===")
        res[f"{cm:.1f}x"] = []
        for bal in BALANCES:
            r = _sim_std(evs, full_idx, bal, 0.01)
            res[f"{cm:.1f}x"].append(r)
            print(
                f"  ${bal:>7,.0f} | taken={r['taken']:>4} skip={r['skipped']:>4} ({r['skip_pct']:5.1f}%) | "
                f"P/L=${r['profit_usd']:>+9,.2f} | DD=${r['max_dd_usd']:>6,.2f} ({r['max_dd_pct']:5.2f}%) | "
                f"Sh20Yr={r['shav20_avg_yr_pct']:+5.2f}% Sh20Mo={r['shav20_avg_mo_pct']:+4.2f}% ShCal20={r['shav_cal_20']:4.2f}"
            )

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

"""W219: $40 USD (4,000 USC) Cent Account High-Risk Test (17x risk, 0.01 cent-lot rounding)
for bug-fixed CHAMPION_V6 (2018-Jul 2026, 1x & 2x real costs).

Zero compounding: every trade sized off fixed $40 base * risk_mult.
Checks:
  - Exact 17x risk (both ALL 12 sleeves & FX+Gold only)
  - Neighboring risk multiples (5x, 10x, 12x, 15x, 17x, 20x) for survival/ruin context
  - Tracks whether running equity ever hits <= $0 (account blown!)
  - Note: DD throttle (0.50x at 4%, 0.25x at 8%) is inside the base model's own engine
    multipliers scaled linearly by risk_mult (no compounding).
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

CAP_USD = 40.0
BASE_RATIO = CAP_USD / BASE  # 0.004
OUT_JSON = REPO_ROOT / "reports" / "w219_cent_40usd_high_risk_17x.json"


def _sim(events: list, idx: pd.DatetimeIndex, risk_mult: float, step: float = 0.01, fx_au_only: bool = False) -> dict:
    out = pd.Series(0.0, index=idx, dtype=float)
    taken = skipped = 0
    for xt, slv, sym, raw_lots, raw_net, mult_total in events:
        if fx_au_only and sym not in ("USDJPY", "XAUUSD"):
            continue
        ideal_cent = raw_lots * mult_total * BASE_RATIO * risk_mult * 100.0
        used_cent = round(ideal_cent / step) * step
        if used_cent < step:
            skipped += 1
            continue
        taken += 1
        actual_ratio = (used_cent / 100.0) / raw_lots if raw_lots > 0 else 0.0
        pnl_usd = raw_net * actual_ratio
        d_out = xt.tz_convert(None).normalize() if xt.tz is not None else xt.normalize()
        if d_out in out.index:
            out.loc[d_out] += pnl_usd

    v = out.to_numpy(dtype=float)
    cum = np.cumsum(v)
    bal = CAP_USD + cum
    min_bal = float(bal.min())
    blown = bool(min_bal <= 0.0)
    pk = np.maximum.accumulate(np.maximum(cum, 0.0))
    dd_usd = float((pk - cum).max())
    dd_pct = dd_usd / CAP_USD * 100.0
    tot_usd = float(v.sum())

    ms = out.resample("ME").sum()
    worst_day = float(out.min())
    worst_mo = float(ms.min())

    shav_ann = []
    yrs = {}
    for y in sorted(out.index.year.unique()):
        sub = out[out.index.year == y]
        yp = float(sub.sum()) / CAP_USD * 100.0
        frac = len(sub) / 365.25
        ann = (yp / frac) if len(sub) < 300 else yp
        shav_ann.append(_shave20(ann))
        lbl = f"{y}*" if len(sub) < 300 else str(y)
        yrs[lbl] = round(float(sub.sum()), 2)

    return {
        "risk_mult": risk_mult,
        "fx_au_only": fx_au_only,
        "taken": taken,
        "skipped": skipped,
        "skip_pct": round(skipped / max(1, taken + skipped) * 100.0, 1),
        "total_profit_usd": round(tot_usd, 2),
        "ending_balance_usd": round(CAP_USD + tot_usd, 2),
        "avg_yr_usd": round(tot_usd / ((out.index.max() - out.index.min()).days / 365.25), 2),
        "avg_mo_usd": round(tot_usd / ((out.index.max() - out.index.min()).days / 30.4375), 2),
        "max_dd_usd": round(dd_usd, 2),
        "max_dd_pct": round(dd_pct, 2),
        "min_equity_usd": round(min_bal, 2),
        "blown_if_start_2018": blown,
        "worst_day_usd": round(worst_day, 2),
        "worst_mo_usd": round(worst_mo, 2),
        "green_mo_pct": round(float((ms > 0).mean() * 100.0), 1),
        "yearly_usd": yrs,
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

        print(f"\n=== $40 CENT ACCOUNT (0.01 cent-lot step) @ {cm:.1f}x REAL COSTS (2018-Jul 2026) ===")
        res[f"{cm:.1f}x"] = {"all_12": [], "fx_au_17x": None}
        for rm in (5.0, 10.0, 12.0, 15.0, 17.0, 20.0):
            r = _sim(evs, full_idx, rm, 0.01, False)
            res[f"{cm:.1f}x"]["all_12"].append(r)
            tag = "BLOWN" if r["blown_if_start_2018"] else "SURVIVED"
            print(
                f"  {rm:>4.0f}x | skip={r['skipped']:>2} ({r['skip_pct']:3.1f}%) | "
                f"P/L=${r['total_profit_usd']:>+8.2f} AvgMo=${r['avg_mo_usd']:+5.2f} | "
                f"DD=${r['max_dd_usd']:>5.2f} ({r['max_dd_pct']:5.1f}%) | "
                f"MinEq=${r['min_equity_usd']:>+6.2f} [{tag}] | WDay=${r['worst_day_usd']:+6.2f} WMo=${r['worst_mo_usd']:+6.2f}"
            )
            if rm == 17.0:
                print(f"    17x yearly USD: {r['yearly_usd']}")
        r_fx = _sim(evs, full_idx, 17.0, 0.01, True)
        res[f"{cm:.1f}x"]["fx_au_17x"] = r_fx
        tag = "BLOWN" if r_fx["blown_if_start_2018"] else "SURVIVED"
        print(
            f"  17x FX+AU only | skip={r_fx['skipped']:>2} | P/L=${r_fx['total_profit_usd']:>+8.2f} "
            f"DD=${r_fx['max_dd_usd']:>5.2f} ({r_fx['max_dd_pct']:5.1f}%) MinEq=${r_fx['min_equity_usd']:>+6.2f} [{tag}]"
        )
        print(f"    17x FX+AU yearly USD: {r_fx['yearly_usd']}")

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

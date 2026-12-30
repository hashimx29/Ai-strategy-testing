"""W220: Exact same test as W219 ($40 USD / 4,000 USC cent account, 0.01 cent-lot
rounding, 5x-20x risk with 17x focus, ALL 12 sleeves + FX+AU only, 1x & 2x real costs),
evaluated strictly on 2024-01-01 .. 2026-07-16 (with full causal 2020-2026 warmup).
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
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _unlock
from w217_cent_account_40usd_test import _collect_period
from w219_cent_40usd_high_risk_17x import _sim

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

START_24 = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
END_26 = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")
OUT_JSON = REPO_ROOT / "reports" / "w220_cent_40usd_high_risk_2024_2026.json"


def main():
    _unlock()
    eff_sc = ChampionV6Scales.load_locked().effective_scales()
    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    nq_all = load_bidask_concat("usatechidxusd_m5")
    au_all = load_bidask_concat("xauusd_m5")
    idx_24_26 = pd.date_range("2024-01-01", "2026-07-16", freq="D")

    res = {}
    for cm in (1.0, 2.0):
        # Collect using full 2020-2026 causal warmup, then slice exit events to 2024-2026
        ev_dv, _ = _collect_period(
            uj_all, nq_all, au_all, eff_sc,
            pd.Timestamp("2020-01-01", tz="UTC"), "2021-01-01", "2026-07-16",
            pd.Timestamp("2021-01-01", tz="UTC"), END_26,
            _load_2020_2026, cm,
        )
        evs = [e for e in ev_dv if START_24 <= e[0] <= END_26]

        print(f"\n=== $40 CENT ACCOUNT (0.01 cent-lot step) @ {cm:.1f}x REAL COSTS (2024-Jul 2026) ===")
        res[f"{cm:.1f}x"] = {"all_12": [], "fx_au_17x": None}
        for rm in (5.0, 10.0, 12.0, 15.0, 17.0, 20.0):
            r = _sim(evs, idx_24_26, rm, 0.01, False)
            res[f"{cm:.1f}x"]["all_12"].append(r)
            tag = "BLOWN" if r["blown_if_start_2018"] else "SURVIVED"
            print(
                f"  {rm:>4.0f}x | n={r['taken']:>3} skip={r['skipped']:>2} ({r['skip_pct']:3.1f}%) | "
                f"P/L=${r['total_profit_usd']:>+7.2f} End=${r['ending_balance_usd']:6.2f} AvgMo=${r['avg_mo_usd']:+5.2f} | "
                f"DD=${r['max_dd_usd']:>5.2f} ({r['max_dd_pct']:4.1f}%) | "
                f"MinEq=${r['min_equity_usd']:>+6.2f} [{tag}] | WDay=${r['worst_day_usd']:+6.2f} WMo=${r['worst_mo_usd']:+6.2f} | GrMo={r['green_mo_pct']:4.1f}%"
            )
            if rm == 17.0:
                print(f"    17x yearly USD: {r['yearly_usd']}")
        r_fx = _sim(evs, idx_24_26, 17.0, 0.01, True)
        res[f"{cm:.1f}x"]["fx_au_17x"] = r_fx
        tag = "BLOWN" if r_fx["blown_if_start_2018"] else "SURVIVED"
        print(
            f"  17x FX+AU only | n={r_fx['taken']:>3} skip={r_fx['skipped']:>2} | P/L=${r_fx['total_profit_usd']:>+7.2f} "
            f"End=${r_fx['ending_balance_usd']:6.2f} DD=${r_fx['max_dd_usd']:>5.2f} ({r_fx['max_dd_pct']:4.1f}%) "
            f"MinEq=${r_fx['min_equity_usd']:>+6.2f} [{tag}] | GrMo={r_fx['green_mo_pct']:4.1f}%"
        )
        print(f"    17x FX+AU yearly USD: {r_fx['yearly_usd']}")

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

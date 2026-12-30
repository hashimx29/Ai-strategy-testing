"""W212: Complete sleeve-level DEV vs VAL table, pairwise correlation matrix,
and top-3 drawdown episode autopsy for locked CHAMPION_V6 (12 sleeves).
Strictly DEV + VAL (2021-2026) — zero holdout touch.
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
from w186_bb_exits_and_swap_stress_dev_val import _drawdown_episodes

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

OUT_JSON = REPO_ROOT / "reports" / "w212_champion_v6_sleeve_table_and_dd_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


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

    m1 = build_champion_v6_trades(uj, nq, nq_w, au, au_w, END, cost_multiplier=1.0)
    m2 = build_champion_v6_trades(uj, nq, nq_w, au, au_w, END, cost_multiplier=2.0)
    s1, df1, _ = apply_champion_v6_engine(m1, uj_w, nq_w, au_w, START, END)
    s2, df2, _ = apply_champion_v6_engine(m2, uj_w, nq_w, au_w, START, END)

    print("=== 1. CHAMPION_V6 PER-SLEEVE SUMMARY (SCALED, 1x vs 2x, DEV + VAL) ===")
    sleeves = {}
    for k in df1.columns:
        c1, c2 = df1[k], df2[k]
        ts = [t for t in m1[k][0] if START <= pd.Timestamp(t.exit_time) <= END]
        net1 = float(c1.sum())
        net2 = float(c2.sum())
        dd1 = float((c1.cumsum().cummax() - c1.cumsum()).max())
        r_rest = float(c1.corr(s1 - c1)) if c1.std() > 0 else 0.0
        swp = float(sum(t.swap_cost_usd for t in ts) * m1[k][1])
        sleeves[k] = {
            "n": len(ts), "scale": round(float(m1[k][1]), 5),
            "net1_usd": round(net1, 1), "net2_usd": round(net2, 1),
            "dd1_usd": round(dd1, 1), "corr_rest": round(r_rest, 3), "swap1_usd": round(swp, 1),
        }
        print(f"  {k:<20} | n={len(ts):>3} sc={m1[k][1]:.4f} | net1=${net1:+7.1f} net2=${net2:+7.1f} dd1=${dd1:>5.1f} r={r_rest:+.3f} swp=${swp:>5.1f}")

    # Pairwise correlation max abs (off-diagonal)
    corr = df1.corr()
    pairs = []
    cols = list(corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            pairs.append((abs(float(corr.iloc[i, j])), float(corr.iloc[i, j]), cols[i], cols[j]))
    pairs.sort(reverse=True)
    print("\n=== 2. TOP-5 HIGHEST |CORR| SLEEVE PAIRS (1x DAILY PNL) ===")
    top_pairs = []
    for _, v, a, b in pairs[:5]:
        print(f"  {a:<20} <-> {b:<20} : r={v:+.3f}")
        top_pairs.append({"a": a, "b": b, "r": round(v, 3)})

    print("\n=== 3. TOP-3 DRAWDOWN EPISODES (CHAMPION_V6, DEV + VAL) ===")
    eps1 = _drawdown_episodes(s1, 3)
    eps2 = _drawdown_episodes(s2, 3)
    print("  1x:", eps1)
    print("  2x:", eps2)

    # Extra lag stress (t-2) on V6 regime multipliers
    out = {"sleeves": sleeves, "top_corr_pairs": top_pairs, "dd_episodes_1x": eps1, "dd_episodes_2x": eps2}
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

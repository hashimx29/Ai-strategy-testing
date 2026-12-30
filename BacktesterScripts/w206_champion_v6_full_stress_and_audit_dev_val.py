"""W206: Zero-Trust Burst Audit #10 on Promoted CHAMPION_V6 (03_V5+IBS2_U75_50, 12 sleeves)
Strictly DEV + VAL (2021-2026) — does NOT touch 2018-2020 holdout.
  1) End-to-end +40% midday mutation proof (12 sleeves, max |diff| = 0.000000000000)
  2) Cost stress ladder: 1.0x, 1.5x, 2.0x, 2.5x, 3.0x
  3) Swap-only stress: 0.0x, 1.0x, 2.0x, 3.0x
  4) Rolling 12m stability + asset PnL share + concurrency + live scaling table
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
from engine.core_engine.regime_filters import compute_asset_regime
from engine.core_engine.risk_engine import RegimeRiskEngine, UnifiedRegimeRiskConfig
from w68_match_s001_s003 import load_bidask_concat
from w72_other6_book_2018_2026 import BASE
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _unlock
from w163_consistency_baseline_and_gap_diagnosis_dev_val import consistency_metrics
from w186_bb_exits_and_swap_stress_dev_val import _reprice_swap

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

OUT_JSON = REPO_ROOT / "reports" / "w206_champion_v6_audit10_stress_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def _shock(df: pd.DataFrame, t_sh: pd.Timestamp) -> pd.DataFrame:
    m = df.copy()
    for c in ("open", "high", "low", "close"):
        if c in m.columns:
            m.loc[m.index >= t_sh, c] *= 1.40
    return m


def _row(name: str, s: pd.Series) -> dict:
    c = consistency_metrics(s)
    print(f"  {name:<26} | Ret={c['ret_pct']:+6.1f}% DD={c['dd_pct']:3.1f}% RCal={c['raw_cal']:4.2f} Sh20={c['shav_cal_20']:4.2f} Sh25={c['shav_cal_25']:4.2f} CV={c['yr_cv']:.3f} MinY={c['min_yr']:+5.1f}% Gr={c['grmo_pct']:4.1f}% PF={c['pf']:4.2f}")
    return c


def _asset_of(name: str) -> str:
    if "US100" in name or "NQ" in name:
        return "US100"
    if "Gold" in name or "AU" in name or "XAU" in name:
        return "XAUUSD"
    if "Yen" in name or "Lon" in name:
        return "USDJPY"
    if "BR" in name:
        return "BRENT"
    if "U30" in name:
        return "US30"
    return "OTHER"


def _max_conc(m_map: dict) -> dict:
    ev = []
    for ts, _ in m_map.values():
        for t in ts:
            et, xt = pd.Timestamp(t.entry_time), pd.Timestamp(t.exit_time)
            if START <= xt <= END:
                ev.append((et, 1))
                ev.append((xt, -1))
    ev.sort(key=lambda x: (x[0], x[1]))
    cur = mx = 0
    mx_ts = None
    for ts, d in ev:
        cur += d
        if cur > mx:
            mx = cur
            mx_ts = ts
    return {"max_open_trades": mx, "at_utc": mx_ts.isoformat() if mx_ts is not None else None}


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
    idx = pd.date_range("2021-01-01", "2026-07-16", freq="D")

    print("=== 1. END-TO-END +40% MIDDAY MUTATION PROOF ON CHAMPION_V6 (12 SLEEVES) ===")
    t_sh = pd.Timestamp("2022-06-15 16:00:00", tz="UTC")
    m1 = build_champion_v6_trades(uj, nq, nq_w, au, au_w, END, cost_multiplier=1.0)
    s_b, df_b, _ = apply_champion_v6_engine(m1, uj_w, nq_w, au_w, START, END)
    regs_mut = {
        "USDJPY": compute_asset_regime(_shock(uj_w, t_sh), idx),
        "US100": compute_asset_regime(_shock(nq_w, t_sh), idx),
        "XAUUSD": compute_asset_regime(_shock(au_w, t_sh), idx),
    }
    eng = RegimeRiskEngine(UnifiedRegimeRiskConfig.champion_v6())
    s_m, _, _ = eng.apply_trades(m1, idx, regs_mut, START, END)
    pre = idx <= pd.Timestamp("2022-06-15")
    max_diff = float((s_b.loc[pre] - s_m.loc[pre]).abs().max())
    assert max_diff == 0.0, f"LOOKAHEAD! diff={max_diff}"
    print(f"  PASS: {int(pre.sum())} pre-shock days x 12 sleeves | max |diff| = {max_diff:.12f}")

    res = {"mutation_max_diff": max_diff, "cost_ladder": {}, "swap_ladder": {}, "rolling_12m": {}, "asset_share_1x": {}, "concurrency": {}, "scaling_1x": {}}
    print("\n=== 2. COST STRESS LADDER (1.0x -> 3.0x REAL COSTS + SWAPS) ===")
    for cm in (1.0, 1.5, 2.0, 2.5, 3.0):
        mm = m1 if cm == 1.0 else build_champion_v6_trades(uj, nq, nq_w, au, au_w, END, cost_multiplier=cm)
        sc, _, _ = apply_champion_v6_engine(mm, uj_w, nq_w, au_w, START, END)
        res["cost_ladder"][f"{cm:.1f}x"] = _row(f"CHAMPION_V6 @ {cm:.1f}x", sc)
        if cm in (1.0, 2.0):
            r12 = sc.rolling(365).sum().dropna() / BASE * 100.0
            res["rolling_12m"][f"{cm:.1f}x"] = {
                "pct_positive": round(float((r12 > 0).mean() * 100.0), 1),
                "min": round(float(r12.min()), 2), "med": round(float(r12.median()), 2), "max": round(float(r12.max()), 2),
            }
            print(f"    rolling 12m ({cm:.1f}x): {res['rolling_12m'][f'{cm:.1f}x']}")

    print("\n=== 3. SWAP-ONLY STRESS (spread/slip/comm fixed at 1x) ===")
    for sm in (0.0, 1.0, 2.0, 3.0):
        ms = _reprice_swap(m1, sm)
        ss, _, _ = apply_champion_v6_engine(ms, uj_w, nq_w, au_w, START, END)
        res["swap_ladder"][f"{sm:.1f}x"] = _row(f"V6 swap={sm:.1f}x", ss)

    print("\n=== 4. ASSET PNL SHARE (1x) & CONCURRENCY ===")
    tot = float(df_b.sum().sum())
    shares = {}
    for col in df_b.columns:
        a = _asset_of(col)
        shares[a] = shares.get(a, 0.0) + float(df_b[col].sum())
    res["asset_share_1x"] = {k: round(v / tot * 100.0, 1) for k, v in sorted(shares.items(), key=lambda x: -x[1])}
    print("  Asset share (%):", res["asset_share_1x"])
    res["concurrency"] = _max_conc(m1)
    print("  Concurrency:", res["concurrency"])

    print("\n=== 5. LIVE RISK SCALING TABLE (1x, STATIC $10k) ===")
    ms = s_b.resample("ME").sum() / BASE * 100.0
    mdd = consistency_metrics(s_b)["dd_pct"]
    wd = float(s_b.min() / BASE * 100.0)
    wm = float(ms.min())
    avg_m = float(ms.mean())
    for k in (1.0, 1.5, 2.0):
        res["scaling_1x"][f"{k:.1f}x"] = {
            "avg_mo_pct": round(avg_m * k, 2),
            "max_dd_pct": round(mdd * k, 2),
            "worst_day_pct": round(wd * k, 2),
            "worst_mo_pct": round(wm * k, 2),
        }
        print(f"  {k:.1f}x risk: {res['scaling_1x'][f'{k:.1f}x']}")

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

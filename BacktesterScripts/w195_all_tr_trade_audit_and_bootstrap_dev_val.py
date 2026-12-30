"""W195: Inspect every changed Gold H4 trade under TR_7.0 / TR_8.0 vs V5_BASE
and compare rolling-12m stability & 10k block bootstrap (DEV + VAL ONLY).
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
from w76_combined_11_book_2018_2026 import _resamp
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _unlock
from w163_consistency_baseline_and_gap_diagnosis_dev_val import consistency_metrics
from w194_all_tr70_sanity_and_year_breakdown_dev_val import _apply_tr

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

OUT_JSON = REPO_ROOT / "reports" / "w195_all_tr_trade_audit_and_bootstrap_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def _boot(s: pd.Series, n_sim: int = 10000, blk: int = 10, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    v = s.to_numpy(dtype=float) / BASE * 100.0
    n = len(v)
    nb = int(np.ceil(252 / blk))
    starts = rng.integers(0, n - blk + 1, size=(n_sim, nb))
    dds, rets = np.empty(n_sim), np.empty(n_sim)
    for i in range(n_sim):
        path = np.concatenate([v[st : st + blk] for st in starts[i]])[:252]
        eq = np.cumsum(path)
        pk = np.maximum.accumulate(np.maximum(eq, 0.0))
        dds[i] = (pk - eq).max()
        rets[i] = eq[-1]
    return {
        "ann_med": round(float(np.median(rets)), 2),
        "ann_p05": round(float(np.percentile(rets, 5)), 2),
        "dd_med": round(float(np.median(dds)), 2),
        "dd_p95": round(float(np.percentile(dds, 95)), 2),
        "p_loss_1y": round(float((rets < 0).mean() * 100.0), 2),
    }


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
    nq_h2 = _resamp(nq, 120)
    nq_h4 = _resamp(nq, 240)

    m1 = build_champion_v5_trades(uj, nq, au, au_w, END, cost_multiplier=1.0)
    m2 = build_champion_v5_trades(uj, nq, au, au_w, END, cost_multiplier=2.0)

    res = {"gold_tr70_trades": [], "gold_tr80_trades": [], "bootstrap": {}, "rolling_12m": {}}

    for tr, key in ((7.0, "gold_tr70_trades"), (8.0, "gold_tr80_trades")):
        mm1 = _apply_tr(m1, uj_h2, nq_h2, nq_h4, au, 1.0, tr)
        tb = {t.entry_time: t for t in m1["D90_1_Gold_BO_H14"][0]}
        print(f"=== CHANGED GOLD H4 TRADES FOR TR_{tr:.1f} vs BASE ===")
        for t in mm1["D90_1_Gold_BO_H14"][0]:
            b = tb.get(t.entry_time)
            if b and abs(t.net_pnl_usd - b.net_pnl_usd) > 0.01:
                row = {
                    "entry": t.entry_time[:10], "exit_b": b.exit_time[:10], "exit_t": t.exit_time[:10],
                    "base": round(b.net_pnl_usd, 1), "trail": round(t.net_pnl_usd, 1),
                    "delta": round(t.net_pnl_usd - b.net_pnl_usd, 1),
                }
                res[key].append(row)
                print(f"  {row['entry']} | {row['exit_b']}->{row['exit_t']} | base={row['base']:+7.1f} -> trail={row['trail']:+7.1f} (d={row['delta']:+7.1f})")

    print("\n=== 10k BLOCK BOOTSTRAP & ROLLING 12M (DEV + VAL) ===")
    for lbl, tr in (("V5_BASE", None), ("ALL_TR7.0", 7.0), ("ALL_TR8.0", 8.0)):
        mm1 = m1 if tr is None else _apply_tr(m1, uj_h2, nq_h2, nq_h4, au, 1.0, tr)
        mm2 = m2 if tr is None else _apply_tr(m2, uj_h2, nq_h2, nq_h4, au, 2.0, tr)
        s1, _, _ = apply_champion_v5_engine(mm1, uj_w, nq_w, au_w, START, END)
        s2, _, _ = apply_champion_v5_engine(mm2, uj_w, nq_w, au_w, START, END)
        b1, b2 = _boot(s1), _boot(s2)
        r12_1 = s1.rolling(365).sum().dropna() / BASE * 100.0
        r12_2 = s2.rolling(365).sum().dropna() / BASE * 100.0
        res["bootstrap"][lbl] = {"1x": b1, "2x": b2}
        res["rolling_12m"][lbl] = {
            "1x_min": round(float(r12_1.min()), 2), "1x_med": round(float(r12_1.median()), 2),
            "2x_min": round(float(r12_2.min()), 2), "2x_med": round(float(r12_2.median()), 2),
        }
        print(f"  {lbl:<10} 1x | boot={b1} | r12_min={r12_1.min():+.2f}% r12_med={r12_1.median():+.2f}%")
        print(f"  {lbl:<10} 2x | boot={b2} | r12_min={r12_2.min():+.2f}% r12_med={r12_2.median():+.2f}%")

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

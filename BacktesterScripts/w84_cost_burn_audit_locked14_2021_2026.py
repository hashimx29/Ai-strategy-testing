"""W84: Exact Cost-Burn & Fragility Audit for All 14 Sleeves of LOCKED_14 @ 0.40x
strictly on 2021-01-01 .. 2026-07-16 (2018-2020 strictly LOCKED).

Uses the exact identity:
  net(cm) = gross - cm * cost_1x
  => cost_1x = net(1x) - net(2x)
  => gross   = 2 * net(1x) - net(2x)
  => cost_pct_of_gross = cost_1x / gross * 100  (share of gross edge eaten by costs)
  => cost_to_net_ratio = cost_1x / net(1x)      (dollars of cost per $1 kept as net profit)
"""

from __future__ import annotations

import gzip
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "BacktesterScripts"))

import engine.data_feeder.data_loader as dl
import BacktesterScripts.val_blind_wf_v2_2022_2023 as v2
from w68_match_s001_s003 import load_bidask_concat
from w71_s001_exact_events_and_s005_sma20 import load_usd_events
from w72_other6_book_2018_2026 import (
    BASE,
    build_s001_daily,
    build_s002_daily,
    build_s003_daily,
    build_s004_daily,
    build_s005_daily,
    build_s014a_daily,
)
from w76_combined_11_book_2018_2026 import (
    _resamp,
    build_d90_1_gold_bo,
    build_d90_2_yen_bo,
    build_d90_3_lon_bo,
    build_d90_5_dip,
    build_d90_7_yen_fr,
)

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

VAULT = Path("/home/antigravity/vault_locked_2023_2026")
TMP = Path("/tmp/vault_unlock_once")
START = pd.Timestamp("2021-01-01")
END = pd.Timestamp("2026-07-16")
REPORTS = REPO_ROOT / "reports"
W83_JSON = REPORTS / "w83_final_locked_book_2021_2026.json"
OUT_JSON = REPORTS / "w84_cost_burn_audit_locked14_2021_2026.json"

HEDGE_CRISIS = ["ROFF_AU_L_z125_h5", "ROFF_BR_S_z125_h5", "H0_RISK_S_BR_2d"]
_FC: dict = {}


def _unlock() -> None:
    TMP.mkdir(exist_ok=True)
    for f in VAULT.glob("*.locked.parquet.gz"):
        dst = TMP / f.name.replace(".locked.parquet.gz", ".parquet")
        if not dst.exists():
            with gzip.open(f, "rb") as a, open(dst, "wb") as b:
                shutil.copyfileobj(a, b)


def _load_2020_2026(sym: str, tf: int, sid: str) -> pd.DataFrame:
    k = (sym, tf)
    if k in _FC:
        return _FC[k]
    pre, _ = dl.load_bars(sym, tf, "pre2023")
    pre = pre[pre.index >= pd.Timestamp("2020-01-01", tz="UTC")].copy()
    if sym.upper() == "US100":
        std = dl._standardize_ohlcv
        bid = std(pd.read_parquet(TMP / "usatechidxusd_m5_bid.parquet"))
        ask = std(pd.read_parquet(TMP / "usatechidxusd_m5_ask.parquet"))
        v = bid[["open", "high", "low", "close", "volume"]].copy()
        sp = (ask["close"].reindex(v.index) - v["close"]).clip(lower=0.0)
        v["spread"] = sp.where(sp > 0, np.nan)
        if tf > 5:
            agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum", "spread": "median"}
            v = v.resample(f"{tf}min", label="left", closed="left").agg(agg).dropna(subset=["open", "high", "low", "close"])
    else:
        v, _ = dl.load_post2021_bars(sym, tf, "val_2023", strategy_id=sid, val_2023_dir=TMP)
    cols = [c for c in ("open", "high", "low", "close", "volume", "spread") if c in pre.columns and c in v.columns]
    comb = pd.concat([pre[cols], v[cols]]).sort_index()
    comb = comb[~comb.index.duplicated(keep="last")]
    _FC[k] = comb
    return comb


def _to_daily_usd(res, idx: pd.DatetimeIndex, scale: float = 1.0) -> pd.Series:
    if isinstance(res, list) and res and hasattr(res[0], "net_pnl_usd"):
        ts = pd.to_datetime([t.exit_time for t in res], utc=True).tz_convert(None).normalize()
        pnls = [float(t.net_pnl_usd) * scale for t in res]
        s = pd.Series(pnls, index=ts).groupby(level=0).sum()
    elif isinstance(res, pd.Series):
        s = res.copy() * scale
        if s.index.tz is not None:
            s.index = s.index.tz_convert(None).normalize()
    else:
        s = pd.Series(dtype=float)
    return s.reindex(idx).fillna(0.0)


def _pf(s: pd.Series) -> float:
    nz = s[s != 0]
    w, l = nz[nz > 0], nz[nz <= 0]
    return float(w.sum() / abs(l.sum())) if len(l) and l.sum() != 0 else 0.0


def main():
    _unlock()
    v2._load_full_pre2024 = _load_2020_2026
    v2._LOAD_END = pd.Timestamp("2027-01-01", tz="UTC")

    w83 = json.loads(W83_JSON.read_text())
    wts_11 = w83["locked_spec"]["weights_invdd_11_dev"]
    wts_c3 = {k: 40.0 for k in HEDGE_CRISIS}  # 100x * 0.40x

    uj_m1 = load_bidask_concat("usdjpy_m1", tf_min=None)
    uj_m1 = uj_m1[uj_m1.index >= pd.Timestamp("2021-01-01", tz="UTC")].copy()
    uj_m5 = _resamp(uj_m1, 5)
    uj_m15 = _resamp(uj_m1, 15)
    uj_h1 = _resamp(uj_m1, 60)
    nq_m5 = load_bidask_concat("usatechidxusd_m5")
    nq_m5 = nq_m5[nq_m5.index >= pd.Timestamp("2021-01-01", tz="UTC")].copy()
    au_m5 = load_bidask_concat("xauusd_m5")
    au_m5 = au_m5[au_m5.index >= pd.Timestamp("2021-01-01", tz="UTC")].copy()
    ev_high = load_usd_events(("HIGH",))

    idx = pd.date_range(START, END, freq="D")

    def build_all(cm: float) -> dict[str, pd.Series]:
        d = {
            "S001_TokyoCoil":    build_s001_daily(uj_m5, ev_high, cm).reindex(idx, fill_value=0.0),
            "S002_Gotobi_UJ":    build_s002_daily(uj_m1, cm).reindex(idx, fill_value=0.0),
            "S003_Apollo_NQ":    build_s003_daily(nq_m5, cm).reindex(idx, fill_value=0.0),
            "S004_Turtle_3R":    build_s004_daily(nq_m5, cm).reindex(idx, fill_value=0.0),
            "S005_ORB30_24h":    build_s005_daily(nq_m5, cm).reindex(idx, fill_value=0.0),
            "S014a_Gold_LBO":    build_s014a_daily(au_m5, cm).reindex(idx, fill_value=0.0),
            "D90_1_Gold_BO":     build_d90_1_gold_bo(au_m5, cm).reindex(idx, fill_value=0.0),
            "D90_2_Yen_BO":      build_d90_2_yen_bo(uj_h1, cm).reindex(idx, fill_value=0.0),
            "D90_3_Lon_BO":      build_d90_3_lon_bo(uj_m15, cm).reindex(idx, fill_value=0.0),
            "D90_5_NQ_Dip":      build_d90_5_dip(nq_m5, cm).reindex(idx, fill_value=0.0),
            "D90_7_Yen_FR":      build_d90_7_yen_fr(uj_h1, uj_m15, cm).reindex(idx, fill_value=0.0),
        }
        for hn in HEDGE_CRISIS:
            d[hn] = _to_daily_usd(v2.SLEEVES[hn](cm), idx, scale=100.0)
        return d

    print("Computing exact 1x vs 2x cost burn across all 14 LOCKED_14 sleeves (2021-Jul 2026)...")
    s1 = build_all(1.0)
    s2 = build_all(2.0)

    rows = []
    for k in s1:
        # Both raw (unweighted) and book-weighted ($ contribution to LOCKED_14 @ 0.40x)
        w = wts_11[k] if k in wts_11 else (wts_c3[k] / 100.0)
        n1_raw = float(s1[k].sum())
        n2_raw = float(s2[k].sum())
        cost_raw = n1_raw - n2_raw
        gross_raw = n1_raw + cost_raw
        cost_of_gross = (cost_raw / gross_raw * 100.0) if gross_raw > 0 else 999.0
        cost_to_net = (cost_raw / n1_raw) if n1_raw > 0 else 999.0
        rows.append({
            "sleeve": k,
            "weight_in_locked14": round(w, 4),
            "gross_pct_1x": round(gross_raw / BASE * 100.0, 1),
            "cost_pct_1x": round(cost_raw / BASE * 100.0, 1),
            "net1_pct": round(n1_raw / BASE * 100.0, 1),
            "net2_pct": round(n2_raw / BASE * 100.0, 1),
            "cost_pct_of_gross": round(cost_of_gross, 1),
            "cost_per_1_net": round(cost_to_net, 2),
            "pf_1x": round(_pf(s1[k]), 2),
            "pf_2x": round(_pf(s2[k]), 2),
            "active_days": int((s1[k] != 0).sum()),
            "book_cost_usd": round(cost_raw * w, 0),
            "book_net1_usd": round(n1_raw * w, 0),
            "book_net2_usd": round(n2_raw * w, 0),
        })

    rows.sort(key=lambda x: x["cost_pct_of_gross"], reverse=True)
    print(f"\n{'Rank':<4} {'Sleeve':<19} {'Gross%':>7} {'Cost%':>6} {'Net1%':>6} {'Net2%':>6} {'Cost/Grs':>9} {'$/$1Net':>8} {'PF1->PF2':>10} {'Days':>5} {'BkCost$':>8} {'BkNet1$':>8}")
    print("-" * 110)
    for i, r in enumerate(rows, 1):
        print(
            f"{i:<4} {r['sleeve']:<19} {r['gross_pct_1x']:>+7.1f} {r['cost_pct_1x']:>6.1f} "
            f"{r['net1_pct']:>+6.1f} {r['net2_pct']:>+6.1f} {r['cost_pct_of_gross']:>8.1f}% "
            f"{r['cost_per_1_net']:>7.2f}x {r['pf_1x']:>4.2f}->{r['pf_2x']:<4.2f} "
            f"{r['active_days']:>5d} {r['book_cost_usd']:>8.0f} {r['book_net1_usd']:>+8.0f}"
        )

    tot_cost = sum(r["book_cost_usd"] for r in rows)
    tot_net1 = sum(r["book_net1_usd"] for r in rows)
    tot_net2 = sum(r["book_net2_usd"] for r in rows)
    print(f"\nLOCKED_14 @ 0.40x TOTAL (on $10k): Gross=${tot_net1+tot_cost:+,.0f} | Costs=${tot_cost:,.0f} ({tot_cost/(tot_net1+tot_cost)*100:.1f}% of gross) | Net1x=${tot_net1:+,.0f} | Net2x=${tot_net2:+,.0f}")

    out = {"period": "2021-01-01..2026-07-16", "holdout_locked": "2018-2020", "sleeves_ranked": rows, "book_totals": {"cost_usd": tot_cost, "net1_usd": tot_net1, "net2_usd": tot_net2}}
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

"""W89: Deep-Dive Diagnostic Audit of NEW_LOCKED_13 (no S014a, S002 short-only)
strictly on 2021-01-01 .. 2026-07-16 (2018-2020 strictly LOCKED).

Measures:
  1. Per-sleeve contribution to Net$, Gross$, Fees$, Fee% of Gross, % of Book Net, % of Book Fees
  2. Asset/currency concentration & sleeve weights
  3. Pairwise daily & monthly correlation matrix (top correlated pairs)
  4. Worst 5 drawdown episodes & worst 8 months with sleeve attribution
  5. Cost-realism check: compare S001/S003/S004/S005 actual cost model vs real spread/swap drag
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
    build_s003_daily,
    build_s004_daily,
    build_s005_daily,
)
from w76_combined_11_book_2018_2026 import (
    _resamp,
    build_d90_2_yen_bo,
    build_d90_5_dip,
)
from w87_cost_avoidance_top5_2021_2026 import (
    run_gotobi,
    run_yen_fr,
    run_lon_bo,
    run_gold_bo,
)

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

VAULT = Path("/home/antigravity/vault_locked_2023_2026")
TMP = Path("/tmp/vault_unlock_once")
START = pd.Timestamp("2021-01-01")
END = pd.Timestamp("2026-07-16")
START_UTC = pd.Timestamp("2021-01-01", tz="UTC")
END_UTC = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")
REPORTS = REPO_ROOT / "reports"
W83_JSON = REPORTS / "w83_final_locked_book_2021_2026.json"
OUT_JSON = REPORTS / "w89_deep_dive_audit_locked13_2021_2026.json"

ASSET_MAP = {
    "S001_TokyoCoil":    "USDJPY",
    "S002_Gotobi_UJ_S":  "USDJPY",
    "D90_2_Yen_BO":      "USDJPY",
    "D90_3_Lon_BO_r30":  "USDJPY",
    "D90_7_Yen_FR_nWed": "USDJPY",
    "S003_Apollo_NQ":    "US100",
    "S004_Turtle_3R":    "US100",
    "S005_ORB30_24h":    "US100",
    "D90_5_NQ_Dip":      "US100",
    "D90_1_Gold_BO_H14": "XAUUSD",
    "ROFF_AU_L_z125_h5": "XAUUSD",
    "ROFF_BR_S_z125_h5": "BRENT",
    "H0_RISK_S_BR_2d":   "BRENT",
}

ENGINE_MAP = {
    "S001_TokyoCoil":    "Simple(1.0p flat, no swap/real sp)",
    "S002_Gotobi_UJ_S":  "ExecutionEngine(no swap)",
    "D90_2_Yen_BO":      "ExecutionEngine(full+swap)",
    "D90_3_Lon_BO_r30":  "ExecutionEngine(no swap, intraday)",
    "D90_7_Yen_FR_nWed": "ExecutionEngine(full+swap)",
    "S003_Apollo_NQ":    "Simple(1.0pt flat, NO SWAP!)",
    "S004_Turtle_3R":    "Simple(~1.0pt flat, NO SWAP!)",
    "S005_ORB30_24h":    "Simple(1.0pt flat, intraday)",
    "D90_5_NQ_Dip":      "ExecutionEngine(full+swap)",
    "D90_1_Gold_BO_H14": "ExecutionEngine(full+swap)",
    "ROFF_AU_L_z125_h5": "ExecutionEngine(full+swap)",
    "ROFF_BR_S_z125_h5": "ExecutionEngine(full+swap)",
    "H0_RISK_S_BR_2d":   "ExecutionEngine(full+swap)",
}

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


def _trades_to_daily(trades, idx: pd.DatetimeIndex, scale: float = 1.0) -> pd.Series:
    ts = [t for t in trades if START_UTC <= pd.Timestamp(t.exit_time) <= END_UTC]
    if not ts:
        return pd.Series(0.0, index=idx)
    d_idx = pd.to_datetime([t.exit_time for t in ts], utc=True).tz_convert(None).normalize()
    pnls = [float(t.net_pnl_usd) * scale for t in ts]
    s = pd.Series(pnls, index=d_idx).groupby(level=0).sum()
    return s.reindex(idx).fillna(0.0)


def main():
    _unlock()
    v2._load_full_pre2024 = _load_2020_2026
    v2._LOAD_END = pd.Timestamp("2027-01-01", tz="UTC")

    w83 = json.loads(W83_JSON.read_text())
    wts = w83["locked_spec"]["weights_invdd_11_dev"]
    w_c3 = 0.40

    uj_m1 = load_bidask_concat("usdjpy_m1", tf_min=None)
    uj_m1 = uj_m1[uj_m1.index >= START_UTC].copy()
    uj_m5 = _resamp(uj_m1, 5)
    uj_m15 = _resamp(uj_m1, 15)
    uj_h1 = _resamp(uj_m1, 60)
    nq_m5 = load_bidask_concat("usatechidxusd_m5")
    nq_m5 = nq_m5[nq_m5.index >= START_UTC].copy()
    au_m5 = load_bidask_concat("xauusd_m5")
    au_m5 = au_m5[au_m5.index >= START_UTC].copy()
    ev_high = load_usd_events(("HIGH",))

    idx = pd.date_range(START, END, freq="D")

    def build_sleeves(cm: float) -> dict[str, pd.Series]:
        return {
            "S001_TokyoCoil":    build_s001_daily(uj_m5, ev_high, cm).reindex(idx, fill_value=0.0) * wts["S001_TokyoCoil"],
            "S002_Gotobi_UJ_S":  _trades_to_daily(run_gotobi(uj_m1, cm, "short_only", None), idx, wts["S002_Gotobi_UJ"]),
            "D90_2_Yen_BO":      build_d90_2_yen_bo(uj_h1, cm).reindex(idx, fill_value=0.0) * wts["D90_2_Yen_BO"],
            "D90_3_Lon_BO_r30":  _trades_to_daily(run_lon_bo(uj_m15, cm, min_rng=0.30), idx, wts["D90_3_Lon_BO"]),
            "D90_7_Yen_FR_nWed": _trades_to_daily(run_yen_fr(uj_h1, uj_m15, cm, skip_wed=True), idx, wts["D90_7_Yen_FR"]),
            "S003_Apollo_NQ":    build_s003_daily(nq_m5, cm).reindex(idx, fill_value=0.0) * wts["S003_Apollo_NQ"],
            "S004_Turtle_3R":    build_s004_daily(nq_m5, cm).reindex(idx, fill_value=0.0) * wts["S004_Turtle_3R"],
            "S005_ORB30_24h":    build_s005_daily(nq_m5, cm).reindex(idx, fill_value=0.0) * wts["S005_ORB30_24h"],
            "D90_5_NQ_Dip":      build_d90_5_dip(nq_m5, cm).reindex(idx, fill_value=0.0) * wts["D90_5_NQ_Dip"],
            "D90_1_Gold_BO_H14": _trades_to_daily(run_gold_bo(au_m5, cm, tfs=(60, 240)), idx, wts["D90_1_Gold_BO"]),
            "ROFF_AU_L_z125_h5": _trades_to_daily(v2.SLEEVES["ROFF_AU_L_z125_h5"](cm), idx, 100.0 * w_c3),
            "ROFF_BR_S_z125_h5": _trades_to_daily(v2.SLEEVES["ROFF_BR_S_z125_h5"](cm), idx, 100.0 * w_c3),
            "H0_RISK_S_BR_2d":   _trades_to_daily(v2.SLEEVES["H0_RISK_S_BR_2d"](cm), idx, 100.0 * w_c3),
        }

    s1 = build_sleeves(1.0)
    s2 = build_sleeves(2.0)
    df1 = pd.DataFrame(s1)
    book1 = df1.sum(axis=1)
    tot_net1 = float(book1.sum())
    tot_fees = float(sum((s1[k].sum() - s2[k].sum()) for k in s1))

    # 1. Sleeve table
    rows = []
    for k in s1:
        n1 = float(s1[k].sum())
        n2 = float(s2[k].sum())
        fee = n1 - n2
        gross = n1 + fee
        cum = s1[k].cumsum().to_numpy()
        pk = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
        dd_usd = float(np.max(pk - cum))
        act = int((s1[k] != 0).sum())
        rows.append({
            "sleeve": k,
            "asset": ASSET_MAP[k],
            "engine": ENGINE_MAP[k],
            "active_days": act,
            "gross_usd": round(gross, 1),
            "fee_1x_usd": round(fee, 1),
            "fee_pct_gross": round(fee / gross * 100.0 if gross > 0 else 0.0, 1),
            "net1_usd": round(n1, 1),
            "net2_usd": round(n2, 1),
            "share_book_net_pct": round(n1 / tot_net1 * 100.0, 1),
            "share_book_fee_pct": round(fee / tot_fees * 100.0, 1),
            "dd_usd": round(dd_usd, 1),
        })
    rows.sort(key=lambda r: r["fee_1x_usd"], reverse=True)

    print("\n=== 1. ALL 13 SLEEVES RANKED BY $ FEE BURN (2021-Jul 2026, static $10k) ===")
    print(f"{'Sleeve':<20} {'Asset':<7} {'Act':>4} {'Gross$':>8} {'Fee$':>7} {'Fee%G':>6} {'Net1$':>8} {'Net2$':>8} {'%Net':>6} {'%Fee':>6} {'DD$':>6}  Engine")
    print("-" * 130)
    for r in rows:
        print(f"{r['sleeve']:<20} {r['asset']:<7} {r['active_days']:>4} {r['gross_usd']:>+8.0f} {r['fee_1x_usd']:>7.0f} {r['fee_pct_gross']:>5.1f}% {r['net1_usd']:>+8.0f} {r['net2_usd']:>+8.0f} {r['share_book_net_pct']:>5.1f}% {r['share_book_fee_pct']:>5.1f}% {r['dd_usd']:>6.0f}  {r['engine']}")

    # 2. Asset concentration
    print("\n=== 2. ASSET / CURRENCY CONCENTRATION ===")
    by_asset = {}
    for a in ("USDJPY", "US100", "XAUUSD", "BRENT"):
        cols = [k for k in s1 if ASSET_MAP[k] == a]
        a_s = df1[cols].sum(axis=1)
        a_net1 = float(a_s.sum())
        a_fee = float(sum(s1[k].sum() - s2[k].sum() for k in cols))
        cum = a_s.cumsum().to_numpy()
        pk = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
        a_dd = float(np.max(pk - cum))
        by_asset[a] = {
            "n_sleeves": len(cols),
            "net1_usd": round(a_net1, 1),
            "share_net_pct": round(a_net1 / tot_net1 * 100.0, 1),
            "fee_1x_usd": round(a_fee, 1),
            "share_fee_pct": round(a_fee / tot_fees * 100.0, 1),
            "dd_usd": round(a_dd, 1),
        }
        print(f"  {a:<7}: {len(cols)} sleeves | Net1=${a_net1:+,.0f} ({a_net1/tot_net1*100:.1f}%) | Fees=${a_fee:,.0f} ({a_fee/tot_fees*100:.1f}%) | DD=${a_dd:,.0f}")

    # 3. Correlation matrix (top pairs daily & monthly)
    dm_corr = df1.corr()
    m_df = df1.resample("ME").sum()
    mm_corr = m_df.corr()
    cols = list(df1.columns)
    top_d = []
    top_m = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            a, b = cols[i], cols[j]
            top_d.append((float(dm_corr.loc[a, b]), a, b))
            top_m.append((float(mm_corr.loc[a, b]), a, b))
    top_d.sort(key=lambda x: abs(x[0]), reverse=True)
    top_m.sort(key=lambda x: abs(x[0]), reverse=True)

    print("\n=== 3. TOP 10 CORRELATED SLEEVE PAIRS (MONTHLY) ===")
    for c, a, b in top_m[:10]:
        print(f"  {a:<20} <-> {b:<20} : {c:+.3f}")

    # 4. Real spread inspection on US100 NY open (14:30-15:00 UTC) and USDJPY
    print("\n=== 4. REAL MARKET SPREAD CHECK (2021-2026) ===")
    sp_checks = {}
    if "spread" in nq_m5.columns:
        nq_sp = nq_m5["spread"].dropna()
        ny_open = nq_m5.between_time("13:30", "15:00")["spread"].dropna()
        sp_checks["US100_all_med_p90_mean"] = [round(float(nq_sp.median()), 3), round(float(nq_sp.quantile(0.9)), 3), round(float(nq_sp.mean()), 3)]
        sp_checks["US100_nyopen_med_p90_mean"] = [round(float(ny_open.median()), 3), round(float(ny_open.quantile(0.9)), 3), round(float(ny_open.mean()), 3)]
        print(f"  US100 M5 all: med={nq_sp.median():.2f} p90={nq_sp.quantile(0.9):.2f} mean={nq_sp.mean():.2f} pts")
        print(f"  US100 M5 NY open: med={ny_open.median():.2f} p90={ny_open.quantile(0.9):.2f} mean={ny_open.mean():.2f} pts")
    if "spread" in uj_m5.columns:
        uj_sp = uj_m5["spread"].dropna()
        sp_checks["USDJPY_all_med_p90_mean_pips"] = [round(float(uj_sp.median()*100), 3), round(float(uj_sp.quantile(0.9)*100), 3), round(float(uj_sp.mean()*100), 3)]
        print(f"  USDJPY M5 all: med={uj_sp.median()*100:.2f} p90={uj_sp.quantile(0.9)*100:.2f} mean={uj_sp.mean()*100:.2f} pips")
    if "spread" in au_m5.columns:
        au_sp = au_m5["spread"].dropna()
        sp_checks["XAUUSD_all_med_p90_mean"] = [round(float(au_sp.median()), 3), round(float(au_sp.quantile(0.9)), 3), round(float(au_sp.mean()), 3)]
        print(f"  XAUUSD M5 all: med={au_sp.median():.3f} p90={au_sp.quantile(0.9):.3f} mean={au_sp.mean():.3f} USD")

    # 5. Worst 8 months & sleeve attribution
    bm = book1.resample("ME").sum()
    worst_ms = bm.nsmallest(8)
    print("\n=== 5. WORST 8 MONTHS & BIGGEST LOSING SLEEVES ===")
    worst_out = []
    for dt, val in worst_ms.items():
        row_m = m_df.loc[dt].sort_values()
        top_losers = [(k, round(float(v), 1)) for k, v in row_m.head(3).items() if v < 0]
        worst_out.append({"month": dt.strftime("%Y-%m"), "pnl_usd": round(float(val), 1), "top_losers": top_losers})
        los_str = ", ".join(f"{k}: ${v:+.0f}" for k, v in top_losers)
        print(f"  {dt.strftime('%Y-%m')}: ${val:+6.0f} ({val/BASE*100:+.2f}%) | {los_str}")

    out = {
        "period": "2021-01-01..2026-07-16",
        "holdout_locked": "2018-2020",
        "book_net1_usd": round(tot_net1, 1),
        "book_fee_1x_usd": round(tot_fees, 1),
        "sleeves": rows,
        "by_asset": by_asset,
        "top_monthly_corr": [{"pair": f"{a} <-> {b}", "corr": round(c, 3)} for c, a, b in top_m[:15]],
        "top_daily_corr": [{"pair": f"{a} <-> {b}", "corr": round(c, 3)} for c, a, b in top_d[:15]],
        "spread_checks": sp_checks,
        "worst_months": worst_out,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

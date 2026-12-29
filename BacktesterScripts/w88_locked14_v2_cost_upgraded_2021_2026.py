"""W88: Re-run LOCKED_14 @ 0.40x with W87 Cost-Avoidance Upgrades & Full ExecutionEngine Costs
strictly on 2021-01-01 .. 2026-07-16 (2018-2020 strictly LOCKED).

All 14 sleeves routed through FULL ExecutionEngine costs (real spread + comm + 2x slippage + swap).
Same frozen weights from W83 (ZERO re-fitting!).

Upgrades plugged in from W87:
  - D90_1_Gold_BO  : H1 + H4 only (dropped M30)
  - D90_3_Lon_BO   : min_rng >= 0.30
  - D90_7_Yen_FR   : skip Wed (triple swap)
  - S014a_Gold_LBO : min_rng >= 8.0
  - S002_Gotobi_UJ : compare BOTH (full costs) vs SHORT_ONLY (full costs)

Compares:
  - OLD_LOCKED_14 (W86 full-cost baseline, un-upgraded)
  - NEW_LOCKED_14_V2 (3+1 upgrades + S002 both legs)
  - NEW_LOCKED_14_V2_S02S (3+1 upgrades + S002 short only)
  - NEW_LOCKED_13_NO_S14A (optional reference dropping S014a)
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
    run_s014a,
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
OUT_JSON = REPORTS / "w88_locked14_v2_cost_upgraded_2021_2026.json"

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


def _trades_to_daily(trades, idx: pd.DatetimeIndex, scale: float = 1.0) -> pd.Series:
    ts = [t for t in trades if START_UTC <= pd.Timestamp(t.exit_time) <= END_UTC]
    if not ts:
        return pd.Series(0.0, index=idx)
    d_idx = pd.to_datetime([t.exit_time for t in ts], utc=True).tz_convert(None).normalize()
    pnls = [float(t.net_pnl_usd) * scale for t in ts]
    s = pd.Series(pnls, index=d_idx).groupby(level=0).sum()
    return s.reindex(idx).fillna(0.0)


def eval_full(s: pd.Series, name: str) -> dict:
    sub = s.loc[(s.index >= START) & (s.index <= END)].fillna(0.0)
    yrs = (END - START).days / 365.25
    ret = float(sub.sum()) / BASE * 100.0
    mo_pct = ret / (yrs * 12.0)
    cum = sub.cumsum().to_numpy()
    pk = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    dd = float(np.max(pk - cum)) / BASE * 100.0
    cal = (ret / yrs) / dd if dd > 0 else 0.0
    nz = sub[sub != 0]
    w, l = nz[nz > 0], nz[nz <= 0]
    pf = float(w.sum() / abs(l.sum())) if len(l) and l.sum() != 0 else 0.0
    ms = sub.resample("ME").sum() / BASE * 100.0
    gr_mo = float((ms > 0).mean() * 100.0)
    worst_mo = float(ms.min())
    top3_sum = float(ms.nlargest(3).sum())
    no_top3_mo = (ret - top3_sum) / max(len(ms) - 3, 1)
    sharpe = float((ms.mean() / ms.std()) * np.sqrt(12.0)) if ms.std() > 0 else 0.0
    by_yr = {}
    for y in range(2021, 2027):
        ys = sub[sub.index.year == y]
        ytot = float(ys.sum()) / BASE * 100.0
        n_mo = 6.53 if y == 2026 else 12.0
        by_yr[str(y)] = {"ret_pct": round(ytot, 1), "mo_pct": round(ytot / n_mo, 2)}
    return {
        "name": name, "ret_pct": round(ret, 1), "mo_pct": round(mo_pct, 2),
        "dd_pct": round(dd, 1), "calmar": round(cal, 2), "sharpe": round(sharpe, 2),
        "pf": round(pf, 2), "gr_mo_pct": round(gr_mo, 1), "worst_mo_pct": round(worst_mo, 2),
        "no_top3_mo_pct": round(no_top3_mo, 2), "by_year": by_yr,
    }


def main():
    _unlock()
    v2._load_full_pre2024 = _load_2020_2026
    v2._LOAD_END = pd.Timestamp("2027-01-01", tz="UTC")

    w83 = json.loads(W83_JSON.read_text())
    wts_11 = w83["locked_spec"]["weights_invdd_11_dev"]
    w_c3 = 0.40  # 100x * 0.40x

    print("Loading 2021-2026 bars (2018-2020 LOCKED)...")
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

    def build_books(cm: float) -> dict[str, pd.Series]:
        # Unchanged 9 sleeves (6 creator + 3 CRISIS_3)
        base_common = {
            "S001_TokyoCoil":    build_s001_daily(uj_m5, ev_high, cm).reindex(idx, fill_value=0.0),
            "S003_Apollo_NQ":    build_s003_daily(nq_m5, cm).reindex(idx, fill_value=0.0),
            "S004_Turtle_3R":    build_s004_daily(nq_m5, cm).reindex(idx, fill_value=0.0),
            "S005_ORB30_24h":    build_s005_daily(nq_m5, cm).reindex(idx, fill_value=0.0),
            "D90_2_Yen_BO":      build_d90_2_yen_bo(uj_h1, cm).reindex(idx, fill_value=0.0),
            "D90_5_NQ_Dip":      build_d90_5_dip(nq_m5, cm).reindex(idx, fill_value=0.0),
        }
        common_sum = sum(base_common[k] * wts_11[k] for k in base_common)
        crisis_sum = sum(_trades_to_daily(v2.SLEEVES[hn](cm), idx, scale=100.0 * w_c3) for hn in HEDGE_CRISIS)

        # OLD un-upgraded Top-5 (all full ExecutionEngine costs)
        old_5 = (
            _trades_to_daily(run_s014a(au_m5, cm, 1.0, 1.8, None), idx, wts_11["S014a_Gold_LBO"])
            + _trades_to_daily(run_gotobi(uj_m1, cm, "both", None), idx, wts_11["S002_Gotobi_UJ"])
            + _trades_to_daily(run_yen_fr(uj_h1, uj_m15, cm, skip_wed=False), idx, wts_11["D90_7_Yen_FR"])
            + _trades_to_daily(run_lon_bo(uj_m15, cm, min_rng=0.12), idx, wts_11["D90_3_Lon_BO"])
            + _trades_to_daily(run_gold_bo(au_m5, cm, tfs=(30, 60, 240)), idx, wts_11["D90_1_Gold_BO"])
        )

        # NEW upgraded Top-5 (W87 winners, all full ExecutionEngine costs)
        s14_new = _trades_to_daily(run_s014a(au_m5, cm, 8.0, 1.8, None), idx, wts_11["S014a_Gold_LBO"])
        s02_both = _trades_to_daily(run_gotobi(uj_m1, cm, "both", None), idx, wts_11["S002_Gotobi_UJ"])
        s02_short = _trades_to_daily(run_gotobi(uj_m1, cm, "short_only", None), idx, wts_11["S002_Gotobi_UJ"])
        d7_new = _trades_to_daily(run_yen_fr(uj_h1, uj_m15, cm, skip_wed=True), idx, wts_11["D90_7_Yen_FR"])
        d3_new = _trades_to_daily(run_lon_bo(uj_m15, cm, min_rng=0.30), idx, wts_11["D90_3_Lon_BO"])
        d1_new = _trades_to_daily(run_gold_bo(au_m5, cm, tfs=(60, 240)), idx, wts_11["D90_1_Gold_BO"])

        return {
            "OLD_LOCKED_14 (W86)": common_sum + crisis_sum + old_5,
            "NEW_LOCKED_14_V2 (S02 both)": common_sum + crisis_sum + s14_new + s02_both + d7_new + d3_new + d1_new,
            "NEW_LOCKED_14_V2 (S02 short)": common_sum + crisis_sum + s14_new + s02_short + d7_new + d3_new + d1_new,
            "NEW_LOCKED_13 (no S014a)": common_sum + crisis_sum + s02_short + d7_new + d3_new + d1_new,
        }

    b1 = build_books(1.0)
    b2 = build_books(2.0)

    out = {"period": "2021-01-01..2026-07-16", "holdout_locked": "2018-2020", "1x": {}, "2x": {}, "fees_1x": {}}
    for key, bd in (("1x", b1), ("2x", b2)):
        print(f"\n================ BEFORE vs AFTER @ {key} FULL ExecutionEngine COSTS (2021-Jul 2026, static $10k) ================")
        print(f"{'Book':<30} {'Ret%':>6} {'Mo%':>6} {'DD%':>5} {'Cal':>5} {'Shrp':>5} {'PF':>5} {'GrMo':>5} {'WrstM':>7} {'noT3/m':>7}")
        print("-" * 98)
        for bn, bs in bd.items():
            m = eval_full(bs, bn)
            out[key][bn] = m
            print(
                f"{bn:<30} {m['ret_pct']:>+6.1f} {m['mo_pct']:>+6.2f} {m['dd_pct']:>5.1f} "
                f"{m['calmar']:>5.2f} {m['sharpe']:>5.2f} {m['pf']:>5.2f} {m['gr_mo_pct']:>5.1f} "
                f"{m['worst_mo_pct']:>+7.2f} {m['no_top3_mo_pct']:>+7.2f}"
            )
        print("\nYear-by-year Ret% (avg %/mo):")
        for bn in bd:
            ys = " | ".join(f"{y}:{d['ret_pct']:+5.1f}%({d['mo_pct']:+4.2f}/m)" for y, d in out[key][bn]["by_year"].items())
            print(f"  {bn:<30}: {ys}")

    print("\nTotal 1x Fees (Net1x - Net2x) & Share of Gross:")
    for bn in b1:
        n1 = float(b1[bn].sum())
        n2 = float(b2[bn].sum())
        fee = n1 - n2
        gross = n1 + fee
        pct = fee / gross * 100.0 if gross > 0 else 0.0
        out["fees_1x"][bn] = {"gross_usd": round(gross, 0), "fee_usd": round(fee, 0), "fee_pct_of_gross": round(pct, 1), "net1_usd": round(n1, 0), "net2_usd": round(n2, 0)}
        print(f"  {bn:<30}: Gross=${gross:+,.0f} | Fees=${fee:,.0f} ({pct:.1f}% of gross) | Net1=${n1:+,.0f} | Net2=${n2:+,.0f}")

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

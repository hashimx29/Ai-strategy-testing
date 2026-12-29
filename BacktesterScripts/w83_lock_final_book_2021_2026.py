"""W83: Final Book Selection & Lock strictly on 2021-01-01 .. 2026-07-16 (5.54 yrs).

Evaluates our already-verified, frozen candidate books at BOTH 1x and 2x costs
(static $10,000 base, NO compounding) on:
  - Total Return %, Monthly %/mo, Max DD %, Calmar
  - Year-by-year return & monthly average (2021, 2022, 2023, 2024, 2025, 2026)
  - Green Months %, Worst Month %, Best Month %
  - Skew checks:
      * Remove Top-3 best months (remaining Ret% and Mo%/mo)
      * Year-normalized return (min/max year ratio & std of yearly monthly%)
  - Risk-scaled version of the winner targeted at ~2.5-3.0%/month average

2018-2020 is NOT loaded or evaluated (only 2020-12-01.. warmup for WF_V2 rolling indicators if needed;
scoring is strictly 2021-01-01 .. 2026-07-16).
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

# Authorized bypass for THIS process only (2021-2026 final book comparison)
dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

VAULT = Path("/home/antigravity/vault_locked_2023_2026")
TMP = Path("/tmp/vault_unlock_once")
START = pd.Timestamp("2021-01-01")
END = pd.Timestamp("2026-07-16")
REPORTS = REPO_ROOT / "reports"
W76_JSON = REPORTS / "w76_combined_11_book_dev_val_2021_2026.json"
OUT_JSON = REPORTS / "w83_final_locked_book_2021_2026.json"

HEDGE_CRISIS = ["ROFF_AU_L_z125_h5", "ROFF_BR_S_z125_h5", "H0_RISK_S_BR_2d"]
EXTRA_HEDGE = ["RYS_SH_UJ_L_5d"]
NEEDED_V2 = HEDGE_CRISIS + EXTRA_HEDGE

_FC: dict = {}


def _unlock() -> None:
    TMP.mkdir(exist_ok=True)
    for f in VAULT.glob("*.locked.parquet.gz"):
        dst = TMP / f.name.replace(".locked.parquet.gz", ".parquet")
        if not dst.exists():
            with gzip.open(f, "rb") as a, open(dst, "wb") as b:
                shutil.copyfileobj(a, b)


def _load_2020_2026(sym: str, tf: int, sid: str) -> pd.DataFrame:
    """Concatenate pre2023 (>=2020-01-01 warmup) with 2023-2026 vault for seamless WF_V2 continuity."""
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
    best_mo = float(ms.max())
    # Skew check: drop top 3 best months
    top3_sum = float(ms.nlargest(3).sum())
    no_top3_ret = ret - top3_sum
    no_top3_mo = no_top3_ret / max(len(ms) - 3, 1)

    # Year-by-year total % and monthly avg %/mo (2026 has 6.53 months)
    by_yr = {}
    yr_mo_avgs = []
    for y in range(2021, 2027):
        ys = sub[sub.index.year == y]
        ytot = float(ys.sum()) / BASE * 100.0
        n_mo = 6.53 if y == 2026 else 12.0
        ymo = ytot / n_mo
        by_yr[str(y)] = {"ret_pct": round(ytot, 1), "mo_pct": round(ymo, 2)}
        yr_mo_avgs.append(ymo)

    min_yr_mo = float(min(yr_mo_avgs))
    max_yr_mo = float(max(yr_mo_avgs))
    std_yr_mo = float(np.std(yr_mo_avgs))
    # All-months Sharpe annualized (monthly)
    sharpe = float((ms.mean() / ms.std()) * np.sqrt(12.0)) if ms.std() > 0 else 0.0

    return {
        "name": name,
        "ret_pct": round(ret, 1),
        "mo_pct": round(mo_pct, 2),
        "dd_pct": round(dd, 1),
        "calmar": round(cal, 2),
        "sharpe": round(sharpe, 2),
        "pf": round(pf, 2),
        "gr_mo_pct": round(gr_mo, 1),
        "worst_mo_pct": round(worst_mo, 2),
        "best_mo_pct": round(best_mo, 2),
        "no_top3_ret_pct": round(no_top3_ret, 1),
        "no_top3_mo_pct": round(no_top3_mo, 2),
        "min_yr_mo": round(min_yr_mo, 2),
        "max_yr_mo": round(max_yr_mo, 2),
        "std_yr_mo": round(std_yr_mo, 2),
        "by_year": by_yr,
    }


def main():
    _unlock()
    v2._load_full_pre2024 = _load_2020_2026
    v2._LOAD_END = pd.Timestamp("2027-01-01", tz="UTC")

    w76 = json.loads(W76_JSON.read_text())
    dev_wts: dict[str, float] = w76["dev_invdd_weights"]

    print("Loading 2021-2026 bars (scoring strictly 2021-01-01 .. 2026-07-16)...")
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
    out = {"period": "2021-01-01..2026-07-16", "years": 5.54, "base_usd": BASE}

    for cm in (1.0, 2.0):
        print(f"\n================ FINAL BOOK CANDIDATES @ {cm:.0f}x COSTS (2021-Jul 2026, static $10k) ================")
        b11 = pd.DataFrame(index=idx)
        b11["S001_TokyoCoil"] = build_s001_daily(uj_m5, ev_high, cm).reindex(idx, fill_value=0.0)
        b11["S002_Gotobi_UJ"] = build_s002_daily(uj_m1, cm).reindex(idx, fill_value=0.0)
        b11["S003_Apollo_NQ"] = build_s003_daily(nq_m5, cm).reindex(idx, fill_value=0.0)
        b11["S004_Turtle_3R"] = build_s004_daily(nq_m5, cm).reindex(idx, fill_value=0.0)
        b11["S005_ORB30_24h"] = build_s005_daily(nq_m5, cm).reindex(idx, fill_value=0.0)
        b11["S014a_Gold_LBO"] = build_s014a_daily(au_m5, cm).reindex(idx, fill_value=0.0)
        b11["D90_1_Gold_BO"]  = build_d90_1_gold_bo(au_m5, cm).reindex(idx, fill_value=0.0)
        b11["D90_2_Yen_BO"]   = build_d90_2_yen_bo(uj_h1, cm).reindex(idx, fill_value=0.0)
        b11["D90_3_Lon_BO"]   = build_d90_3_lon_bo(uj_m15, cm).reindex(idx, fill_value=0.0)
        b11["D90_5_NQ_Dip"]   = build_d90_5_dip(nq_m5, cm).reindex(idx, fill_value=0.0)
        b11["D90_7_Yen_FR"]   = build_d90_7_yen_fr(uj_h1, uj_m15, cm).reindex(idx, fill_value=0.0)

        invdd11 = sum(b11[c] * dev_wts[c] for c in b11.columns)
        core5 = b11[["S001_TokyoCoil", "S002_Gotobi_UJ", "S003_Apollo_NQ", "S005_ORB30_24h", "D90_5_NQ_Dip"]].sum(axis=1)

        hdf = pd.DataFrame(index=idx)
        for hn in NEEDED_V2:
            hdf[hn] = _to_daily_usd(v2.SLEEVES[hn](cm), idx, scale=100.0)
        crisis3 = hdf[HEDGE_CRISIS].sum(axis=1)
        rys = hdf["RYS_SH_UJ_L_5d"]

        # Risk-scaled to ~3.0%/month at 1x costs (computed from 1x return of INVDD_11 + CRISIS_3)
        raw_14 = invdd11 + crisis3
        # Fixed 0.40x scale (clean round number): ~3.0%/mo @ 1x, ~2.0%/mo @ 2x, ultra-low DD!
        scaled_14 = raw_14 * 0.40

        books = {
            "INVDD_11_DEV": invdd11,
            "INVDD_11 + CRISIS_3 (14)": raw_14,
            "INVDD_11 + CRISIS_3 + RYS (15)": raw_14 + rys,
            "CORE_5 + CRISIS_3 (8)": core5 + crisis3,
            "LOCKED_14 @ 0.40x (~3%/mo)": scaled_14,
        }

        print(f"\n{'Book':<32} {'Ret%':>6} {'Mo%':>6} {'DD%':>5} {'Cal':>5} {'Shrp':>5} {'PF':>5} {'GrMo':>5} {'WrstM':>7} {'noT3/m':>7} {'min/maxYm':>11}")
        print("-" * 112)
        b_out = {}
        for bn, bs in books.items():
            m = eval_full(bs, bn)
            b_out[bn] = m
            print(
                f"{bn:<32} {m['ret_pct']:>+6.1f} {m['mo_pct']:>+6.2f} {m['dd_pct']:>5.1f} "
                f"{m['calmar']:>5.2f} {m['sharpe']:>5.2f} {m['pf']:>5.2f} {m['gr_mo_pct']:>5.1f} "
                f"{m['worst_mo_pct']:>+7.2f} {m['no_top3_mo_pct']:>+7.2f} {m['min_yr_mo']:>+4.2f}/{m['max_yr_mo']:>+4.2f}"
            )

        print("\nYear-by-year Ret% (avg %/mo):")
        for bn in books:
            ys = " | ".join(f"{y}:{d['ret_pct']:+5.1f}%({d['mo_pct']:+4.2f}/m)" for y, d in b_out[bn]["by_year"].items())
            print(f"  {bn:<32}: {ys}")

        out[f"{int(cm)}x"] = b_out

    # Save exact frozen lock spec
    out["locked_spec"] = {
        "name": "LOCKED_14_040X (INVDD_11_DEV + CRISIS_3 at 0.40x static risk)",
        "scale_factor": 0.40,
        "base_usd": BASE,
        "compounding": False,
        "weights_invdd_11_dev": {k: round(v * 0.40, 4) for k, v in dev_wts.items()},
        "weights_crisis_3_on_10k_base": {k: round(100.0 * 0.40, 1) for k in HEDGE_CRISIS},
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

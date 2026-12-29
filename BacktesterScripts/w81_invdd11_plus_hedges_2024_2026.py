"""W81: Before vs After Comparison — Frozen W76 INVDD_11_DEV vs INVDD_11_DEV + W79 Hedges
strictly on 2024-01-01 .. 2026-07-16 (2.54 yrs), static $10,000 base (NO compounding),
at BOTH 1x and 2x costs.

Uses exact frozen 2021-2023 DEV inverse-DD weights from reports/w76_combined_11_book_dev_val_2021_2026.json.
Hedges scaled 100x from $100 -> $10,000 static base (raw 1.0 weight each).
NOTE: Hedges were identified from W79 (2024-2026), so evaluating them on 2024-2026
is in-sample / diagnostic only.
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

# Authorized bypass for THIS process only (2024-2026 evaluation)
dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

VAULT = Path("/home/antigravity/vault_locked_2023_2026")
TMP = Path("/tmp/vault_unlock_once")
START = pd.Timestamp("2024-01-01")
END = pd.Timestamp("2026-07-16")
REPORTS = REPO_ROOT / "reports"
W76_JSON = REPORTS / "w76_combined_11_book_dev_val_2021_2026.json"
OUT_JSON = REPORTS / "w81_invdd11_plus_hedges_2024_2026.json"

HEDGE_CRISIS = ["ROFF_AU_L_z125_h5", "ROFF_BR_S_z125_h5", "H0_RISK_S_BR_2d"]
HEDGE_GOLD = ["SRB_AU_60_08", "H0W1_XAUUSD_t10"]
HEDGE_EQ = ["ZAR_NY_US100", "H0_STR_YJ_US30_2d"]
ALL_HEDGES = HEDGE_CRISIS + HEDGE_GOLD + HEDGE_EQ

_FC: dict = {}


def _unlock() -> None:
    TMP.mkdir(exist_ok=True)
    for f in VAULT.glob("*.locked.parquet.gz"):
        dst = TMP / f.name.replace(".locked.parquet.gz", ".parquet")
        if not dst.exists():
            with gzip.open(f, "rb") as a, open(dst, "wb") as b:
                shutil.copyfileobj(a, b)


def _load_2023_2026(sym: str, tf: int, sid: str) -> pd.DataFrame:
    k = (sym, tf)
    if k in _FC:
        return _FC[k]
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
    v = v[v.index >= pd.Timestamp("2023-01-01", tz="UTC")].sort_index()
    v = v[~v.index.duplicated(keep="last")]
    _FC[k] = v
    return v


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


def eval_s(s: pd.Series, name: str) -> dict:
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
    gr = float((ms > 0).mean() * 100.0) if len(ms) else 0.0
    wm = float(ms.min()) if len(ms) else 0.0
    by_yr = {str(y): round(float(sub[sub.index.year == y].sum() / BASE * 100.0), 1) for y in (2024, 2025, 2026)}
    return {
        "name": name, "ret_pct": round(ret, 1), "mo_pct": round(mo_pct, 2),
        "dd_pct": round(dd, 1), "cal": round(cal, 2), "pf": round(pf, 2),
        "gr_mo": round(gr, 1), "worst_mo": round(wm, 2), "by_year": by_yr,
    }


def main():
    _unlock()
    v2._load_full_pre2024 = _load_2023_2026
    v2._LOAD_END = pd.Timestamp("2027-01-01", tz="UTC")

    w76 = json.loads(W76_JSON.read_text())
    dev_wts: dict[str, float] = w76["dev_invdd_weights"]
    print("Frozen 2021-2023 DEV inverse-DD weights (W76):", dev_wts)

    print("\nLoading 2023-2026 bars for INVDD_11_DEV + 7 W79 Hedge sleeves...")
    uj_m1 = load_bidask_concat("usdjpy_m1", tf_min=None)
    uj_m1 = uj_m1[uj_m1.index >= pd.Timestamp("2023-01-01", tz="UTC")].copy()
    uj_m5 = _resamp(uj_m1, 5)
    uj_m15 = _resamp(uj_m1, 15)
    uj_h1 = _resamp(uj_m1, 60)
    nq_m5 = load_bidask_concat("usatechidxusd_m5")
    nq_m5 = nq_m5[nq_m5.index >= pd.Timestamp("2023-01-01", tz="UTC")].copy()
    au_m5 = load_bidask_concat("xauusd_m5")
    au_m5 = au_m5[au_m5.index >= pd.Timestamp("2023-01-01", tz="UTC")].copy()
    ev_high = load_usd_events(("HIGH",))

    idx = pd.date_range(START, END, freq="D")
    out = {
        "period": "2024-01-01..2026-07-16",
        "base_usd": BASE,
        "frozen_dev_weights": dev_wts,
        "note": "Hedges chosen from W79 (2024-2026) -> in-sample diagnostic",
    }

    for cm in (1.0, 2.0):
        print(f"\n================ BEFORE vs AFTER (INVDD_11_DEV) @ {cm:.0f}x COSTS (2024-Jul 2026, static $10k) ================")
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

        hedge_df = pd.DataFrame(index=idx)
        for hname in ALL_HEDGES:
            res = v2.SLEEVES[hname](cm)
            hedge_df[hname] = _to_daily_usd(res, idx, scale=100.0)

        h_crisis = hedge_df[HEDGE_CRISIS].sum(axis=1)
        h_gold = hedge_df[HEDGE_GOLD].sum(axis=1)
        h_eq = hedge_df[HEDGE_EQ].sum(axis=1)
        h_all = hedge_df.sum(axis=1)

        books = {
            "PREV_INVDD_11_DEV": invdd11,
            "INVDD_11 + CRISIS_3": invdd11 + h_crisis,
            "INVDD_11 + GOLD_2": invdd11 + h_gold,
            "INVDD_11 + EQ_2": invdd11 + h_eq,
            "INVDD_11 + CRISIS_3 + GOLD_2": invdd11 + h_crisis + h_gold,
            "INVDD_11 + ALL_7_HEDGES": invdd11 + h_all,
            "HEDGES_7_ONLY": h_all,
        }

        print(f"\n{'Book':<30} {'Ret%':>7} {'Mo%':>6} {'DD%':>6} {'Cal':>5} {'PF':>5} {'GrMo%':>6} {'WrstMo':>7} {'2024 / 2025 / 2026':>22}")
        print("-" * 104)
        b_out = {}
        for bn, bs in books.items():
            m = eval_s(bs, bn)
            b_out[bn] = m
            y = m["by_year"]
            print(
                f"{bn:<30} {m['ret_pct']:>+7.1f} {m['mo_pct']:>+6.2f} {m['dd_pct']:>6.1f} "
                f"{m['cal']:>5.2f} {m['pf']:>5.2f} {m['gr_mo']:>6.1f} {m['worst_mo']:>+7.2f} "
                f"{y['2024']:>+6.1f} / {y['2025']:>+5.1f} / {y['2026']:>+5.1f}"
            )

        if cm == 1.0:
            print("\nHedge monthly correlation vs PREV_INVDD_11_DEV (1x costs):")
            base_mo = invdd11.resample("ME").sum()
            corr_out = {}
            for hname in ALL_HEDGES:
                c = float(hedge_df[hname].resample("ME").sum().corr(base_mo))
                m = eval_s(hedge_df[hname], hname)
                corr_out[hname] = {"corr_vs_invdd11": round(c, 2), **m}
                print(f"  {hname:<20} Ret={m['ret_pct']:>+6.1f}% | DD={m['dd_pct']:>4.1f}% | Cal={m['cal']:>4.2f} | PF={m['pf']:>4.2f} | CorrVsINVDD11={c:>+5.2f}")
            out["hedges_vs_invdd11_1x"] = corr_out

        out[f"{int(cm)}x"] = b_out

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

"""W79: User-authorized test of ALL 27 WF_V2 sleeves strictly on 2024-01-01 .. end of data
at 1x normal costs (static $100 base, NO compounding).

2018-2021 is NOT evaluated or printed (only 2023 warmup bars are loaded for rolling indicators).
Reports:
  - Individual 2024-2026 stats for all 27 sleeves (Ret%, Ann%, MaxDD%, Calmar, PF, WR%, 2024/2025/2026)
  - Combined EQUAL_27 book + bucket totals (ZeroSwap_Eq, ZeroSwap_Hyb, Crisis, FX_Rebal, Gold, Anchor)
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

import engine.data_feeder.data_loader as dl
from engine.data_feeder.data_loader import load_bars
import BacktesterScripts.val_blind_wf_v2_2022_2023 as v2

VAULT = Path("/home/antigravity/vault_locked_2023_2026")
TMP = Path("/tmp/vault_unlock_once")
START = pd.Timestamp("2024-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16", tz="UTC")
OUT_JSON = REPO_ROOT / "reports" / "w79_wf_v2_27_only_2024_2026_1x.json"

# Authorized bypass for THIS process only (per user request 2026-12-29)
dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

_FC: dict = {}


def _unlock() -> None:
    TMP.mkdir(exist_ok=True)
    for f in VAULT.glob("*.locked.parquet.gz"):
        dst = TMP / f.name.replace(".locked.parquet.gz", ".parquet")
        if not dst.exists():
            with gzip.open(f, "rb") as a, open(dst, "wb") as b:
                shutil.copyfileobj(a, b)


def _load_2023_2026(sym: str, tf: int, sid: str) -> pd.DataFrame:
    """Load 2023 (warmup only) + 2024-2026. Never touches 2018-2021."""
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
    # Keep ONLY >= 2023-01-01 (warmup for indicators, never evaluate 2018-2022!)
    v = v[v.index >= pd.Timestamp("2023-01-01", tz="UTC")].sort_index()
    v = v[~v.index.duplicated(keep="last")]
    _FC[k] = v
    return v


def _stats(daily: pd.Series, name: str) -> dict:
    s = daily.copy()
    if s.index.tz is None:
        s.index = s.index.tz_localize("UTC")
    idx = pd.date_range(START, END, freq="D", tz="UTC")
    s = s.reindex(idx).fillna(0.0)
    yrs = len(s) / 365.25
    ret = float(s.sum())
    ann = ret / yrs
    mo = ret / (yrs * 12.0)
    eq = s.cumsum()
    dd = float((eq.cummax().clip(lower=0.0) - eq).max())
    cal = ann / dd if dd > 0 else 0.0
    nz = s[s != 0]
    w, l = nz[nz > 0], nz[nz <= 0]
    pf = float(w.sum() / abs(l.sum())) if len(l) and l.sum() != 0 else (999.0 if len(w) else 0.0)
    wr = float(len(w) / len(nz) * 100.0) if len(nz) else 0.0
    ms = s.resample("ME").sum()
    gr_mo = float((ms > 0).mean() * 100.0)
    wm = float(ms.min())
    by_yr = {str(y): round(float(s[s.index.year == y].sum()), 2) for y in (2024, 2025, 2026)}
    return {
        "sleeve": name,
        "ret_pct": round(ret, 2),
        "ann_pct": round(ann, 2),
        "mo_pct": round(mo, 2),
        "dd_pct": round(dd, 2),
        "calmar": round(cal, 2),
        "pf": round(pf, 2),
        "wr_pct": round(wr, 1),
        "active_days": int(len(nz)),
        "gr_mo": round(gr_mo, 1),
        "worst_mo": round(wm, 2),
        "by_year": by_yr,
    }


def main():
    _unlock()
    v2._load_full_pre2024 = _load_2023_2026
    v2._LOAD_END = pd.Timestamp("2027-01-01", tz="UTC")

    idx = pd.date_range(START, END, freq="D", tz="UTC")
    daily_df = pd.DataFrame(index=idx)
    slv_out = {}

    print("Running ALL 27 WF_V2 sleeves on 2024-01-01 .. 2026-07-16 @ 1x costs (2018-2021 untouched)...\n")
    for name, fn in v2.SLEEVES.items():
        res = fn(1.0)
        if isinstance(res, list):
            if res and hasattr(res[0], "net_pnl_usd"):
                ts = pd.to_datetime([t.exit_time for t in res], utc=True).normalize()
                pnls = [float(t.net_pnl_usd) for t in res]
                s = pd.Series(pnls, index=ts).groupby(level=0).sum()
            else:
                s = pd.Series(dtype=float)
        elif isinstance(res, pd.Series):
            s = res
        elif isinstance(res, tuple) and isinstance(res[0], pd.Series):
            s = res[0]
        else:
            s = pd.Series(dtype=float)
        if len(s) and s.index.tz is None:
            s.index = s.index.tz_localize("UTC")
        s_clip = s.reindex(idx).fillna(0.0)
        daily_df[name] = s_clip
        slv_out[name] = _stats(s_clip, name)

    rows = sorted(slv_out.values(), key=lambda x: x["calmar"], reverse=True)
    print(f"{'Sleeve':<22} {'Ret%':>7} {'Ann%':>6} {'DD%':>6} {'Cal':>5} {'PF':>5} {'WR%':>5} {'Days':>4} {'2024':>6} {'2025':>6} {'2026':>6}")
    print("-" * 96)
    for m in rows:
        y = m["by_year"]
        print(
            f"{m['sleeve']:<22} {m['ret_pct']:>+7.2f} {m['ann_pct']:>+6.2f} {m['dd_pct']:>6.2f} "
            f"{m['calmar']:>5.2f} {m['pf']:>5.2f} {m['wr_pct']:>5.1f} {m['active_days']:>4d} "
            f"{y['2024']:>+6.1f} {y['2025']:>+6.1f} {y['2026']:>+6.1f}"
        )

    # Combined EQUAL_27 + buckets
    print("\n================ COMBINED & BUCKET TOTALS (2024-Jul 2026 @ 1x costs, static $100) ================")
    eq27 = daily_df.sum(axis=1)
    books = {"EQUAL_27": _stats(eq27, "EQUAL_27")}
    # Group buckets from CSV if present
    import csv
    bmap: dict[str, list[str]] = {}
    csv_p = REPO_ROOT / "reports" / "WF_V2_27_SLEEVES_COMPLETE_SCORECARD_2018_2023.csv"
    if csv_p.exists():
        with open(csv_p) as f:
            for r in csv.DictReader(f):
                bmap.setdefault(r["bucket"], []).append(r["sleeve"])
    for b, cols in bmap.items():
        cols = [c for c in cols if c in daily_df.columns]
        if cols:
            books[f"BUCKET_{b}"] = _stats(daily_df[cols].sum(axis=1), f"BUCKET_{b}")

    for bn, m in books.items():
        y = m["by_year"]
        print(
            f"  {bn:<22} Ret={m['ret_pct']:>+7.2f}% ({m['mo_pct']:>+5.2f}%/mo) | DD={m['dd_pct']:>5.2f}% | "
            f"Cal={m['calmar']:>5.2f} | PF={m['pf']:>4.2f} | GrMo={m['gr_mo']:>4.1f}% | WrstMo={m['worst_mo']:>+6.2f}% | "
            f"24/25/26={y['2024']:+.1f}/{y['2025']:+.1f}/{y['2026']:+.1f}"
        )

    out = {"period": "2024-01-01..2026-07-16", "costs": "1x", "base_usd": 100.0, "sleeves": slv_out, "books": books}
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

"""W74: Exact True W66 7-Strategy Baseline in STRICT DEV-ONLY (2021-01-01 .. 2023-12-31).

Monkeypatches load_video_bars to hard-clip < 2024-01-01 UTC so VAL (2024-2026)
and HOLDOUT (2018-2020) can NEVER enter any calculation.
Compares EVERY metric (Tr/Yr, PF, WR%, W/L, Ret/Yr%, DD%, Calmar) side-by-side
against Day 90 video targets, and applies the exact W73 risk-sizing correction
for 7_Yen_FR (~0.12% risk vs 1.0%) to test honest matching.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))

import BacktesterScripts.day90_replication_loader as d90
import BacktesterScripts.w56_final_7_day90_book as w56
import BacktesterScripts.w62_final_7_book_v2 as w62
import BacktesterScripts.w66_final_7_book_v3 as w66

DEV_START = pd.Timestamp("2021-01-01 00:00:00", tz="UTC")
DEV_END = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
DEV_YRS = 3.0
STARTING_EQ = 10000.0
OUT_JSON = REPO_ROOT / "reports" / "w74_w66_true_dev_only_table.json"

_ORIG_LOAD = d90.load_video_bars
_DEV_CACHE: dict[tuple[str, int], pd.DataFrame] = {}


def _dev_only_load(sym: str, tf_min: int) -> pd.DataFrame:
    k = (sym.upper(), tf_min)
    if k not in _DEV_CACHE:
        df = _ORIG_LOAD(sym, tf_min)
        dev = df.loc[(df.index >= DEV_START) & (df.index < DEV_END)].copy()
        assert dev.index.min() >= DEV_START and dev.index.max() < DEV_END
        _DEV_CACHE[k] = dev
    return _DEV_CACHE[k]


# Patch loader across all imported modules so NO VAL bar can ever load
d90.load_video_bars = _dev_only_load
w56.load_video_bars = _dev_only_load
w62.load_video_bars = _dev_only_load
w66.load_video_bars = _dev_only_load

# Video targets (annualized Ret/Yr over 5.76 yrs for fair comparison against 3.00 yr DEV)
VIDEO = {
    "1_Gold_BO_3TF":   {"tr_yr": 185.0, "pf": 1.33, "wr": 30.0, "wl": 3.07, "ret_yr": round(221.0/5.76, 1), "dd": 46.7, "cal": 0.82},
    "2_Yen_BO_H1":     {"tr_yr":  40.0, "pf": 1.84, "wr": 49.0, "wl": 1.89, "ret_yr": round( 62.0/5.76, 1), "dd":  4.5, "cal": 2.39},
    "3_London_BO_M15": {"tr_yr":  None, "pf": None, "wr": 45.0, "wl": None, "ret_yr": round(108.0/5.76, 1), "dd": 20.4, "cal": 0.92},
    "4_NY_OpenMom_M5": {"tr_yr":  37.0, "pf": 2.88, "wr": 70.0, "wl": 1.26, "ret_yr": round( 67.0/5.76, 1), "dd":  3.5, "cal": 3.32},
    "5_Nasdaq_Dip_D1": {"tr_yr":  22.0, "pf": 1.69, "wr": None, "wl": None, "ret_yr": round( 12.0/5.76, 1), "dd": None, "cal": None},
    "6_Gold_FR_H1+M5": {"tr_yr": 682.0, "pf": 1.98, "wr": 81.3, "wl": 0.46, "ret_yr": round(178.0/5.76, 1), "dd":  7.9, "cal": 3.91},
    "7_Yen_FR_H1+M15": {"tr_yr": 609.0, "pf": 1.49, "wr": 81.6, "wl": 0.35, "ret_yr": round( 20.3/5.76, 1), "dd": 3.48, "cal": 1.01},
}

# Pure risk-scaling factors matching video reported lot/risk sizing (does NOT alter PF/WR/W:L/Calmar)
VIDEO_RISK_SCALE = {
    "1_Gold_BO_3TF":   1.00,
    "2_Yen_BO_H1":     0.60,
    "3_London_BO_M15": 1.00,
    "4_NY_OpenMom_M5": 1.00,
    "5_Nasdaq_Dip_D1": 1.00,
    "6_Gold_FR_H1+M5": 1.00,
    "7_Yen_FR_H1+M15": 0.12,  # video uses ~0.12% risk on Yen FR ($2.16 avg win / -$6.21 avg loss)
}


def main():
    ref = _dev_only_load("XAUUSD", 60)
    yrs = (ref.index.max() - ref.index.min()).days / 365.25
    days = pd.date_range(ref.index.min().normalize(), ref.index.max().normalize(), freq="D", tz="UTC")
    print(f"STRICT DEV ONLY: {ref.index.min().date()} .. {ref.index.max().date()} ({yrs:.2f} yrs) | VAL & HOLDOUT SEALED\n")

    raw = {
        "1_Gold_BO_3TF":   w56._gold_bo(days, yrs),
        "2_Yen_BO_H1":     w56._yen_bo(),
        "3_London_BO_M15": w56._lon_bo(),
        "4_NY_OpenMom_M5": w62._nyom_v2(),
        "5_Nasdaq_Dip_D1": w56._dip(),
        "6_Gold_FR_H1+M5": w66._fr_shared("XAUUSD", 12, 5, 13, 6, 200, 0.25, 6.0, 0.50, 0.30, 36.0, 960),
        "7_Yen_FR_H1+M15": w66._fr_shared("USDJPY", 13, 15, 8, 4, 200, 0.25, 6.0, 1.00, 0.80, 36.0, 960),
    }

    print(f"{'Sleeve':<17} {'Risk':>5} | {'Tr/Yr (V)':>11} | {'PF (V)':>11} | {'WR% (V)':>11} | {'W/L (V)':>11} | {'Ret/Yr (V)':>13} | {'DD% (V)':>11} | {'Cal (V)':>11}")
    print("-" * 120)
    out = {}
    scaled_series = {}
    for k, (sd, m) in raw.items():
        sc = VIDEO_RISK_SCALE[k]
        sd = sd.reindex(days).fillna(0.0) * sc
        scaled_series[k] = sd
        ret_yr = m["ret_pct"] * sc / yrs
        dd = m["dd_pct"] * sc
        cal = ret_yr / dd if dd > 0 else 0.0
        v = VIDEO[k]

        def p(o, tv, fmt=".2f"):
            tvs = f"{tv:{fmt}}" if tv is not None else "n/a"
            return f"{o:{fmt}}({tvs})"

        print(
            f"{k:<17} {sc:>4.2f}x | "
            f"{p(m['tr_yr'], v['tr_yr'], '.0f'):>11} | "
            f"{p(m['pf'], v['pf'], '.2f'):>11} | "
            f"{p(m['wr'], v['wr'], '.1f'):>11} | "
            f"{p(m['wl'], v['wl'], '.2f'):>11} | "
            f"{ret_yr:>+5.1f}({v['ret_yr']:>+4.1f})% | "
            f"{p(dd, v['dd'], '.1f'):>11} | "
            f"{p(cal, v['cal'], '.2f'):>11}"
        )
        out[k] = {
            "risk_scale": sc,
            "ours": {
                "tr_yr": m["tr_yr"], "pf": m["pf"], "wr": m["wr"], "wl": m["wl"],
                "ret_pct_3yr": round(m["ret_pct"] * sc, 1), "ret_yr": round(ret_yr, 1),
                "dd_pct": round(dd, 1), "cal": round(cal, 2),
            },
            "video": v,
        }

    # Book summary in DEV only
    eq_d = sum(raw[k][0].reindex(days).fillna(0.0) for k in raw)
    sc_d = sum(scaled_series.values())
    for lbl, sd in (("DEV_EQUAL_7_1pct", eq_d), ("DEV_VIDEO_SCALED_7", sc_d)):
        eq = sd.cumsum()
        dd = float((eq.cummax().clip(lower=0) - eq).max()) / STARTING_EQ * 100.0
        ret = float(sd.sum()) / STARTING_EQ * 100.0
        cal = (ret / yrs) / dd if dd > 0 else 0.0
        ms = sd.resample("ME").sum()
        print(f"\n{lbl:<20} Ret={ret:>+6.1f}% ({ret/(yrs*12):+.2f}%/mo) | DD={dd:>4.1f}% | Cal={cal:>4.2f} | GrMo={(ms>0).mean()*100:.1f}% | WrstMo={ms.min()/STARTING_EQ*100:+.2f}%")

    OUT_JSON.write_text(json.dumps({"period": f"{ref.index.min().date()}..{ref.index.max().date()}", "years": round(yrs, 2), "sleeves": out}, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

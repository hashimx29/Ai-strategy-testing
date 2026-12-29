"""W77: Single-Shot Frozen Confirmation of W76 11-Strategy Book on 2018-2020 Holdout.

STRICTLY FROZEN:
- Loads exact frozen 2021-2023 DEV inverse-DD weights from reports/w76_combined_11_book_dev_val_2021_2026.json
- Exact same W76 strategy functions & parameters (ZERO re-tuning!)
- Static $10,000 base (no compounding), BOTH 1x and 2x costs.
- Window: 2018-01-01 .. 2020-12-31 (3.00 yrs).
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

REPORTS = REPO_ROOT / "reports"
W76_JSON = REPORTS / "w76_combined_11_book_dev_val_2021_2026.json"
OUT_JSON = REPORTS / "w77_holdout_2018_2020_frozen_11_book.json"

HO_START = pd.Timestamp("2018-01-01")
HO_END = pd.Timestamp("2020-12-31")


def eval_ho(s: pd.Series, name: str) -> dict:
    sub = s.loc[(s.index >= HO_START) & (s.index <= HO_END)].fillna(0.0)
    yrs = (HO_END - HO_START).days / 365.25
    ret = float(sub.sum()) / BASE * 100.0
    mo_pct = ret / (yrs * 12.0)
    cum = sub.cumsum().to_numpy()
    pk = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    dd = float(np.max(pk - cum)) / BASE * 100.0
    cal = (ret / yrs) / dd if dd > 0 else 999.0
    nz = sub[sub != 0]
    w, l = nz[nz > 0], nz[nz <= 0]
    pf = float(w.sum() / abs(l.sum())) if len(l) and l.sum() != 0 else 999.0
    ms = sub.resample("ME").sum() / BASE * 100.0
    gr = float((ms > 0).mean() * 100.0) if len(ms) else 0.0
    wm = float(ms.min()) if len(ms) else 0.0
    by_yr = {str(y): round(float(sub[sub.index.year == y].sum() / BASE * 100.0), 1) for y in (2018, 2019, 2020)}
    return {
        "name": name, "ret_pct": round(ret, 1), "mo_pct": round(mo_pct, 2),
        "dd_pct": round(dd, 1), "cal": round(cal, 2), "pf": round(pf, 2),
        "gr_mo": round(gr, 1), "worst_mo": round(wm, 2), "by_year": by_yr,
    }


def _clip_ho(df: pd.DataFrame, label: str) -> pd.DataFrame:
    # Include a small 2017 warmup tail only for XAUUSD/USDJPY indicators, never evaluate pre-2018
    end = pd.Timestamp("2021-01-01 00:00:00", tz="UTC")
    out = df.loc[df.index < end].copy()
    assert out.index.max() < end, f"LEAK in {label}: {out.index.max()}"
    return out


def main():
    w76 = json.loads(W76_JSON.read_text())
    dev_wts: dict[str, float] = w76["dev_invdd_weights"]
    print("Loaded FROZEN 2021-2023 DEV inverse-DD weights from W76:")
    print(" ", dev_wts)

    print("\nLoading 2018-2020 holdout bars (strictly < 2021-01-01 UTC)...")
    uj_m1 = _clip_ho(load_bidask_concat("usdjpy_m1", tf_min=None), "USDJPY_M1")
    uj_m5 = _resamp(uj_m1, 5)
    uj_m15 = _resamp(uj_m1, 15)
    uj_h1 = _resamp(uj_m1, 60)
    nq_m5 = _clip_ho(load_bidask_concat("usatechidxusd_m5"), "US100_M5")
    au_m5 = _clip_ho(load_bidask_concat("xauusd_m5"), "XAUUSD_M5")
    ev_high = load_usd_events(("HIGH",))

    idx = pd.date_range(HO_START, HO_END, freq="D")
    out = {"period": "2018-01-01..2020-12-31", "frozen_dev_weights": dev_wts}

    for cm in (1.0, 2.0):
        print(f"\n================ FROZEN W76 11-STRATEGY BOOK ON 2018-2020 @ {cm:.0f}x COSTS (static $10k) ================")
        df = pd.DataFrame(index=idx)
        df["S001_TokyoCoil"] = build_s001_daily(uj_m5, ev_high, cm).reindex(idx, fill_value=0.0)
        df["S002_Gotobi_UJ"] = build_s002_daily(uj_m1, cm).reindex(idx, fill_value=0.0)
        df["S003_Apollo_NQ"] = build_s003_daily(nq_m5, cm).reindex(idx, fill_value=0.0)
        df["S004_Turtle_3R"] = build_s004_daily(nq_m5, cm).reindex(idx, fill_value=0.0)
        df["S005_ORB30_24h"] = build_s005_daily(nq_m5, cm).reindex(idx, fill_value=0.0)
        df["S014a_Gold_LBO"] = build_s014a_daily(au_m5, cm).reindex(idx, fill_value=0.0)
        df["D90_1_Gold_BO"]  = build_d90_1_gold_bo(au_m5, cm).reindex(idx, fill_value=0.0)
        df["D90_2_Yen_BO"]   = build_d90_2_yen_bo(uj_h1, cm).reindex(idx, fill_value=0.0)
        df["D90_3_Lon_BO"]   = build_d90_3_lon_bo(uj_m15, cm).reindex(idx, fill_value=0.0)
        df["D90_5_NQ_Dip"]   = build_d90_5_dip(nq_m5, cm).reindex(idx, fill_value=0.0)
        df["D90_7_Yen_FR"]   = build_d90_7_yen_fr(uj_h1, uj_m15, cm).reindex(idx, fill_value=0.0)

        print("\nIndividual sleeves (2018-2020):")
        slv = {}
        for c in df.columns:
            m = eval_ho(df[c], c)
            slv[c] = m
            ys = " | ".join(f"{y}:{v:+5.1f}%" for y, v in m["by_year"].items())
            print(f"  {c:<16} Ret={m['ret_pct']:>+6.1f}% | DD={m['dd_pct']:>5.1f}% | Cal={m['cal']:>5.2f} | PF={m['pf']:>4.2f} | {ys}")

        books_s = {
            "EQUAL_11": df.sum(axis=1),
            "INVDD_11_DEV": sum(df[c] * dev_wts[c] for c in df.columns),
            "CLEAN_10_NO_LBO": df.drop(columns=["S014a_Gold_LBO"]).sum(axis=1),
            "NO_USDJPY_5": df[["S003_Apollo_NQ", "S004_Turtle_3R", "S005_ORB30_24h", "D90_1_Gold_BO", "D90_5_NQ_Dip"]].sum(axis=1),
        }

        print("\nFrozen Books (2018-2020):")
        b_out = {}
        for bn, bs in books_s.items():
            m = eval_ho(bs, bn)
            b_out[bn] = m
            ys = " | ".join(f"{y}:{v:+5.1f}%" for y, v in m["by_year"].items())
            print(f"  {bn:<16} Ret={m['ret_pct']:>+6.1f}% ({m['mo_pct']:>+5.2f}%/mo) | DD={m['dd_pct']:>4.1f}% | Cal={m['cal']:>5.2f} | PF={m['pf']:>4.2f} | GrMo={m['gr_mo']:>4.1f}% | WrstMo={m['worst_mo']:>+6.2f}% | {ys}")

        out[f"{int(cm)}x"] = {"sleeves": slv, "books": b_out}

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

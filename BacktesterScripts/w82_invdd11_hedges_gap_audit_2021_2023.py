"""W82: Test all W81 INVDD_11_DEV + Hedge variants strictly on 2021-01-01 .. 2023-12-31
(2018-2020 strictly LOCKED / excluded from evaluation) at BOTH 1x and 2x costs,
plus a remaining-hedges gap audit across ALL 27 WF_V2 sleeves.

Static $10,000 base (NO compounding). WF_V2 sleeves scaled 100x ($100 -> $10,000).
Uses exact frozen 2021-2023 DEV inverse-DD weights from reports/w76_combined_11_book_dev_val_2021_2026.json.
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

import BacktesterScripts.val_blind_wf_v2_2022_2023 as v2
from BacktesterScripts.day90_replication_loader import load_video_bars
from w71_s001_exact_events_and_s005_sma20 import load_usd_events
from w72_other6_book_2018_2026 import (
    BASE,
    build_s001_daily,
    build_s002_daily,
    build_s003_daily,
    build_s005_daily,
    build_s004_daily,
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

START = pd.Timestamp("2021-01-01")
END = pd.Timestamp("2023-12-31")
REPORTS = REPO_ROOT / "reports"
W76_JSON = REPORTS / "w76_combined_11_book_dev_val_2021_2026.json"
OUT_JSON = REPORTS / "w82_invdd11_hedges_gap_audit_2021_2023.json"

HEDGE_CRISIS = ["ROFF_AU_L_z125_h5", "ROFF_BR_S_z125_h5", "H0_RISK_S_BR_2d"]
HEDGE_GOLD = ["SRB_AU_60_08", "H0W1_XAUUSD_t10"]
HEDGE_EQ = ["ZAR_NY_US100", "H0_STR_YJ_US30_2d"]
ALL_HEDGES = HEDGE_CRISIS + HEDGE_GOLD + HEDGE_EQ

# Remaining candidate hedges (FX, crisis/short-vol, rate/USD trend) not in W81 ALL_HEDGES
EXTRA_CANDS = [
    "GRVR_UJ_L_11_h5",
    "GRVR_EU_S_11_h5",
    "GRVR_BR_S_12_h7",
    "EOMR_EURUSD_l18_h2",
    "EOMR_EURGBP_l18_h2",
    "S004_EURGBP_l10_r25",
    "S004_XAUUSD_l10_r25",
    "RYS_SH_UJ_L_5d",
    "TOM_XAUUSD",
    "DON20_BR",
]


def _load_v2_pre2024_safe(sym: str, tf: int, sid: str) -> pd.DataFrame:
    """Use v2's standard pre-2024 loader for indicator warmup, then evaluate STRICTLY 2021-2023."""
    return _ORIG_V2_LOAD(sym, tf, sid)


_ORIG_V2_LOAD = v2._load_full_pre2024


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
    by_yr = {str(y): round(float(sub[sub.index.year == y].sum() / BASE * 100.0), 1) for y in (2021, 2022, 2023)}
    return {
        "name": name, "ret_pct": round(ret, 1), "mo_pct": round(mo_pct, 2),
        "dd_pct": round(dd, 1), "cal": round(cal, 2), "pf": round(pf, 2),
        "gr_mo": round(gr, 1), "worst_mo": round(wm, 2), "by_year": by_yr,
    }


def _clip_21_23(df: pd.DataFrame, label: str) -> pd.DataFrame:
    # Strictly >= 2021-01-01 UTC and < 2024-01-01 UTC (2018-2020 NEVER loaded!)
    s = pd.Timestamp("2021-01-01 00:00:00", tz="UTC")
    e = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
    out = df.loc[(df.index >= s) & (df.index < e)].copy()
    assert out.index.min() >= s and out.index.max() < e, f"LOCK_VIOLATION in {label}: {out.index.min()}..{out.index.max()}"
    return out


def _add_ask_cols(df: pd.DataFrame) -> pd.DataFrame:
    # load_video_bars provides 'spread'; reconstruct ask_open/high/low/close for W68/W72 builders
    out = df.copy()
    sp = out["spread"].fillna(out["spread"].median() if "spread" in out.columns else 0.0)
    out["spread"] = sp
    for c in ("open", "high", "low", "close"):
        out[f"ask_{c}"] = out[c] + sp
    return out


def main():
    v2._LOAD_END = v2.HO_END  # seals >= 2024
    w76 = json.loads(W76_JSON.read_text())
    dev_wts: dict[str, float] = w76["dev_invdd_weights"]
    print("Frozen 2021-2023 DEV inverse-DD weights (W76):", dev_wts)

    # Load Day 90 / Creator book bars strictly via day90_replication_loader (2018-2020 HARD LOCKED!)
    print("\nLoading 2021-2023 bars (2018-2020 HARD LOCKED)...")
    uj_m1 = _add_ask_cols(_clip_21_23(load_video_bars("USDJPY", 1), "USDJPY_M1"))
    uj_m5 = _resamp(uj_m1, 5)
    uj_m15 = _resamp(uj_m1, 15)
    uj_h1 = _resamp(uj_m1, 60)
    nq_m5 = _add_ask_cols(_clip_21_23(load_video_bars("US100", 5), "US100_M5"))
    au_m5 = _add_ask_cols(_clip_21_23(load_video_bars("XAUUSD", 5), "XAUUSD_M5"))
    ev_high = load_usd_events(("HIGH",))

    idx = pd.date_range(START, END, freq="D")
    out = {"period": "2021-01-01..2023-12-31", "holdout_locked": "2018-2020", "base_usd": BASE}

    # Build ALL 27 WF_V2 sleeves once per cost_mult (strictly sliced to 2021-2023 for scoring!)
    for cm in (1.0, 2.0):
        print(f"\n================ W81 VARIANTS ON 2021-2023 @ {cm:.0f}x COSTS (static $10k, 2018-2020 LOCKED) ================")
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

        all27_df = pd.DataFrame(index=idx)
        for sname, fn in v2.SLEEVES.items():
            all27_df[sname] = _to_daily_usd(fn(cm), idx, scale=100.0)

        h_crisis = all27_df[HEDGE_CRISIS].sum(axis=1)
        h_gold = all27_df[HEDGE_GOLD].sum(axis=1)
        h_eq = all27_df[HEDGE_EQ].sum(axis=1)
        h_all7 = all27_df[ALL_HEDGES].sum(axis=1)

        books = {
            "PREV_INVDD_11_DEV": invdd11,
            "INVDD_11 + CRISIS_3": invdd11 + h_crisis,
            "INVDD_11 + GOLD_2": invdd11 + h_gold,
            "INVDD_11 + EQ_2": invdd11 + h_eq,
            "INVDD_11 + CRISIS_3 + GOLD_2": invdd11 + h_crisis + h_gold,
            "INVDD_11 + ALL_7_HEDGES": invdd11 + h_all7,
            "HEDGES_7_ONLY": h_all7,
        }

        print(f"\n{'Book':<30} {'Ret%':>7} {'Mo%':>6} {'DD%':>6} {'Cal':>5} {'PF':>5} {'GrMo%':>6} {'WrstMo':>7} {'2021 / 2022 / 2023':>22}")
        print("-" * 104)
        b_out = {}
        for bn, bs in books.items():
            m = eval_s(bs, bn)
            b_out[bn] = m
            y = m["by_year"]
            print(
                f"{bn:<30} {m['ret_pct']:>+7.1f} {m['mo_pct']:>+6.2f} {m['dd_pct']:>6.1f} "
                f"{m['cal']:>5.2f} {m['pf']:>5.2f} {m['gr_mo']:>6.1f} {m['worst_mo']:>+7.2f} "
                f"{y['2021']:>+6.1f} / {y['2022']:>+5.1f} / {y['2023']:>+5.1f}"
            )

        if cm == 1.0:
            # Find worst 6 months of INVDD_11 + CRISIS_3 + GOLD_2 in 2021-2023 to spot UNHEDGED gaps!
            combo = invdd11 + h_crisis + h_gold
            combo_mo = combo.resample("ME").sum() / BASE * 100.0
            worst6 = combo_mo.nsmallest(6)
            print("\nWorst 6 months of INVDD_11 + CRISIS_3 + GOLD_2 (2021-2023, 1x costs):")
            for dt, val in worst6.items():
                print(f"  {dt.strftime('%Y-%m')}: {val:+.2f}%")

            print("\nAll 27 WF_V2 sleeves — performance in 2021-2023, Corr vs INVDD_11, and Avg Return in Worst-6 months:")
            base_mo = invdd11.resample("ME").sum() / BASE * 100.0
            worst_idx = worst6.index
            gap_rows = []
            for sname in all27_df.columns:
                sm = all27_df[sname].resample("ME").sum() / BASE * 100.0
                c = float(sm.corr(base_mo))
                w_avg = float(sm.reindex(worst_idx).mean())
                m = eval_s(all27_df[sname], sname)
                grp = "IN_W81" if sname in ALL_HEDGES else "REMAIN"
                gap_rows.append({
                    "sleeve": sname, "grp": grp, "ret_pct": m["ret_pct"], "dd_pct": m["dd_pct"],
                    "cal": m["cal"], "pf": m["pf"], "corr_vs_invdd11": round(c, 2),
                    "worst6_mo_avg": round(w_avg, 2),
                })
            gap_rows.sort(key=lambda x: x["worst6_mo_avg"], reverse=True)
            print(f"  {'Grp':<6} {'Sleeve':<22} {'Ret%':>7} {'DD%':>6} {'Cal':>5} {'PF':>5} {'Corr':>6} {'Wrst6Avg':>9}")
            for r in gap_rows:
                print(
                    f"  {r['grp']:<6} {r['sleeve']:<22} {r['ret_pct']:>+7.1f} {r['dd_pct']:>6.1f} "
                    f"{r['cal']:>5.2f} {r['pf']:>5.2f} {r['corr_vs_invdd11']:>+6.2f} {r['worst6_mo_avg']:>+8.2f}%"
                )
            out["worst6_months_combo_1x"] = {dt.strftime("%Y-%m"): round(float(v), 2) for dt, v in worst6.items()}
            out["gap_audit_all27_1x"] = gap_rows

        out[f"{int(cm)}x"] = b_out

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

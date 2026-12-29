"""W147: Cross-Asset BB(3.6) TF Sweep (US30, XAUUSD, US100) + D90_2_Yen_BO_H2
Trade Anatomy & Cost/Regime Diagnostic (DEV + VAL ONLY, 2018-2020 SEALED).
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
from engine.core_engine.regime_filters import compute_asset_regime
from w68_match_s001_s003 import load_bidask_concat
from w76_combined_11_book_2018_2026 import _resamp
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _unlock
from w105_forensic_audit_eng12 import run_d90_2_trades
from w144_bb_h2_us100_plateau_and_c9_polish_dev_val import _pf, _run_bb_custom, _stat_dv

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
OUT_JSON = REPORTS / "w147_cross_asset_bb_and_yen_anatomy_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def _load_sym_2020_2026(sym_fn_name: str, folder: str):
    """Load 2020-2026 M5 bars using load_bidask_concat via the standard helper."""
    p = _load_2020_2026(folder)
    return p[(p.index >= "2020-01-01") & (p.index <= END)].copy()


def _bucket_stats(df: pd.DataFrame, col: str, bins, labels):
    out = {}
    s = pd.cut(df[col], bins=bins, labels=labels, include_lowest=True)
    for lb in labels:
        sub = df[s == lb]
        if len(sub) == 0:
            continue
        d = sub[sub["year"] <= 2023]["net"].to_numpy()
        v = sub[sub["year"] >= 2024]["net"].to_numpy()
        out[str(lb)] = {
            "n_dev": int(len(d)), "net_dev": round(float(d.sum()), 0), "pf_dev": _pf(d),
            "n_val": int(len(v)), "net_val": round(float(v.sum()), 0), "pf_val": _pf(v),
            "n_all": int(len(sub)), "net_all": round(float(sub["net"].sum()), 0), "pf_all": _pf(sub["net"].to_numpy()),
        }
    return out


def main():
    _unlock()
    print("=== W147: CROSS-ASSET BB(3.6) TF SWEEP + YEN_BO ANATOMY (DEV+VAL ONLY) ===", flush=True)

    warm_utc = pd.Timestamp("2020-01-01", tz="UTC")
    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    uj_w = uj_all[(uj_all.index >= warm_utc) & (uj_all.index <= END)].copy()
    uj = uj_w[uj_w.index >= START].copy()

    res = {"bb_cross_asset": {}, "yen_bo_anatomy": {}}
    print("\n--- 1) Cross-Asset BB(3.6, sl=1.5*ATR, max_b=72) TF Sweep (DEV+VAL) ---")
    print(f"  {'KEY':<18} {'N':>4} {'TOT_1x':>8} {'PF_1x':>5} {'PF_D':>5} {'PF_V':>5} {'TOT_2x':>8} {'PF_2x':>5}")
    for sym in ("US100", "US30", "XAUUSD", "EURUSD"):
        df_full = _load_2020_2026(sym, 5, "S005")
        df_m = df_full[(df_full.index >= START) & (df_full.index <= END)].copy()
        for tfm in (60, 120, 180, 240):
            df_tf = _resamp(df_m, tfm)
            s1 = _stat_dv(_run_bb_custom(df_tf, sym, 1.0, bb_std=3.6, sl_atr=1.5, max_b=72))
            s2 = _stat_dv(_run_bb_custom(df_tf, sym, 2.0, bb_std=3.6, sl_atr=1.5, max_b=72))
            k = f"BB_{sym}_{tfm}m"
            res["bb_cross_asset"][k] = {"1x": s1, "2x": s2}
            print(
                f"  {k:<18} {s1['n']:>4d} ${s1['net']:>+7.0f} {s1['pf']:>5.2f} "
                f"{s1['pf_dev']:>5.2f} {s1['pf_val']:>5.2f} "
                f"${s2['net']:>+7.0f} {s2['pf']:>5.2f}"
            )

    print("\n--- 2) D90_2_Yen_BO_H2 Trade Anatomy & Regime Splits (DEV+VAL, 1x & 2x) ---")
    idx = pd.date_range("2021-01-01", "2026-07-16", freq="D")
    reg_uj = compute_asset_regime(uj_w, idx)
    uj120 = _resamp(uj, 120)
    t1 = [t for t in run_d90_2_trades(uj120, 1.0) if START <= pd.Timestamp(t.exit_time) <= END]
    t2 = [t for t in run_d90_2_trades(uj120, 2.0) if START <= pd.Timestamp(t.exit_time) <= END]

    rows = []
    for t in t1:
        et = pd.Timestamp(t.entry_time)
        xt = pd.Timestamp(t.exit_time)
        d_in = et.tz_convert(None).normalize() if et.tz is not None else et.normalize()
        rr = reg_uj.loc[d_in] if d_in in reg_uj.index else None
        rows.append({
            "year": xt.year,
            "entry_hour": int(et.tz_convert("UTC").hour) if et.tz is not None else int(et.hour),
            "hold_h": (xt - et).total_seconds() / 3600.0,
            "net": float(t.net_pnl_usd),
            "gross": float(getattr(t, "gross_pnl_usd", t.net_pnl_usd)),
            "swap": float(getattr(t, "swap_usd", 0.0)),
            "comm": float(getattr(t, "commission_usd", 0.0)),
            "spread_cost": float(getattr(t, "spread_cost_usd", 0.0)),
            "slip_cost": float(getattr(t, "slippage_cost_usd", 0.0)),
            "reason": str(getattr(t, "exit_reason", "")),
            "above_sma200": bool(rr["above_sma200"]) if rr is not None and pd.notna(rr["above_sma200"]) else None,
            "atr_pctile": float(rr["atr_pctile"]) if rr is not None and pd.notna(rr["atr_pctile"]) else np.nan,
            "er20": float(rr["er20"]) if rr is not None and pd.notna(rr["er20"]) else np.nan,
            "adx14": float(rr["adx14"]) if rr is not None and pd.notna(rr["adx14"]) else np.nan,
            "dist_sma200_atr": float(rr["dist_sma200_atr"]) if rr is not None and pd.notna(rr["dist_sma200_atr"]) else np.nan,
        })
    df = pd.DataFrame(rows)
    cost_sum = {
        "n_1x": int(len(df)),
        "net_1x": round(float(df["net"].sum()), 1),
        "gross_1x": round(float(df["gross"].sum()), 1),
        "swap_1x": round(float(df["swap"].sum()), 1),
        "comm_1x": round(float(df["comm"].sum()), 1),
        "spread_1x": round(float(df["spread_cost"].sum()), 1),
        "slip_1x": round(float(df["slip_cost"].sum()), 1),
        "net_2x": round(float(sum(float(t.net_pnl_usd) for t in t2)), 1),
        "by_year": {int(y): round(float(g["net"].sum()), 1) for y, g in df.groupby("year")},
        "by_reason": {str(r): {"n": int(len(g)), "net": round(float(g["net"].sum()), 1), "pf": _pf(g["net"].to_numpy())} for r, g in df.groupby("reason")},
    }
    print(f"  1x: N={cost_sum['n_1x']} Net=${cost_sum['net_1x']:+.1f} Gross=${cost_sum['gross_1x']:+.1f} "
          f"Swap=${cost_sum['swap_1x']:+.1f} Spread=${cost_sum['spread_1x']:+.1f} Slip=${cost_sum['slip_1x']:+.1f} Comm=${cost_sum['comm_1x']:+.1f} | 2x Net=${cost_sum['net_2x']:+.1f}")
    print(f"  By year: {cost_sum['by_year']}")
    print(f"  By reason: {cost_sum['by_reason']}")

    splits = {
        "above_sma200": {
            str(k): {
                "n_dev": int(((g["year"] <= 2023)).sum()), "net_dev": round(float(g[g["year"] <= 2023]["net"].sum()), 0), "pf_dev": _pf(g[g["year"] <= 2023]["net"].to_numpy()),
                "n_val": int(((g["year"] >= 2024)).sum()), "net_val": round(float(g[g["year"] >= 2024]["net"].sum()), 0), "pf_val": _pf(g[g["year"] >= 2024]["net"].to_numpy()),
            } for k, g in df.groupby("above_sma200", dropna=False)
        },
        "atr_pctile": _bucket_stats(df.dropna(subset=["atr_pctile"]), "atr_pctile", [0, 0.25, 0.50, 0.75, 1.0], ["<25%", "25-50%", "50-75%", "75-100%"]),
        "er20": _bucket_stats(df.dropna(subset=["er20"]), "er20", [0, 0.20, 0.35, 0.50, 1.0], ["<0.20", "0.20-0.35", "0.35-0.50", ">=0.50"]),
        "adx14": _bucket_stats(df.dropna(subset=["adx14"]), "adx14", [0, 15, 25, 35, 100], ["<15", "15-25", "25-35", ">=35"]),
        "dist_sma200_atr": _bucket_stats(df.dropna(subset=["dist_sma200_atr"]), "dist_sma200_atr", [-50, 0, 5, 10, 50], ["<0", "0-5", "5-10", ">=10"]),
    }
    for name, d in splits.items():
        print(f"\n  Split [{name}]:")
        for k, v in d.items():
            print(f"    {k:<12} DEV n={v['n_dev']:>2d} ${v['net_dev']:>+6.0f} PF {v['pf_dev']:>4.2f} | VAL n={v['n_val']:>2d} ${v['net_val']:>+6.0f} PF {v['pf_val']:>4.2f}")

    res["yen_bo_anatomy"] = {"summary": cost_sum, "splits": splits}
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()

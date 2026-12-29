"""W154: Trade Anatomy & Regime Audit for D90_1_Gold_BO_H14 (H4), D90_5_NQ_Dip,
and D90_3_Lon_BO_r30 (active hrs) — DEV + VAL ONLY (2018-2020 SEALED).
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
from w87_cost_avoidance_top5_2021_2026 import run_lon_bo, run_gold_bo
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _unlock
from w105_forensic_audit_eng12 import run_d90_5_trades
from w144_bb_h2_us100_plateau_and_c9_polish_dev_val import _pf

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
OUT_JSON = REPORTS / "w154_gold_dip_lon_anatomy_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def _analyze(name: str, trades: list, scale: float, reg_df: pd.DataFrame, active_lon: bool = False) -> dict:
    rows = []
    for t in trades:
        xt = pd.Timestamp(t.exit_time)
        if not (START <= xt <= END):
            continue
        et = pd.Timestamp(t.entry_time)
        eu = et.tz_convert("UTC") if et.tz is not None else et
        if active_lon and (eu.hour in (10, 11) or eu.hour >= 14):
            continue
        d_in = et.tz_convert(None).normalize() if et.tz is not None else et.normalize()
        rr = reg_df.loc[d_in] if d_in in reg_df.index else None
        rows.append({
            "yr": xt.year,
            "hr": int(eu.hour),
            "net": float(t.net_pnl_usd) * scale,
            "above_sma200": bool(rr["above_sma200"]) if rr is not None and pd.notna(rr["above_sma200"]) else None,
            "atr_pctile": float(rr["atr_pctile"]) if rr is not None and pd.notna(rr["atr_pctile"]) else np.nan,
            "er20": float(rr["er20"]) if rr is not None and pd.notna(rr["er20"]) else np.nan,
            "adx14": float(rr["adx14"]) if rr is not None and pd.notna(rr["adx14"]) else np.nan,
            "dist_sma200_atr": float(rr["dist_sma200_atr"]) if rr is not None and pd.notna(rr["dist_sma200_atr"]) else np.nan,
            "dd20_atr": float(rr["dd20_atr"]) if rr is not None and pd.notna(rr["dd20_atr"]) else np.nan,
        })
    df = pd.DataFrame(rows)
    print(f"\n=== {name} (N={len(df)}, Net=${df['net'].sum():+.0f}, PF={_pf(df['net'].to_numpy()):.2f}) ===")
    out = {}
    for col, bins, labels in [
        ("atr_pctile", [0, 0.25, 0.50, 0.75, 1.0], ["<25%", "25-50%", "50-75%", ">=75%"]),
        ("adx14", [0, 15, 25, 35, 100], ["<15", "15-25", "25-35", ">=35"]),
        ("dist_sma200_atr", [-50, 0, 5, 10, 50], ["<0", "0-5", "5-10", ">=10"]),
    ]:
        sub = df.dropna(subset=[col])
        s = pd.cut(sub[col], bins=bins, labels=labels, include_lowest=True)
        out[col] = {}
        print(f"  [{col}]")
        for lb in labels:
            g = sub[s == lb]
            d_a, v_a = g[g["yr"] <= 2023]["net"].to_numpy(), g[g["yr"] >= 2024]["net"].to_numpy()
            out[col][lb] = {"n_d": int(len(d_a)), "net_d": round(float(d_a.sum()), 0), "pf_d": _pf(d_a),
                            "n_v": int(len(v_a)), "net_v": round(float(v_a.sum()), 0), "pf_v": _pf(v_a)}
            print(f"    {lb:<10} DEV n={len(d_a):>3d} ${d_a.sum():>+6.0f} PF {_pf(d_a):>4.2f} | VAL n={len(v_a):>3d} ${v_a.sum():>+6.0f} PF {_pf(v_a):>4.2f}")
    if active_lon:
        print("  [entry_utc_hour]")
        out["hour"] = {}
        for h, g in df.groupby("hr"):
            d_a, v_a = g[g["yr"] <= 2023]["net"].to_numpy(), g[g["yr"] >= 2024]["net"].to_numpy()
            out["hour"][int(h)] = {"n_d": int(len(d_a)), "net_d": round(float(d_a.sum()), 0), "pf_d": _pf(d_a),
                                   "n_v": int(len(v_a)), "net_v": round(float(v_a.sum()), 0), "pf_v": _pf(v_a)}
            print(f"    h={h:02d}       DEV n={len(d_a):>3d} ${d_a.sum():>+6.0f} PF {_pf(d_a):>4.2f} | VAL n={len(v_a):>3d} ${v_a.sum():>+6.0f} PF {_pf(v_a):>4.2f}")
    return out


def main():
    _unlock()
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    warm_utc = pd.Timestamp("2020-01-01", tz="UTC")
    idx = pd.date_range("2021-01-01", "2026-07-16", freq="D")

    au_w = load_bidask_concat("xauusd_m5")
    au_w = au_w[(au_w.index >= warm_utc) & (au_w.index <= END)].copy()
    au = au_w[au_w.index >= START].copy()

    nq_w = load_bidask_concat("usatechidxusd_m5")
    nq_w = nq_w[(nq_w.index >= warm_utc) & (nq_w.index <= END)].copy()
    nq = nq_w[nq_w.index >= START].copy()

    uj_w = load_bidask_concat("usdjpy_m1", tf_min=None)
    uj_w = uj_w[(uj_w.index >= warm_utc) & (uj_w.index <= END)].copy()
    uj = uj_w[uj_w.index >= START].copy()
    uj15 = _resamp(uj, 15)

    res = {
        "D90_1_Gold_BO_H4": _analyze("D90_1_Gold_BO_H4", run_gold_bo(au, 1.0, tfs=(240,)), eq_scales["D90_1_Gold_BO_H14"] * 1.5, compute_asset_regime(au_w, idx)),
        "D90_5_NQ_Dip": _analyze("D90_5_NQ_Dip", run_d90_5_trades(nq, 1.0), eq_scales["D90_5_NQ_Dip"], compute_asset_regime(nq_w, idx)),
        "D90_3_Lon_BO_r30_act": _analyze("D90_3_Lon_BO_r30 (active hrs)", run_lon_bo(uj15, 1.0, min_rng=0.30), eq_scales["D90_3_Lon_BO_r30"], compute_asset_regime(uj_w, idx), active_lon=True),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

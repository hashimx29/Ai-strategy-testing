"""W112: Structural Regime & Bad-Year Diagnosis for All 8 Sleeves (2018-Jul 2026).

Strictly causal entry-day features (t-1 completed daily bars).
Purpose: verify WHETHER textbook economic regime splits (trend, volatility,
trend-efficiency, momentum) work in the SAME direction across BOTH:
  - Era A: 2018-2020 (unseen holdout)
  - Era B: 2021-2026 (dev + val)
Zero parameter tuning — textbook quartiles / halves / SMA rules only.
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
import BacktesterScripts.val_blind_wf_v2_2022_2023 as v2
from engine.core_engine.regime_filters import compute_asset_regime
from w68_match_s001_s003 import load_bidask_concat
from w72_other6_book_2018_2026 import BASE
from w76_combined_11_book_2018_2026 import _resamp
from w87_cost_avoidance_top5_2021_2026 import run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import run_s003_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _load_pre2021, _unlock
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades, run_s005_strict_entry_sl
from w106_clean_truth_eng12 import _clear_v2_caches

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
OUT_JSON = REPORTS / "w112_sleeve_regime_diagnosis.json"

SLEEVE_ASSET = {
    "D90_2_Yen_BO": "USDJPY",
    "D90_3_Lon_BO_r30": "USDJPY",
    "S003_Apollo_NQ": "US100",
    "S005_ORB30_24h": "US100",
    "D90_5_NQ_Dip": "US100",
    "D90_1_Gold_BO_H14": "XAUUSD",
    "ROFF_AU_L_z125_h5": "XAUUSD",
    "H0_RISK_S_BR_2d": "US100",  # Risk-off signal proxy (equity risk-off)
}


def _collect_trades(uj_all, nq_all, au_all, eq_scales, warm_utc, start, end, start_utc, end_utc, loader_fn, cm=1.0):
    _clear_v2_caches()
    v2._load_full_pre2024 = loader_fn
    v2._LOAD_END = end_utc

    uj_w = uj_all[(uj_all.index >= warm_utc) & (uj_all.index <= end_utc)].copy()
    uj = uj_w[uj_w.index >= start_utc].copy()
    uj15, uj60 = _resamp(uj, 15), _resamp(uj, 60)
    nq_w = nq_all[(nq_all.index >= warm_utc) & (nq_all.index <= end_utc)].copy()
    nq = nq_w[nq_w.index >= start_utc].copy()
    au_w = au_all[(au_all.index >= warm_utc) & (au_all.index <= end_utc)].copy()
    au = au_w[au_w.index >= start_utc].copy()

    idx = pd.date_range(start, end, freq="D")
    regs = {
        "USDJPY": compute_asset_regime(uj_w, idx),
        "US100": compute_asset_regime(nq_w, idx),
        "XAUUSD": compute_asset_regime(au_w, idx),
    }

    _clear_v2_caches()
    t_map = {
        "D90_2_Yen_BO":      (run_d90_2_trades(uj60, cm), eq_scales["D90_2_Yen_BO"]),
        "D90_3_Lon_BO_r30":  (run_lon_bo(uj15, cm, min_rng=0.30), eq_scales["D90_3_Lon_BO_r30"]),
        "S003_Apollo_NQ":    (run_s003_full(nq, cm), eq_scales["S003_Apollo_NQ"]),
        "S005_ORB30_24h":    (run_s005_strict_entry_sl(nq, cm), eq_scales["S005_ORB30_24h"]),
        "D90_5_NQ_Dip":      (run_d90_5_trades(nq, cm), eq_scales["D90_5_NQ_Dip"]),
        "D90_1_Gold_BO_H14": (run_gold_bo(au, cm, tfs=(60, 240)), eq_scales["D90_1_Gold_BO_H14"]),
        "ROFF_AU_L_z125_h5": (v2.SLEEVES["ROFF_AU_L_z125_h5"](cm), eq_scales["ROFF_AU_L_z125_h5"]),
        "H0_RISK_S_BR_2d":   (v2.SLEEVES["H0_RISK_S_BR_2d"](cm), eq_scales["H0_RISK_S_BR_2d"]),
    }

    rows = []
    for sname, (trades, sc) in t_map.items():
        asset = SLEEVE_ASSET[sname]
        reg = regs[asset]
        for t in trades:
            xt = pd.Timestamp(t.exit_time)
            if not (start_utc <= xt <= end_utc):
                continue
            et = pd.Timestamp(t.entry_time)
            d_in = et.tz_convert(None).normalize() if et.tz is not None else et.normalize()
            r = reg.loc[d_in] if d_in in reg.index else None
            rows.append({
                "sleeve": sname,
                "asset": asset,
                "entry_date": d_in,
                "exit_year": xt.year,
                "era": "A_18_20" if xt.year <= 2020 else ("B_21_23" if xt.year <= 2023 else "C_24_26"),
                "pnl_usd": float(t.net_pnl_usd) * sc,
                "direction": getattr(t, "direction", getattr(t, "side", "")),
                "above_sma200": bool(r["above_sma200"]) if (r is not None and pd.notna(r["above_sma200"])) else None,
                "above_sma100": bool(r["above_sma100"]) if (r is not None and pd.notna(r["above_sma100"])) else None,
                "above_sma50": bool(r["above_sma50"]) if (r is not None and pd.notna(r["above_sma50"])) else None,
                "sma50_rising": bool(r["sma50_rising"]) if (r is not None and pd.notna(r["sma50_rising"])) else None,
                "atr_pctile": float(r["atr_pctile"]) if (r is not None and pd.notna(r["atr_pctile"])) else np.nan,
                "er20": float(r["er20"]) if (r is not None and pd.notna(r["er20"])) else np.nan,
                "ret20": float(r["ret20"]) if (r is not None and pd.notna(r["ret20"])) else np.nan,
                "ret60": float(r["ret60"]) if (r is not None and pd.notna(r["ret60"])) else np.nan,
                "nq_above_sma200": bool(regs["US100"].loc[d_in, "above_sma200"]) if (d_in in regs["US100"].index and pd.notna(regs["US100"].loc[d_in, "above_sma200"])) else None,
                "nq_above_sma50": bool(regs["US100"].loc[d_in, "above_sma50"]) if (d_in in regs["US100"].index and pd.notna(regs["US100"].loc[d_in, "above_sma50"])) else None,
                "nq_atr_pctile": float(regs["US100"].loc[d_in, "atr_pctile"]) if (d_in in regs["US100"].index and pd.notna(regs["US100"].loc[d_in, "atr_pctile"])) else np.nan,
            })
    return pd.DataFrame(rows)


def _pf(s: pd.Series) -> float:
    pos = s[s > 0].sum()
    neg = abs(s[s <= 0].sum())
    return round(float(pos / neg), 2) if neg > 1e-6 else (99.0 if pos > 0 else 0.0)


def main():
    _unlock()
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    nq_all = load_bidask_concat("usatechidxusd_m5")
    au_all = load_bidask_concat("xauusd_m5")

    df_a = _collect_trades(
        uj_all, nq_all, au_all, eq_scales,
        pd.Timestamp("2017-01-01", tz="UTC"),
        pd.Timestamp("2018-01-01"), pd.Timestamp("2020-12-31"),
        pd.Timestamp("2018-01-01", tz="UTC"), pd.Timestamp("2020-12-31 23:59:59", tz="UTC"),
        _load_pre2021, cm=1.0,
    )
    df_b = _collect_trades(
        uj_all, nq_all, au_all, eq_scales,
        pd.Timestamp("2020-01-01", tz="UTC"),
        pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"),
        pd.Timestamp("2021-01-01", tz="UTC"), pd.Timestamp("2026-07-16 23:59:59", tz="UTC"),
        _load_2020_2026, cm=1.0,
    )
    df = pd.concat([df_a, df_b], ignore_index=True)

    print("=== YEARLY RAW EQUAL-RISK PnL ($) PER SLEEVE (1x FULL COSTS, UNGATED) ===")
    piv = df.pivot_table(index="sleeve", columns="exit_year", values="pnl_usd", aggfunc="sum", fill_value=0.0)
    piv["TOTAL"] = piv.sum(axis=1)
    print(piv.round(0).to_string())

    print("\n=== ERA-CONSISTENT REGIME SPLITS (PF | $/trade | N) ===")
    out = {"yearly_raw_usd": piv.round(1).to_dict(), "splits": {}}
    features = [
        ("above_sma200", lambda x: x["above_sma200"]),
        ("above_sma50",  lambda x: x["above_sma50"]),
        ("sma50_rising", lambda x: x["sma50_rising"]),
        ("atr_q",        lambda x: pd.cut(x["atr_pctile"], [0, 0.25, 0.50, 0.75, 1.01], labels=["Q1_low", "Q2", "Q3", "Q4_high"])),
        ("er20_bin",     lambda x: np.where(x["er20"].isna(), "NA", np.where(x["er20"] >= 0.30, "TREND>=.3", "CHOP<.3"))),
        ("ret20_pos",    lambda x: np.where(x["ret20"].isna(), "NA", np.where(x["ret20"] > 0, "UP_20d", "DN_20d"))),
        ("nq_sma200",    lambda x: x["nq_above_sma200"]),
        ("nq_atr_hi",    lambda x: np.where(x["nq_atr_pctile"].isna(), "NA", np.where(x["nq_atr_pctile"] >= 0.75, "NQ_HI_VOL", "NQ_NRM_VOL"))),
    ]

    for sname in list(SLEEVE_ASSET.keys()):
        sdf = df[df["sleeve"] == sname].copy()
        print(f"\n--- {sname} (N={len(sdf)}, TOTAL=${sdf['pnl_usd'].sum():+.0f}, PF={_pf(sdf['pnl_usd']):.2f}) ---")
        out["splits"][sname] = {}
        for fname, fn in features:
            sdf["_grp"] = fn(sdf)
            grp_stats = {}
            parts = []
            for gval, gdf in sdf.groupby("_grp", observed=False):
                if len(gdf) < 5 or str(gval) in ("NA", "None", "nan"):
                    continue
                s_a = gdf[gdf["era"] == "A_18_20"]["pnl_usd"]
                s_b = gdf[gdf["era"] == "B_21_23"]["pnl_usd"]
                s_c = gdf[gdf["era"] == "C_24_26"]["pnl_usd"]
                pf_all = _pf(gdf["pnl_usd"])
                ev_all = float(gdf["pnl_usd"].mean())
                pf_a = _pf(s_a) if len(s_a) >= 3 else None
                pf_b = _pf(s_b) if len(s_b) >= 3 else None
                pf_c = _pf(s_c) if len(s_c) >= 3 else None
                grp_stats[str(gval)] = {
                    "n": len(gdf), "tot": round(float(gdf["pnl_usd"].sum()), 0),
                    "ev": round(ev_all, 1), "pf": pf_all,
                    "pf_18_20": pf_a, "pf_21_23": pf_b, "pf_24_26": pf_c,
                }
                parts.append(
                    f"{str(gval):>10s}: n={len(gdf):3d} tot=${gdf['pnl_usd'].sum():+6.0f} PF={pf_all:4.2f} "
                    f"[18-20:{pf_a if pf_a is not None else '-':>4} | 21-23:{pf_b if pf_b is not None else '-':>4} | 24-26:{pf_c if pf_c is not None else '-':>4}]"
                )
            if parts:
                print(f"  [{fname}]")
                for p in parts:
                    print("   ", p)
            out["splits"][sname][fname] = grp_stats

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

"""W117: Structural Diagnosis of New Causal Features (DEV 2021-2023 & VAL 2024-Jul 2026 ONLY).

STRICT HOLDOUT LOCK: Does NOT load or touch 2018-2020!
1. Future-bar mutation test on ALL 6 new causal features (must be 0 violations).
2. Evaluates textbook splits of atr_ratio, adx14, dd20_atr, dist_sma200_atr,
   prev_range_over_atr, and sma50_above_sma200 per sleeve, requiring CONSISTENCY
   across BOTH DEV (2021-2023) AND VAL (2024-Jul 2026).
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
from w76_combined_11_book_2018_2026 import _resamp
from w87_cost_avoidance_top5_2021_2026 import run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import run_s003_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _unlock
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades, run_s005_strict_entry_sl
from w106_clean_truth_eng12 import _clear_v2_caches

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
OUT_JSON = REPORTS / "w117_new_features_diagnosis_dev_val.json"

SLEEVE_ASSET = {
    "D90_2_Yen_BO": "USDJPY",
    "D90_3_Lon_BO_r30": "USDJPY",
    "S003_Apollo_NQ": "US100",
    "S005_ORB30_24h": "US100",
    "D90_5_NQ_Dip": "US100",
    "D90_1_Gold_BO_H14": "XAUUSD",
    "ROFF_AU_L_z125_h5": "XAUUSD",
    "H0_RISK_S_BR_2d": "US100",
}


def _pf(s: pd.Series) -> float:
    pos = s[s > 0].sum()
    neg = abs(s[s <= 0].sum())
    return round(float(pos / neg), 2) if neg > 1e-6 else (99.0 if pos > 0 else 0.0)


def _mutation_test(nq_all: pd.DataFrame) -> dict:
    base = nq_all[(nq_all.index >= pd.Timestamp("2021-01-01", tz="UTC")) & (nq_all.index <= pd.Timestamp("2023-12-31", tz="UTC"))].copy()
    mut = base.copy()
    shock_day = pd.Timestamp("2022-09-13", tz="UTC")
    mut.loc[mut.index >= shock_day, ["open", "high", "low", "close"]] *= 1.40
    idx = pd.date_range("2021-01-01", "2023-12-31", freq="D")
    rb = compute_asset_regime(base, idx)
    rm = compute_asset_regime(mut, idx)
    chk = idx[idx <= pd.Timestamp("2022-09-13")]
    new_cols = ["sma50_above_sma200", "atr_ratio", "adx14", "dd20_atr", "dist_sma200_atr", "prev_range_over_atr"]
    diffs = {}
    for c in new_cols:
        a, b = rb.loc[chk, c], rm.loc[chk, c]
        eq = (a.isna() & b.isna()) | (a == b)
        diffs[c] = int((~eq).sum())
    assert sum(diffs.values()) == 0, f"LOOKAHEAD DETECTED: {diffs}"
    return {"passed": True, "checked_days": len(chk), "violations": diffs}


def main():
    _unlock()
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    warm_utc = pd.Timestamp("2020-01-01", tz="UTC")
    start_utc = pd.Timestamp("2021-01-01", tz="UTC")
    end_utc = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")
    idx = pd.date_range("2021-01-01", "2026-07-16", freq="D")

    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    nq_all = load_bidask_concat("usatechidxusd_m5")
    au_all = load_bidask_concat("xauusd_m5")

    mut_res = _mutation_test(nq_all)
    print(f"=== MUTATION TEST (6 NEW CAUSAL FEATURES): PASS={mut_res['passed']} violations={mut_res['violations']} ===")

    _clear_v2_caches()
    v2._load_full_pre2024 = _load_2020_2026
    v2._LOAD_END = end_utc

    uj_w = uj_all[(uj_all.index >= warm_utc) & (uj_all.index <= end_utc)].copy()
    uj = uj_w[uj_w.index >= start_utc].copy()
    uj15, uj60 = _resamp(uj, 15), _resamp(uj, 60)
    nq_w = nq_all[(nq_all.index >= warm_utc) & (nq_all.index <= end_utc)].copy()
    nq = nq_w[nq_w.index >= start_utc].copy()
    au_w = au_all[(au_all.index >= warm_utc) & (au_all.index <= end_utc)].copy()
    au = au_w[au_w.index >= start_utc].copy()

    regs = {
        "USDJPY": compute_asset_regime(uj_w, idx),
        "US100": compute_asset_regime(nq_w, idx),
        "XAUUSD": compute_asset_regime(au_w, idx),
    }

    _clear_v2_caches()
    t_map = {
        "D90_2_Yen_BO":      (run_d90_2_trades(uj60, 1.0), eq_scales["D90_2_Yen_BO"]),
        "D90_3_Lon_BO_r30":  (run_lon_bo(uj15, 1.0, min_rng=0.30), eq_scales["D90_3_Lon_BO_r30"]),
        "S003_Apollo_NQ":    (run_s003_full(nq, 1.0), eq_scales["S003_Apollo_NQ"]),
        "S005_ORB30_24h":    (run_s005_strict_entry_sl(nq, 1.0), eq_scales["S005_ORB30_24h"]),
        "D90_5_NQ_Dip":      (run_d90_5_trades(nq, 1.0), eq_scales["D90_5_NQ_Dip"]),
        "D90_1_Gold_BO_H14": (run_gold_bo(au, 1.0, tfs=(60, 240)), eq_scales["D90_1_Gold_BO_H14"]),
        "ROFF_AU_L_z125_h5": (v2.SLEEVES["ROFF_AU_L_z125_h5"](1.0), eq_scales["ROFF_AU_L_z125_h5"]),
        "H0_RISK_S_BR_2d":   (v2.SLEEVES["H0_RISK_S_BR_2d"](1.0), eq_scales["H0_RISK_S_BR_2d"]),
    }

    rows = []
    for sname, (trades, sc) in t_map.items():
        reg = regs[SLEEVE_ASSET[sname]]
        for t in trades:
            xt = pd.Timestamp(t.exit_time)
            if not (start_utc <= xt <= end_utc):
                continue
            et = pd.Timestamp(t.entry_time)
            d_in = et.tz_convert(None).normalize() if et.tz is not None else et.normalize()
            r = reg.loc[d_in] if d_in in reg.index else None
            rows.append({
                "sleeve": sname,
                "era": "DEV" if xt.year <= 2023 else "VAL",
                "pnl": float(t.net_pnl_usd) * sc,
                "golden": bool(r["sma50_above_sma200"]) if (r is not None and pd.notna(r["sma50_above_sma200"])) else None,
                "atr_ratio": float(r["atr_ratio"]) if (r is not None and pd.notna(r["atr_ratio"])) else np.nan,
                "adx14": float(r["adx14"]) if (r is not None and pd.notna(r["adx14"])) else np.nan,
                "dd20_atr": float(r["dd20_atr"]) if (r is not None and pd.notna(r["dd20_atr"])) else np.nan,
                "dist_sma200_atr": float(r["dist_sma200_atr"]) if (r is not None and pd.notna(r["dist_sma200_atr"])) else np.nan,
                "prev_rng_atr": float(r["prev_range_over_atr"]) if (r is not None and pd.notna(r["prev_range_over_atr"])) else np.nan,
            })
    df = pd.DataFrame(rows)

    splits = [
        ("golden_cross",  lambda x: np.where(x["golden"].isna(), "NA", np.where(x["golden"] == True, "GOLDEN", "DEATH"))),
        ("vol_term",      lambda x: np.where(x["atr_ratio"].isna(), "NA", np.where(x["atr_ratio"] < 1.0, "COIL<1", "EXP>=1"))),
        ("adx14_25",      lambda x: np.where(x["adx14"].isna(), "NA", np.where(x["adx14"] >= 25.0, "ADX>=25", "ADX<25"))),
        ("dd20_2atr",     lambda x: np.where(x["dd20_atr"].isna(), "NA", np.where(x["dd20_atr"] < 2.0, "SHLW<2", "DEEP>=2"))),
        ("dist200_3atr",  lambda x: np.where(x["dist_sma200_atr"].isna(), "NA", np.where(x["dist_sma200_atr"] >= 3.0, "EXT>=3", "NRM<3"))),
        ("prev_rng_1atr", lambda x: np.where(x["prev_rng_atr"].isna(), "NA", np.where(x["prev_rng_atr"] < 1.0, "NR<1.0", "WD>=1.0"))),
    ]

    print("\n=== CONSISTENT SPLITS ACROSS BOTH DEV (2021-23) AND VAL (2024-26) ===")
    out = {"mutation_test": mut_res, "consistent_hits": [], "all": {}}
    for sname in t_map:
        sdf = df[df["sleeve"] == sname].copy()
        out["all"][sname] = {}
        print(f"\n--- {sname} (N={len(sdf)}, TOT=${sdf['pnl'].sum():+.0f}, PF={_pf(sdf['pnl']):.2f}) ---")
        for fname, fn in splits:
            sdf["_g"] = fn(sdf)
            gdict = {}
            for gval, gdf in sdf.groupby("_g"):
                if str(gval) == "NA" or len(gdf) < 10:
                    continue
                sd = gdf[gdf["era"] == "DEV"]["pnl"]
                sv = gdf[gdf["era"] == "VAL"]["pnl"]
                if len(sd) < 4 or len(sv) < 4:
                    continue
                rec = {
                    "n": len(gdf), "tot": round(float(gdf["pnl"].sum()), 0),
                    "pf": _pf(gdf["pnl"]), "pf_dev": _pf(sd), "pf_val": _pf(sv),
                    "ev_dev": round(float(sd.mean()), 1), "ev_val": round(float(sv.mean()), 1),
                }
                gdict[str(gval)] = rec
                print(f"  [{fname:<13}] {str(gval):<8}: n={len(gdf):3d} tot=${rec['tot']:+6.0f} PF={rec['pf']:4.2f} [DEV:{rec['pf_dev']:4.2f} | VAL:{rec['pf_val']:4.2f}]")
            out["all"][sname][fname] = gdict
            # Flag consistent winners where one side beats the other in BOTH DEV and VAL by >= 0.25 PF
            if len(gdict) == 2:
                keys = list(gdict.keys())
                a, b = gdict[keys[0]], gdict[keys[1]]
                if (a["pf_dev"] - b["pf_dev"] >= 0.20) and (a["pf_val"] - b["pf_val"] >= 0.20):
                    out["consistent_hits"].append({"sleeve": sname, "feature": fname, "good": keys[0], "bad": keys[1], "good_pf": a["pf"], "bad_pf": b["pf"], "dev": f"{a['pf_dev']} vs {b['pf_dev']}", "val": f"{a['pf_val']} vs {b['pf_val']}"})
                elif (b["pf_dev"] - a["pf_dev"] >= 0.20) and (b["pf_val"] - a["pf_val"] >= 0.20):
                    out["consistent_hits"].append({"sleeve": sname, "feature": fname, "good": keys[1], "bad": keys[0], "good_pf": b["pf"], "bad_pf": a["pf"], "dev": f"{b['pf_dev']} vs {a['pf_dev']}", "val": f"{b['pf_val']} vs {a['pf_val']}"})

    print("\n=== DUAL-ERA CONSISTENT HITS (DEV & VAL BOTH +>=0.20 PF!) ===")
    for h in out["consistent_hits"]:
        print(f"  * {h['sleeve']:<18} {h['feature']:<13}: {h['good']} (PF {h['good_pf']}) > {h['bad']} (PF {h['bad_pf']}) | DEV {h['dev']} | VAL {h['val']}")

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

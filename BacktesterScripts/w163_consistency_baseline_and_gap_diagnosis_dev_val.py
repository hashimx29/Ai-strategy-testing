"""W163: Consistency & Excess-Shaved Calmar Baseline Diagnosis for CHAMPION_V3
(DEV + VAL ONLY: 2021-Jul 2026; 2018-2020 SEALED).

Defines our pre-registered Consistency Metric Suite:
  - shaved_cal(cap, keep=0.25): for each calendar year (annualized for partial 2026),
      shaved = y if y <= cap else cap + keep * (y - cap)
      shaved_cal = mean(shaved_years) / MaxDD%
  - yr_cv: std(ann_years) / mean(ann_years)   [lower = more consistent]
  - min_yr: minimum full-year return %        [higher = better]
  - med_mo / mean_mo / med_over_mean          [closer to 1.0 = less skewed]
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
from engine.core_engine.risk_engine import RegimeRiskEngine, UnifiedRegimeRiskConfig
from w68_match_s001_s003 import load_bidask_concat
from w72_other6_book_2018_2026 import BASE
from w76_combined_11_book_2018_2026 import _resamp
from w87_cost_avoidance_top5_2021_2026 import run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import eval_window, run_s003_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _unlock
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades
from w106_clean_truth_eng12 import _clear_v2_caches
from w132_u6_final_plateau_and_verify_dev_val import _run_str_yj
from w144_bb_h2_us100_plateau_and_c9_polish_dev_val import _run_bb_custom

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
W133_JSON = REPORTS / "w133_str_yj_xauusd_and_carry_unwind_dev_val.json"
W145_JSON = REPORTS / "w145_bb_mtf_us100_dev_val.json"
OUT_JSON = REPORTS / "w163_consistency_baseline_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def consistency_metrics(s: pd.Series, d0: str = "2021-01-01", d1: str = "2026-07-16", cap20: float = 20.0, cap25: float = 25.0, keep: float = 0.25) -> dict:
    sub = s.loc[d0:d1].fillna(0.0)
    m = eval_window(sub, pd.Timestamp(d0), pd.Timestamp(d1))
    dd = m["dd_pct"]
    yrs = sorted(set(sub.index.year))
    ann_yrs = []
    raw_yrs = {}
    for y in yrs:
        ys = sub[f"{y}-01-01":f"{y}-12-31"]
        r_raw = float(ys.sum()) / BASE * 100.0
        frac = max(len(ys) / 365.25, 0.25)
        r_ann = r_raw / frac if len(ys) < 350 else r_raw
        raw_yrs[str(y)] = round(r_raw, 2)
        ann_yrs.append(r_ann)

    sh20 = [y if y <= cap20 else cap20 + keep * (y - cap20) for y in ann_yrs]
    sh25 = [y if y <= cap25 else cap25 + keep * (y - cap25) for y in ann_yrs]
    mean_y = float(np.mean(ann_yrs))
    std_y = float(np.std(ann_yrs, ddof=1)) if len(ann_yrs) > 1 else 0.0
    cv = std_y / mean_y if mean_y > 1e-9 else 99.0

    ms = (sub.resample("ME").sum() / BASE * 100.0).to_numpy()
    mean_m = float(np.mean(ms))
    med_m = float(np.median(ms))
    return {
        "ret_pct": m["ret_pct"],
        "dd_pct": dd,
        "raw_cal": m["calmar"],
        "shav_cal_20": round(float(np.mean(sh20)) / dd, 2) if dd > 0 else 0.0,
        "shav_cal_25": round(float(np.mean(sh25)) / dd, 2) if dd > 0 else 0.0,
        "shav_ann_20": round(float(np.mean(sh20)), 2),
        "shav_ann_25": round(float(np.mean(sh25)), 2),
        "yr_cv": round(cv, 3),
        "min_yr": round(float(min(ann_yrs)), 2),
        "mean_mo": round(mean_m, 2),
        "med_mo": round(med_m, 2),
        "med_over_mean": round(med_m / mean_m, 2) if mean_m > 1e-9 else 0.0,
        "sharpe": m["sharpe"],
        "pf": m["pf"],
        "grmo_pct": m["gr_mo_pct"],
        "raw_yrs": raw_yrs,
    }


def main():
    _unlock()
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    new_sc = json.loads(W133_JSON.read_text())["new_scales"]
    bb_sc = json.loads(W145_JSON.read_text())["bb_scales"]

    warm_utc = pd.Timestamp("2020-01-01", tz="UTC")
    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    nq_all = load_bidask_concat("usatechidxusd_m5")
    au_all = load_bidask_concat("xauusd_m5")
    uj_w = uj_all[(uj_all.index >= warm_utc) & (uj_all.index <= END)].copy()
    uj = uj_w[uj_w.index >= START].copy()
    uj15, uj120 = _resamp(uj, 15), _resamp(uj, 120)
    nq_w = nq_all[(nq_all.index >= warm_utc) & (nq_all.index <= END)].copy()
    nq = nq_w[nq_w.index >= START].copy()
    au_w = au_all[(au_all.index >= warm_utc) & (au_all.index <= END)].copy()
    au = au_w[au_w.index >= START].copy()
    idx = pd.date_range("2021-01-01", "2026-07-16", freq="D")
    regs = {"USDJPY": compute_asset_regime(uj_w, idx), "US100": compute_asset_regime(nq_w, idx), "XAUUSD": compute_asset_regime(au_w, idx)}
    eng = RegimeRiskEngine(UnifiedRegimeRiskConfig.champion_v3())

    res = {}
    for cm in (1.0, 2.0):
        _clear_v2_caches()
        v2._load_full_pre2024 = _load_2020_2026
        v2._LOAD_END = END
        m10 = {
            "D90_2_Yen_BO":      (run_d90_2_trades(uj120, cm), eq_scales["D90_2_Yen_BO"] * 1.5),
            "D90_3_Lon_BO_r30":  (run_lon_bo(uj15, cm, min_rng=0.30), eq_scales["D90_3_Lon_BO_r30"]),
            "S003_Apollo_NQ":    (run_s003_full(nq, cm), eq_scales["S003_Apollo_NQ"]),
            "D90_5_NQ_Dip":      (run_d90_5_trades(nq, cm), eq_scales["D90_5_NQ_Dip"]),
            "D90_1_Gold_BO_H14": (run_gold_bo(au, cm, tfs=(240,)), eq_scales["D90_1_Gold_BO_H14"] * 1.5),
            "ROFF_AU_L_z125_h5": (v2.SLEEVES["ROFF_AU_L_z125_h5"](cm), eq_scales["ROFF_AU_L_z125_h5"]),
            "H0_RISK_S_BR_2d":   (v2.SLEEVES["H0_RISK_S_BR_2d"](cm), eq_scales["H0_RISK_S_BR_2d"]),
            "STR_YJ_U30_1d":     (_run_str_yj("US30", cm, hold_d=1, use_ny=True), new_sc["STR_YJ_U30_1d"]),
            "BB_H2_US100":       (_run_bb_custom(_resamp(nq, 120), "US100", cm), bb_sc["BB_H2_US100"]),
            "BB_H4_US100":       (_run_bb_custom(_resamp(nq, 240), "US100", cm), bb_sc["BB_H4_US100"]),
        }
        s, df, _ = eng.apply_trades(m10, idx, regs, START, END)
        c = consistency_metrics(s)
        res[f"{cm:.0f}x"] = c
        print(f"\n=== CHAMPION_V3 CONSISTENCY BASELINE @ {cm:.0f}x (2021-Jul 2026) ===")
        print(f"  RawCal={c['raw_cal']:.2f} | ShavCal20={c['shav_cal_20']:.2f} (ann {c['shav_ann_20']:.1f}%) | ShavCal25={c['shav_cal_25']:.2f} (ann {c['shav_ann_25']:.1f}%)")
        print(f"  DD={c['dd_pct']:.1f}% | YrCV={c['yr_cv']:.3f} | MinYr={c['min_yr']:+.1f}% | MedMo={c['med_mo']:+.2f}% / MeanMo={c['mean_mo']:+.2f}% (ratio {c['med_over_mean']:.2f}) | GrMo={c['grmo_pct']:.1f}%")
        print(f"  Yearly: {c['raw_yrs']}")
        if cm == 1.0:
            print("\n  Per-sleeve YEARLY PnL (USD on $10k static):")
            yt = df.groupby(df.index.year).sum().round(0).astype(int)
            print(yt.T.to_string())
            # Identify weakest 15 months
            ms = (s.resample("ME").sum() / BASE * 100.0).sort_values()
            print("\n  Weakest 10 months (%):")
            print(ms.head(10).round(2).to_string())
            res["per_sleeve_yearly_1x"] = yt.to_dict()

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

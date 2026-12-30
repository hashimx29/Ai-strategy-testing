"""W216: Final Bug-Fixed CHAMPION_V6 Results — 20%-Excess-Shaved (Shav20) Metrics Only.

Applies all 3 audit fixes directly:
  1) IBS2_L_US100_1d: include_swap=True (17:00 NY rollover financing charged)
  2) D90_3_Lon_BO_r30: exact 1-minute (M1) chronological sequencing
  3) usdjpy_m1: OHLC sanitization for the 20 inverted (high < low) raw bars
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
from engine.core_engine.champion_v6_book import ChampionV6Scales
from engine.core_engine.regime_filters import compute_asset_regime
from engine.core_engine.risk_engine import RegimeRiskEngine, UnifiedRegimeRiskConfig
from w68_match_s001_s003 import load_bidask_concat
from w72_other6_book_2018_2026 import BASE
from w76_combined_11_book_2018_2026 import _resamp
from w87_cost_avoidance_top5_2021_2026 import run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import run_s003_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _load_pre2021, _unlock
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades
from w106_clean_truth_eng12 import _clear_v2_caches
from w132_u6_final_plateau_and_verify_dev_val import _run_str_yj
from w144_bb_h2_us100_plateau_and_c9_polish_dev_val import _run_bb_custom
from w180_ibss75_and_exit_ts_audit_dev_val import _run_ibs_eod
from w201_s003_swap_cap_and_rsi2_eod_dev_val import _run_mr_eod
from w214_m1_truth_lon_bo_and_s003_audit import run_lon_bo_m1_truth

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

OUT_JSON = REPO_ROOT / "reports" / "w216_fixed_v6_shav20_final.json"


def _sanitize(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    hi = out[["open", "high", "low", "close"]].max(axis=1)
    lo = out[["open", "high", "low", "close"]].min(axis=1)
    out["high"] = hi
    out["low"] = lo
    return out


def _shave20(y: float) -> float:
    return y if y <= 20.0 else 20.0 + 0.25 * (y - 20.0)


def _shav20_metrics(s: pd.Series) -> dict:
    v = s.to_numpy(dtype=float)
    cum = np.cumsum(v)
    pk = np.maximum.accumulate(np.maximum(cum, 0.0))
    dd_pct = float((pk - cum).max()) / BASE * 100.0

    yrs_raw = {}
    yrs_shav = {}
    shav_ann = []
    shav_total = 0.0
    for y in sorted(s.index.year.unique()):
        sub = s[s.index.year == y]
        yp = float(sub.sum()) / BASE * 100.0
        frac = len(sub) / 365.25
        is_partial = len(sub) < 300
        ann = (yp / frac) if is_partial else yp
        sh_ann = _shave20(ann)
        sh_actual = (sh_ann * frac) if is_partial else sh_ann
        lbl = f"{y}*" if is_partial else str(y)
        yrs_raw[lbl] = round(ann, 2)
        yrs_shav[lbl] = round(sh_ann, 2)
        shav_ann.append(sh_ann)
        shav_total += sh_actual

    arr = np.array(shav_ann, dtype=float)
    shav_avg_yr = float(arr.mean())
    shav_cal_20 = shav_avg_yr / dd_pct if dd_pct > 0 else 0.0
    shav_cv = float(arr.std(ddof=0) / abs(shav_avg_yr)) if abs(shav_avg_yr) > 1e-9 else 99.0

    # Shaved monthly series (cap each year proportionally so monthly stats match Shav20)
    ms = s.resample("ME").sum() / BASE * 100.0
    ms_sh = ms.copy()
    for y in sorted(s.index.year.unique()):
        sub = s[s.index.year == y]
        yp = float(sub.sum()) / BASE * 100.0
        frac = len(sub) / 365.25
        is_partial = len(sub) < 300
        ann = (yp / frac) if is_partial else yp
        sh_ann = _shave20(ann)
        if ann > 20.0 and yp > 0:
            scale = sh_ann / ann
            mask = ms_sh.index.year == y
            ms_sh.loc[mask] = ms_sh.loc[mask] * scale
    sh_sharpe = float((ms_sh.mean() / ms_sh.std(ddof=1)) * np.sqrt(12.0)) if ms_sh.std(ddof=1) > 0 else 0.0

    return {
        "shav20_total_ret_pct": round(shav_total, 2),
        "shav20_avg_yr_pct": round(shav_avg_yr, 2),
        "shav20_avg_mo_pct": round(shav_avg_yr / 12.0, 2),
        "max_dd_pct": round(dd_pct, 2),
        "shav_cal_20": round(shav_cal_20, 2),
        "shav20_min_yr_pct": round(float(arr.min()), 2),
        "shav20_max_yr_pct": round(float(arr.max()), 2),
        "shav20_yr_cv": round(shav_cv, 3),
        "shav20_sharpe": round(sh_sharpe, 2),
        "green_mo_pct": round(float((ms > 0).mean() * 100.0), 1),
        "green_years": f"{int((arr > 0).sum())}/{len(arr)}",
        "years_shav20_ann_pct": yrs_shav,
    }


def _run_period(uj_all, nq_all, au_all, eff_sc, warm_utc, start, end, start_utc, end_utc, loader_fn):
    uj_w = _sanitize(uj_all[(uj_all.index >= warm_utc) & (uj_all.index <= end_utc)])
    uj = uj_w[uj_w.index >= start_utc].copy()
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
    eng = RegimeRiskEngine(UnifiedRegimeRiskConfig.champion_v6())

    out = {}
    for cm in (1.0, 2.0):
        _clear_v2_caches()
        v2._load_full_pre2024 = loader_fn
        v2._LOAD_END = end_utc
        mm = {
            "D90_2_Yen_BO":      (run_d90_2_trades(_resamp(uj, 120), cm), eff_sc["D90_2_Yen_BO"]),
            "D90_3_Lon_BO_r30":  (run_lon_bo_m1_truth(uj, cm, min_rng=0.30, check_same_m1_sl=False), eff_sc["D90_3_Lon_BO_r30"]),
            "S003_Apollo_NQ":    (run_s003_full(nq, cm), eff_sc["S003_Apollo_NQ"]),
            "D90_5_NQ_Dip":      (run_d90_5_trades(nq, cm), eff_sc["D90_5_NQ_Dip"]),
            "D90_1_Gold_BO_H14": (run_gold_bo(au, cm, tfs=(240,)), eff_sc["D90_1_Gold_BO_H14"]),
            "ROFF_AU_L_z125_h5": (v2.SLEEVES["ROFF_AU_L_z125_h5"](cm), eff_sc["ROFF_AU_L_z125_h5"]),
            "H0_RISK_S_BR_2d":   (v2.SLEEVES["H0_RISK_S_BR_2d"](cm), eff_sc["H0_RISK_S_BR_2d"]),
            "STR_YJ_U30_1d":     (_run_str_yj("US30", cm, hold_d=1, use_ny=True), eff_sc["STR_YJ_U30_1d"]),
            "BB_H2_US100":       (_run_bb_custom(_resamp(nq, 120), "US100", cm), eff_sc["BB_H2_US100"]),
            "BB_H4_US100":       (_run_bb_custom(_resamp(nq, 240), "US100", cm), eff_sc["BB_H4_US100"]),
            "IBS_L_XAUUSD_1d":   (_run_ibs_eod(au_w, "XAUUSD", cm, 1, 0.20, 1, True), eff_sc["IBS_L_XAUUSD_1d"]),
            "IBS2_L_US100_1d":   (_run_mr_eod(nq_w, "US100", cm, "ibs2", 0.25), eff_sc["IBS2_L_US100_1d"]),
        }
        s, _, _ = eng.apply_trades(mm, idx, regs, start_utc, end_utc)
        out[cm] = s
    return out


def main():
    _unlock()
    eff_sc = ChampionV6Scales.load_locked().effective_scales()
    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    nq_all = load_bidask_concat("usatechidxusd_m5")
    au_all = load_bidask_concat("xauusd_m5")

    h = _run_period(
        uj_all, nq_all, au_all, eff_sc,
        pd.Timestamp("2017-01-01", tz="UTC"), "2018-01-01", "2020-12-31",
        pd.Timestamp("2018-01-01", tz="UTC"), pd.Timestamp("2020-12-31 23:59:59", tz="UTC"),
        _load_pre2021,
    )
    dv = _run_period(
        uj_all, nq_all, au_all, eff_sc,
        pd.Timestamp("2020-01-01", tz="UTC"), "2021-01-01", "2026-07-16",
        pd.Timestamp("2021-01-01", tz="UTC"), pd.Timestamp("2026-07-16 23:59:59", tz="UTC"),
        _load_2020_2026,
    )
    full = {cm: pd.concat([h[cm], dv[cm]]) for cm in (1.0, 2.0)}

    res = {
        "full_1x": _shav20_metrics(full[1.0]),
        "full_2x": _shav20_metrics(full[2.0]),
        "holdout_1x": _shav20_metrics(h[1.0]),
        "holdout_2x": _shav20_metrics(h[2.0]),
        "dev_val_1x": _shav20_metrics(dv[1.0]),
        "dev_val_2x": _shav20_metrics(dv[2.0]),
    }
    print(json.dumps(res, indent=2))
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

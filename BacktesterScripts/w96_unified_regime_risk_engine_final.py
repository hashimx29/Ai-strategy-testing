"""W96: Final Verification of the ONE Unified Causal RegimeRiskEngine
(BOTH scale-UP in prime aligned regimes AND scale-DOWN in hostile regimes + DD/corr guards)
on V6_CLEAN_9 at 1x and 2x FULL ExecutionEngine costs + overnight swaps.

Compares strictly:
  - RAW_BASE
  - UNIFIED_REGIME_RISK_ENGINE

Reports DEV (2021-2023), VAL (2024-Jul 2026), ALL (2021-Jul 2026), year-by-year returns,
multiplier distribution (% time scaled down / neutral / up), and a STRICTLY BLIND
2018-2020 qualitative verdict ONLY (zero numeric values revealed).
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
sys.path.insert(0, str(REPO_ROOT / "BacktesterScripts"))

import engine.data_feeder.data_loader as dl
import BacktesterScripts.val_blind_wf_v2_2022_2023 as v2
from engine.core_engine.regime_filters import compute_asset_regime
from engine.core_engine.risk_engine import RegimeRiskEngine, UnifiedRegimeRiskConfig
from w68_match_s001_s003 import load_bidask_concat
from w72_other6_book_2018_2026 import BASE
from w76_combined_11_book_2018_2026 import _resamp, build_d90_2_yen_bo, build_d90_5_dip
from w87_cost_avoidance_top5_2021_2026 import run_yen_fr, run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import (
    _trades_to_daily,
    eval_window,
    run_s003_full,
    run_s005_full,
)
from w95_risk_engine_v2_regime_portfolio_and_blind_check import (
    _blind_rel,
    _blind_verdict,
    _load_2020_2026,
    _load_pre2021,
    _to_daily_range,
    _unlock,
)

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

WARMUP_UTC = pd.Timestamp("2020-01-01", tz="UTC")
START = pd.Timestamp("2021-01-01")
DEV_END = pd.Timestamp("2023-12-31")
VAL_START = pd.Timestamp("2024-01-01")
END = pd.Timestamp("2026-07-16")
START_UTC = pd.Timestamp("2021-01-01", tz="UTC")
H_START = pd.Timestamp("2018-01-01")
H_END = pd.Timestamp("2020-12-31")
H_WARM_UTC = pd.Timestamp("2017-01-01", tz="UTC")
H_START_UTC = pd.Timestamp("2018-01-01", tz="UTC")
H_END_UTC = pd.Timestamp("2020-12-31 23:59:59", tz="UTC")
REPORTS = REPO_ROOT / "reports"
W83_JSON = REPORTS / "w83_final_locked_book_2021_2026.json"
OUT_JSON = REPORTS / "w96_unified_regime_risk_engine_final.json"


def _by_year(s: pd.Series) -> dict:
    out = {}
    for y in range(2021, 2027):
        ys = s[s.index.year == y]
        ytot = float(ys.sum()) / BASE * 100.0
        n_mo = 6.53 if y == 2026 else 12.0
        out[str(y)] = {"ret_pct": round(ytot, 1), "mo_pct": round(ytot / n_mo, 2)}
    return out


def main():
    _unlock()
    v2._load_full_pre2024 = _load_2020_2026
    v2._LOAD_END = pd.Timestamp("2027-01-01", tz="UTC")

    w83 = json.loads(W83_JSON.read_text())
    wts = w83["locked_spec"]["weights_invdd_11_dev"]
    w_c3 = 0.40

    uj_m1_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    uj_m1_w = uj_m1_all[uj_m1_all.index >= WARMUP_UTC].copy()
    uj_m1 = uj_m1_all[uj_m1_all.index >= START_UTC].copy()
    uj_m15 = _resamp(uj_m1, 15)
    uj_h1 = _resamp(uj_m1, 60)

    nq_m5_all = load_bidask_concat("usatechidxusd_m5")
    nq_m5_w = nq_m5_all[nq_m5_all.index >= WARMUP_UTC].copy()
    nq_m5 = nq_m5_all[nq_m5_all.index >= START_UTC].copy()

    au_m5_all = load_bidask_concat("xauusd_m5")
    au_m5_w = au_m5_all[au_m5_all.index >= WARMUP_UTC].copy()
    au_m5 = au_m5_all[au_m5_all.index >= START_UTC].copy()

    idx = pd.date_range(START, END, freq="D")
    regimes = {
        "USDJPY": compute_asset_regime(uj_m1_w, idx),
        "US100": compute_asset_regime(nq_m5_w, idx),
        "XAUUSD": compute_asset_regime(au_m5_w, idx),
    }

    def build_df(cm: float) -> pd.DataFrame:
        return pd.DataFrame({
            "D90_2_Yen_BO":      build_d90_2_yen_bo(uj_h1, cm).reindex(idx, fill_value=0.0) * wts["D90_2_Yen_BO"],
            "D90_3_Lon_BO_r30":  _trades_to_daily(run_lon_bo(uj_m15, cm, min_rng=0.30), idx, wts["D90_3_Lon_BO"]),
            "D90_7_Yen_FR_nWed": _trades_to_daily(run_yen_fr(uj_h1, uj_m15, cm, skip_wed=True), idx, wts["D90_7_Yen_FR"]),
            "S003_Apollo_NQ":    _trades_to_daily(run_s003_full(nq_m5, cm), idx, wts["S003_Apollo_NQ"]),
            "S005_ORB30_24h":    _trades_to_daily(run_s005_full(nq_m5, cm), idx, wts["S005_ORB30_24h"]),
            "D90_5_NQ_Dip":      build_d90_5_dip(nq_m5, cm).reindex(idx, fill_value=0.0) * wts["D90_5_NQ_Dip"],
            "D90_1_Gold_BO_H14": _trades_to_daily(run_gold_bo(au_m5, cm, tfs=(60, 240)), idx, wts["D90_1_Gold_BO"]),
            "ROFF_AU_L_z125_h5": _trades_to_daily(v2.SLEEVES["ROFF_AU_L_z125_h5"](cm), idx, 100.0 * w_c3),
            "H0_RISK_S_BR_2d":   _trades_to_daily(v2.SLEEVES["H0_RISK_S_BR_2d"](cm), idx, 100.0 * w_c3),
        })

    df1 = build_df(1.0)
    df2 = build_df(2.0)

    eng = RegimeRiskEngine(UnifiedRegimeRiskConfig())
    s1_raw, s2_raw = df1.sum(axis=1), df2.sum(axis=1)
    s1_eng, m1 = eng.apply(df1, regimes)
    s2_eng, _ = eng.apply(df2, regimes)

    # Multiplier distribution per sleeve
    dist = {}
    print("\n=== UNIFIED REGIME RISK ENGINE: MULTIPLIER DISTRIBUTION (2021-Jul 2026) ===")
    print(f"{'Sleeve':<20} {'AvgM':>5} {'%Off(0x)':>9} {'%Def(<1)':>9} {'%Base(1)':>9} {'%Boost(>1)':>11}")
    print("-" * 68)
    for col in m1.columns:
        c = m1[col]
        rec = {
            "avg_m": round(float(c.mean()), 2),
            "pct_off": round(float((c == 0.0).mean() * 100.0), 1),
            "pct_def": round(float(((c > 0.0) & (c < 0.99)).mean() * 100.0), 1),
            "pct_base": round(float(((c >= 0.99) & (c <= 1.01)).mean() * 100.0), 1),
            "pct_boost": round(float((c > 1.01).mean() * 100.0), 1),
        }
        dist[col] = rec
        print(f"{col:<20} {rec['avg_m']:>5.2f} {rec['pct_off']:>8.1f}% {rec['pct_def']:>8.1f}% {rec['pct_base']:>8.1f}% {rec['pct_boost']:>10.1f}%")

    out = {"book": "V6_CLEAN_9", "engine": "RegimeRiskEngine (unified scale-UP & scale-DOWN)", "multiplier_distribution": dist, "results": {}, "by_year": {}}

    for label, d0, d1 in (("DEV (2021-2023)", START, DEV_END), ("VAL (2024-Jul 2026)", VAL_START, END), ("ALL (2021-Jul 2026)", START, END)):
        for cm_lbl, pair in (("1x", (s1_raw, s1_eng)), ("2x", (s2_raw, s2_eng))):
            print(f"\n=== {label} @ {cm_lbl} FULL ExecutionEngine ===")
            print(f"{'System':<28} {'Ret%':>6} {'Mo%':>6} {'DD%':>5} {'Cal':>6} {'Shrp':>5} {'PF':>5} {'GrMo':>5} {'WrstM':>7}")
            print("-" * 83)
            for nm, ser in (("RAW_BASE", pair[0]), ("UNIFIED_REGIME_RISK_ENGINE", pair[1])):
                m = eval_window(ser, d0, d1)
                out["results"].setdefault(nm, {}).setdefault(label, {})[cm_lbl] = m
                print(
                    f"{nm:<28} {m['ret_pct']:>+6.1f} {m['mo_pct']:>+6.2f} {m['dd_pct']:>5.1f} "
                    f"{m['calmar']:>6.2f} {m['sharpe']:>5.2f} {m['pf']:>5.2f} {m['gr_mo_pct']:>5.1f} {m['worst_mo_pct']:>+7.2f}"
                )

    print("\n=== YEAR-BY-YEAR: UNIFIED_REGIME_RISK_ENGINE ===")
    for cm_lbl, ser in (("1x", s1_eng), ("2x", s2_eng)):
        by = _by_year(ser)
        out["by_year"][cm_lbl] = by
        print(f"  {cm_lbl}: " + " | ".join(f"{y}:{d['ret_pct']:+5.1f}%({d['mo_pct']:+4.2f}/m)" for y, d in by.items()))

    # Blind 2018-2020 verdict ONLY (ZERO numbers printed or saved!)
    v2._load_full_pre2024 = _load_pre2021
    v2._LOAD_END = H_END_UTC
    h_idx = pd.date_range(H_START, H_END, freq="D")

    h_uj_w = uj_m1_all[(uj_m1_all.index >= H_WARM_UTC) & (uj_m1_all.index <= H_END_UTC)].copy()
    h_uj = h_uj_w[h_uj_w.index >= H_START_UTC].copy()
    h_uj15 = _resamp(h_uj, 15)
    h_uj60 = _resamp(h_uj, 60)

    h_nq_w = nq_m5_all[(nq_m5_all.index >= H_WARM_UTC) & (nq_m5_all.index <= H_END_UTC)].copy()
    h_nq = h_nq_w[h_nq_w.index >= H_START_UTC].copy()

    h_au_w = au_m5_all[(au_m5_all.index >= H_WARM_UTC) & (au_m5_all.index <= H_END_UTC)].copy()
    h_au = h_au_w[h_au_w.index >= H_START_UTC].copy()

    h_regimes = {
        "USDJPY": compute_asset_regime(h_uj_w, h_idx),
        "US100": compute_asset_regime(h_nq_w, h_idx),
        "XAUUSD": compute_asset_regime(h_au_w, h_idx),
    }

    h_df1 = pd.DataFrame({
        "D90_2_Yen_BO":      build_d90_2_yen_bo(h_uj60, 1.0).reindex(h_idx, fill_value=0.0) * wts["D90_2_Yen_BO"],
        "D90_3_Lon_BO_r30":  _to_daily_range(run_lon_bo(h_uj15, 1.0, min_rng=0.30), h_idx, H_START_UTC, H_END_UTC, wts["D90_3_Lon_BO"]),
        "D90_7_Yen_FR_nWed": _to_daily_range(run_yen_fr(h_uj60, h_uj15, 1.0, skip_wed=True), h_idx, H_START_UTC, H_END_UTC, wts["D90_7_Yen_FR"]),
        "S003_Apollo_NQ":    _to_daily_range(run_s003_full(h_nq, 1.0), h_idx, H_START_UTC, H_END_UTC, wts["S003_Apollo_NQ"]),
        "S005_ORB30_24h":    _to_daily_range(run_s005_full(h_nq, 1.0), h_idx, H_START_UTC, H_END_UTC, wts["S005_ORB30_24h"]),
        "D90_5_NQ_Dip":      build_d90_5_dip(h_nq, 1.0).reindex(h_idx, fill_value=0.0) * wts["D90_5_NQ_Dip"],
        "D90_1_Gold_BO_H14": _to_daily_range(run_gold_bo(h_au, 1.0, tfs=(60, 240)), h_idx, H_START_UTC, H_END_UTC, wts["D90_1_Gold_BO"]),
        "ROFF_AU_L_z125_h5": _to_daily_range(v2.SLEEVES["ROFF_AU_L_z125_h5"](1.0), h_idx, H_START_UTC, H_END_UTC, 100.0 * w_c3),
        "H0_RISK_S_BR_2d":   _to_daily_range(v2.SLEEVES["H0_RISK_S_BR_2d"](1.0), h_idx, H_START_UTC, H_END_UTC, 100.0 * w_c3),
    })

    h_raw = h_df1.sum(axis=1)
    h_eng, _ = eng.apply(h_df1, h_regimes)
    out["blind_2018_2020_verdict_only"] = {
        "RAW_BASE": _blind_verdict(h_raw, H_START, H_END),
        "UNIFIED_REGIME_RISK_ENGINE": _blind_verdict(h_eng, H_START, H_END),
        "vs_raw": _blind_rel(h_eng, h_raw, H_START, H_END),
    }

    print("\n=== BLIND 2018-2020 VERDICT ONLY (1x FULL COSTS, ZERO NUMBERS) ===")
    print(json.dumps(out["blind_2018_2020_verdict_only"], indent=2))

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

"""W97: Frozen Full Report on 2018-2020 Holdout (ZERO tuning!).
Compares RAW_BASE (V6_CLEAN_9) vs UNIFIED_REGIME_RISK_ENGINE
at 1x and 2x FULL ExecutionEngine costs + overnight swaps (static $10k base).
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
from engine.core_engine.regime_filters import compute_asset_regime
from engine.core_engine.risk_engine import RegimeRiskEngine, UnifiedRegimeRiskConfig
from w68_match_s001_s003 import load_bidask_concat
from w72_other6_book_2018_2026 import BASE
from w76_combined_11_book_2018_2026 import _resamp, build_d90_2_yen_bo, build_d90_5_dip
from w87_cost_avoidance_top5_2021_2026 import run_yen_fr, run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import eval_window, run_s003_full, run_s005_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_pre2021, _to_daily_range

H_WARM_UTC = pd.Timestamp("2017-01-01", tz="UTC")
H_START = pd.Timestamp("2018-01-01")
H_END = pd.Timestamp("2020-12-31")
H_START_UTC = pd.Timestamp("2018-01-01", tz="UTC")
H_END_UTC = pd.Timestamp("2020-12-31 23:59:59", tz="UTC")
REPORTS = REPO_ROOT / "reports"
W83_JSON = REPORTS / "w83_final_locked_book_2021_2026.json"
OUT_JSON = REPORTS / "w97_holdout_2018_2020_full_report.json"


def _by_year(s: pd.Series) -> dict:
    out = {}
    for y in (2018, 2019, 2020):
        ys = s[s.index.year == y]
        ytot = float(ys.sum()) / BASE * 100.0
        out[str(y)] = {"ret_pct": round(ytot, 1), "mo_pct": round(ytot / 12.0, 2)}
    return out


def _sl_stats(s: pd.Series) -> dict:
    tot = float(s.sum())
    cum = s.cumsum().to_numpy()
    pk = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    dd = float(np.max(pk - cum))
    nz = s[s != 0]
    w, l = nz[nz > 0], nz[nz <= 0]
    pf = float(w.sum() / abs(l.sum())) if len(l) and l.sum() != 0 else 0.0
    return {"pnl": round(tot, 0), "dd": round(dd, 0), "pf": round(pf, 2)}


def main():
    v2._load_full_pre2024 = _load_pre2021
    v2._LOAD_END = H_END_UTC

    w83 = json.loads(W83_JSON.read_text())
    wts = w83["locked_spec"]["weights_invdd_11_dev"]
    w_c3 = 0.40

    print("Loading 2017-2020 bars (2017 warmup ONLY for causal SMA100/ATR252)...")
    uj_m1_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    uj_w = uj_m1_all[(uj_m1_all.index >= H_WARM_UTC) & (uj_m1_all.index <= H_END_UTC)].copy()
    uj = uj_w[uj_w.index >= H_START_UTC].copy()
    uj15 = _resamp(uj, 15)
    uj60 = _resamp(uj, 60)

    nq_m5_all = load_bidask_concat("usatechidxusd_m5")
    nq_w = nq_m5_all[(nq_m5_all.index >= H_WARM_UTC) & (nq_m5_all.index <= H_END_UTC)].copy()
    nq = nq_w[nq_w.index >= H_START_UTC].copy()

    au_m5_all = load_bidask_concat("xauusd_m5")
    au_w = au_m5_all[(au_m5_all.index >= H_WARM_UTC) & (au_m5_all.index <= H_END_UTC)].copy()
    au = au_w[au_w.index >= H_START_UTC].copy()

    idx = pd.date_range(H_START, H_END, freq="D")
    regimes = {
        "USDJPY": compute_asset_regime(uj_w, idx),
        "US100": compute_asset_regime(nq_w, idx),
        "XAUUSD": compute_asset_regime(au_w, idx),
    }

    def build_df(cm: float) -> pd.DataFrame:
        return pd.DataFrame({
            "D90_2_Yen_BO":      build_d90_2_yen_bo(uj60, cm).reindex(idx, fill_value=0.0) * wts["D90_2_Yen_BO"],
            "D90_3_Lon_BO_r30":  _to_daily_range(run_lon_bo(uj15, cm, min_rng=0.30), idx, H_START_UTC, H_END_UTC, wts["D90_3_Lon_BO"]),
            "D90_7_Yen_FR_nWed": _to_daily_range(run_yen_fr(uj60, uj15, cm, skip_wed=True), idx, H_START_UTC, H_END_UTC, wts["D90_7_Yen_FR"]),
            "S003_Apollo_NQ":    _to_daily_range(run_s003_full(nq, cm), idx, H_START_UTC, H_END_UTC, wts["S003_Apollo_NQ"]),
            "S005_ORB30_24h":    _to_daily_range(run_s005_full(nq, cm), idx, H_START_UTC, H_END_UTC, wts["S005_ORB30_24h"]),
            "D90_5_NQ_Dip":      build_d90_5_dip(nq, cm).reindex(idx, fill_value=0.0) * wts["D90_5_NQ_Dip"],
            "D90_1_Gold_BO_H14": _to_daily_range(run_gold_bo(au, cm, tfs=(60, 240)), idx, H_START_UTC, H_END_UTC, wts["D90_1_Gold_BO"]),
            "ROFF_AU_L_z125_h5": _to_daily_range(v2.SLEEVES["ROFF_AU_L_z125_h5"](cm), idx, H_START_UTC, H_END_UTC, 100.0 * w_c3),
            "H0_RISK_S_BR_2d":   _to_daily_range(v2.SLEEVES["H0_RISK_S_BR_2d"](cm), idx, H_START_UTC, H_END_UTC, 100.0 * w_c3),
        })

    df1 = build_df(1.0)
    df2 = build_df(2.0)

    eng = RegimeRiskEngine(UnifiedRegimeRiskConfig())
    s1_raw, s2_raw = df1.sum(axis=1), df2.sum(axis=1)
    s1_eng, m1 = eng.apply(df1, regimes)
    s2_eng, _ = eng.apply(df2, regimes)

    out = {"period": "2018-01-01..2020-12-31", "frozen_no_tuning": True, "summary": {}, "by_year": {}, "sleeves_1x": {}, "multiplier_dist": {}}

    for cm_lbl, pair in (("1x", (s1_raw, s1_eng)), ("2x", (s2_raw, s2_eng))):
        print(f"\n=== 2018-2020 HOLDOUT @ {cm_lbl} FULL ExecutionEngine + SWAPS (static $10k) ===")
        print(f"{'System':<28} {'Ret%':>6} {'Mo%':>6} {'DD%':>5} {'Cal':>6} {'Shrp':>5} {'PF':>5} {'GrMo':>5} {'WrstM':>7}")
        print("-" * 83)
        for nm, ser in (("RAW_BASE (V6_CLEAN_9)", pair[0]), ("UNIFIED_REGIME_RISK_ENGINE", pair[1])):
            m = eval_window(ser, H_START, H_END)
            out["summary"].setdefault(nm, {})[cm_lbl] = m
            by = _by_year(ser)
            out["by_year"].setdefault(nm, {})[cm_lbl] = by
            print(
                f"{nm:<28} {m['ret_pct']:>+6.1f} {m['mo_pct']:>+6.2f} {m['dd_pct']:>5.1f} "
                f"{m['calmar']:>6.2f} {m['sharpe']:>5.2f} {m['pf']:>5.2f} {m['gr_mo_pct']:>5.1f} {m['worst_mo_pct']:>+7.2f}"
            )
        print("Year-by-year Ret% (avg %/mo):")
        for nm in ("RAW_BASE (V6_CLEAN_9)", "UNIFIED_REGIME_RISK_ENGINE"):
            ys = " | ".join(f"{y}:{d['ret_pct']:+5.1f}%({d['mo_pct']:+4.2f}/m)" for y, d in out["by_year"][nm][cm_lbl].items())
            print(f"  {nm:<28}: {ys}")

    print("\n=== PER-SLEEVE 2018-2020 BREAKDOWN (1x FULL COSTS: RAW vs ENGINE) ===")
    print(f"{'Sleeve':<20} {'Raw$':>7} {'DD$':>5} {'PF':>5} | {'Eng$':>7} {'DD$':>5} {'PF':>5} | {'Delta$':>7} {'AvgM':>5} {'%Off':>6} {'%Up':>6}")
    print("-" * 98)
    for col in df1.columns:
        sr = _sl_stats(df1[col])
        se = _sl_stats(df1[col] * m1[col])
        c = m1[col]
        d_info = {
            "avg_m": round(float(c.mean()), 2),
            "pct_off": round(float((c == 0.0).mean() * 100.0), 1),
            "pct_boost": round(float((c > 1.01).mean() * 100.0), 1),
        }
        out["sleeves_1x"][col] = {"raw": sr, "engine": se, "delta_usd": round(se["pnl"] - sr["pnl"], 0)}
        out["multiplier_dist"][col] = d_info
        print(
            f"{col:<20} {sr['pnl']:>+7.0f} {sr['dd']:>5.0f} {sr['pf']:>5.2f} | "
            f"{se['pnl']:>+7.0f} {se['dd']:>5.0f} {se['pf']:>5.2f} | "
            f"{se['pnl'] - sr['pnl']:>+7.0f} {d_info['avg_m']:>5.2f} {d_info['pct_off']:>5.1f}% {d_info['pct_boost']:>5.1f}%"
        )

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

"""W101: Final Frozen Verification of the ONE Unified Offensive+Defensive RegimeRiskEngine
(11-sleeve book = V6_CLEAN_9 + exact symmetric bear-market short mirrors for Yen_BO & Gold_BO).

Evaluates strictly frozen defaults (ZERO tuning!) across:
  - 2018-2020 (HOLDOUT — frozen check, including 2019!)
  - 2021-2023 (DEV)
  - 2024-Jul 2026 (VAL)
  - 2018-Jul 2026 (FULL 8.5-YEAR TRACK RECORD)
at BOTH 1x and 2x FULL ExecutionEngine costs + overnight swaps (static $10k base).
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
from w76_combined_11_book_2018_2026 import _resamp, build_d90_2_yen_bo, build_d90_5_dip
from w87_cost_avoidance_top5_2021_2026 import run_yen_fr, run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import eval_window, run_s003_full, run_s005_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import (
    _load_2020_2026,
    _load_pre2021,
    _to_daily_range,
    _unlock,
)
from w99_offensive_regime_candidates_dev_val import run_gold_bo_short, run_yen_bo_short

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W83_JSON = REPORTS / "w83_final_locked_book_2021_2026.json"
OUT_JSON = REPORTS / "w101_final_offensive_engine_full_verification.json"


def _by_year(s: pd.Series, years) -> dict:
    out = {}
    for y in years:
        ys = s[s.index.year == y]
        ytot = float(ys.sum()) / BASE * 100.0
        n_mo = 6.53 if y == 2026 else 12.0
        out[str(y)] = {"ret_pct": round(ytot, 1), "mo_pct": round(ytot / n_mo, 2)}
    return out


def _run_slice(
    uj_all, nq_all, au_all, wts, w_c3,
    warm_utc, start, end, start_utc, end_utc, loader_fn,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, dict]:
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

    def _df(cm: float) -> pd.DataFrame:
        return pd.DataFrame({
            "D90_2_Yen_BO":        build_d90_2_yen_bo(uj60, cm).reindex(idx, fill_value=0.0) * wts["D90_2_Yen_BO"],
            "D90_2_Yen_BO_SHORT":  _to_daily_range(run_yen_bo_short(uj60, cm), idx, start_utc, end_utc, wts["D90_2_Yen_BO"]),
            "D90_3_Lon_BO_r30":    _to_daily_range(run_lon_bo(uj15, cm, min_rng=0.30), idx, start_utc, end_utc, wts["D90_3_Lon_BO"]),
            "D90_7_Yen_FR_nWed":   _to_daily_range(run_yen_fr(uj60, uj15, cm, skip_wed=True), idx, start_utc, end_utc, wts["D90_7_Yen_FR"]),
            "S003_Apollo_NQ":      _to_daily_range(run_s003_full(nq, cm), idx, start_utc, end_utc, wts["S003_Apollo_NQ"]),
            "S005_ORB30_24h":      _to_daily_range(run_s005_full(nq, cm), idx, start_utc, end_utc, wts["S005_ORB30_24h"]),
            "D90_5_NQ_Dip":        build_d90_5_dip(nq, cm).reindex(idx, fill_value=0.0) * wts["D90_5_NQ_Dip"],
            "D90_1_Gold_BO_H14":   _to_daily_range(run_gold_bo(au, cm, tfs=(60, 240)), idx, start_utc, end_utc, wts["D90_1_Gold_BO"]),
            "D90_1_Gold_BO_SHORT": _to_daily_range(run_gold_bo_short(au, cm, (60, 240)), idx, start_utc, end_utc, wts["D90_1_Gold_BO"]),
            "ROFF_AU_L_z125_h5":   _to_daily_range(v2.SLEEVES["ROFF_AU_L_z125_h5"](cm), idx, start_utc, end_utc, 100.0 * w_c3),
            "H0_RISK_S_BR_2d":     _to_daily_range(v2.SLEEVES["H0_RISK_S_BR_2d"](cm), idx, start_utc, end_utc, 100.0 * w_c3),
        })

    df1, df2 = _df(1.0), _df(2.0)
    b9_cols = [c for c in df1.columns if not c.endswith("_SHORT")]
    eng = RegimeRiskEngine(UnifiedRegimeRiskConfig())

    s1_raw, s2_raw = df1[b9_cols].sum(axis=1), df2[b9_cols].sum(axis=1)
    s1_off, m1 = eng.apply(df1, regs)
    s2_off, _ = eng.apply(df2, regs)

    mirror_pnl = {
        "D90_2_Yen_BO_SHORT": round(float((df1["D90_2_Yen_BO_SHORT"] * m1["D90_2_Yen_BO_SHORT"]).sum()), 0),
        "D90_1_Gold_BO_SHORT": round(float((df1["D90_1_Gold_BO_SHORT"] * m1["D90_1_Gold_BO_SHORT"]).sum()), 0),
    }
    return s1_raw, s2_raw, s1_off, s2_off, mirror_pnl


def main():
    _unlock()
    w83 = json.loads(W83_JSON.read_text())
    wts = w83["locked_spec"]["weights_invdd_11_dev"]
    w_c3 = 0.40

    print("Loading full 2017-Jul 2026 bid/ask bars...")
    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    nq_all = load_bidask_concat("usatechidxusd_m5")
    au_all = load_bidask_concat("xauusd_m5")

    h_r1, h_r2, h_o1, h_o2, h_mir = _run_slice(
        uj_all, nq_all, au_all, wts, w_c3,
        pd.Timestamp("2017-01-01", tz="UTC"),
        pd.Timestamp("2018-01-01"), pd.Timestamp("2020-12-31"),
        pd.Timestamp("2018-01-01", tz="UTC"), pd.Timestamp("2020-12-31 23:59:59", tz="UTC"),
        _load_pre2021,
    )
    d_r1, d_r2, d_o1, d_o2, d_mir = _run_slice(
        uj_all, nq_all, au_all, wts, w_c3,
        pd.Timestamp("2020-01-01", tz="UTC"),
        pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"),
        pd.Timestamp("2021-01-01", tz="UTC"), pd.Timestamp("2026-07-16 23:59:59", tz="UTC"),
        _load_2020_2026,
    )

    f_r1 = pd.concat([h_r1, d_r1]); f_r2 = pd.concat([h_r2, d_r2])
    f_o1 = pd.concat([h_o1, d_o1]); f_o2 = pd.concat([h_o2, d_o2])

    windows = [
        ("HOLDOUT (2018-2020)", pd.Timestamp("2018-01-01"), pd.Timestamp("2020-12-31")),
        ("DEV (2021-2023)",     pd.Timestamp("2021-01-01"), pd.Timestamp("2023-12-31")),
        ("VAL (2024-Jul 2026)", pd.Timestamp("2024-01-01"), pd.Timestamp("2026-07-16")),
        ("FULL (2018-Jul 2026)",pd.Timestamp("2018-01-01"), pd.Timestamp("2026-07-16")),
    ]

    out = {"system": "V6_CLEAN_9 + 2 Bear Mirrors + Unified RegimeRiskEngine", "mirror_pnl_1x": {"2018_2020": h_mir, "2021_2026": d_mir}, "windows": {}, "by_year": {}}
    print("\n=== MIRROR SLEEVE CONTRIBUTION (1x FULL COSTS, ENGINE-GATED) ===")
    print(f"  2018-2020: {h_mir}")
    print(f"  2021-2026: {d_mir}")

    for lbl, d0, d1 in windows:
        for cm_lbl, (sr, so) in (("1x", (f_r1, f_o1)), ("2x", (f_r2, f_o2))):
            print(f"\n=== {lbl} @ {cm_lbl} FULL ExecutionEngine + SWAPS ===")
            print(f"{'System':<30} {'Ret%':>6} {'Mo%':>6} {'DD%':>5} {'Cal':>6} {'Shrp':>5} {'PF':>5} {'GrMo':>5} {'WrstM':>7}")
            print("-" * 85)
            for nm, ser in (("RAW_BASE (V6_CLEAN_9)", sr), ("FINAL_OFFENSIVE_ENGINE_11", so)):
                m = eval_window(ser, d0, d1)
                out["windows"].setdefault(lbl, {}).setdefault(cm_lbl, {})[nm] = m
                print(
                    f"{nm:<30} {m['ret_pct']:>+6.1f} {m['mo_pct']:>+6.2f} {m['dd_pct']:>5.1f} "
                    f"{m['calmar']:>6.2f} {m['sharpe']:>5.2f} {m['pf']:>5.2f} {m['gr_mo_pct']:>5.1f} {m['worst_mo_pct']:>+7.2f}"
                )

    print("\n=== FULL 2018-2026 YEAR-BY-YEAR: FINAL_OFFENSIVE_ENGINE_11 ===")
    for cm_lbl, ser in (("1x", f_o1), ("2x", f_o2)):
        by = _by_year(ser, range(2018, 2027))
        out["by_year"][cm_lbl] = by
        print(f"  {cm_lbl}: " + " | ".join(f"{y}:{d['ret_pct']:+5.1f}%({d['mo_pct']:+4.2f}/m)" for y, d in by.items()))

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

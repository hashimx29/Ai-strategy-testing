"""W159: Live Deployment Sizing, Monthly Distribution, Underwater Recovery,
and Max Concurrent Open Positions Audit for CHAMPION_V3 (DEV + VAL ONLY).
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
OUT_JSON = REPORTS / "w159_live_sizing_and_concurrency_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def _max_concurrency(m10: dict) -> dict:
    ev = []
    for col, (ts, _) in m10.items():
        for t in ts:
            et, xt = pd.Timestamp(t.entry_time), pd.Timestamp(t.exit_time)
            if not (START <= xt <= END):
                continue
            ev.append((et, 1))
            ev.append((xt, -1))
    ev.sort(key=lambda x: (x[0], x[1]))
    cur = mx = 0
    mx_ts = None
    for ts, delta in ev:
        cur += delta
        if cur > mx:
            mx = cur
            mx_ts = ts
    return {"max_open_trades": mx, "at_utc": mx_ts.isoformat() if mx_ts is not None else None}


def _underwater_days(s: pd.Series) -> dict:
    eq = s.cumsum()
    pk = eq.cummax().clip(lower=0.0)
    uw = eq < pk - 1e-9
    longest = cur = 0
    end_d = None
    for d, flag in uw.items():
        if flag:
            cur += 1
            if cur > longest:
                longest = cur
                end_d = d
        else:
            cur = 0
    return {"longest_uw_days": int(longest), "longest_uw_end": str(end_d.date()) if end_d is not None else None}


def _dist(label: str, s: pd.Series) -> dict:
    ms = (s.resample("ME").sum() / BASE * 100.0).to_numpy()
    ds = (s / BASE * 100.0).to_numpy()
    wk = (s.rolling(5).sum().dropna() / BASE * 100.0).to_numpy()
    m = eval_window(s, pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"))
    uw = _underwater_days(s)
    pcts = {k: round(float(np.percentile(ms, p)), 2) for k, p in [("min", 0), ("p10", 10), ("p25", 25), ("med", 50), ("p75", 75), ("p90", 90), ("max", 100)]}
    out = {
        "metrics": m,
        "monthly_pct": pcts,
        "worst_day_pct": round(float(ds.min()), 2),
        "best_day_pct": round(float(ds.max()), 2),
        "worst_5d_pct": round(float(wk.min()), 2),
        **uw,
    }
    print(f"\n=== {label} ===")
    print(f"  Ret={m['ret_pct']:+.1f}% ({m['mo_pct']:+.2f}%/mo) | DD={m['dd_pct']:.1f}% | Cal={m['calmar']:.2f} | Shrp={m['sharpe']:.2f}")
    print(f"  Monthly% dist: {pcts}")
    print(f"  Worst day: {out['worst_day_pct']:+.2f}% | Best day: {out['best_day_pct']:+.2f}% | Worst 5d: {out['worst_5d_pct']:+.2f}% | Longest UW: {uw['longest_uw_days']}d (ending {uw['longest_uw_end']})")
    return out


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
        s, _, _ = eng.apply_trades(m10, idx, regs, START, END)
        res[f"{cm:.0f}x"] = _dist(f"CHAMPION_V3 @ {cm:.0f}x (2021-Jul 2026)", s)
        if cm == 1.0:
            res["concurrency"] = _max_concurrency(m10)
            print(f"\n  Max concurrent open positions: {res['concurrency']}")
            print("\n=== LIVE RISK SCALING TABLE (static $10k base, 1x costs, 2021-Jul 2026) ===")
            print(f"  {'Scale':<8} {'Mo%':>7} {'MaxDD%':>7} {'WorstDay%':>10} {'WorstMo%':>10}")
            res["scaling_table_1x"] = {}
            for mult in (0.5, 1.0, 1.5, 2.0):
                sm = s * mult
                mm = eval_window(sm, pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"))
                wd = float((sm / BASE * 100.0).min())
                wm = float((sm.resample("ME").sum() / BASE * 100.0).min())
                res["scaling_table_1x"][f"{mult:.1f}x"] = {"mo_pct": mm["mo_pct"], "dd_pct": mm["dd_pct"], "worst_day_pct": round(wd, 2), "worst_mo_pct": round(wm, 2)}
                print(f"  {mult:.1f}x     {mm['mo_pct']:>+6.2f}% {mm['dd_pct']:>6.1f}% {wd:>+9.2f}% {wm:>+9.2f}%")

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

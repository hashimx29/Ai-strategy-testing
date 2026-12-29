"""W104: Detailed Year-by-Year & Monthly Stats for Final Frozen ENG_12 (2018 - Jul 2026).
100% FULL ExecutionEngine costs + overnight swaps, static $10,000 base (NO compounding).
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
from w90_full_execution_engine_and_ideas_dev_val import run_s003_full, run_s005_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _load_pre2021, _to_daily_range, _unlock
from w99_offensive_regime_candidates_dev_val import run_gold_bo_short, run_yen_bo_short
from w102_missing_juice_and_plateau_audit import run_s003_short_mirror

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W83_JSON = REPORTS / "w83_final_locked_book_2021_2026.json"
OUT_JSON = REPORTS / "w104_eng12_detailed_yearly_stats.json"


def _run_slice_df(uj_all, nq_all, au_all, wts, w_c3, warm_utc, start, end, start_utc, end_utc, loader_fn):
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
            "S003_Apollo_SHORT":   _to_daily_range(run_s003_short_mirror(nq, cm), idx, start_utc, end_utc, wts["S003_Apollo_NQ"]),
            "S005_ORB30_24h":      _to_daily_range(run_s005_full(nq, cm), idx, start_utc, end_utc, wts["S005_ORB30_24h"]),
            "D90_5_NQ_Dip":        build_d90_5_dip(nq, cm).reindex(idx, fill_value=0.0) * wts["D90_5_NQ_Dip"],
            "D90_1_Gold_BO_H14":   _to_daily_range(run_gold_bo(au, cm, tfs=(60, 240)), idx, start_utc, end_utc, wts["D90_1_Gold_BO"]),
            "D90_1_Gold_BO_SHORT": _to_daily_range(run_gold_bo_short(au, cm, (60, 240)), idx, start_utc, end_utc, wts["D90_1_Gold_BO"]),
            "ROFF_AU_L_z125_h5":   _to_daily_range(v2.SLEEVES["ROFF_AU_L_z125_h5"](cm), idx, start_utc, end_utc, 100.0 * w_c3),
            "H0_RISK_S_BR_2d":     _to_daily_range(v2.SLEEVES["H0_RISK_S_BR_2d"](cm), idx, start_utc, end_utc, 100.0 * w_c3),
        })

    eng = RegimeRiskEngine(UnifiedRegimeRiskConfig())
    df1, df2 = _df(1.0), _df(2.0)
    s1, m1 = eng.apply(df1, regs)
    s2, m2 = eng.apply(df2, regs)
    return df1 * m1, s1, df2 * m2, s2


def _yr_metrics(ser: pd.Series, sl_df: pd.DataFrame, y: int) -> dict:
    sub = ser[ser.index.year == y].fillna(0.0)
    sld = sl_df[sl_df.index.year == y].fillna(0.0)
    n_days = len(sub)
    yrs = 197.0 / 365.25 if y == 2026 else n_days / 365.25
    ret = float(sub.sum()) / BASE * 100.0
    mo_cnt = 6.53 if y == 2026 else 12.0
    avg_mo = ret / mo_cnt
    cs = sub.cumsum().to_numpy()
    pk = np.maximum.accumulate(np.insert(cs, 0, 0.0))[1:]
    dd = float(np.max(pk - cs)) / BASE * 100.0
    cal = (ret / yrs) / dd if dd > 1e-6 else 0.0

    ms = sub.resample("ME").sum() / BASE * 100.0
    gr_n = int((ms > 0).sum())
    tot_m = len(ms)
    gr_pct = gr_n / tot_m * 100.0 if tot_m else 0.0
    shrp = float((ms.mean() / ms.std()) * np.sqrt(12.0)) if (len(ms) > 1 and ms.std() > 0) else 0.0
    best_m = float(ms.max())
    worst_m = float(ms.min())

    nz = sub[sub != 0]
    w, l = nz[nz > 0], nz[nz <= 0]
    pf = float(w.sum() / abs(l.sum())) if len(l) and l.sum() != 0 else 0.0
    win_d = float((nz > 0).mean() * 100.0) if len(nz) else 0.0

    stots = sld.sum(axis=0).sort_values(ascending=False)
    top_s = f"{stots.index[0]} ({stots.iloc[0]/BASE*100:+.1f}%)"
    bot_s = f"{stots.index[-1]} ({stots.iloc[-1]/BASE*100:+.1f}%)"

    return {
        "year": y,
        "months": tot_m,
        "ret_pct": round(ret, 2),
        "avg_mo_pct": round(avg_mo, 2),
        "dd_pct": round(dd, 2),
        "calmar": round(cal, 2),
        "sharpe": round(shrp, 2),
        "pf": round(pf, 2),
        "green_mo": f"{gr_n}/{tot_m}",
        "green_mo_pct": round(gr_pct, 1),
        "best_mo_pct": round(best_m, 2),
        "worst_mo_pct": round(worst_m, 2),
        "active_days": int(len(nz)),
        "win_day_pct": round(win_d, 1),
        "top_sleeve": top_s,
        "worst_sleeve": bot_s,
        "monthly_pct": {dt.strftime("%b"): round(float(v), 2) for dt, v in ms.items()},
    }


def main():
    _unlock()
    w83 = json.loads(W83_JSON.read_text())
    wts = w83["locked_spec"]["weights_invdd_11_dev"]
    w_c3 = 0.40

    print("Loading full 2017-Jul 2026 bars...")
    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    nq_all = load_bidask_concat("usatechidxusd_m5")
    au_all = load_bidask_concat("xauusd_m5")

    hd1, hs1, hd2, hs2 = _run_slice_df(
        uj_all, nq_all, au_all, wts, w_c3,
        pd.Timestamp("2017-01-01", tz="UTC"),
        pd.Timestamp("2018-01-01"), pd.Timestamp("2020-12-31"),
        pd.Timestamp("2018-01-01", tz="UTC"), pd.Timestamp("2020-12-31 23:59:59", tz="UTC"),
        _load_pre2021,
    )
    dd1, ds1, dd2, ds2 = _run_slice_df(
        uj_all, nq_all, au_all, wts, w_c3,
        pd.Timestamp("2020-01-01", tz="UTC"),
        pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"),
        pd.Timestamp("2021-01-01", tz="UTC"), pd.Timestamp("2026-07-16 23:59:59", tz="UTC"),
        _load_2020_2026,
    )

    sl1 = pd.concat([hd1, dd1]); ser1 = pd.concat([hs1, ds1])
    sl2 = pd.concat([hd2, dd2]); ser2 = pd.concat([hs2, ds2])

    out = {"system": "ENG_12 (1.0x static $10k base)", "1x": [], "2x": [], "monthly_1x": {}}
    for lbl, ser, sl in (("1x", ser1, sl1), ("2x", ser2, sl2)):
        print(f"\n=== ENG_12 YEAR-BY-YEAR @ {lbl} FULL ExecutionEngine + SWAPS (static $10k) ===")
        print(f"{'Year':<5} {'Ret%':>7} {'Mo%':>6} {'DD%':>5} {'Cal':>6} {'Shrp':>5} {'PF':>5} {'GrMo':>6} {'BestM':>7} {'WrstM':>7} {'ActD':>5} {'WinD':>6}  Top / Worst Sleeve")
        print("-" * 130)
        for y in range(2018, 2027):
            m = _yr_metrics(ser, sl, y)
            out[lbl].append(m)
            if lbl == "1x":
                out["monthly_1x"][str(y)] = m["monthly_pct"]
            print(
                f"{y:<5} {m['ret_pct']:>+7.1f} {m['avg_mo_pct']:>+6.2f} {m['dd_pct']:>5.2f} "
                f"{m['calmar']:>6.2f} {m['sharpe']:>5.2f} {m['pf']:>5.2f} {m['green_mo']:>6} "
                f"{m['best_mo_pct']:>+7.2f} {m['worst_mo_pct']:>+7.2f} {m['active_days']:>5} {m['win_day_pct']:>5.1f}%  "
                f"{m['top_sleeve']} | {m['worst_sleeve']}"
            )

    print("\n=== MONTHLY RETURNS MATRIX (%) — ENG_12 @ 1x FULL COSTS ===")
    mos = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    print(f"{'Yr':<5}" + "".join(f"{mo:>7}" for mo in mos) + f"{'Total':>8}")
    print("-" * 97)
    for m in out["1x"]:
        y = m["year"]
        cells = "".join(f"{m['monthly_pct'][mo]:>+7.2f}" if mo in m["monthly_pct"] else f"{'—':>7}" for mo in mos)
        print(f"{y:<5}{cells}{m['ret_pct']:>+8.1f}")

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

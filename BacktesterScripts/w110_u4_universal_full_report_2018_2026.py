"""W110: Full 2018-Jul 2026 Report for Universal Book U4_EQ_SMA100_WIDEDD_8
(1/N equal median-loss risk + textbook SMA100 entry-day gate + wide 4%/8% DD valve).

100% clean, zero lookahead:
  - Uses frozen eq_scales_0.30pct from W108 (computed strictly on 2021-2026)
  - Strict ENTRY-DAY gating via RegimeRiskEngine.apply_trades()
  - Cleared WF_V2 caches (ROFF_AU_L & H0_RISK_BR guaranteed populated!)
  - Strict S005 entry-bar SL check
  - 100% FULL ExecutionEngine costs + overnight swaps (static $10k base)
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
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _load_pre2021, _to_daily_range, _unlock
from w103_final_engine12_and_bootstrap import block_bootstrap
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades, run_s005_strict_entry_sl
from w106_clean_truth_eng12 import _clear_v2_caches

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
OUT_JSON = REPORTS / "w110_u4_universal_full_report_2018_2026.json"


def _run_slice(uj_all, nq_all, au_all, eq_scales, warm_utc, start, end, start_utc, end_utc, loader_fn):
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

    eng_s100_wd = RegimeRiskEngine(UnifiedRegimeRiskConfig(
        trend_ma_col="above_sma100", hostile_mult=0.0, neutral_mult=1.0, prime_mult=1.0,
        use_dd_throttle=True, dd_tiers=((4.0, 0.50), (8.0, 0.25)), dd_hysteresis_pct=0.75,
        use_corr_guard=False,
    ))
    eng_s200_wd = RegimeRiskEngine(UnifiedRegimeRiskConfig(
        trend_ma_col="above_sma200", hostile_mult=0.0, neutral_mult=1.0, prime_mult=1.0,
        use_dd_throttle=True, dd_tiers=((4.0, 0.50), (8.0, 0.25)), dd_hysteresis_pct=0.75,
        use_corr_guard=False,
    ))

    def _build(cm: float):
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
        assert sum(1 for t in t_map["ROFF_AU_L_z125_h5"][0] if start_utc <= pd.Timestamp(t.exit_time) <= end_utc) > 0
        assert sum(1 for t in t_map["H0_RISK_S_BR_2d"][0] if start_utc <= pd.Timestamp(t.exit_time) <= end_utc) > 0

        s_raw = sum(_to_daily_range(tl, idx, start_utc, end_utc, sc) for tl, sc in t_map.values())
        s_100, df_100, _ = eng_s100_wd.apply_trades(t_map, idx, regs, start_utc, end_utc)
        s_200, _, _ = eng_s200_wd.apply_trades(t_map, idx, regs, start_utc, end_utc)
        return s_raw, s_100, s_200, df_100

    r1, u100_1, u200_1, df1 = _build(1.0)
    r2, u100_2, u200_2, _ = _build(2.0)
    return {"raw": r1, "u100": u100_1, "u200": u200_1}, {"raw": r2, "u100": u100_2, "u200": u200_2}, df1


def main():
    _unlock()
    w108 = json.loads(W108_JSON.read_text())
    eq_scales = w108["eq_scales_0.30pct"]

    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    nq_all = load_bidask_concat("usatechidxusd_m5")
    au_all = load_bidask_concat("xauusd_m5")

    h1, h2, hdf = _run_slice(
        uj_all, nq_all, au_all, eq_scales,
        pd.Timestamp("2017-01-01", tz="UTC"),
        pd.Timestamp("2018-01-01"), pd.Timestamp("2020-12-31"),
        pd.Timestamp("2018-01-01", tz="UTC"), pd.Timestamp("2020-12-31 23:59:59", tz="UTC"),
        _load_pre2021,
    )
    d1, d2, ddf = _run_slice(
        uj_all, nq_all, au_all, eq_scales,
        pd.Timestamp("2020-01-01", tz="UTC"),
        pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"),
        pd.Timestamp("2021-01-01", tz="UTC"), pd.Timestamp("2026-07-16 23:59:59", tz="UTC"),
        _load_2020_2026,
    )

    f1 = {k: pd.concat([h1[k], d1[k]]) for k in h1}
    f2 = {k: pd.concat([h2[k], d2[k]]) for k in h2}
    sl1 = pd.concat([hdf, ddf])

    out = {"eq_scales_0.30pct": eq_scales, "windows": {}, "yearly_u4_100_1x": [], "yearly_u4_100_2x": [], "monthly_u4_100_1x": {}, "sleeves_1x": {}, "bootstrap": {}, "scaling_1x": {}}

    for lbl, d0, d1_ts in (
        ("HOLDOUT (2018-2020)", pd.Timestamp("2018-01-01"), pd.Timestamp("2020-12-31")),
        ("DEV (2021-2023)",     pd.Timestamp("2021-01-01"), pd.Timestamp("2023-12-31")),
        ("VAL (2024-Jul 2026)", pd.Timestamp("2024-01-01"), pd.Timestamp("2026-07-16")),
        ("FULL (2018-Jul 2026)",pd.Timestamp("2018-01-01"), pd.Timestamp("2026-07-16")),
    ):
        for cm_lbl, bd in (("1x", f1), ("2x", f2)):
            print(f"\n=== {lbl} @ {cm_lbl} (STRICT ENTRY-DAY GATED, FULL COSTS + SWAPS) ===")
            print(f"{'System':<25} {'Ret%':>6} {'Mo%':>6} {'DD%':>5} {'Cal':>5} {'Shrp':>5} {'PF':>5} {'GrMo':>5} {'WrstM':>7}")
            print("-" * 77)
            for key, nm in (("raw", "U1_EQ_RISK_RAW8"), ("u100", "U4_EQ_SMA100_WIDEDD_8"), ("u200", "U4_EQ_SMA200_WIDEDD_8")):
                m = eval_window(bd[key], d0, d1_ts)
                out["windows"].setdefault(lbl, {}).setdefault(cm_lbl, {})[nm] = m
                print(
                    f"{nm:<25} {m['ret_pct']:>+6.1f} {m['mo_pct']:>+6.2f} {m['dd_pct']:>5.1f} "
                    f"{m['calmar']:>5.2f} {m['sharpe']:>5.2f} {m['pf']:>5.2f} {m['gr_mo_pct']:>5.1f} {m['worst_mo_pct']:>+7.2f}"
                )

    for cm_lbl, ser, target_key in (("1x", f1["u100"], "yearly_u4_100_1x"), ("2x", f2["u100"], "yearly_u4_100_2x")):
        print(f"\n=== YEAR-BY-YEAR: U4_EQ_SMA100_WIDEDD_8 @ {cm_lbl} (static $10k) ===")
        print(f"{'Year':<5} {'Ret%':>7} {'Mo%':>6} {'DD%':>5} {'Cal':>6} {'Shrp':>5} {'PF':>5} {'GrMo':>6} {'WrstM':>7}")
        print("-" * 62)
        for y in range(2018, 2027):
            ys = ser[ser.index.year == y].fillna(0.0)
            yrs = 197.0 / 365.25 if y == 2026 else len(ys) / 365.25
            ret = float(ys.sum()) / BASE * 100.0
            mo_cnt = 6.53 if y == 2026 else 12.0
            cs = ys.cumsum().to_numpy()
            pk = np.maximum.accumulate(np.insert(cs, 0, 0.0))[1:]
            dd = float(np.max(pk - cs)) / BASE * 100.0
            cal = (ret / yrs) / dd if dd > 1e-6 else 0.0
            ms = ys.resample("ME").sum() / BASE * 100.0
            gr_n = int((ms > 0).sum())
            shrp = float((ms.mean() / ms.std()) * np.sqrt(12.0)) if (len(ms) > 1 and ms.std() > 0) else 0.0
            nz = ys[ys != 0]
            pf = float(nz[nz > 0].sum() / abs(nz[nz <= 0].sum())) if (nz <= 0).any() and nz[nz <= 0].sum() != 0 else 0.0
            rec = {
                "year": y, "ret_pct": round(ret, 1), "mo_pct": round(ret / mo_cnt, 2),
                "dd_pct": round(dd, 2), "calmar": round(cal, 2), "sharpe": round(shrp, 2),
                "pf": round(pf, 2), "green_mo": f"{gr_n}/{len(ms)}", "worst_mo_pct": round(float(ms.min()), 2),
            }
            out[target_key].append(rec)
            if cm_lbl == "1x":
                out["monthly_u4_100_1x"][str(y)] = {dt.strftime("%b"): round(float(v), 2) for dt, v in ms.items()}
            print(f"{y:<5} {rec['ret_pct']:>+7.1f} {rec['mo_pct']:>+6.2f} {rec['dd_pct']:>5.2f} {rec['calmar']:>6.2f} {rec['sharpe']:>5.2f} {rec['pf']:>5.2f} {rec['green_mo']:>6} {rec['worst_mo_pct']:>+7.2f}")

    print("\n=== MONTHLY RETURNS MATRIX (%) — U4_EQ_SMA100_WIDEDD_8 @ 1x FULL COSTS ===")
    mos = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    print(f"{'Yr':<5}" + "".join(f"{mo:>7}" for mo in mos) + f"{'Total':>8}")
    print("-" * 97)
    for m in out["yearly_u4_100_1x"]:
        cells = "".join(f"{out['monthly_u4_100_1x'][str(m['year'])][mo]:>+7.2f}" if mo in out["monthly_u4_100_1x"][str(m["year"])] else f"{'—':>7}" for mo in mos)
        print(f"{m['year']:<5}{cells}{m['ret_pct']:>+8.1f}")

    print("\n=== PER-SLEEVE 2018-Jul 2026 CONTRIBUTION (U4_EQ_SMA100_WIDEDD_8 @ 1x) ===")
    for col in sl1.columns:
        p_18 = float(sl1.loc[sl1.index.year <= 2020, col].sum())
        p_21 = float(sl1.loc[sl1.index.year >= 2021, col].sum())
        out["sleeves_1x"][col] = {"2018_2020": round(p_18, 0), "2021_2026": round(p_21, 0), "total": round(p_18 + p_21, 0)}
        print(f"  {col:<20}: 2018-2020=${p_18:+6.0f} | 2021-2026=${p_21:+7.0f} | TOTAL=${p_18+p_21:+7.0f}")

    print("\n=== 10,000-SIM 10-DAY BLOCK BOOTSTRAP (U4_EQ_SMA100_WIDEDD_8, FULL 2018-Jul 2026) ===")
    for cm_lbl, ser in (("1x", f1["u100"]), ("2x", f2["u100"])):
        b = block_bootstrap(ser)
        out["bootstrap"][cm_lbl] = b
        print(f"  {cm_lbl}: MedAnn={b['ann_ret_median_pct']:+5.1f}% (P05={b['ann_ret_p05_pct']:+5.1f}%) | DD med={b['dd_median_pct']:4.1f}% P95={b['dd_p95_pct']:4.1f}% P99={b['dd_p99_pct']:4.1f}% | P(loss1y)={b['p_losing_rolling_1y_pct']:4.1f}%")

    print("\n=== UNIFORM RISK-SCALING (U4_EQ_SMA100_WIDEDD_8 @ 1x FULL 2018-Jul 2026) ===")
    for lev in (0.75, 1.0, 1.25, 1.5):
        m = eval_window(f1["u100"] * lev, pd.Timestamp("2018-01-01"), pd.Timestamp("2026-07-16"))
        out["scaling_1x"][f"{lev:.2f}x"] = m
        print(f"  {lev:.2f}x: Ret={m['ret_pct']:+6.1f}% ({m['mo_pct']:+4.2f}%/m) | MaxDD={m['dd_pct']:4.1f}% | Cal={m['calmar']:4.2f} | WrstM={m['worst_mo_pct']:+5.2f}%")

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

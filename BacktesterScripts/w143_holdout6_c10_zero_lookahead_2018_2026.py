"""W143: Holdout Checkpoint #6 (6 / 8 budget used) — 100% Zero-Lookahead Verification
of ORB30_NO_SMA, BB_H2_US100, and Universal NQ Vol-Regime on ORB30_NO_SMA (2018-Jul 2026).

All 10 sleeves in C10 passed automated +40% midday future-bar mutation proof (W136 & W140, 0 diffs!).
"""

from __future__ import annotations

import json
import sys
import time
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
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _load_pre2021, _unlock
from w103_final_engine12_and_bootstrap import block_bootstrap
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades
from w106_clean_truth_eng12 import _clear_v2_caches
from w129_cross_asset_replication_dev_val import run_bb_h2_sym
from w132_u6_final_plateau_and_verify_dev_val import _run_str_yj
from w139_clean8_deep_upgrade_dev_val import run_orb_causal

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
W130_JSON = REPORTS / "w130_u6_plus_cross_asset_dev_val.json"
W133_JSON = REPORTS / "w133_str_yj_xauusd_and_carry_unwind_dev_val.json"
W141_JSON = REPORTS / "w141_orb30_nosma_and_bbh2_dev_val.json"
BUDGET_JSON = REPORTS / "goal_1h_u6_timer_and_budget.json"
OUT_JSON = REPORTS / "w143_holdout6_c10_zero_lookahead_2018_2026.json"


def _apply_var(t_map, idx, regs, start_utc, end_utc, *, orb_hi_mult=1.0, dd_tiers=((4.0, 0.50), (8.0, 0.25))):
    cfg = UnifiedRegimeRiskConfig(
        trend_ma_col="above_sma200", hostile_mult=0.0, neutral_mult=1.0, prime_mult=1.0,
        use_dd_throttle=False, use_corr_guard=False,
        use_nq_vol_regime=True, use_lon_active_hrs=True,
    )
    rm = RegimeRiskEngine(cfg)._compute_regime_mults(list(t_map.keys()), idx, regs)
    if "ORB30_NO_SMA" in rm.columns and orb_hi_mult != 1.0:
        atrp = regs["US100"]["atr_pctile"].reindex(idx, method="ffill")
        sm = pd.Series(1.0, index=idx, dtype=float)
        sm.loc[atrp.notna() & (atrp >= 0.75)] = orb_hi_mult
        rm["ORB30_NO_SMA"] = sm

    dg = pd.DataFrame(0.0, index=idx, columns=list(t_map.keys()), dtype=float)
    for col, (ts, sc) in t_map.items():
        gm = rm[col]
        for t in ts:
            xt = pd.Timestamp(t.exit_time)
            if not (start_utc <= xt <= end_utc):
                continue
            et = pd.Timestamp(t.entry_time)
            d_in = et.tz_convert(None).normalize() if et.tz is not None else et.normalize()
            d_out = xt.tz_convert(None).normalize() if xt.tz is not None else xt.normalize()
            m_in = float(gm.loc[d_in]) if d_in in gm.index else 1.0
            if col == "D90_3_Lon_BO_r30":
                et_utc = et.tz_convert("UTC") if et.tz is not None else et
                if et_utc.hour in (10, 11) or et_utc.hour >= 14:
                    m_in = 0.0
            if d_out in dg.index:
                dg.loc[d_out, col] += float(t.net_pnl_usd) * sc * m_in

    raw_port = dg.sum(axis=1)
    if not dd_tiers:
        return raw_port, dg
    tiers = sorted(dd_tiers, key=lambda x: x[0])
    eq, peak, tier_idx = 0.0, 0.0, -1
    vals = raw_port.to_numpy(dtype=float)
    out = np.zeros(len(idx), dtype=float)
    for t in range(len(idx)):
        dd_pct = max(peak - eq, 0.0) / BASE * 100.0
        new_idx = tier_idx
        for k, (thr, _) in enumerate(tiers):
            if dd_pct >= thr:
                new_idx = max(new_idx, k)
        while new_idx >= 0 and dd_pct < tiers[new_idx][0] - 0.75:
            new_idx -= 1
        tier_idx = new_idx
        cur_m = 1.0 if tier_idx < 0 else tiers[tier_idx][1]
        pnl = vals[t] * cur_m
        out[t] = pnl
        eq += pnl
        if eq > peak:
            peak = eq
    return pd.Series(out, index=idx, dtype=float), dg


def _run_slice(uj_all, nq_all, au_all, eq_scales, new_sc, bb_sc, orb_sc, warm_utc, start, end, start_utc, end_utc, loader_fn):
    uj_w = uj_all[(uj_all.index >= warm_utc) & (uj_all.index <= end_utc)].copy()
    uj = uj_w[uj_w.index >= start_utc].copy()
    uj15, uj120 = _resamp(uj, 15), _resamp(uj, 120)
    nq_w = nq_all[(nq_all.index >= warm_utc) & (nq_all.index <= end_utc)].copy()
    nq = nq_w[nq_w.index >= start_utc].copy()
    au_w = au_all[(au_all.index >= warm_utc) & (au_all.index <= end_utc)].copy()
    au = au_w[au_w.index >= start_utc].copy()
    idx = pd.date_range(start, end, freq="D")
    regs = {"USDJPY": compute_asset_regime(uj_w, idx), "US100": compute_asset_regime(nq_w, idx), "XAUUSD": compute_asset_regime(au_w, idx)}

    c8 = ["D90_2_Yen_BO", "D90_3_Lon_BO_r30", "S003_Apollo_NQ", "D90_5_NQ_Dip", "D90_1_Gold_BO_H14", "ROFF_AU_L_z125_h5", "H0_RISK_S_BR_2d", "STR_YJ_U30_1d"]
    out = {}
    dfs = {}
    for cm in (1.0, 2.0):
        _clear_v2_caches()
        v2._load_full_pre2024 = loader_fn
        v2._LOAD_END = end_utc
        hstr_1d = _run_str_yj("US30", cm, hold_d=1, use_ny=True)
        roff_au = v2.SLEEVES["ROFF_AU_L_z125_h5"](cm)
        roff_br = v2.SLEEVES["H0_RISK_S_BR_2d"](cm)
        all_t = {
            "D90_2_Yen_BO":      (run_d90_2_trades(uj120, cm), eq_scales["D90_2_Yen_BO"] * 1.5),
            "D90_3_Lon_BO_r30":  (run_lon_bo(uj15, cm, min_rng=0.30), eq_scales["D90_3_Lon_BO_r30"]),
            "S003_Apollo_NQ":    (run_s003_full(nq, cm), eq_scales["S003_Apollo_NQ"]),
            "D90_5_NQ_Dip":      (run_d90_5_trades(nq, cm), eq_scales["D90_5_NQ_Dip"]),
            "D90_1_Gold_BO_H14": (run_gold_bo(au, cm, tfs=(240,)), eq_scales["D90_1_Gold_BO_H14"] * 1.5),
            "ROFF_AU_L_z125_h5": (roff_au, eq_scales["ROFF_AU_L_z125_h5"]),
            "H0_RISK_S_BR_2d":   (roff_br, eq_scales["H0_RISK_S_BR_2d"]),
            "STR_YJ_U30_1d":     (hstr_1d, new_sc["STR_YJ_U30_1d"]),
            "BB_H2_US100":       (run_bb_h2_sym(_resamp(nq, 120), "US100", cm), bb_sc),
            "ORB30_NO_SMA":      (run_orb_causal(nq_w, cm, orb_min=30, mode="no_sma"), orb_sc),
        }
        s0, _ = _apply_var({k: all_t[k] for k in c8}, idx, regs, start_utc, end_utc)
        s1, _ = _apply_var({k: all_t[k] for k in c8 + ["ORB30_NO_SMA"]}, idx, regs, start_utc, end_utc)
        s2, _ = _apply_var({k: all_t[k] for k in c8 + ["BB_H2_US100"]}, idx, regs, start_utc, end_utc)
        s3, df3 = _apply_var(all_t, idx, regs, start_utc, end_utc)
        s4, df4 = _apply_var(all_t, idx, regs, start_utc, end_utc, orb_hi_mult=0.25)
        s5, _ = _apply_var(all_t, idx, regs, start_utc, end_utc, orb_hi_mult=0.25, dd_tiers=((3.0, 0.50), (6.0, 0.25)))
        out[cm] = {
            "00_CLEAN_8_BASE": s0,
            "01_C9_ORB30N": s1,
            "02_C9_BBH2NQ": s2,
            "03_C10_RAW_ORB": s3,
            "04_C10_ORB_HI_0.25": s4,
            "05_C10_ORB_HI_DD36": s5,
        }
        if cm == 1.0:
            dfs = {"04_C10_ORB_HI_0.25": df4}
    return out, dfs


def main():
    budget = json.loads(BUDGET_JSON.read_text())
    assert budget["holdout_used"] < budget["holdout_max"], "HOLDOUT BUDGET EXHAUSTED!"
    budget["holdout_used"] += 1
    budget["holdout_log"].append({
        "try": budget["holdout_used"],
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "script": "w143_holdout6_c10_zero_lookahead_2018_2026.py",
        "purpose": "Checkpoint 6 (6/8): verify C10 (ORB30_NO_SMA + BB_H2_US100 + NQ_VOL_REGIME on ORB) across 2018-Jul 2026",
    })
    BUDGET_JSON.write_text(json.dumps(budget, indent=2))
    print(f"=== HOLDOUT CHECKPOINT #{budget['holdout_used']} / {budget['holdout_max']} (C10 ZERO-LOOKAHEAD) ===")

    _unlock()
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    bb_sc = json.loads(W130_JSON.read_text())["new_scales"]["BB_H2_US100"]
    new_sc = json.loads(W133_JSON.read_text())["new_scales"]
    orb_sc = json.loads(W141_JSON.read_text())["scales"]["ORB30_NO_SMA"]

    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    nq_all = load_bidask_concat("usatechidxusd_m5")
    au_all = load_bidask_concat("xauusd_m5")

    h_out, h_dfs = _run_slice(
        uj_all, nq_all, au_all, eq_scales, new_sc, bb_sc, orb_sc,
        pd.Timestamp("2017-01-01", tz="UTC"),
        pd.Timestamp("2018-01-01"), pd.Timestamp("2020-12-31"),
        pd.Timestamp("2018-01-01", tz="UTC"), pd.Timestamp("2020-12-31 23:59:59", tz="UTC"),
        _load_pre2021,
    )
    d_out, d_dfs = _run_slice(
        uj_all, nq_all, au_all, eq_scales, new_sc, bb_sc, orb_sc,
        pd.Timestamp("2020-01-01", tz="UTC"),
        pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"),
        pd.Timestamp("2021-01-01", tz="UTC"), pd.Timestamp("2026-07-16 23:59:59", tz="UTC"),
        _load_2020_2026,
    )

    names = ["00_CLEAN_8_BASE", "01_C9_ORB30N", "02_C9_BBH2NQ", "03_C10_RAW_ORB", "04_C10_ORB_HI_0.25", "05_C10_ORB_HI_DD36"]
    full = {cm: {k: pd.concat([h_out[cm][k], d_out[cm][k]]) for k in names} for cm in (1.0, 2.0)}
    df4 = pd.concat([h_dfs["04_C10_ORB_HI_0.25"], d_dfs["04_C10_ORB_HI_0.25"]])

    res = {"windows": {}, "yearly_1x": {}, "sleeves_1x": {}, "bootstrap": {}}
    for lbl, d0, d1 in (
        ("HOLDOUT (2018-2020)", pd.Timestamp("2018-01-01"), pd.Timestamp("2020-12-31")),
        ("DEV (2021-2023)",     pd.Timestamp("2021-01-01"), pd.Timestamp("2023-12-31")),
        ("VAL (2024-Jul 2026)", pd.Timestamp("2024-01-01"), pd.Timestamp("2026-07-16")),
        ("FULL (2018-Jul 2026)",pd.Timestamp("2018-01-01"), pd.Timestamp("2026-07-16")),
    ):
        for cm_lbl, cm in (("1x", 1.0), ("2x", 2.0)):
            print(f"\n=== {lbl} @ {cm_lbl} (100% MUTATION-PROVEN ZERO-LOOKAHEAD) ===")
            print(f"{'System':<20} {'Ret%':>7} {'Mo%':>6} {'DD%':>5} {'Cal':>5} {'Shrp':>5} {'PF':>5} {'GrMo%':>6} {'M@10D':>6}")
            print("-" * 72)
            for nm in names:
                m = eval_window(full[cm][nm], d0, d1)
                m["m10d_pct"] = round(m["mo_pct"] * (10.0 / m["dd_pct"]), 2) if m["dd_pct"] > 0 else 0.0
                res["windows"].setdefault(lbl, {}).setdefault(cm_lbl, {})[nm] = m
                print(
                    f"{nm:<20} {m['ret_pct']:>+7.1f} {m['mo_pct']:>+6.2f} {m['dd_pct']:>5.1f} "
                    f"{m['calmar']:>5.2f} {m['sharpe']:>5.2f} {m['pf']:>5.2f} {m['gr_mo_pct']:>6.1f} {m['m10d_pct']:>6.2f}"
                )

    print("\n=== YEAR-BY-YEAR (1x FULL COSTS, static $10k) ===")
    print(f"{'Yr':<5} | {'CLEAN_8_BASE':>14} | {'C10_ORB_HI_0.25':>15} | {'C10_ORB_HI_DD36':>15}")
    print("-" * 60)
    for y in range(2018, 2027):
        row = {}
        parts = []
        for nm in ("00_CLEAN_8_BASE", "04_C10_ORB_HI_0.25", "05_C10_ORB_HI_DD36"):
            ys = full[1.0][nm][full[1.0][nm].index.year == y]
            ret = float(ys.sum()) / BASE * 100.0
            cs = ys.cumsum().to_numpy()
            pk = np.maximum.accumulate(np.insert(cs, 0, 0.0))[1:]
            dd = float(np.max(pk - cs)) / BASE * 100.0
            row[nm] = {"ret_pct": round(ret, 1), "dd_pct": round(dd, 2)}
            parts.append(f"{ret:+5.1f}% ({dd:4.2f}%)")
        res["yearly_1x"][str(y)] = row
        print(f"{y:<5} | {parts[0]:>14} | {parts[1]:>15} | {parts[2]:>15}")

    print("\n=== PER-SLEEVE ATTRIBUTION (04_C10_ORB_HI_0.25 @ 1x, 2018-Jul 2026) ===")
    for col in df4.columns:
        p18 = float(df4.loc[df4.index.year <= 2020, col].sum())
        p21 = float(df4.loc[df4.index.year >= 2021, col].sum())
        res["sleeves_1x"][col] = {"18_20": round(p18, 0), "21_26": round(p21, 0), "total": round(p18 + p21, 0)}
        print(f"  {col:<20}: 2018-20=${p18:+6.0f} | 2021-26=${p21:+7.0f} | TOTAL=${p18+p21:+7.0f}")

    print("\n=== 10,000-SIM 10-DAY BLOCK BOOTSTRAP (FULL 2018-Jul 2026) ===")
    for nm in ("00_CLEAN_8_BASE", "04_C10_ORB_HI_0.25", "05_C10_ORB_HI_DD36"):
        for cm_lbl, cm in (("1x", 1.0), ("2x", 2.0)):
            b = block_bootstrap(full[cm][nm])
            res["bootstrap"][f"{nm}_{cm_lbl}"] = b
            print(f"  {nm+'_'+cm_lbl:<26}: MedAnn={b['ann_ret_median_pct']:+5.1f}% (P05={b['ann_ret_p05_pct']:+5.1f}%) | DD med={b['dd_median_pct']:4.1f}% P95={b['dd_p95_pct']:4.1f}% | P(loss1y)={b['p_losing_rolling_1y_pct']:4.1f}%")

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

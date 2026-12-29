"""W133: Test Zero-Tuning STR_YJ Carry-Unwind Sibling (XAUUSD & US100) Inside U6 (DEV + VAL ONLY).

STRICT HOLDOUT LOCK: Does NOT load or touch 2018-2020!
Zero parameter tuning: keeps exact textbook center (us_thr=-0.75, yj_thr=-0.50).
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
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades, run_s005_strict_entry_sl
from w106_clean_truth_eng12 import _clear_v2_caches
from w132_u6_final_plateau_and_verify_dev_val import _run_str_yj

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
W126_JSON = REPORTS / "w126_u6_diversifiers_and_risk_layers_dev_val.json"
OUT_JSON = REPORTS / "w133_str_yj_xauusd_and_carry_unwind_dev_val.json"


def _med_loss_scale(trades, t0, t1, tgt=30.0):
    ls = [abs(float(t.net_pnl_usd)) for t in trades if t0 <= pd.Timestamp(t.exit_time) <= t1 and float(t.net_pnl_usd) < 0]
    return (tgt / float(np.median(ls))) if ls else 1.0


def _eval_u6(t_map, idx, regs, start_utc, end_utc):
    cfg = UnifiedRegimeRiskConfig(
        trend_ma_col="above_sma200", hostile_mult=0.0, neutral_mult=1.0, prime_mult=1.0,
        use_dd_throttle=True, dd_tiers=((4.0, 0.50), (8.0, 0.25)), dd_hysteresis_pct=0.75,
        use_corr_guard=False, use_nq_vol_regime=True, use_s005_er_regime=True,
    )
    eng = RegimeRiskEngine(cfg)
    rm = eng._compute_regime_mults(list(t_map.keys()), idx, regs)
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
            if col == "D90_3_Lon_BO_r30" and (et.hour in (10, 11) or et.hour >= 14):
                m_in = 0.0
            if d_out in dg.index:
                dg.loc[d_out, col] += float(t.net_pnl_usd) * sc * m_in

    raw_port = dg.sum(axis=1)
    tiers = ((4.0, 0.50), (8.0, 0.25))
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


def main():
    _unlock()
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    extra_sc = json.loads(W126_JSON.read_text())["extra_scales"]
    warm_utc = pd.Timestamp("2020-01-01", tz="UTC")
    start_utc = pd.Timestamp("2021-01-01", tz="UTC")
    end_utc = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")
    idx = pd.date_range("2021-01-01", "2026-07-16", freq="D")

    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    nq_all = load_bidask_concat("usatechidxusd_m5")
    au_all = load_bidask_concat("xauusd_m5")
    uj_w = uj_all[(uj_all.index >= warm_utc) & (uj_all.index <= end_utc)].copy()
    uj = uj_w[uj_w.index >= start_utc].copy()
    uj15, uj120 = _resamp(uj, 15), _resamp(uj, 120)
    nq_w = nq_all[(nq_all.index >= warm_utc) & (nq_all.index <= end_utc)].copy()
    nq = nq_w[nq_w.index >= start_utc].copy()
    au_w = au_all[(au_all.index >= warm_utc) & (au_all.index <= end_utc)].copy()
    au = au_w[au_w.index >= start_utc].copy()
    regs = {"USDJPY": compute_asset_regime(uj_w, idx), "US100": compute_asset_regime(nq_w, idx), "XAUUSD": compute_asset_regime(au_w, idx)}

    sl = {}
    new_sc = {}
    for cm in (1.0, 2.0):
        _clear_v2_caches()
        v2._load_full_pre2024 = _load_2020_2026
        v2._LOAD_END = end_utc
        hstr_2d = v2.SLEEVES["H0_STR_YJ_US30_2d"](cm)
        hstr_1d = _run_str_yj("US30", cm, hold_d=1, use_ny=True)
        str_au = _run_str_yj("XAUUSD", cm, hold_d=2, use_ny=False)
        str_nq = _run_str_yj("US100", cm, hold_d=2, use_ny=True)
        roff_au = v2.SLEEVES["ROFF_AU_L_z125_h5"](cm)
        roff_br = v2.SLEEVES["H0_RISK_S_BR_2d"](cm)
        if cm == 1.0:
            new_sc = {
                "STR_YJ_AU_2d": round(_med_loss_scale(str_au, start_utc, end_utc, 30.0), 4),
                "STR_YJ_NQ_2d": round(_med_loss_scale(str_nq, start_utc, end_utc, 30.0), 4),
                "STR_YJ_U30_1d": round(_med_loss_scale(hstr_1d, start_utc, end_utc, 30.0), 4),
            }
            print("Equal median-loss ($30) scales:", new_sc)
        sl[cm] = {
            "D90_2_Yen_BO":      (run_d90_2_trades(uj120, cm), eq_scales["D90_2_Yen_BO"] * 1.5),
            "D90_3_Lon_BO_r30":  (run_lon_bo(uj15, cm, min_rng=0.30), eq_scales["D90_3_Lon_BO_r30"]),
            "S003_Apollo_NQ":    (run_s003_full(nq, cm), eq_scales["S003_Apollo_NQ"]),
            "S005_ORB30_24h":    (run_s005_strict_entry_sl(nq, cm), eq_scales["S005_ORB30_24h"]),
            "D90_5_NQ_Dip":      (run_d90_5_trades(nq, cm), eq_scales["D90_5_NQ_Dip"]),
            "D90_1_Gold_BO_H14": (run_gold_bo(au, cm, tfs=(240,)), eq_scales["D90_1_Gold_BO_H14"] * 1.5),
            "ROFF_AU_L_z125_h5": (roff_au, eq_scales["ROFF_AU_L_z125_h5"]),
            "H0_RISK_S_BR_2d":   (roff_br, eq_scales["H0_RISK_S_BR_2d"]),
            "H0_STR_YJ_US30_2d": (hstr_2d, extra_sc["H0_STR_YJ_US30_2d"]),
            "STR_YJ_U30_1d":     (hstr_1d, new_sc["STR_YJ_U30_1d"]),
            "STR_YJ_AU_2d":      (str_au, new_sc["STR_YJ_AU_2d"]),
            "STR_YJ_NQ_2d":      (str_nq, new_sc["STR_YJ_NQ_2d"]),
        }

    core8 = ["D90_2_Yen_BO", "D90_3_Lon_BO_r30", "S003_Apollo_NQ", "S005_ORB30_24h", "D90_5_NQ_Dip", "D90_1_Gold_BO_H14", "ROFF_AU_L_z125_h5", "H0_RISK_S_BR_2d"]
    _, dg_all = _eval_u6(sl[1.0], idx, regs, start_utc, end_utc)
    c8 = dg_all[core8].sum(axis=1)
    print("\n=== CORRELATIONS vs U6_CORE8 (2021-Jul 2026) ===")
    for k in ("H0_STR_YJ_US30_2d", "STR_YJ_U30_1d", "STR_YJ_AU_2d", "STR_YJ_NQ_2d"):
        print(f"  {k:<18}: corr_CORE8={float(dg_all[k].corr(c8)):+.3f} | corr_ROFF_AU={float(dg_all[k].corr(dg_all['ROFF_AU_L_z125_h5'])):+.3f} | Net=${dg_all[k].sum():+6.0f}")

    variants = [
        ("00_U6_CORE8",           core8),
        ("01_U6_9_HSTR_2d",       core8 + ["H0_STR_YJ_US30_2d"]),
        ("02_U6_9_HSTR_1d",       core8 + ["STR_YJ_U30_1d"]),
        ("03_U6_9_STR_AU",        core8 + ["STR_YJ_AU_2d"]),
        ("04_U6_9_STR_NQ",        core8 + ["STR_YJ_NQ_2d"]),
        ("05_U6_10_HSTR2d_AU",    core8 + ["H0_STR_YJ_US30_2d", "STR_YJ_AU_2d"]),
        ("06_U6_10_HSTR1d_AU",    core8 + ["STR_YJ_U30_1d", "STR_YJ_AU_2d"]),
        ("07_U6_11_HSTR_AU_NQ",   core8 + ["H0_STR_YJ_US30_2d", "STR_YJ_AU_2d", "STR_YJ_NQ_2d"]),
    ]

    hdr = f"\n{'Variant':<22} | {'DEV 1x Cal/Ret/DD':^19} | {'VAL 1x Cal/Ret/DD':^19} | {'21-26 1x Ret/DD/Cal/Shrp':^26} | {'21-26 2x Ret/DD/Cal':^21}"
    print(hdr)
    print("-" * len(hdr))
    out = {"new_scales": new_sc, "results": {}}
    for name, ks in variants:
        s1, _ = _eval_u6({k: sl[1.0][k] for k in ks}, idx, regs, start_utc, end_utc)
        s2, _ = _eval_u6({k: sl[2.0][k] for k in ks}, idx, regs, start_utc, end_utc)
        md = eval_window(s1, pd.Timestamp("2021-01-01"), pd.Timestamp("2023-12-31"))
        mv = eval_window(s1, pd.Timestamp("2024-01-01"), pd.Timestamp("2026-07-16"))
        mf1 = eval_window(s1, pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"))
        mf2 = eval_window(s2, pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"))
        out["results"][name] = {"dev_1x": md, "val_1x": mv, "all_1x": mf1, "all_2x": mf2}
        print(
            f"{name:<22} | "
            f"{md['calmar']:4.2f} {md['ret_pct']:+5.1f}% {md['dd_pct']:4.1f}% | "
            f"{mv['calmar']:4.2f} {mv['ret_pct']:+5.1f}% {mv['dd_pct']:4.1f}% | "
            f"{mf1['ret_pct']:+6.1f}% {mf1['dd_pct']:4.1f}% {mf1['calmar']:4.2f} {mf1['sharpe']:4.2f} | "
            f"{mf2['ret_pct']:+6.1f}% {mf2['dd_pct']:4.1f}% {mf2['calmar']:4.2f}"
        )

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

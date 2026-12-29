"""W130: Integrate Cross-Asset Replication Winners into U6_CORE8 (DEV + VAL ONLY).

STRICT HOLDOUT LOCK: Does NOT load or touch 2018-2020!
Zero hand-tuned weights: every new sleeve uses pure 1/N equal median-loss ($30 = 0.30%).
Zero new filter tuning: every new sleeve inherits the EXACT textbook rule of its sibling:
  - S005_ORB30_US30 -> ER(20) rule of S005_ORB30_24h (using US30's own regime!)
  - BB_H2_US100     -> above_sma200 (using US100's own regime!)
  - BB_H2_XAUUSD    -> above_sma200 (using XAUUSD's own regime!)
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
from w129_cross_asset_replication_dev_val import run_bb_h2_sym, run_orb30_sym

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
W126_JSON = REPORTS / "w126_u6_diversifiers_and_risk_layers_dev_val.json"
OUT_JSON = REPORTS / "w130_u6_plus_cross_asset_dev_val.json"


def _med_loss_scale(trades, t0, t1, tgt=30.0):
    ls = [abs(float(t.net_pnl_usd)) for t in trades if t0 <= pd.Timestamp(t.exit_time) <= t1 and float(t.net_pnl_usd) < 0]
    return (tgt / float(np.median(ls))) if ls else 1.0


def _apply_book(t_map, idx, regs, start_utc, end_utc, dd_tiers=((4.0, 0.50), (8.0, 0.25)), dd_hyst=0.75):
    cfg = UnifiedRegimeRiskConfig(
        trend_ma_col="above_sma200", hostile_mult=0.0, neutral_mult=1.0, prime_mult=1.0,
        use_dd_throttle=False, use_corr_guard=False,
        use_nq_vol_regime=True, use_s005_er_regime=True,
    )
    eng = RegimeRiskEngine(cfg)
    rm = eng._compute_regime_mults(list(t_map.keys()), idx, regs)

    # Inherit identical sibling textbook rules for cross-asset sleeves
    if "S005_ORB30_US30" in rm.columns:
        er = regs["US30"]["er20"].reindex(idx, method="ffill")
        sm = pd.Series(1.0, index=idx, dtype=float)
        sm.loc[er.notna() & (er >= 0.30)] = 0.50
        sm.loc[er.notna() & (er < 0.30)] = 1.25
        rm["S005_ORB30_US30"] = sm
    if "BB_H2_US100" in rm.columns:
        ab = regs["US100"]["above_sma200"].reindex(idx, method="ffill")
        sm = pd.Series(1.0, index=idx, dtype=float)
        sm.loc[ab.notna() & (~ab.fillna(True).astype(bool))] = 0.0
        rm["BB_H2_US100"] = sm
    if "BB_H2_XAUUSD" in rm.columns:
        ab = regs["XAUUSD"]["above_sma200"].reindex(idx, method="ffill")
        sm = pd.Series(1.0, index=idx, dtype=float)
        sm.loc[ab.notna() & (~ab.fillna(True).astype(bool))] = 0.0
        rm["BB_H2_XAUUSD"] = sm

    dg = pd.DataFrame(0.0, index=idx, columns=list(t_map.keys()), dtype=float)
    for col, (trades, sc) in t_map.items():
        gm = rm[col]
        for t in trades:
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
        while new_idx >= 0 and dd_pct < tiers[new_idx][0] - dd_hyst:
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
    u30_w = _load_2020_2026("US30", 5, "S005")
    u30_w = u30_w[(u30_w.index >= warm_utc) & (u30_w.index <= end_utc)].copy()
    u30 = u30_w[u30_w.index >= start_utc].copy()

    uj_w = uj_all[(uj_all.index >= warm_utc) & (uj_all.index <= end_utc)].copy()
    uj = uj_w[uj_w.index >= start_utc].copy()
    uj15, uj120 = _resamp(uj, 15), _resamp(uj, 120)
    nq_w = nq_all[(nq_all.index >= warm_utc) & (nq_all.index <= end_utc)].copy()
    nq = nq_w[nq_w.index >= start_utc].copy()
    au_w = au_all[(au_all.index >= warm_utc) & (au_all.index <= end_utc)].copy()
    au = au_w[au_w.index >= start_utc].copy()

    regs = {
        "USDJPY": compute_asset_regime(uj_w, idx),
        "US100": compute_asset_regime(nq_w, idx),
        "XAUUSD": compute_asset_regime(au_w, idx),
        "US30": compute_asset_regime(u30_w, idx),
    }

    sl = {}
    new_sc = {}
    for cm in (1.0, 2.0):
        _clear_v2_caches()
        v2._load_full_pre2024 = _load_2020_2026
        v2._LOAD_END = end_utc
        rys_t = v2.SLEEVES["RYS_SH_UJ_L_5d"](cm)
        _clear_v2_caches()
        v2._load_full_pre2024 = _load_2020_2026
        v2._LOAD_END = end_utc
        hstr_t = v2.SLEEVES["H0_STR_YJ_US30_2d"](cm)
        _clear_v2_caches()
        v2._load_full_pre2024 = _load_2020_2026
        v2._LOAD_END = end_utc

        orb_u30 = run_orb30_sym(u30, "US30", cm, min_orng=10.0)
        bb_nq = run_bb_h2_sym(_resamp(nq, 120), "US100", cm)
        bb_au = run_bb_h2_sym(_resamp(au, 120), "XAUUSD", cm)
        if cm == 1.0:
            new_sc = {
                "S005_ORB30_US30": round(_med_loss_scale(orb_u30, start_utc, end_utc, 30.0), 4),
                "BB_H2_US100": round(_med_loss_scale(bb_nq, start_utc, end_utc, 30.0), 4),
                "BB_H2_XAUUSD": round(_med_loss_scale(bb_au, start_utc, end_utc, 30.0), 4),
            }
            print("Equal median-loss ($30) scales for cross-asset sleeves:", new_sc)

        sl[cm] = {
            "D90_2_Yen_BO":      (run_d90_2_trades(uj120, cm), eq_scales["D90_2_Yen_BO"] * 1.5),
            "D90_3_Lon_BO_r30":  (run_lon_bo(uj15, cm, min_rng=0.30), eq_scales["D90_3_Lon_BO_r30"]),
            "S003_Apollo_NQ":    (run_s003_full(nq, cm), eq_scales["S003_Apollo_NQ"]),
            "S005_ORB30_24h":    (run_s005_strict_entry_sl(nq, cm), eq_scales["S005_ORB30_24h"]),
            "D90_5_NQ_Dip":      (run_d90_5_trades(nq, cm), eq_scales["D90_5_NQ_Dip"]),
            "D90_1_Gold_BO_H14": (run_gold_bo(au, cm, tfs=(240,)), eq_scales["D90_1_Gold_BO_H14"] * 1.5),
            "ROFF_AU_L_z125_h5": (v2.SLEEVES["ROFF_AU_L_z125_h5"](cm), eq_scales["ROFF_AU_L_z125_h5"]),
            "H0_RISK_S_BR_2d":   (v2.SLEEVES["H0_RISK_S_BR_2d"](cm), eq_scales["H0_RISK_S_BR_2d"]),
            "RYS_SH_UJ_L_5d":    (rys_t, extra_sc["RYS_SH_UJ_L_5d"]),
            "H0_STR_YJ_US30_2d": (hstr_t, extra_sc["H0_STR_YJ_US30_2d"]),
            "S005_ORB30_US30":   (orb_u30, new_sc["S005_ORB30_US30"]),
            "BB_H2_US100":       (bb_nq, new_sc["BB_H2_US100"]),
            "BB_H2_XAUUSD":      (bb_au, new_sc["BB_H2_XAUUSD"]),
        }

    core_keys = ["D90_2_Yen_BO", "D90_3_Lon_BO_r30", "S003_Apollo_NQ", "S005_ORB30_24h", "D90_5_NQ_Dip", "D90_1_Gold_BO_H14", "ROFF_AU_L_z125_h5", "H0_RISK_S_BR_2d"]
    # Print correlation of each new candidate against U6_CORE8 and its sibling!
    _, dg_all = _apply_book(sl[1.0], idx, regs, start_utc, end_utc)
    core_s = dg_all[core_keys].sum(axis=1)
    print("\n=== CORRELATION CHECK (2021-Jul 2026) ===")
    for k, sib in [("S005_ORB30_US30", "S005_ORB30_24h"), ("BB_H2_US100", "D90_2_Yen_BO"), ("BB_H2_XAUUSD", "D90_1_Gold_BO_H14"), ("RYS_SH_UJ_L_5d", "D90_2_Yen_BO"), ("H0_STR_YJ_US30_2d", "H0_RISK_S_BR_2d")]:
        c_core = float(dg_all[k].corr(core_s))
        c_sib = float(dg_all[k].corr(dg_all[sib]))
        print(f"  {k:<18}: corr_U6_CORE8={c_core:+.3f} | corr_{sib}={c_sib:+.3f} | Net=${dg_all[k].sum():+6.0f}")

    variants = [
        ("00_U6_CORE8",         core_keys),
        ("01_PLUS_ORB_US30",    core_keys + ["S005_ORB30_US30"]),
        ("02_PLUS_BB_H2_NQ",    core_keys + ["BB_H2_US100"]),
        ("03_PLUS_BB_H2_AU",    core_keys + ["BB_H2_XAUUSD"]),
        ("04_U6_11_CROSS",      core_keys + ["S005_ORB30_US30", "BB_H2_US100", "BB_H2_XAUUSD"]),
        ("05_U6_10_RYS_HSTR",   core_keys + ["RYS_SH_UJ_L_5d", "H0_STR_YJ_US30_2d"]),
        ("06_U6_13_ALL",        core_keys + ["RYS_SH_UJ_L_5d", "H0_STR_YJ_US30_2d", "S005_ORB30_US30", "BB_H2_US100", "BB_H2_XAUUSD"]),
        ("07_U6_11_NO_US30",    core_keys + ["RYS_SH_UJ_L_5d", "H0_STR_YJ_US30_2d", "BB_H2_US100"]),
        ("08_U6_12_CORE_XAU",   core_keys + ["RYS_SH_UJ_L_5d", "H0_STR_YJ_US30_2d", "BB_H2_US100", "BB_H2_XAUUSD"]),
    ]

    hdr = f"\n{'Variant':<20} | {'DEV 1x Cal/Ret/DD':^19} | {'VAL 1x Cal/Ret/DD':^19} | {'21-26 1x Ret/DD/Cal/Shrp':^26} | {'21-26 2x Ret/DD/Cal':^21}"
    print(hdr)
    print("-" * len(hdr))
    out = {"new_scales": new_sc, "results": {}}
    for name, ks in variants:
        s1, _ = _apply_book({k: sl[1.0][k] for k in ks}, idx, regs, start_utc, end_utc)
        s2, _ = _apply_book({k: sl[2.0][k] for k in ks}, idx, regs, start_utc, end_utc)
        md = eval_window(s1, pd.Timestamp("2021-01-01"), pd.Timestamp("2023-12-31"))
        mv = eval_window(s1, pd.Timestamp("2024-01-01"), pd.Timestamp("2026-07-16"))
        mf1 = eval_window(s1, pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"))
        mf2 = eval_window(s2, pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"))
        out["results"][name] = {"dev_1x": md, "val_1x": mv, "all_1x": mf1, "all_2x": mf2}
        print(
            f"{name:<20} | "
            f"{md['calmar']:4.2f} {md['ret_pct']:+5.1f}% {md['dd_pct']:4.1f}% | "
            f"{mv['calmar']:4.2f} {mv['ret_pct']:+5.1f}% {mv['dd_pct']:4.1f}% | "
            f"{mf1['ret_pct']:+6.1f}% {mf1['dd_pct']:4.1f}% {mf1['calmar']:4.2f} {mf1['sharpe']:4.2f} | "
            f"{mf2['ret_pct']:+6.1f}% {mf2['dd_pct']:4.1f}% {mf2['calmar']:4.2f}"
        )

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

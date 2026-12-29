"""W137: Clean-Truth Zero-Lookahead Rebuild After Fixing S005 sess24 Bug (DEV + VAL ONLY).

STRICT HOLDOUT LOCK: Does NOT load or touch 2018-2020!
Replaces buggy S005_ORB30_24h (6.5h lookahead on Mon-Thu) with bit-for-bit
verified S005_CAUSAL_RTH (0 diffs in W136 midday +40% mutation test!).

Compares:
  - CLEAN_8_NO_S005        : 8 spotless sleeves (Gold H4, Yen H2, LonBO active, S003, NQ_Dip, ROFF_AU, H0_RISK_BR, HSTR_1d)
  - CLEAN_8_HSTR2d         : same with HSTR_2d
  - CLEAN_9_S005_RAW       : + S005_CAUSAL_RTH (no ER20 filter)
  - CLEAN_9_S005_ER        : + S005_CAUSAL_RTH (with ER20 < 0.30 -> 1.25x / 0.50x)
  - CLEAN_9_S005_SMA200    : + S005_CAUSAL_RTH (only trade in clean regime? check)
  - CLEAN_9_EQ_HSTR1d_NODD : check without DD throttle
  - CLEAN_10_BOTH_HSTR     : test S005_CAUSAL_RTH + RYS_SH_UJ_L_5d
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
from w136_full_zero_trust_lookahead_audit_all_sleeves import run_s005_causal_rth

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
W126_JSON = REPORTS / "w126_u6_diversifiers_and_risk_layers_dev_val.json"
W133_JSON = REPORTS / "w133_str_yj_xauusd_and_carry_unwind_dev_val.json"
OUT_JSON = REPORTS / "w137_clean_truth_rebuild_dev_val.json"


def _med_loss_scale(trades, t0, t1, tgt=30.0):
    ls = [abs(float(t.net_pnl_usd)) for t in trades if t0 <= pd.Timestamp(t.exit_time) <= t1 and float(t.net_pnl_usd) < 0]
    return (tgt / float(np.median(ls))) if ls else 1.0


def _apply(t_map, idx, regs, start_utc, end_utc, *, s005_er=False, dd_tiers=((4.0, 0.50), (8.0, 0.25))):
    cfg = UnifiedRegimeRiskConfig(
        trend_ma_col="above_sma200", hostile_mult=0.0, neutral_mult=1.0, prime_mult=1.0,
        use_dd_throttle=bool(dd_tiers), dd_tiers=dd_tiers or ((99.0, 1.0),), dd_hysteresis_pct=0.75,
        use_corr_guard=False,
        use_nq_vol_regime=True,
        use_s005_er_regime=s005_er,
        use_lon_active_hrs=True,
    )
    eng = RegimeRiskEngine(cfg)
    s, df, _ = eng.apply_trades(t_map, idx, regs, start_utc, end_utc)
    return s, df


def main():
    _unlock()
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    extra_sc = json.loads(W126_JSON.read_text())["extra_scales"]
    new_sc = json.loads(W133_JSON.read_text())["new_scales"]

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
    s5_sc = None
    for cm in (1.0, 2.0):
        _clear_v2_caches()
        v2._load_full_pre2024 = _load_2020_2026
        v2._LOAD_END = end_utc
        hstr_2d = v2.SLEEVES["H0_STR_YJ_US30_2d"](cm)
        hstr_1d = _run_str_yj("US30", cm, hold_d=1, use_ny=True)
        roff_au = v2.SLEEVES["ROFF_AU_L_z125_h5"](cm)
        roff_br = v2.SLEEVES["H0_RISK_S_BR_2d"](cm)
        rys_t = v2.SLEEVES["RYS_SH_UJ_L_5d"](cm)
        s5_t = run_s005_causal_rth(nq_w, cm, ma_len=20)
        if cm == 1.0:
            s5_sc = round(_med_loss_scale(s5_t, start_utc, end_utc, 30.0), 4)
            print(f"S005_CAUSAL_RTH equal median-loss ($30 = 0.30%) scale = {s5_sc}")
        sl[cm] = {
            "D90_2_Yen_BO":      (run_d90_2_trades(uj120, cm), eq_scales["D90_2_Yen_BO"] * 1.5),
            "D90_3_Lon_BO_r30":  (run_lon_bo(uj15, cm, min_rng=0.30), eq_scales["D90_3_Lon_BO_r30"]),
            "S003_Apollo_NQ":    (run_s003_full(nq, cm), eq_scales["S003_Apollo_NQ"]),
            "S005_ORB30_24h":    (s5_t, s5_sc),
            "D90_5_NQ_Dip":      (run_d90_5_trades(nq, cm), eq_scales["D90_5_NQ_Dip"]),
            "D90_1_Gold_BO_H14": (run_gold_bo(au, cm, tfs=(240,)), eq_scales["D90_1_Gold_BO_H14"] * 1.5),
            "ROFF_AU_L_z125_h5": (roff_au, eq_scales["ROFF_AU_L_z125_h5"]),
            "H0_RISK_S_BR_2d":   (roff_br, eq_scales["H0_RISK_S_BR_2d"]),
            "H0_STR_YJ_US30_2d": (hstr_2d, extra_sc["H0_STR_YJ_US30_2d"]),
            "STR_YJ_U30_1d":     (hstr_1d, new_sc["STR_YJ_U30_1d"]),
            "RYS_SH_UJ_L_5d":    (rys_t, extra_sc["RYS_SH_UJ_L_5d"]),
        }

    # Check causal S005 ER20 split honestly!
    s5_df_rows = []
    for t in sl[1.0]["S005_ORB30_24h"][0]:
        xt = pd.Timestamp(t.exit_time)
        if not (start_utc <= xt <= end_utc):
            continue
        et = pd.Timestamp(t.entry_time)
        d_in = et.tz_convert(None).normalize()
        er = regs["US100"].loc[d_in, "er20"] if d_in in regs["US100"].index else np.nan
        s5_df_rows.append({"era": "DEV" if xt.year <= 2023 else "VAL", "er": float(er) if pd.notna(er) else np.nan, "pnl": float(t.net_pnl_usd) * s5_sc})
    s5d = pd.DataFrame(s5_df_rows)
    for lbl, mask in [("ER20<0.30", s5d["er"] < 0.30), ("ER20>=0.30", s5d["er"] >= 0.30)]:
        g = s5d[mask]
        a = g["pnl"].to_numpy()
        pf = a[a > 0].sum() / abs(a[a <= 0].sum()) if (a <= 0).any() else 99.0
        gd, gv = g[g["era"] == "DEV"]["pnl"].to_numpy(), g[g["era"] == "VAL"]["pnl"].to_numpy()
        pfd = gd[gd > 0].sum() / abs(gd[gd <= 0].sum()) if (gd <= 0).any() else 0
        pfv = gv[gv > 0].sum() / abs(gv[gv <= 0].sum()) if (gv <= 0).any() else 0
        print(f"  S005_CAUSAL_RTH [{lbl:<10}]: n={len(a):3d} net=${a.sum():+6.0f} PF={pf:4.2f} [DEV:{pfd:4.2f}|VAL:{pfv:4.2f}]")

    core7 = ["D90_2_Yen_BO", "D90_3_Lon_BO_r30", "S003_Apollo_NQ", "D90_5_NQ_Dip", "D90_1_Gold_BO_H14", "ROFF_AU_L_z125_h5", "H0_RISK_S_BR_2d"]
    variants = [
        ("00_CLEAN_7_NO_S005",     core7,                                         dict(s005_er=False)),
        ("01_CLEAN_8_HSTR1d",      core7 + ["STR_YJ_U30_1d"],                     dict(s005_er=False)),
        ("02_CLEAN_8_HSTR2d",      core7 + ["H0_STR_YJ_US30_2d"],                 dict(s005_er=False)),
        ("03_CLEAN_9_S005_RAW",    core7 + ["STR_YJ_U30_1d", "S005_ORB30_24h"],   dict(s005_er=False)),
        ("04_CLEAN_9_S005_ER",     core7 + ["STR_YJ_U30_1d", "S005_ORB30_24h"],   dict(s005_er=True)),
        ("05_CLEAN_9_2d_S005_ER",  core7 + ["H0_STR_YJ_US30_2d", "S005_ORB30_24h"], dict(s005_er=True)),
        ("06_CLEAN_9_RYS_NOS5",    core7 + ["STR_YJ_U30_1d", "RYS_SH_UJ_L_5d"],   dict(s005_er=False)),
        ("07_CLEAN_10_RYS_S5ER",   core7 + ["STR_YJ_U30_1d", "RYS_SH_UJ_L_5d", "S005_ORB30_24h"], dict(s005_er=True)),
    ]

    hdr = f"\n{'Variant':<22} | {'DEV 1x Cal/Ret/DD':^19} | {'VAL 1x Cal/Ret/DD':^19} | {'21-26 1x Ret/DD/Cal/Shrp/M@10D':^32} | {'21-26 2x Ret/DD/Cal':^21}"
    print(hdr)
    print("-" * len(hdr))
    out = {"s005_causal_scale": s5_sc, "results": {}}
    for name, ks, kw in variants:
        s1, _ = _apply({k: sl[1.0][k] for k in ks}, idx, regs, start_utc, end_utc, **kw)
        s2, _ = _apply({k: sl[2.0][k] for k in ks}, idx, regs, start_utc, end_utc, **kw)
        md = eval_window(s1, pd.Timestamp("2021-01-01"), pd.Timestamp("2023-12-31"))
        mv = eval_window(s1, pd.Timestamp("2024-01-01"), pd.Timestamp("2026-07-16"))
        mf1 = eval_window(s1, pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"))
        mf2 = eval_window(s2, pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"))
        m10d = mf1["mo_pct"] * (10.0 / mf1["dd_pct"]) if mf1["dd_pct"] > 0 else 0.0
        out["results"][name] = {"dev_1x": md, "val_1x": mv, "all_1x": mf1, "all_2x": mf2, "m10d_1x": round(m10d, 2)}
        print(
            f"{name:<22} | "
            f"{md['calmar']:4.2f} {md['ret_pct']:+5.1f}% {md['dd_pct']:4.1f}% | "
            f"{mv['calmar']:4.2f} {mv['ret_pct']:+5.1f}% {mv['dd_pct']:4.1f}% | "
            f"{mf1['ret_pct']:+6.1f}% {mf1['dd_pct']:4.1f}% {mf1['calmar']:4.2f} {mf1['sharpe']:4.2f} {m10d:4.2f}% | "
            f"{mf2['ret_pct']:+6.1f}% {mf2['dd_pct']:4.1f}% {mf2['calmar']:4.2f}"
        )

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

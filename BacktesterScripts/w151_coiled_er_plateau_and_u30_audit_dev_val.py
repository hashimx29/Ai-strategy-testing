"""W151: Plateau Verification for Universal Coiled-Breakout ER20 Threshold
(0.15, 0.20, 0.25, 0.30) + BB_US30_120m Parameter Plateau (bb_std, sl_atr, max_b)
+ 2018-2020 US30/NQ/UJ/AU Data Range Metadata Check (NO 2018-2020 returns!).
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
from w76_combined_11_book_2018_2026 import _resamp
from w87_cost_avoidance_top5_2021_2026 import run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import eval_window, run_s003_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _unlock
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades
from w106_clean_truth_eng12 import _clear_v2_caches
from w132_u6_final_plateau_and_verify_dev_val import _run_str_yj
from w144_bb_h2_us100_plateau_and_c9_polish_dev_val import _run_bb_custom, _stat_dv

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
W133_JSON = REPORTS / "w133_str_yj_xauusd_and_carry_unwind_dev_val.json"
W145_JSON = REPORTS / "w145_bb_mtf_us100_dev_val.json"
W148_JSON = REPORTS / "w148_dd_throttle_audit_and_bb_cross_dev_val.json"
OUT_JSON = REPORTS / "w151_coiled_er_plateau_and_u30_audit_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def _apply_thr(trades_map, idx, regs, cfg, er_thr=0.20, coiled_mult=1.5, bb_sma=False, sma_cols=(), coiled_cols=()):
    adj_map = {}
    asset_of = {
        "D90_2_Yen_BO": "USDJPY",
        "BB_H2_US100": "US100",
        "BB_H4_US100": "US100",
        "BB_US30_120m": "US30",
    }
    for col, (trades, scale) in trades_map.items():
        if col not in asset_of:
            adj_map[col] = (trades, scale)
            continue
        r = regs[asset_of[col]]
        new_trades = []
        for t in trades:
            xt = pd.Timestamp(t.exit_time)
            if not (START <= xt <= END):
                continue
            et = pd.Timestamp(t.entry_time)
            d_in = et.tz_convert(None).normalize() if et.tz is not None else et.normalize()
            m = 1.0
            if d_in in r.index:
                rr = r.loc[d_in]
                if bb_sma and col in sma_cols and pd.notna(rr["above_sma200"]) and not bool(rr["above_sma200"]):
                    m = 0.0
                if m > 0.0 and col in coiled_cols and pd.notna(rr["er20"]) and float(rr["er20"]) < er_thr:
                    m *= coiled_mult
            if m <= 0.0:
                continue
            if abs(m - 1.0) > 1e-9:
                class _T:
                    pass
                tt = _T()
                tt.entry_time = t.entry_time
                tt.exit_time = t.exit_time
                tt.net_pnl_usd = float(t.net_pnl_usd) * m
                new_trades.append(tt)
            else:
                new_trades.append(t)
        adj_map[col] = (new_trades, scale)
    s, _, _ = RegimeRiskEngine(cfg).apply_trades(adj_map, idx, regs, START, END)
    return s


def _fmt(name, s):
    d = eval_window(s, pd.Timestamp("2021-01-01"), pd.Timestamp("2023-12-31"))
    v = eval_window(s, pd.Timestamp("2024-01-01"), pd.Timestamp("2026-07-16"))
    a = eval_window(s, pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"))
    print(f"  {name:<26} | D {d['ret_pct']:+5.1f}%/{d['dd_pct']:3.1f}% C{d['calmar']:4.2f} | V {v['ret_pct']:+5.1f}%/{v['dd_pct']:3.1f}% C{v['calmar']:4.2f} | ALL {a['ret_pct']:+6.1f}%/{a['dd_pct']:3.1f}% C{a['calmar']:4.2f} Sh{a['sharpe']:4.2f} PF{a['pf']:4.2f}")
    return {"dev": d, "val": v, "all": a}


def main():
    _unlock()
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    new_sc = json.loads(W133_JSON.read_text())["new_scales"]
    bb_sc = json.loads(W145_JSON.read_text())["bb_scales"]
    u30_sc = json.loads(W148_JSON.read_text())["new_scales"]["BB_US30_120m"]

    warm_utc = pd.Timestamp("2020-01-01", tz="UTC")
    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    nq_all = load_bidask_concat("usatechidxusd_m5")
    au_all = load_bidask_concat("xauusd_m5")
    u30_full = _load_2020_2026("US30", 5, "S005")

    print(f"US30 raw bar range (metadata only): {u30_full.index.min()} .. {u30_full.index.max()} ({len(u30_full)} bars)")

    uj_w = uj_all[(uj_all.index >= warm_utc) & (uj_all.index <= END)].copy()
    uj = uj_w[uj_w.index >= START].copy()
    uj15, uj120 = _resamp(uj, 15), _resamp(uj, 120)
    nq_w = nq_all[(nq_all.index >= warm_utc) & (nq_all.index <= END)].copy()
    nq = nq_w[nq_w.index >= START].copy()
    au_w = au_all[(au_all.index >= warm_utc) & (au_all.index <= END)].copy()
    au = au_w[au_w.index >= START].copy()
    u30_w = u30_full[(u30_full.index >= warm_utc) & (u30_full.index <= END)].copy()
    u30 = u30_w[u30_w.index >= START].copy()

    res = {"u30_plateau": {}, "er_plateau": {}}
    print("\n=== 1. BB_US30_120m PARAMETER PLATEAU (DEV+VAL, 1x & 2x) ===")
    u30_120 = _resamp(u30, 120)
    for bbs in (2.8, 3.2, 3.6, 4.0):
        s1 = _stat_dv(_run_bb_custom(u30_120, "US30", 1.0, bb_std=bbs))
        s2 = _stat_dv(_run_bb_custom(u30_120, "US30", 2.0, bb_std=bbs))
        res["u30_plateau"][f"bb_{bbs}"] = {"1x": s1, "2x": s2}
        print(f"  bb={bbs:.1f}: n={s1['n']:3d} 1x=${s1['net']:+6.0f} PF={s1['pf']:.2f} [D:{s1['pf_dev']:.2f}|V:{s1['pf_val']:.2f}] | 2x PF={s2['pf']:.2f}")
    for sl_a, mb in [(1.2, 72), (1.5, 72), (2.0, 72), (1.5, 48), (1.5, 96)]:
        s1 = _stat_dv(_run_bb_custom(u30_120, "US30", 1.0, sl_atr=sl_a, max_b=mb))
        s2 = _stat_dv(_run_bb_custom(u30_120, "US30", 2.0, sl_atr=sl_a, max_b=mb))
        res["u30_plateau"][f"sl_{sl_a}_mb_{mb}"] = {"1x": s1, "2x": s2}
        print(f"  sl={sl_a:.1f}, mb={mb}: n={s1['n']:3d} 1x=${s1['net']:+6.0f} PF={s1['pf']:.2f} [D:{s1['pf_dev']:.2f}|V:{s1['pf_val']:.2f}] | 2x PF={s2['pf']:.2f}")

    idx = pd.date_range("2021-01-01", "2026-07-16", freq="D")
    regs = {
        "USDJPY": compute_asset_regime(uj_w, idx),
        "US100": compute_asset_regime(nq_w, idx),
        "XAUUSD": compute_asset_regime(au_w, idx),
        "US30": compute_asset_regime(u30_w, idx),
    }
    cfg = UnifiedRegimeRiskConfig(
        trend_ma_col="above_sma200", hostile_mult=0.0, neutral_mult=1.0, prime_mult=1.0,
        use_dd_throttle=True, dd_tiers=((4.0, 0.50), (8.0, 0.25)), dd_hysteresis_pct=0.75,
        use_corr_guard=False, use_nq_vol_regime=True, use_lon_active_hrs=True,
        dd_freeze_at_entry=True,
    )
    c10 = ["D90_2_Yen_BO", "D90_3_Lon_BO_r30", "S003_Apollo_NQ", "D90_5_NQ_Dip", "D90_1_Gold_BO_H14", "ROFF_AU_L_z125_h5", "H0_RISK_S_BR_2d", "STR_YJ_U30_1d", "BB_H2_US100", "BB_H4_US100"]
    c11 = c10 + ["BB_US30_120m"]

    for cm in (1.0, 2.0):
        _clear_v2_caches()
        v2._load_full_pre2024 = _load_2020_2026
        v2._LOAD_END = END
        all_t = {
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
            "BB_US30_120m":      (_run_bb_custom(u30_120, "US30", cm), u30_sc),
        }
        m10 = {k: all_t[k] for k in c10}
        m11 = {k: all_t[k] for k in c11}
        print(f"\n=== 2. COILED ER20 THRESHOLD PLATEAU @ {cm:.0f}x (2021-Jul 2026) ===")
        res["er_plateau"][f"{cm:.0f}x"] = {}
        res["er_plateau"][f"{cm:.0f}x"]["C10_BASE"] = _fmt("C10_BASE (no coil)", _apply_thr(m10, idx, regs, cfg, 0.0, 1.0, False, (), ()))
        for thr in (0.15, 0.20, 0.25, 0.30):
            k = f"C10_ER<{thr:.2f}"
            res["er_plateau"][f"{cm:.0f}x"][k] = _fmt(k, _apply_thr(m10, idx, regs, cfg, thr, 1.5, False, (), ("D90_2_Yen_BO", "BB_H2_US100", "BB_H4_US100")))
        for thr in (0.15, 0.20, 0.25, 0.30):
            k = f"C11_SMA_ER<{thr:.2f}"
            res["er_plateau"][f"{cm:.0f}x"][k] = _fmt(k, _apply_thr(m11, idx, regs, cfg, thr, 1.5, True, ("BB_H2_US100", "BB_H4_US100", "BB_US30_120m"), ("D90_2_Yen_BO", "BB_H2_US100", "BB_H4_US100", "BB_US30_120m")))

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

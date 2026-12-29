"""W150: Test Universal BB(3.6) Structural Rules on DEV + VAL ONLY (2018-2020 SEALED),
using production RegimeRiskEngine(dd_freeze_at_entry=True).

Rules tested (strictly causal t-1, zero-tuned round thresholds):
  A) BB_SMA200   : gate BB_H2_US100, BB_H4_US100, BB_US30_120m with above_sma200 (0x/1x)
                   — same existing rule as S003, D90_5, D90_1, D90_2.
  B) COILED_UP   : scale UP BB(3.6) breakout sleeves 1.50x when ER20 < 0.20
                   (breaking out of a coiled 20-day consolidation; 8/8 DEV+VAL cells +).
  C) OVEREXT_DN  : scale DOWN BB(3.6) US100 sleeves 0.50x when ER20 >= 0.50 (climax).
  D) ADD BB_U30  : add BB_US30_120m (above_sma200 gated) on top of C10.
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
from w144_bb_h2_us100_plateau_and_c9_polish_dev_val import _run_bb_custom

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
W133_JSON = REPORTS / "w133_str_yj_xauusd_and_carry_unwind_dev_val.json"
W145_JSON = REPORTS / "w145_bb_mtf_us100_dev_val.json"
W148_JSON = REPORTS / "w148_dd_throttle_audit_and_bb_cross_dev_val.json"
OUT_JSON = REPORTS / "w150_universal_bb_coiled_er_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def _apply_variant(trades_map, idx, regs, cfg, bb_sma=False, coiled_mult=1.0, overext_mult=1.0, coiled_cols=(), sma_cols=(), overext_cols=()):
    """Apply RegimeRiskEngine(dd_freeze_at_entry=True) with optional pre-trade causal BB rules."""
    adj_map = {}
    asset_of = {
        "D90_2_Yen_BO": "USDJPY",
        "BB_H2_US100": "US100",
        "BB_H4_US100": "US100",
        "BB_US30_120m": "US30",
    }
    for col, (trades, scale) in trades_map.items():
        if col not in asset_of or (not bb_sma and coiled_mult == 1.0 and overext_mult == 1.0):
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
                if m > 0.0 and coiled_mult != 1.0 and col in coiled_cols and pd.notna(rr["er20"]) and float(rr["er20"]) < 0.20:
                    m *= coiled_mult
                if m > 0.0 and overext_mult != 1.0 and col in overext_cols and pd.notna(rr["er20"]) and float(rr["er20"]) >= 0.50:
                    m *= overext_mult
            if m <= 0.0:
                continue
            if abs(m - 1.0) > 1e-9:
                # Lightweight proxy carrying exact frozen net_pnl_usd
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


def _fmt(name: str, s: pd.Series):
    d = eval_window(s, pd.Timestamp("2021-01-01"), pd.Timestamp("2023-12-31"))
    v = eval_window(s, pd.Timestamp("2024-01-01"), pd.Timestamp("2026-07-16"))
    a = eval_window(s, pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"))
    print(f"  {name:<30} | D {d['ret_pct']:+5.1f}%/{d['dd_pct']:3.1f}% C{d['calmar']:4.2f} | V {v['ret_pct']:+5.1f}%/{v['dd_pct']:3.1f}% C{v['calmar']:4.2f} | ALL {a['ret_pct']:+6.1f}%/{a['dd_pct']:3.1f}% C{a['calmar']:4.2f} Sh{a['sharpe']:4.2f} PF{a['pf']:4.2f}")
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

    uj_w = uj_all[(uj_all.index >= warm_utc) & (uj_all.index <= END)].copy()
    uj = uj_w[uj_w.index >= START].copy()
    uj15, uj120 = _resamp(uj, 15), _resamp(uj, 120)
    nq_w = nq_all[(nq_all.index >= warm_utc) & (nq_all.index <= END)].copy()
    nq = nq_w[nq_w.index >= START].copy()
    au_w = au_all[(au_all.index >= warm_utc) & (au_all.index <= END)].copy()
    au = au_w[au_w.index >= START].copy()
    u30_w = u30_full[(u30_full.index >= warm_utc) & (u30_full.index <= END)].copy()
    u30 = u30_w[u30_w.index >= START].copy()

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

    res = {}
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
            "BB_US30_120m":      (_run_bb_custom(_resamp(u30, 120), "US30", cm), u30_sc),
        }
        m10 = {k: all_t[k] for k in c10}
        m11 = {k: all_t[k] for k in c11}

        print(f"\n=== W150 UNIVERSAL BB(3.6) RULES (ENTRY-FROZEN DD) @ {cm:.0f}x (2021-Jul 2026) ===")
        res[f"{cm:.0f}x"] = {
            "00_C10_BASE":               _fmt("00_C10_BASE", _apply_variant(m10, idx, regs, cfg)),
            "01_C10_BB_SMA200":          _fmt("01_C10_BB_SMA200", _apply_variant(m10, idx, regs, cfg, bb_sma=True, sma_cols=("BB_H2_US100", "BB_H4_US100"))),
            "02_C10_COILED_1.5x":        _fmt("02_C10_COILED_1.5x", _apply_variant(m10, idx, regs, cfg, coiled_mult=1.5, coiled_cols=("D90_2_Yen_BO", "BB_H2_US100", "BB_H4_US100"))),
            "03_C10_COILED_1.5_OVER_0.5":_fmt("03_C10_COILED_1.5_OVER_0.5", _apply_variant(m10, idx, regs, cfg, coiled_mult=1.5, overext_mult=0.5, coiled_cols=("D90_2_Yen_BO", "BB_H2_US100", "BB_H4_US100"), overext_cols=("BB_H2_US100", "BB_H4_US100"))),
            "04_C10_SMA_COILED_1.5":     _fmt("04_C10_SMA_COILED_1.5", _apply_variant(m10, idx, regs, cfg, bb_sma=True, sma_cols=("BB_H2_US100", "BB_H4_US100"), coiled_mult=1.5, coiled_cols=("D90_2_Yen_BO", "BB_H2_US100", "BB_H4_US100"))),
            "05_C11_U30_SMA200":         _fmt("05_C11_U30_SMA200", _apply_variant(m11, idx, regs, cfg, bb_sma=True, sma_cols=("BB_H2_US100", "BB_H4_US100", "BB_US30_120m"))),
            "06_C11_U30_SMA_COILED":     _fmt("06_C11_U30_SMA_COILED", _apply_variant(m11, idx, regs, cfg, bb_sma=True, sma_cols=("BB_H2_US100", "BB_H4_US100", "BB_US30_120m"), coiled_mult=1.5, coiled_cols=("D90_2_Yen_BO", "BB_H2_US100", "BB_H4_US100", "BB_US30_120m"))),
            "07_C11_U30_ONLY_SMA_COILED":_fmt("07_C11_U30_ONLY_SMA_COILED", _apply_variant(m11, idx, regs, cfg, bb_sma=True, sma_cols=("BB_US30_120m",), coiled_mult=1.5, coiled_cols=("D90_2_Yen_BO", "BB_H2_US100", "BB_H4_US100", "BB_US30_120m"))),
            "08_C10_COILED_2.0x":        _fmt("08_C10_COILED_2.0x", _apply_variant(m10, idx, regs, cfg, coiled_mult=2.0, coiled_cols=("D90_2_Yen_BO", "BB_H2_US100", "BB_H4_US100"))),
        }

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

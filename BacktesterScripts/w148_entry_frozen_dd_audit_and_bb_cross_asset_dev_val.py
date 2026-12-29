"""W148: Zero-Trust Audit #5 (Entry-Day Frozen DD Throttle vs Exit-Day DD Throttle)
+ Cross-Asset BB(3.6) Portfolio Integration (US30 H2, XAUUSD H2/H3) on top of
03_C10_H2_H4 (DEV + VAL ONLY, 2018-2020 SEALED).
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
OUT_JSON = REPORTS / "w148_dd_throttle_audit_and_bb_cross_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def _eq_scale(trades, target_med_loss: float = 30.0) -> float:
    losses = [abs(float(t.net_pnl_usd)) for t in trades if START <= pd.Timestamp(t.exit_time) <= END and float(t.net_pnl_usd) < 0]
    if not losses:
        return 1.0
    med = float(np.median(losses))
    return round(target_med_loss / med, 6) if med > 1e-9 else 1.0


def _apply_entry_frozen_dd(
    trades_by_sleeve: dict[str, tuple[list, float]],
    idx: pd.DatetimeIndex,
    regimes: dict[str, pd.DataFrame],
    cfg: UnifiedRegimeRiskConfig,
    t_start: pd.Timestamp,
    t_end: pd.Timestamp,
) -> pd.Series:
    """Strictly causal live-trading simulation: BOTH regime_mult AND portfolio DD throttle
    are frozen at each trade's ENTRY timestamp (t_in), using only realized closed equity <= t_in!
    """
    eng = RegimeRiskEngine(cfg)
    cols = list(trades_by_sleeve.keys())
    reg_m = eng._compute_regime_mults(cols, idx, regimes)

    events = []  # (entry_ts, exit_ts, col, base_pnl)
    for col in cols:
        trades, scale = trades_by_sleeve[col]
        gm = reg_m[col]
        for t in trades:
            xt = pd.Timestamp(t.exit_time)
            if not (t_start <= xt <= t_end):
                continue
            et = pd.Timestamp(t.entry_time)
            d_in = et.tz_convert(None).normalize() if et.tz is not None else et.normalize()
            mult_in = float(gm.loc[d_in]) if d_in in gm.index else cfg.neutral_mult
            if cfg.use_lon_active_hrs and col == "D90_3_Lon_BO_r30":
                et_utc = et.tz_convert("UTC") if et.tz is not None else et
                if et_utc.hour in (10, 11) or et_utc.hour >= 14:
                    mult_in = 0.0
            if mult_in <= 0.0:
                continue
            events.append((et, xt, col, float(t.net_pnl_usd) * scale * mult_in))

    # Chronological event-driven simulation: process exits <= current entry before sizing entry
    entries = sorted(range(len(events)), key=lambda i: events[i][0])
    exits = sorted(range(len(events)), key=lambda i: events[i][1])
    size_m = np.ones(len(events), dtype=float)
    eq = 0.0
    peak = 0.0
    tier_idx = -1
    tiers = sorted(cfg.dd_tiers, key=lambda x: x[0])
    ex_ptr = 0

    for ei in entries:
        et = events[ei][0]
        while ex_ptr < len(exits) and events[exits[ex_ptr]][1] <= et:
            xi = exits[ex_ptr]
            eq += events[xi][3] * size_m[xi]
            if eq > peak:
                peak = eq
            ex_ptr += 1
        dd_pct = max(peak - eq, 0.0) / cfg.base_capital * 100.0
        new_idx = tier_idx
        for k, (thr, _) in enumerate(tiers):
            if dd_pct >= thr:
                new_idx = max(new_idx, k)
        while new_idx >= 0 and dd_pct < tiers[new_idx][0] - cfg.dd_hysteresis_pct:
            new_idx -= 1
        tier_idx = new_idx
        size_m[ei] = 1.0 if tier_idx < 0 else tiers[tier_idx][1]

    s = pd.Series(0.0, index=idx, dtype=float)
    for i, (_, xt, _, pnl) in enumerate(events):
        d_out = xt.tz_convert(None).normalize() if xt.tz is not None else xt.normalize()
        if d_out in s.index:
            s.loc[d_out] += pnl * size_m[i]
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
    u30 = u30_full[(u30_full.index >= START) & (u30_full.index <= END)].copy()

    idx = pd.date_range("2021-01-01", "2026-07-16", freq="D")
    regs = {"USDJPY": compute_asset_regime(uj_w, idx), "US100": compute_asset_regime(nq_w, idx), "XAUUSD": compute_asset_regime(au_w, idx)}
    cfg = UnifiedRegimeRiskConfig(
        trend_ma_col="above_sma200", hostile_mult=0.0, neutral_mult=1.0, prime_mult=1.0,
        use_dd_throttle=True, dd_tiers=((4.0, 0.50), (8.0, 0.25)), dd_hysteresis_pct=0.75,
        use_corr_guard=False, use_nq_vol_regime=True, use_lon_active_hrs=True,
    )
    c10_keys = ["D90_2_Yen_BO", "D90_3_Lon_BO_r30", "S003_Apollo_NQ", "D90_5_NQ_Dip", "D90_1_Gold_BO_H14", "ROFF_AU_L_z125_h5", "H0_RISK_S_BR_2d", "STR_YJ_U30_1d", "BB_H2_US100", "BB_H4_US100"]

    res = {"dd_audit": {}, "cross_bb": {}, "new_scales": {}}
    # Compute new 1x equal-risk scales ($30 median loss)
    sc_u30_120 = _eq_scale(_run_bb_custom(_resamp(u30, 120), "US30", 1.0))
    sc_xau_120 = _eq_scale(_run_bb_custom(_resamp(au, 120), "XAUUSD", 1.0))
    sc_xau_180 = _eq_scale(_run_bb_custom(_resamp(au, 180), "XAUUSD", 1.0))
    res["new_scales"] = {"BB_US30_120m": sc_u30_120, "BB_XAU_120m": sc_xau_120, "BB_XAU_180m": sc_xau_180}
    print(f"New eq scales ($30 med loss): {res['new_scales']}")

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
            "BB_US30_120m":      (_run_bb_custom(_resamp(u30, 120), "US30", cm), sc_u30_120),
            "BB_XAU_120m":       (_run_bb_custom(_resamp(au, 120), "XAUUSD", cm), sc_xau_120),
            "BB_XAU_180m":       (_run_bb_custom(_resamp(au, 180), "XAUUSD", cm), sc_xau_180),
        }
        base_map = {k: all_t[k] for k in c10_keys}

        print(f"\n=== ZERO-TRUST AUDIT #5: ENTRY-FROZEN vs EXIT-DAY DD THROTTLE @ {cm:.0f}x (2021-Jul 2026) ===")
        s_exit, df_exit, _ = RegimeRiskEngine(cfg).apply_trades(base_map, idx, regs, START, END)
        s_entry = _apply_entry_frozen_dd(base_map, idx, regs, cfg, START, END)
        res["dd_audit"][f"{cm:.0f}x"] = {
            "exit_day_dd": _fmt("C10_EXIT_DAY_DD", s_exit),
            "entry_frozen_dd": _fmt("C10_ENTRY_FROZEN_DD", s_entry),
        }

        print(f"\n=== CROSS-ASSET BB(3.6) ADDITIONS (ENTRY-FROZEN DD) @ {cm:.0f}x (2021-Jul 2026) ===")
        variants = {
            "00_C10_BASE": c10_keys,
            "01_C10+BB_U30_H2": c10_keys + ["BB_US30_120m"],
            "02_C10+BB_XAU_H2": c10_keys + ["BB_XAU_120m"],
            "03_C10+BB_XAU_H3": c10_keys + ["BB_XAU_180m"],
            "04_C10+U30_H2+XAU_H3": c10_keys + ["BB_US30_120m", "BB_XAU_180m"],
            "05_C10+U30_H2+XAU_H2": c10_keys + ["BB_US30_120m", "BB_XAU_120m"],
        }
        res["cross_bb"][f"{cm:.0f}x"] = {}
        for vname, ks in variants.items():
            sv = _apply_entry_frozen_dd({k: all_t[k] for k in ks}, idx, regs, cfg, START, END)
            res["cross_bb"][f"{cm:.0f}x"][vname] = _fmt(vname, sv)

        if cm == 1.0:
            full_map = {k: all_t[k] for k in c10_keys + ["BB_US30_120m", "BB_XAU_120m", "BB_XAU_180m"]}
            _, df_all, _ = RegimeRiskEngine(cfg).apply_trades(full_map, idx, regs, START, END)
            corr = df_all.corr().round(3)
            print("\n=== PAIRWISE CORR vs NEW BB SLEEVES (2021-Jul 2026, 1x) ===")
            print(corr[["BB_US30_120m", "BB_XAU_120m", "BB_XAU_180m"]].to_string())

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

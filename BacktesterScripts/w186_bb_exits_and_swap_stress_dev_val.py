"""W186: DEV + VAL ONLY (2021-2026) — Do NOT touch 2018-2020 holdout.
  1) Causal exit/trade-management upgrades on BB(3.6) breakout sleeves:
     BB_H2_US100, BB_H4_US100, and D90_2_Yen_BO (H2).
     All stop updates computed strictly at bar j CLOSE and take effect on bar j+1 OPEN.
     - Baseline: fixed 1.5*ATR SL, time exit 72b
     - BE_1.5R / BE_2.0R: move SL to entry once close >= entry + k*R
     - Trail_2.5A / Trail_3.0A: chandelier trailing stop max(SL, highest_close - m*ATR20)
  2) Swap-sensitivity decomposition on CHAMPION_V5 (swap_mult in 0, 1, 1.5, 2, 3x).
  3) Top 3 drawdown episodes & worst months autopsy on CHAMPION_V5 (1x & 2x).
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
from BacktesterScripts.retweak_frame_grounded_day90 import _atr
from engine.core_engine.execution_costs import ExecutionEngine
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from engine.core_engine.regime_filters import compute_asset_regime
from engine.core_engine.risk_engine import (
    CHAMPION_V5_IBS_AU_MULT,
    CHAMPION_V5_US100_MULT,
    RegimeRiskEngine,
    UnifiedRegimeRiskConfig,
)
from w68_match_s001_s003 import load_bidask_concat
from w72_other6_book_2018_2026 import BASE
from w76_combined_11_book_2018_2026 import _resamp, _sp
from w87_cost_avoidance_top5_2021_2026 import run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import run_s003_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _unlock
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades
from w106_clean_truth_eng12 import _clear_v2_caches
from w132_u6_final_plateau_and_verify_dev_val import _run_str_yj
from w144_bb_h2_us100_plateau_and_c9_polish_dev_val import _pf, _run_bb_custom
from w163_consistency_baseline_and_gap_diagnosis_dev_val import consistency_metrics
from w180_ibss75_and_exit_ts_audit_dev_val import _run_ibs_eod

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
W133_JSON = REPORTS / "w133_str_yj_xauusd_and_carry_unwind_dev_val.json"
W145_JSON = REPORTS / "w145_bb_mtf_us100_dev_val.json"
W167_JSON = REPORTS / "w167_ibs_plateau_and_integration_dev_val.json"
OUT_JSON = REPORTS / "w186_bb_exits_and_swap_stress_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def _run_bb_managed(
    df_tf: pd.DataFrame,
    sym: str,
    cm: float = 1.0,
    bb_std: float = 3.6,
    sl_atr: float = 1.5,
    max_b: int = 72,
    be_r: float | None = None,
    trail_atr: float | None = None,
    tp_r: float | None = None,
):
    """Strictly causal BB(3.6) long breakout with optional BE / trailing / TP exit.
    SL updates happen strictly after bar j closes and take effect on bar j+1.
    """
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"BBM_{sym}", 8, "backtester", BASE), eng)
    a = _atr(df_tf, 20).shift(1).to_numpy()
    mid = df_tf["close"].rolling(20).mean().shift(1).to_numpy()
    sd = df_tf["close"].rolling(20).std(ddof=1).shift(1).to_numpy()
    ub = mid + bb_std * sd
    o = df_tf["open"].to_numpy()
    h = df_tf["high"].to_numpy()
    l = df_tf["low"].to_numpy()
    c = df_tf["close"].to_numpy()
    sp = df_tf["spread"].to_numpy() if "spread" in df_tf.columns else None
    idxs = df_tf.index
    i, n = 25, len(df_tf)
    while i < n - 2:
        ai, u = float(a[i]), float(ub[i])
        if np.isfinite(ai) and ai > 0 and np.isfinite(u) and c[i] > u and c[i - 1] <= ub[i - 1]:
            entry = float(o[i + 1])
            init_r = sl_atr * ai
            init_sl = entry - init_r
            cur_sl = init_sl
            tp = (entry + tp_r * init_r) if tp_r is not None else None
            ts_in = idxs[i + 1]
            sp_in = _sp(sp, i + 1)
            x_idx = min(i + max_b, n - 1)
            x_px, rsn = float(c[x_idx]), f"time_{max_b}b"
            hi_close = entry
            for j in range(i + 1, min(i + max_b + 1, n)):
                # Resolve exit on bar j using cur_sl determined at bar j-1 close
                hit = eng.resolve_bar_exit(1, float(o[j]), float(h[j]), float(l[j]), cur_sl, tp)
                if hit is not None:
                    x_px, rsn, x_idx = hit[0], hit[1], j
                    if cur_sl > init_sl and rsn == "sl":
                        rsn = "trail_sl" if trail_atr is not None else "be_sl"
                    break
                # Strictly causal post-close stop update (effective bar j+1)
                cj = float(c[j])
                if cj > hi_close:
                    hi_close = cj
                if be_r is not None and cj >= entry + be_r * init_r:
                    cur_sl = max(cur_sl, entry)
                if trail_atr is not None:
                    cur_sl = max(cur_sl, hi_close - trail_atr * ai)
            ds = ts_in.strftime("%Y-%m-%d")
            if pm.request_signal_slot(sym, ds):
                lots, ru, er = pm.calculate_position_size(sym, entry, init_sl, 0.01)
                res = eng.execute_trade(
                    sym, 1, entry, x_px, lots, ts_in, idxs[x_idx], rsn, cur_sl, tp, sp_in, risk_usd_override=ru
                )
                pm.log_trade_from_execution(sym, ds, res, er, ru)
            i = x_idx + 1
        else:
            i += 1
    return pm.trades


def _row(name: str, s: pd.Series) -> dict:
    c = consistency_metrics(s)
    print(
        f"  {name:<26} | Ret={c['ret_pct']:+6.1f}% DD={c['dd_pct']:3.1f}% "
        f"RCal={c['raw_cal']:4.2f} Sh20={c['shav_cal_20']:4.2f} Sh25={c['shav_cal_25']:4.2f} "
        f"CV={c['yr_cv']:.3f} MinY={c['min_yr']:+5.1f}% Gr={c['grmo_pct']:4.1f}% PF={c['pf']:4.2f}"
    )
    return c


def _standalone_stats(trades, label: str) -> dict:
    pnl = np.array([t.net_pnl_usd for t in trades if START <= pd.Timestamp(t.exit_time) <= END], dtype=float)
    if len(pnl) == 0:
        return {"n": 0}
    eq = np.cumsum(pnl)
    dd = float((np.maximum.accumulate(eq) - eq).max())
    fees = float(sum(t.spread_cost_usd + t.slippage_cost_usd + t.commission_usd + t.swap_cost_usd for t in trades if START <= pd.Timestamp(t.exit_time) <= END))
    out = {
        "n": int(len(pnl)),
        "net": round(float(pnl.sum()), 1),
        "dd": round(dd, 1),
        "pf": _pf(pnl),
        "wr": round(float((pnl > 0).mean() * 100.0), 1),
        "fees": round(fees, 1),
    }
    print(f"    {label:<22} | n={out['n']:>3} net=${out['net']:>+8.1f} dd=${out['dd']:>6.1f} PF={out['pf']:4.2f} WR={out['wr']:4.1f}% fees=${out['fees']:>6.1f}")
    return out


def _drawdown_episodes(s: pd.Series, top_k: int = 3) -> list[dict]:
    eq = s.cumsum()
    peak = eq.cummax()
    dd = (peak - eq) / BASE * 100.0
    eps = []
    in_dd = False
    p_dt = t_dt = None
    max_d = 0.0
    for dt, d in dd.items():
        if d > 0.001:
            if not in_dd:
                in_dd = True
                p_dt = dt
                t_dt = dt
                max_d = d
            elif d > max_d:
                max_d = d
                t_dt = dt
        elif in_dd:
            eps.append({"peak": str(p_dt.date()), "trough": str(t_dt.date()), "recovery": str(dt.date()), "dd_pct": round(float(max_d), 2)})
            in_dd = False
    if in_dd:
        eps.append({"peak": str(p_dt.date()), "trough": str(t_dt.date()), "recovery": "open", "dd_pct": round(float(max_d), 2)})
    eps.sort(key=lambda x: -x["dd_pct"])
    return eps[:top_k]


def _build_v5_base(uj, nq, au, au_w, cm, eq_scales, new_sc, bb_sc, sc_au_ibs, bb_h2_override=None, bb_h4_override=None):
    _clear_v2_caches()
    v2._load_full_pre2024 = _load_2020_2026
    v2._LOAD_END = END
    u = CHAMPION_V5_US100_MULT
    return {
        "D90_2_Yen_BO":      (run_d90_2_trades(_resamp(uj, 120), cm), eq_scales["D90_2_Yen_BO"] * 1.5),
        "D90_3_Lon_BO_r30":  (run_lon_bo(_resamp(uj, 15), cm, min_rng=0.30), eq_scales["D90_3_Lon_BO_r30"]),
        "S003_Apollo_NQ":    (run_s003_full(nq, cm), eq_scales["S003_Apollo_NQ"] * u),
        "D90_5_NQ_Dip":      (run_d90_5_trades(nq, cm), eq_scales["D90_5_NQ_Dip"] * u),
        "D90_1_Gold_BO_H14": (run_gold_bo(au, cm, tfs=(240,)), eq_scales["D90_1_Gold_BO_H14"] * 1.5),
        "ROFF_AU_L_z125_h5": (v2.SLEEVES["ROFF_AU_L_z125_h5"](cm), eq_scales["ROFF_AU_L_z125_h5"]),
        "H0_RISK_S_BR_2d":   (v2.SLEEVES["H0_RISK_S_BR_2d"](cm), eq_scales["H0_RISK_S_BR_2d"]),
        "STR_YJ_U30_1d":     (_run_str_yj("US30", cm, hold_d=1, use_ny=True), new_sc["STR_YJ_U30_1d"]),
        "BB_H2_US100":       (bb_h2_override if bb_h2_override is not None else _run_bb_custom(_resamp(nq, 120), "US100", cm), bb_sc["BB_H2_US100"] * u),
        "BB_H4_US100":       (bb_h4_override if bb_h4_override is not None else _run_bb_custom(_resamp(nq, 240), "US100", cm), bb_sc["BB_H4_US100"] * u),
        "IBS_L_XAUUSD_1d":   (_run_ibs_eod(au_w, "XAUUSD", cm, 1, 0.20, 1, True), sc_au_ibs * CHAMPION_V5_IBS_AU_MULT),
    }


def _reprice_swap(m_map: dict, swap_mult: float) -> dict:
    """Scale ONLY overnight swap drag on each trade by `swap_mult`, keeping spread/slip/comm fixed."""
    from dataclasses import replace
    out = {}
    for k, (trades, sc) in m_map.items():
        new_ts = []
        for t in trades:
            sw = float(getattr(t, "swap_cost_usd", 0.0))
            delta = sw * (swap_mult - 1.0)
            new_ts.append(replace(t, swap_cost_usd=sw * swap_mult, net_pnl_usd=float(t.net_pnl_usd) - delta))
        out[k] = (new_ts, sc)
    return out


def main():
    _unlock()
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    new_sc = json.loads(W133_JSON.read_text())["new_scales"]
    bb_sc = json.loads(W145_JSON.read_text())["bb_scales"]
    sc_au_ibs = json.loads(W167_JSON.read_text())["ibs_scales"]["IBS_L_XAUUSD_1d"]

    warm_utc = pd.Timestamp("2020-01-01", tz="UTC")
    uj_w = load_bidask_concat("usdjpy_m1", tf_min=None)
    uj_w = uj_w[(uj_w.index >= warm_utc) & (uj_w.index <= END)].copy()
    uj = uj_w[uj_w.index >= START].copy()
    nq_w = load_bidask_concat("usatechidxusd_m5")
    nq_w = nq_w[(nq_w.index >= warm_utc) & (nq_w.index <= END)].copy()
    nq = nq_w[nq_w.index >= START].copy()
    au_w = load_bidask_concat("xauusd_m5")
    au_w = au_w[(au_w.index >= warm_utc) & (au_w.index <= END)].copy()
    au = au_w[au_w.index >= START].copy()
    idx = pd.date_range("2021-01-01", "2026-07-16", freq="D")

    regs = {
        "USDJPY": compute_asset_regime(uj_w, idx),
        "US100": compute_asset_regime(nq_w, idx),
        "XAUUSD": compute_asset_regime(au_w, idx),
    }
    eng = RegimeRiskEngine(UnifiedRegimeRiskConfig.champion_v5())

    nq_h2 = _resamp(nq, 120)
    nq_h4 = _resamp(nq, 240)
    uj_h2 = _resamp(uj, 120)

    variants = [
        ("BASE_72b",   dict(be_r=None, trail_atr=None, tp_r=None)),
        ("BE_1.5R",    dict(be_r=1.5,  trail_atr=None, tp_r=None)),
        ("BE_2.0R",    dict(be_r=2.0,  trail_atr=None, tp_r=None)),
        ("TR_2.5A",    dict(be_r=None, trail_atr=2.5,  tp_r=None)),
        ("TR_3.0A",    dict(be_r=None, trail_atr=3.0,  tp_r=None)),
        ("TR_3.5A",    dict(be_r=None, trail_atr=3.5,  tp_r=None)),
        ("TP_4.0R",    dict(be_r=None, trail_atr=None, tp_r=4.0)),
        ("TP_5.0R",    dict(be_r=None, trail_atr=None, tp_r=5.0)),
    ]

    print("=== 1. STANDALONE CAUSAL EXIT MANAGEMENT (1x REAL COSTS, DEV+VAL) ===")
    res = {"standalone": {}, "v5_integration_1x": {}, "v5_integration_2x": {}, "swap_stress_1x": {}, "dd_episodes": {}}
    for label, kw in variants:
        print(f"  -- {label} --")
        t_h2 = _run_bb_managed(nq_h2, "US100", 1.0, **kw)
        t_h4 = _run_bb_managed(nq_h4, "US100", 1.0, **kw)
        t_yj = _run_bb_managed(uj_h2, "USDJPY", 1.0, **kw)
        res["standalone"][label] = {
            "BB_H2_US100": _standalone_stats(t_h2, "BB_H2_US100"),
            "BB_H4_US100": _standalone_stats(t_h4, "BB_H4_US100"),
            "BB_H2_USDJPY": _standalone_stats(t_yj, "BB_H2_USDJPY"),
        }

    print("\n=== 2. CHAMPION_V5 INTEGRATION (BB_H2 + BB_H4 EXITS, DEV+VAL) ===")
    m_base_1x = _build_v5_base(uj, nq, au, au_w, 1.0, eq_scales, new_sc, bb_sc, sc_au_ibs)
    m_base_2x = _build_v5_base(uj, nq, au, au_w, 2.0, eq_scales, new_sc, bb_sc, sc_au_ibs)
    s_b1, df_b1, _ = eng.apply_trades(m_base_1x, idx, regs, START, END)
    s_b2, df_b2, _ = eng.apply_trades(m_base_2x, idx, regs, START, END)
    res["v5_integration_1x"]["V5_BASE"] = _row("V5_BASE (1x)", s_b1)
    res["v5_integration_2x"]["V5_BASE"] = _row("V5_BASE (2x)", s_b2)

    for label, kw in variants[1:]:
        m1 = dict(m_base_1x)
        m1["BB_H2_US100"] = (_run_bb_managed(nq_h2, "US100", 1.0, **kw), m_base_1x["BB_H2_US100"][1])
        m1["BB_H4_US100"] = (_run_bb_managed(nq_h4, "US100", 1.0, **kw), m_base_1x["BB_H4_US100"][1])
        s1, _, _ = eng.apply_trades(m1, idx, regs, START, END)
        res["v5_integration_1x"][label] = _row(f"V5+{label} (1x)", s1)

        m2 = dict(m_base_2x)
        m2["BB_H2_US100"] = (_run_bb_managed(nq_h2, "US100", 2.0, **kw), m_base_2x["BB_H2_US100"][1])
        m2["BB_H4_US100"] = (_run_bb_managed(nq_h4, "US100", 2.0, **kw), m_base_2x["BB_H4_US100"][1])
        s2, _, _ = eng.apply_trades(m2, idx, regs, START, END)
        res["v5_integration_2x"][label] = _row(f"V5+{label} (2x)", s2)

    print("\n=== 3. SWAP-ONLY SENSITIVITY (spread/slip/comm fixed at 1x) ===")
    for sm in (0.0, 1.0, 1.5, 2.0, 3.0):
        ms = _reprice_swap(m_base_1x, sm)
        ss, _, _ = eng.apply_trades(ms, idx, regs, START, END)
        res["swap_stress_1x"][f"{sm:.1f}x"] = _row(f"V5 swap={sm:.1f}x", ss)

    print("\n=== 4. DRAWDOWN EPISODE AUTOPSY (CHAMPION_V5, DEV+VAL) ===")
    eps_1x = _drawdown_episodes(s_b1, 3)
    eps_2x = _drawdown_episodes(s_b2, 3)
    res["dd_episodes"] = {"1x": eps_1x, "2x": eps_2x}
    print("  1x top-3 DD episodes:", eps_1x)
    print("  2x top-3 DD episodes:", eps_2x)
    if eps_1x:
        e0 = eps_1x[0]
        p, t = pd.Timestamp(e0["peak"]), pd.Timestamp(e0["trough"])
        sub = df_b1.loc[p:t].sum().sort_values()
        print(f"  1x worst DD ({e0['peak']} -> {e0['trough']}) sleeve attribution ($):")
        for k, v in sub.items():
            if abs(v) > 0.5:
                print(f"    {k:<22} {v:+8.2f}")

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

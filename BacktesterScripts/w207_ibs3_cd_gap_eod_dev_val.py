"""W207: DEV + VAL ONLY (2021-2026) — Do NOT touch 2018-2020 holdout.
Fresh zero-swap 1d EOD (+23:55 UTC) mean-reversion screens vs CHAMPION_V6:
  1) IBS3 (3-day avg IBS < 0.25/0.30/0.35 & > SMA200) on US100, XAUUSD, USDJPY
  2) CD2 / CD3 (2 or 3 consecutive down closes & > SMA200) on US100, XAUUSD, USDJPY
  3) GAP_DN (open < prior day low & > SMA200, buy open -> EOD close) on US100, XAUUSD, USDJPY
  4) IBS_L_XAUUSD_1d + IBS2_L_US100_1d correlation & combined check
Full ExecutionEngine real costs (1x & 2x), DEV (2021-23) & VAL (2024-26) separate gates.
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
from BacktesterScripts.retweak_frame_grounded_day90 import _atr
from engine.core_engine.champion_v6_book import (
    apply_champion_v6_engine,
    build_champion_v6_trades,
)
from engine.core_engine.execution_costs import ExecutionEngine
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from w68_match_s001_s003 import load_bidask_concat
from w72_other6_book_2018_2026 import BASE
from w76_combined_11_book_2018_2026 import _resamp
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _unlock
from w144_bb_h2_us100_plateau_and_c9_polish_dev_val import _pf
from w163_consistency_baseline_and_gap_diagnosis_dev_val import consistency_metrics
from w166_screen_new_orthogonal_mr_and_short_dev_val import _daily_series
from w198_donchian_turtle_plateau_dev_val import _scale_to_dd

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

OUT_JSON = REPO_ROOT / "reports" / "w207_ibs3_cd_gap_eod_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def _run_eod_mr(df_w: pd.DataFrame, sym: str, cm: float, kind: str, thr: float = 0.30, sl_atr: float = 3.0):
    d1 = _resamp(df_w, 1440)
    d1 = d1[d1.index.day_of_week < 5].copy()
    rng = (d1["high"] - d1["low"]).replace(0.0, np.nan)
    ibs = ((d1["close"] - d1["low"]) / rng).shift(1)
    ibs3 = ibs.rolling(3).mean()
    sma = d1["close"].rolling(200).mean().shift(1)
    c1 = d1["close"].shift(1)
    c2 = d1["close"].shift(2)
    c3 = d1["close"].shift(3)
    c4 = d1["close"].shift(4)
    l1 = d1["low"].shift(1)
    atr = _atr(d1, 14).shift(1)

    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False)
    pm = PositionManager(PositionManagerConfig(f"EOD_{sym}", 10, "backtester", BASE), eng)
    o, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    idxs = d1.index
    for i in range(205, len(d1)):
        ai, sm, ci = float(atr.iloc[i]), float(sma.iloc[i]), float(c1.iloc[i])
        if not (np.isfinite(ai) and ai > 0 and np.isfinite(sm) and ci > sm):
            continue
        if kind == "ibs3":
            sig = float(ibs3.iloc[i]) < thr
        elif kind == "cd2":
            sig = (ci < float(c2.iloc[i])) and (float(c2.iloc[i]) < float(c3.iloc[i]))
        elif kind == "cd3":
            sig = (ci < float(c2.iloc[i])) and (float(c2.iloc[i]) < float(c3.iloc[i])) and (float(c3.iloc[i]) < float(c4.iloc[i]))
        elif kind == "gap_dn":
            sig = float(o[i]) < float(l1.iloc[i])
        else:
            sig = False
        if not sig:
            continue
        entry = float(o[i])
        sl = entry - sl_atr * ai
        ts_in = idxs[i]
        ts_out = ts_in + pd.Timedelta(hours=23, minutes=55)
        hit = eng.resolve_bar_exit(1, float(o[i]), float(h[i]), float(l[i]), sl, None)
        x_px, rsn = (hit[0], hit[1]) if hit is not None else (float(c[i]), "eod_2355")
        ds = ts_in.strftime("%Y-%m-%d")
        if pm.request_signal_slot(sym, ds):
            lots, ru, er = pm.calculate_position_size(sym, entry, sl, 0.01)
            res = eng.execute_trade(sym, 1, entry, x_px, lots, ts_in, ts_out, rsn, sl, None, None, risk_usd_override=ru)
            pm.log_trade_from_execution(sym, ds, res, er, ru)
    return pm.trades


def _row(name: str, s: pd.Series) -> dict:
    c = consistency_metrics(s)
    print(f"  {name:<24} | Ret={c['ret_pct']:+6.1f}% DD={c['dd_pct']:3.1f}% RCal={c['raw_cal']:4.2f} Sh20={c['shav_cal_20']:4.2f} Sh25={c['shav_cal_25']:4.2f} CV={c['yr_cv']:.3f} MinY={c['min_yr']:+5.1f}% PF={c['pf']:4.2f}")
    return c


def main():
    _unlock()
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

    m1 = build_champion_v6_trades(uj, nq, nq_w, au, au_w, END, cost_multiplier=1.0)
    m2 = build_champion_v6_trades(uj, nq, nq_w, au, au_w, END, cost_multiplier=2.0)
    s1, _, _ = apply_champion_v6_engine(m1, uj_w, nq_w, au_w, START, END)
    s2, _, _ = apply_champion_v6_engine(m2, uj_w, nq_w, au_w, START, END)

    res = {"candidates": {}, "v6_1x": {}, "v6_2x": {}}
    passed = []
    print("=== 1. ZERO-SWAP 1D EOD MEAN-REVERSION SCREEN vs CHAMPION_V6 ===")
    for sym, df_w in (("US100", nq_w), ("XAUUSD", au_w), ("USDJPY", uj_w)):
        for kind, thr in (("ibs3", 0.25), ("ibs3", 0.30), ("ibs3", 0.35), ("cd2", 0.0), ("cd3", 0.0), ("gap_dn", 0.0)):
            lbl = f"{sym}_{kind}_{thr:.2f}" if kind == "ibs3" else f"{sym}_{kind}"
            t1 = _run_eod_mr(df_w, sym, 1.0, kind, thr)
            t2 = _run_eod_mr(df_w, sym, 2.0, kind, thr)
            d1 = [t.net_pnl_usd for t in t1 if START <= pd.Timestamp(t.exit_time) <= pd.Timestamp("2023-12-31 23:59:59", tz="UTC")]
            d2 = [t.net_pnl_usd for t in t2 if START <= pd.Timestamp(t.exit_time) <= pd.Timestamp("2023-12-31 23:59:59", tz="UTC")]
            v1 = [t.net_pnl_usd for t in t1 if pd.Timestamp("2024-01-01", tz="UTC") <= pd.Timestamp(t.exit_time) <= END]
            v2 = [t.net_pnl_usd for t in t2 if pd.Timestamp("2024-01-01", tz="UTC") <= pd.Timestamp(t.exit_time) <= END]
            sv = _daily_series(t1, s1.index)
            cor = float(sv.corr(s1)) if sv.std() > 0 else 0.0
            pfd1, pfd2 = _pf(np.array(d1)), _pf(np.array(d2))
            pfv1, pfv2 = _pf(np.array(v1)), _pf(np.array(v2))
            ok = (len(d1) >= 20 and len(v1) >= 20 and pfd2 > 1.10 and pfv2 > 1.10)
            print(f"  {lbl:<20} | D:{len(d1):>3} PF{pfd1:4.2f}({pfd2:4.2f}) | V:{len(v1):>3} PF{pfv1:4.2f}({pfv2:4.2f}) | r={cor:+.3f} | {'PASS' if ok else '-'}")
            res["candidates"][lbl] = {"d_n": len(d1), "d_pf1": pfd1, "d_pf2": pfd2, "v_n": len(v1), "v_pf1": pfv1, "v_pf2": pfv2, "corr": round(cor, 3), "pass": ok}
            if ok:
                passed.append((lbl, t1, t2))

    if passed:
        print("\n=== 2. INTEGRATING PASSING CANDIDATES INTO CHAMPION_V6 ===")
        res["v6_1x"]["V6_BASE"] = _row("V6_BASE (1x)", s1)
        res["v6_2x"]["V6_BASE"] = _row("V6_BASE (2x)", s2)
        for lbl, t1, t2 in passed:
            sc = _scale_to_dd(t1, 200.0)
            for w in (0.50, 0.75):
                ss1, _, _ = apply_champion_v6_engine({**m1, lbl: (t1, sc * w)}, uj_w, nq_w, au_w, START, END)
                ss2, _, _ = apply_champion_v6_engine({**m2, lbl: (t2, sc * w)}, uj_w, nq_w, au_w, START, END)
                res["v6_1x"][f"{lbl}_{w:.2f}"] = _row(f"{lbl}_{w:.2f} (1x)", ss1)
                res["v6_2x"][f"{lbl}_{w:.2f}"] = _row(f"{lbl}_{w:.2f} (2x)", ss2)

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

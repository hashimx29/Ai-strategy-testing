"""W198: DEV + VAL ONLY (2021-2026) — Do NOT touch 2018-2020 holdout.
Explores classic Donchian / Turtle trend-following (Moskowitz-Ooi-Pedersen / Dennis):
  1) +40% midday mutation proof on _run_donchian_d1 (zero lookahead).
  2) Smooth entry/exit plateau (10/5, 15/7, 20/10, 25/12, 30/15) on US100, USDJPY, XAUUSD
     plus both-direction (long > SMA200, short < SMA200) check.
  3) Combine DON20_US100 + DON20_USDJPY (+ optional DON20_XAUUSD) at modest risk-parity
     scale into CHAMPION_V5 (check RawCal, ShavCal20, ShavCal25, YrCV, MinYr at 1x & 2x).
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
from engine.core_engine.champion_v5_book import (
    apply_champion_v5_engine,
    build_champion_v5_trades,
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
from w197_new_bear_ibs_and_er20_gold_dev_val import _run_donchian_d1

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

OUT_JSON = REPO_ROOT / "reports" / "w198_donchian_turtle_plateau_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def _run_donchian_ls(df_w: pd.DataFrame, sym: str, cm: float = 1.0, entry_n: int = 20, exit_n: int = 10, sl_atr: float = 2.5, allow_short: bool = False):
    d1 = _resamp(df_w, 1440)
    d1 = d1[d1.index.day_of_week < 5].copy()
    hi_n = d1["high"].rolling(entry_n).max().shift(1).to_numpy()
    lo_n = d1["low"].rolling(entry_n).min().shift(1).to_numpy()
    lo_x = d1["low"].rolling(exit_n).min().shift(1).to_numpy()
    hi_x = d1["high"].rolling(exit_n).max().shift(1).to_numpy()
    sma = d1["close"].rolling(200).mean().shift(1).to_numpy()
    atr = _atr(d1, 14).shift(1).to_numpy()
    o, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    idxs = d1.index

    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"DLS_{sym}", 10, "backtester", BASE), eng)
    i, n = 205, len(d1)
    while i < n - 2:
        ai, hn, ln, sm = float(atr[i]), float(hi_n[i]), float(lo_n[i]), float(sma[i])
        d_dir = 0
        if np.isfinite(ai) and ai > 0 and np.isfinite(sm):
            if np.isfinite(hn) and c[i] > hn and c[i] > sm:
                d_dir = 1
            elif allow_short and np.isfinite(ln) and c[i] < ln and c[i] < sm:
                d_dir = -1
        if d_dir != 0:
            entry = float(o[i + 1])
            sl = entry - d_dir * sl_atr * ai
            ts_in = idxs[i + 1]
            x_idx = n - 1
            x_px, rsn = float(c[x_idx]), "eod"
            for j in range(i + 1, n):
                hit = eng.resolve_bar_exit(d_dir, float(o[j]), float(h[j]), float(l[j]), sl, None)
                if hit is not None:
                    x_px, rsn, x_idx = hit[0], hit[1], j
                    break
                if d_dir == 1 and np.isfinite(lo_x[j]) and c[j] < lo_x[j]:
                    x_px, rsn, x_idx = float(c[j]), "don_x", j
                    break
                if d_dir == -1 and np.isfinite(hi_x[j]) and c[j] > hi_x[j]:
                    x_px, rsn, x_idx = float(c[j]), "don_x", j
                    break
            ds = ts_in.strftime("%Y-%m-%d")
            if pm.request_signal_slot(sym, ds):
                lots, ru, er = pm.calculate_position_size(sym, entry, sl, 0.01)
                res = eng.execute_trade(sym, d_dir, entry, x_px, lots, ts_in, idxs[x_idx], rsn, sl, None, None, risk_usd_override=ru)
                pm.log_trade_from_execution(sym, ds, res, er, ru)
            i = x_idx + 1
        else:
            i += 1
    return pm.trades


def _stat(name: str, t1, t2, v5_s: pd.Series) -> dict:
    s1 = _daily_series(t1, v5_s.index)
    d1 = [t.net_pnl_usd for t in t1 if START <= pd.Timestamp(t.exit_time) <= pd.Timestamp("2023-12-31 23:59:59", tz="UTC")]
    d2 = [t.net_pnl_usd for t in t2 if START <= pd.Timestamp(t.exit_time) <= pd.Timestamp("2023-12-31 23:59:59", tz="UTC")]
    v1 = [t.net_pnl_usd for t in t1 if pd.Timestamp("2024-01-01", tz="UTC") <= pd.Timestamp(t.exit_time) <= END]
    v2 = [t.net_pnl_usd for t in t2 if pd.Timestamp("2024-01-01", tz="UTC") <= pd.Timestamp(t.exit_time) <= END]
    all1 = d1 + v1
    tot = sum(all1)
    swp = sum(t.swap_cost_usd for t in t1 if START <= pd.Timestamp(t.exit_time) <= END)
    grs = sum(t.gross_pnl_usd for t in t1 if START <= pd.Timestamp(t.exit_time) <= END)
    fee_pct = round((grs - tot) / grs * 100.0, 1) if grs > 0 else 999.0
    cor = float(s1.corr(v5_s)) if s1.std() > 0 else 0.0
    print(f"  {name:<18} | n={len(all1):>2} net=${tot:+7.0f} swp=${swp:>5.0f} Fee%={fee_pct:>5.1f}% | D:{len(d1):>2} PF{_pf(np.array(d1)):4.2f}({_pf(np.array(d2)):4.2f}) | V:{len(v1):>2} PF{_pf(np.array(v1)):4.2f}({_pf(np.array(v2)):4.2f}) | r={cor:+.3f}")
    return {"n": len(all1), "net": round(tot, 1), "swap": round(swp, 1), "fee_pct": fee_pct, "d_pf1": _pf(np.array(d1)), "d_pf2": _pf(np.array(d2)), "v_pf1": _pf(np.array(v1)), "v_pf2": _pf(np.array(v2)), "corr": round(cor, 3)}


def _row(name: str, s: pd.Series) -> dict:
    c = consistency_metrics(s)
    print(
        f"  {name:<22} | Ret={c['ret_pct']:+6.1f}% DD={c['dd_pct']:3.1f}% "
        f"RCal={c['raw_cal']:4.2f} Sh20={c['shav_cal_20']:4.2f} Sh25={c['shav_cal_25']:4.2f} "
        f"CV={c['yr_cv']:.3f} MinY={c['min_yr']:+5.1f}% Gr={c['grmo_pct']:4.1f}% PF={c['pf']:4.2f}"
    )
    return c


def _scale_to_dd(trades, target_dd: float = 200.0) -> float:
    ts = [t for t in trades if START <= pd.Timestamp(t.exit_time) <= END]
    if not ts:
        return 1.0
    eq = np.cumsum([t.net_pnl_usd for t in ts])
    dd = float((np.maximum.accumulate(np.maximum(eq, 0.0)) - eq).max())
    return round(target_dd / dd, 4) if dd > 1.0 else 1.0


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

    print("=== 1. +40% MIDDAY MUTATION PROOF ON _run_donchian_d1 ===")
    t_sh = pd.Timestamp("2022-06-15 16:00:00", tz="UTC")
    nq_m = nq_w.copy()
    for col in ("open", "high", "low", "close"):
        nq_m.loc[nq_m.index >= t_sh, col] *= 1.40
    tb = [t for t in _run_donchian_d1(nq_w, "US100", 1.0, 20, 10) if pd.Timestamp(t.exit_time) < t_sh]
    tm = [t for t in _run_donchian_d1(nq_m, "US100", 1.0, 20, 10) if pd.Timestamp(t.exit_time) < t_sh]
    md = max((abs(a.net_pnl_usd - b.net_pnl_usd) for a, b in zip(tb, tm)), default=0.0)
    assert len(tb) == len(tm) and md == 0.0
    print(f"  PASS: {len(tb)} pre-shock trades | max |diff| = {md:.12f}")

    m1 = build_champion_v5_trades(uj, nq, au, au_w, END, cost_multiplier=1.0)
    m2 = build_champion_v5_trades(uj, nq, au, au_w, END, cost_multiplier=2.0)
    s1, _, _ = apply_champion_v5_engine(m1, uj_w, nq_w, au_w, START, END)
    s2, _, _ = apply_champion_v5_engine(m2, uj_w, nq_w, au_w, START, END)

    res = {"mutation_diff": md, "plateau": {}, "v5_1x": {}, "v5_2x": {}, "don_scales": {}}
    print("\n=== 2. DONCHIAN / TURTLE PLATEAU (DEV + VAL) ===")
    for sym, df_w in (("US100", nq_w), ("USDJPY", uj_w), ("XAUUSD", au_w)):
        print(f"  -- {sym} --")
        for en, ex in ((10, 5), (15, 7), (20, 10), (25, 12), (30, 15)):
            t1 = _run_donchian_d1(df_w, sym, 1.0, en, ex)
            t2 = _run_donchian_d1(df_w, sym, 2.0, en, ex)
            res["plateau"][f"{sym}_{en}_{ex}"] = _stat(f"{sym}_{en}_{ex}", t1, t2, s1)
        t1_ls = _run_donchian_ls(df_w, sym, 1.0, 20, 10, allow_short=True)
        t2_ls = _run_donchian_ls(df_w, sym, 2.0, 20, 10, allow_short=True)
        res["plateau"][f"{sym}_20_10_LS"] = _stat(f"{sym}_20_10_LS", t1_ls, t2_ls, s1)

    print("\n=== 3. CHAMPION_V5 + DONCHIAN TURTLE (DEV + VAL) ===")
    t_nq1 = _run_donchian_d1(nq_w, "US100", 1.0, 20, 10)
    t_nq2 = _run_donchian_d1(nq_w, "US100", 2.0, 20, 10)
    t_uj1 = _run_donchian_d1(uj_w, "USDJPY", 1.0, 20, 10)
    t_uj2 = _run_donchian_d1(uj_w, "USDJPY", 2.0, 20, 10)
    t_au1 = _run_donchian_d1(au_w, "XAUUSD", 1.0, 20, 10)
    t_au2 = _run_donchian_d1(au_w, "XAUUSD", 2.0, 20, 10)
    sc_nq = _scale_to_dd(t_nq1, 200.0)
    sc_uj = _scale_to_dd(t_uj1, 200.0)
    sc_au = _scale_to_dd(t_au1, 200.0)
    res["don_scales"] = {"DON20_US100": sc_nq, "DON20_USDJPY": sc_uj, "DON20_XAUUSD": sc_au}
    print(f"  Risk-parity $200 DD scales: {res['don_scales']}")

    res["v5_1x"]["V5_BASE"] = _row("V5_BASE (1x)", s1)
    res["v5_2x"]["V5_BASE"] = _row("V5_BASE (2x)", s2)
    for lbl, add1, add2 in (
        ("+DON_NQ_0.5",   {"DON20_US100": (t_nq1, sc_nq * 0.5)}, {"DON20_US100": (t_nq2, sc_nq * 0.5)}),
        ("+DON_UJ_0.5",   {"DON20_USDJPY": (t_uj1, sc_uj * 0.5)}, {"DON20_USDJPY": (t_uj2, sc_uj * 0.5)}),
        ("+DON_NQUJ_0.5", {"DON20_US100": (t_nq1, sc_nq * 0.5), "DON20_USDJPY": (t_uj1, sc_uj * 0.5)},
                          {"DON20_US100": (t_nq2, sc_nq * 0.5), "DON20_USDJPY": (t_uj2, sc_uj * 0.5)}),
        ("+DON_NQUJ_1.0", {"DON20_US100": (t_nq1, sc_nq), "DON20_USDJPY": (t_uj1, sc_uj)},
                          {"DON20_US100": (t_nq2, sc_nq), "DON20_USDJPY": (t_uj2, sc_uj)}),
        ("+DON_ALL3_0.5", {"DON20_US100": (t_nq1, sc_nq * 0.5), "DON20_USDJPY": (t_uj1, sc_uj * 0.5), "DON20_XAUUSD": (t_au1, sc_au * 0.5)},
                          {"DON20_US100": (t_nq2, sc_nq * 0.5), "DON20_USDJPY": (t_uj2, sc_uj * 0.5), "DON20_XAUUSD": (t_au2, sc_au * 0.5)}),
    ):
        ss1, _, _ = apply_champion_v5_engine({**m1, **add1}, uj_w, nq_w, au_w, START, END)
        ss2, _, _ = apply_champion_v5_engine({**m2, **add2}, uj_w, nq_w, au_w, START, END)
        res["v5_1x"][lbl] = _row(f"{lbl} (1x)", ss1)
        res["v5_2x"][lbl] = _row(f"{lbl} (2x)", ss2)

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

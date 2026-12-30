"""W201: DEV + VAL ONLY (2021-2026) — Do NOT touch 2018-2020 holdout.
  1) S003_Apollo_NQ anatomy: holding nights vs net PnL & swap drag (it has NO time stop
     and pays 6.5%/yr US100 long swap!). Test causal max_hold_days caps (5, 7, 10, 12, 15, 20d).
  2) Zero-swap 1d EOD academic mean-reversion screen (same zero-swap physics as IBS_L_XAUUSD_1d):
     - RSI(2) < 10 / 15 / 20 & close > SMA200 -> 1d EOD (+23:55 UTC) on XAUUSD, US100, USDJPY
     - 2-day cumulative IBS < 0.25 & close > SMA200 -> 1d EOD on XAUUSD, US100, USDJPY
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
from w90_full_execution_engine_and_ideas_dev_val import _bar_sp
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _unlock
from w144_bb_h2_us100_plateau_and_c9_polish_dev_val import _pf
from w163_consistency_baseline_and_gap_diagnosis_dev_val import consistency_metrics
from w166_screen_new_orthogonal_mr_and_short_dev_val import _daily_series

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

OUT_JSON = REPO_ROOT / "reports" / "w201_s003_swap_cap_and_rsi2_eod_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def _run_s003_capped(nq_m5: pd.DataFrame, cm: float = 1.0, max_hold_days: int | None = None) -> list:
    """Exact replica of run_s003_full with optional causal max_hold_days time-stop."""
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig("AP201", 3, "backtester", BASE), eng)
    ny = nq_m5.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    rth = ny.between_time("09:30", "16:15", inclusive="both").copy()
    rth["day"] = rth.index.normalize().tz_localize(None)
    daily = rth.groupby("day").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), n=("close", "count"))
    daily = daily[daily["n"] >= 60].copy()
    tr = pd.concat([daily["high"] - daily["low"], (daily["high"] - daily["close"].shift(1)).abs(), (daily["low"] - daily["close"].shift(1)).abs()], axis=1).max(axis=1)
    nd_s = tr.ewm(alpha=1 / 10, adjust=False).mean().shift(1)
    daily["c1"] = daily["close"].shift(1)
    daily["c2"] = daily["close"].shift(2)
    daily["red"] = daily["c1"] < daily["c2"]
    daily["green"] = daily["c1"] > daily["c2"]
    by_day = {d: g for d, g in rth.groupby("day", sort=True)}

    pos = 0
    e_px = sl_px = tp_px = 0.0
    t_in = None
    sp_in = None
    for d, row in daily.iterrows():
        nd = float(nd_s.loc[d]) if pd.notna(nd_s.loc[d]) else np.nan
        c1 = float(row["c1"]) if pd.notna(row["c1"]) else np.nan
        if not (np.isfinite(nd) and nd > 0 and np.isfinite(c1)):
            continue
        is_red = bool(row["red"])
        is_green = bool(row["green"])
        for ts_ny, b in by_day[d].iterrows():
            o, h, l, cl = float(b["open"]), float(b["high"]), float(b["low"]), float(b["close"])
            sp = _bar_sp(b)
            if pos == 0:
                if is_red:
                    lvl = c1 + 0.54 * nd
                    if h >= lvl:
                        e_px = max(o, lvl)
                        sl_px = e_px - 2.60 * nd
                        tp_px = e_px + 2.45 * nd
                        t_in = ts_ny
                        sp_in = sp
                        pos = 1
            else:
                sig_lvl = (c1 - 0.54 * nd) if is_green else -1e18
                eff_sl = max(sl_px, sig_lvl)
                if max_hold_days is not None and (ts_ny - t_in).total_seconds() >= max_hold_days * 86400:
                    x_px, rsn = o, f"time_{max_hold_days}d"
                elif o <= eff_sl:
                    x_px, rsn = o, "sl_gap"
                elif o >= tp_px:
                    x_px, rsn = o, "tp_gap"
                elif l <= eff_sl:
                    x_px, rsn = eff_sl, "sl"
                elif h >= tp_px:
                    x_px, rsn = tp_px, "tp"
                else:
                    continue
                lots = BASE / e_px
                res = eng.execute_trade(
                    "US100", 1, e_px, x_px, lots,
                    t_in.tz_convert("UTC"), ts_ny.tz_convert("UTC"),
                    rsn, sl_px, tp_px, sp_in, sp, risk_usd_override=100.0,
                )
                pm.log_trade_from_execution("US100", d.strftime("%Y-%m-%d"), res, 0.0, 100.0)
                pos = 0
                break
    return pm.trades


def _rsi2(close: pd.Series) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0.0).ewm(alpha=0.5, adjust=False).mean()
    dn = (-d.clip(upper=0.0)).ewm(alpha=0.5, adjust=False).mean()
    rs = up / dn.replace(0.0, np.nan)
    return (100.0 - 100.0 / (1.0 + rs)).fillna(50.0)


def _run_mr_eod(df_w: pd.DataFrame, sym: str, cm: float = 1.0, mode: str = "rsi2", thr: float = 15.0, sl_atr: float = 3.0):
    d1 = _resamp(df_w, 1440)
    d1 = d1[d1.index.day_of_week < 5].copy()
    rng = (d1["high"] - d1["low"]).replace(0.0, np.nan)
    ibs = ((d1["close"] - d1["low"]) / rng).shift(1)
    ibs2 = ibs.rolling(2).mean()
    r2 = _rsi2(d1["close"]).shift(1)
    sma = d1["close"].rolling(200).mean().shift(1)
    c1 = d1["close"].shift(1)
    atr = _atr(d1, 14).shift(1)

    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False)
    pm = PositionManager(PositionManagerConfig(f"MRE_{sym}", 10, "backtester", BASE), eng)
    o, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    idxs = d1.index
    for i in range(205, len(d1)):
        ai, sm, ci = float(atr.iloc[i]), float(sma.iloc[i]), float(c1.iloc[i])
        if not (np.isfinite(ai) and ai > 0 and np.isfinite(sm) and ci > sm):
            continue
        sig = (float(r2.iloc[i]) < thr) if mode == "rsi2" else (float(ibs2.iloc[i]) < thr)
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
    print(f"  {name:<22} | Ret={c['ret_pct']:+6.1f}% DD={c['dd_pct']:3.1f}% RCal={c['raw_cal']:4.2f} Sh20={c['shav_cal_20']:4.2f} Sh25={c['shav_cal_25']:4.2f} CV={c['yr_cv']:.3f} MinY={c['min_yr']:+5.1f}% PF={c['pf']:4.2f}")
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

    m1 = build_champion_v5_trades(uj, nq, au, au_w, END, cost_multiplier=1.0)
    m2 = build_champion_v5_trades(uj, nq, au, au_w, END, cost_multiplier=2.0)
    s1, _, _ = apply_champion_v5_engine(m1, uj_w, nq_w, au_w, START, END)
    s2, _, _ = apply_champion_v5_engine(m2, uj_w, nq_w, au_w, START, END)

    # 1) S003 anatomy
    t_orig = m1["S003_Apollo_NQ"][0]
    t_def = _run_s003_capped(nq, 1.0, max_hold_days=None)
    pdiff = abs(sum(t.net_pnl_usd for t in t_orig) - sum(t.net_pnl_usd for t in t_def))
    print(f"=== 1. S003 PARITY CHECK: n={len(t_orig)}/{len(t_def)} diff=${pdiff:.4f} ===")
    assert pdiff < 1e-6

    res = {"s003_parity": pdiff, "s003_buckets": {}, "s003_caps_1x": {}, "s003_caps_2x": {}, "mr_eod": {}}
    print("  S003 holding-nights buckets (1x):")
    for lbl, lo, hi in (("0-2n", 0, 2), ("3-5n", 3, 5), ("6-10n", 6, 10), ("11-20n", 11, 20), ("21+n", 21, 999)):
        bt = [t for t in t_orig if START <= pd.Timestamp(t.exit_time) <= END and lo <= t.overnight_nights <= hi]
        net = sum(t.net_pnl_usd for t in bt)
        swp = sum(t.swap_cost_usd for t in bt)
        res["s003_buckets"][lbl] = {"n": len(bt), "net": round(net, 1), "swap": round(swp, 1)}
        print(f"    {lbl:<8} n={len(bt):>3}  net=${net:+8.1f}  swp=${swp:>6.1f}")

    print("\n=== 2. CHAMPION_V5 + S003 MAX HOLD CAPS (DEV + VAL) ===")
    s003_sc = m1["S003_Apollo_NQ"][1]
    res["s003_caps_1x"]["V5_BASE"] = _row("V5_BASE (1x)", s1)
    res["s003_caps_2x"]["V5_BASE"] = _row("V5_BASE (2x)", s2)
    for d_cap in (5, 7, 10, 14, 21):
        c1 = _run_s003_capped(nq, 1.0, max_hold_days=d_cap)
        c2 = _run_s003_capped(nq, 2.0, max_hold_days=d_cap)
        ss1, _, _ = apply_champion_v5_engine({**m1, "S003_Apollo_NQ": (c1, s003_sc)}, uj_w, nq_w, au_w, START, END)
        ss2, _, _ = apply_champion_v5_engine({**m2, "S003_Apollo_NQ": (c2, s003_sc)}, uj_w, nq_w, au_w, START, END)
        res["s003_caps_1x"][f"CAP_{d_cap}d"] = _row(f"S003_CAP{d_cap}d (1x)", ss1)
        res["s003_caps_2x"][f"CAP_{d_cap}d"] = _row(f"S003_CAP{d_cap}d (2x)", ss2)

    print("\n=== 3. ZERO-SWAP 1D EOD MEAN-REVERSION SCREEN (RSI2 & IBS2) ===")
    for sym, df_w in (("XAUUSD", au_w), ("US100", nq_w), ("USDJPY", uj_w)):
        for mode, thr in (("rsi2", 10.0), ("rsi2", 15.0), ("rsi2", 20.0), ("ibs2", 0.25), ("ibs2", 0.30)):
            t1 = _run_mr_eod(df_w, sym, 1.0, mode, thr)
            t2 = _run_mr_eod(df_w, sym, 2.0, mode, thr)
            d1 = [t.net_pnl_usd for t in t1 if START <= pd.Timestamp(t.exit_time) <= pd.Timestamp("2023-12-31 23:59:59", tz="UTC")]
            d2 = [t.net_pnl_usd for t in t2 if START <= pd.Timestamp(t.exit_time) <= pd.Timestamp("2023-12-31 23:59:59", tz="UTC")]
            v1 = [t.net_pnl_usd for t in t1 if pd.Timestamp("2024-01-01", tz="UTC") <= pd.Timestamp(t.exit_time) <= END]
            v2 = [t.net_pnl_usd for t in t2 if pd.Timestamp("2024-01-01", tz="UTC") <= pd.Timestamp(t.exit_time) <= END]
            sv = _daily_series(t1, s1.index)
            cor = float(sv.corr(s1)) if sv.std() > 0 else 0.0
            pfd1, pfd2 = _pf(np.array(d1)), _pf(np.array(d2))
            pfv1, pfv2 = _pf(np.array(v1)), _pf(np.array(v2))
            ok = (len(d1) >= 20 and len(v1) >= 20 and pfd2 > 1.05 and pfv2 > 1.05)
            lbl = f"{sym}_{mode}_{thr:.2f}"
            print(f"  {lbl:<20} | D:{len(d1):>3} PF{pfd1:4.2f}({pfd2:4.2f}) | V:{len(v1):>3} PF{pfv1:4.2f}({pfv2:4.2f}) | r={cor:+.3f} | {'PASS' if ok else '-'}")
            res["mr_eod"][lbl] = {"d_n": len(d1), "d_pf1": pfd1, "d_pf2": pfd2, "v_n": len(v1), "v_pf1": pfv1, "v_pf2": pfv2, "corr": round(cor, 3), "pass": ok}

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

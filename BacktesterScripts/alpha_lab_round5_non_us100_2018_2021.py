"""Round 5 Cross-Asset Alpha Lab: Non-US100 Canonical Strategies (STRICTLY 2018-2021 DEV).

Zero peeking at 2022-2023 holdout! Post-lock vault permanently sealed!
Tests classic, textbook, low-turnover, cost-resistant institutional alphas across the 7
under-represented holdout-capable markets: DAX, US30, XAUUSD, USDJPY, EURUSD, EURGBP, BRENTCMDUSD.

Real Dukascopy bid/ask spreads, $3.50/lot/side comm, 2x slippage, overnight swap, SL-first,
gap-through stop fills via ExecutionEngine.resolve_bar_exit().
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))

from engine.auditor.audit import audit_script
from engine.core_engine.execution_costs import ExecutionEngine
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from engine.data_feeder.data_loader import load_bars
from BacktesterScripts.goal_holdout_2022_2023 import _rsi, _sp, _clip, _cstats, _monthly
from BacktesterScripts.promax_holdout_2022_2023 import NORM_SYMS, STARTING_EQ, _trade_metrics

DEV_START = pd.Timestamp("2018-01-01 00:00:00", tz="UTC")
DEV_END = pd.Timestamp("2022-01-01 00:00:00", tz="UTC")
MONTHS_DEV = list(pd.period_range("2018-01", "2021-12", freq="M").strftime("%Y-%m"))
REPORT_PATH = REPO_ROOT / "reports" / "alpha_lab_round5_non_us100_2018_2021.json"

NON_US100 = ["DAX", "US30", "XAUUSD", "USDJPY", "EURUSD", "EURGBP", "BRENTCMDUSD"]
_CACHE_D1: dict[str, pd.DataFrame] = {}
_CACHE_M15: dict[str, pd.DataFrame] = {}
_CACHE_SP: dict[str, float] = {}


def _d1_dev(sym: str) -> pd.DataFrame:
    if sym in _CACHE_D1:
        return _CACHE_D1[sym]
    df, _ = load_bars(sym, 60, "pre2023")
    df = df[(df.index >= pd.Timestamp("2017-01-01", tz="UTC")) & (df.index < DEV_END)].copy()
    if "spread" in df.columns:
        med_sp = float(df["spread"].dropna().median()) if df["spread"].notna().any() else 0.0
        if med_sp > 0:
            _CACHE_SP[sym] = med_sp
    d1 = df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    d1["bc"] = df["close"].resample("1D").count().reindex(d1.index).fillna(0)
    d1["sp"] = df["spread"].resample("1D").median().reindex(d1.index) if "spread" in df.columns else np.nan
    d1 = d1[d1["bc"] >= 4].copy()
    tr = pd.concat([
        d1["high"] - d1["low"],
        (d1["high"] - d1["close"].shift(1)).abs(),
        (d1["low"] - d1["close"].shift(1)).abs(),
    ], axis=1).max(axis=1)
    d1["atr"] = tr.rolling(14).mean().shift(1)
    d1["sma200"] = d1["close"].rolling(200, min_periods=60).mean()
    d1["sma50"] = d1["close"].rolling(50).mean()
    d1["sma5"] = d1["close"].rolling(5).mean()
    d1["ema20"] = d1["close"].ewm(span=20, adjust=False).mean()
    d1["ema50"] = d1["close"].ewm(span=50, adjust=False).mean()
    d1["rsi2"] = _rsi(d1["close"], 2)
    rng = (d1["high"] - d1["low"]).replace(0, np.nan)
    d1["ibs"] = (d1["close"] - d1["low"]) / rng
    _CACHE_D1[sym] = d1
    return d1


def _m15_dev(sym: str) -> pd.DataFrame:
    if sym in _CACHE_M15:
        return _CACHE_M15[sym]
    df, _ = load_bars(sym, 15, "pre2023")
    df = df[(df.index >= pd.Timestamp("2017-11-01", tz="UTC")) & (df.index < DEV_END)].copy()
    _CACHE_M15[sym] = df
    return df


def _sp_val(sp_arr, i: int, sym: str):
    v = _sp(sp_arr, i, sym)
    if v is not None:
        return v
    return _CACHE_SP.get(sym)


def _eval(name: str, sym: str, fn) -> dict | None:
    t1 = _clip(fn(1.0), DEV_START, DEV_END, True)
    if len(t1) < 18:
        return None
    m1 = _trade_metrics(t1)
    if m1["pf"] < 1.05:
        return None
    t2 = _clip(fn(2.0), DEV_START, DEV_END, True)
    m2 = _trade_metrics(t2)
    ms = _monthly(t1, MONTHS_DEV, 1.0)
    cs = _cstats(ms, 4.0)
    h1 = float(ms.loc["2018-01":"2019-12"].sum())
    h2 = float(ms.loc["2020-01":"2021-12"].sum())
    return {
        "name": name, "sym": sym, "n": len(t1),
        "pf1": round(m1["pf"], 3), "pf2": round(m2["pf"], 3),
        "net1": round(cs["end"] - 100.0, 2), "net2": round(_cstats(_monthly(t2, MONTHS_DEV, 1.0), 4.0)["end"] - 100.0, 2),
        "dd": round(cs["dd"], 2), "cal": round(cs["calmar"], 2), "sh": round(cs["sharpe"], 2),
        "h1": round(h1, 2), "h2": round(h2, 2),
    }


def _exec_d1_hold(sym: str, cm: float, cond_fn, hold_days: int, sl_atr: float, exit_fn=None, swap: bool = True) -> list:
    d1 = _d1_dev(sym)
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    a = d1["atr"].to_numpy(); sp = d1["sp"].to_numpy(); days = d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=swap, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"R5_{sym}", 61, "backtester", STARTING_EQ), eng)
    i, n = 65, len(d1)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0:
            dr = cond_fn(d1, i)
            if dr != 0:
                ei = i + 1; entry = float(op[ei]); sl_px = entry - dr * sl_atr * float(a[i])
                xi = min(n - 1, ei + hold_days); xp = float(c[xi]); rsn = f"t_{hold_days}d"
                for k in range(ei, xi + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None:
                        xp, xi, rsn = hit[0], k, hit[1]; break
                    if exit_fn is not None and k > ei and exit_fn(d1, k, dr):
                        xi = min(n - 1, k + 1); xp = float(op[xi]); rsn = "sig_x"; break
                ds = days[ei].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(
                        sym, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None,
                        _sp_val(sp, ei, sym), _sp_val(sp, xi, sym), risk_usd_override=ru
                    ), er, ru)
                    i = xi + 1; continue
        i += 1
    return pm.trades


def _run_tsmom(sym: str, cm: float, lb: int, hold: int) -> list:
    d1 = _d1_dev(sym)
    ret = (d1["close"] / d1["close"].shift(lb) - 1.0).to_numpy()
    def cond(_, i):
        return (1 if ret[i] > 0 else -1) if np.isfinite(ret[i]) and abs(ret[i]) > 0 else 0
    return _exec_d1_hold(sym, cm, cond, hold, 2.5, swap=True)


def _run_ema_cross(sym: str, cm: float) -> list:
    d1 = _d1_dev(sym)
    e20, e50 = d1["ema20"].to_numpy(), d1["ema50"].to_numpy()
    def cond(_, i):
        if i < 2 or not (np.isfinite(e20[i-1]) and np.isfinite(e50[i-1])): return 0
        if e20[i-1] <= e50[i-1] and e20[i] > e50[i]: return 1
        if e20[i-1] >= e50[i-1] and e20[i] < e50[i]: return -1
        return 0
    def ex(_, k, dr):
        return (dr == 1 and e20[k] < e50[k]) or (dr == -1 and e20[k] > e50[k])
    return _exec_d1_hold(sym, cm, cond, 40, 2.5, exit_fn=ex, swap=True)


def _run_donchian(sym: str, cm: float, ent: int, ext: int, long_only: bool = False) -> list:
    d1 = _d1_dev(sym)
    hi_e = d1["high"].rolling(ent).max().shift(1).to_numpy()
    lo_e = d1["low"].rolling(ent).min().shift(1).to_numpy()
    hi_x = d1["high"].rolling(ext).max().shift(1).to_numpy()
    lo_x = d1["low"].rolling(ext).min().shift(1).to_numpy()
    c = d1["close"].to_numpy()
    def cond(_, i):
        if c[i] > hi_e[i]: return 1
        if (not long_only) and c[i] < lo_e[i]: return -1
        return 0
    def ex(_, k, dr):
        return (dr == 1 and c[k] < lo_x[k]) or (dr == -1 and c[k] > hi_x[k])
    return _exec_d1_hold(sym, cm, cond, 60, 2.5, exit_fn=ex, swap=True)


def _run_crsi2(sym: str, cm: float, cum: bool = False) -> list:
    d1 = _d1_dev(sym)
    r2 = d1["rsi2"].to_numpy(); s2 = d1["sma200"].to_numpy(); s5 = d1["sma5"].to_numpy(); c = d1["close"].to_numpy()
    def cond(_, i):
        if i < 2 or not (np.isfinite(s2[i]) and np.isfinite(r2[i]) and np.isfinite(r2[i-1])): return 0
        if cum:
            return 1 if (c[i] > s2[i] and (r2[i] + r2[i-1]) < 35.0) else 0
        return 1 if (c[i] > s2[i] and r2[i] < 10.0) else 0
    def ex(_, k, dr):
        return c[k] > s5[k]
    return _exec_d1_hold(sym, cm, cond, 10, 2.5, exit_fn=ex, swap=True)


def _run_ibs_solo(sym: str, cm: float) -> list:
    d1 = _d1_dev(sym)
    ibs = d1["ibs"].to_numpy(); h = d1["high"].to_numpy(); c = d1["close"].to_numpy()
    def cond(_, i):
        return 1 if (np.isfinite(ibs[i]) and ibs[i] < 0.20) else 0
    def ex(_, k, dr):
        return c[k] > h[k - 1]
    return _exec_d1_hold(sym, cm, cond, 5, 2.5, exit_fn=ex, swap=True)


def _run_tom(sym: str, cm: float) -> list:
    d1 = _d1_dev(sym)
    days = d1.index
    # Identify last trading day of each month -> enter next open? Classic TOM: last 1 day + first 3 days = buy close of T-2 (last 2 trading days of month) exit after 4 trading days.
    ym = days.to_period("M") if days.tz is None else days.tz_localize(None).to_period("M")
    pos_from_end = np.zeros(len(days), dtype=int)
    for _, grp in pd.Series(np.arange(len(days))).groupby(ym):
        idxs = grp.to_numpy()
        for j, idx in enumerate(idxs):
            pos_from_end[idx] = len(idxs) - 1 - j
    def cond(_, i):
        return 1 if pos_from_end[i] == 2 else 0
    return _exec_d1_hold(sym, cm, cond, 5, 2.5, swap=True)


def _run_atr_bo(sym: str, cm: float, mult: float = 1.25) -> list:
    d1 = _d1_dev(sym)
    c = d1["close"].to_numpy(); a = d1["atr"].to_numpy()
    def cond(_, i):
        if i < 2 or not (np.isfinite(a[i]) and a[i] > 0): return 0
        mv = c[i] - c[i - 1]
        if mv > mult * a[i]: return 1
        if mv < -mult * a[i]: return -1
        return 0
    return _exec_d1_hold(sym, cm, cond, 5, 2.0, swap=True)


def _run_day_bo_m15(sym: str, cm: float, kind: str) -> list:
    df = _m15_dev(sym)
    loc = df.copy(); loc["day"] = loc.index.normalize()
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"DB5_{sym}_{kind}", 63, "backtester", STARTING_EQ), eng)
    d_hi, d_lo, d_rng = [], [], []
    for d, g in loc.groupby("day", sort=True):
        if len(g) < 16: continue
        if d >= DEV_START and d < DEV_END and len(d_rng) >= 8:
            ok = (d_hi[-1] < d_hi[-2] and d_lo[-1] > d_lo[-2] and d_rng[-1] > 0) if kind == "id" else (d_rng[-1] > 0 and d_rng[-1] <= min(d_rng[-7:]))
            if ok:
                tu, td, su, sd = d_hi[-1], d_lo[-1], d_lo[-1], d_hi[-1]
                op, h, l, c = g["open"].to_numpy(), g["high"].to_numpy(), g["low"].to_numpy(), g["close"].to_numpy()
                sp = g["spread"].to_numpy() if "spread" in g.columns else None; idxs = g.index
                dr, entry, sl_px = 0, 0.0, 0.0
                for k in range(len(g)):
                    if dr == 0:
                        hu, hd = h[k] >= tu, l[k] <= td
                        if hu and hd:
                            dr, entry, sl_px = 1, max(float(op[k]), tu), su
                            ds = d.strftime("%Y-%m-%d")
                            if dr * (entry - sl_px) > 0 and pm.request_signal_slot(sym, ds):
                                lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                                pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, sl_px, lots, idxs[k], idxs[k], "ambig_sl", sl_px, None, _sp_val(sp, k, sym), _sp_val(sp, k, sym), risk_usd_override=ru), er, ru)
                            dr = 99; break
                        if hu: dr, entry, sl_px = 1, max(float(op[k]), tu), su
                        elif hd: dr, entry, sl_px = -1, min(float(op[k]), td), sd
                        if dr != 0:
                            if dr * (entry - sl_px) <= 0: dr = 99; break
                            hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                            if hit is not None:
                                ds = d.strftime("%Y-%m-%d")
                                if pm.request_signal_slot(sym, ds):
                                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, hit[0], lots, idxs[k], idxs[k], hit[1], sl_px, None, _sp_val(sp, k, sym), _sp_val(sp, k, sym), risk_usd_override=ru), er, ru)
                                dr = 99; break
                    else:
                        hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                        if hit is not None:
                            ds = d.strftime("%Y-%m-%d")
                            if pm.request_signal_slot(sym, ds):
                                lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                                pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, hit[0], lots, idxs[k], idxs[k], hit[1], sl_px, None, _sp_val(sp, k, sym), _sp_val(sp, k, sym), risk_usd_override=ru), er, ru)
                            dr = 99; break
                if 0 < abs(dr) < 90:
                    ds = d.strftime("%Y-%m-%d")
                    if pm.request_signal_slot(sym, ds):
                        lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                        pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, float(c[-1]), lots, idxs[0], idxs[-1], "eod", sl_px, None, _sp_val(sp, 0, sym), _sp_val(sp, -1, sym), risk_usd_override=ru), er, ru)
        d_hi.append(float(g["high"].max())); d_lo.append(float(g["low"].min())); d_rng.append(d_hi[-1] - d_lo[-1])
    return pm.trades


def _run_dax_orb(cm: float) -> list:
    df = _m15_dev("DAX")
    loc = df.copy(); loc["day"] = loc.index.normalize(); loc["hr"] = loc.index.hour
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig("DAX_ORB", 64, "backtester", STARTING_EQ), eng)
    for d, g in loc.groupby("day", sort=True):
        if d < DEV_START or d >= DEV_END or len(g) < 16: continue
        # 07:00-08:00 UTC = 08:00-09:00 CET (London/Frankfurt pre-Xetra & Xetra open)
        orr = g[(g["hr"] == 7)]
        post = g[(g["hr"] >= 8) & (g["hr"] <= 16)]
        if len(orr) < 3 or len(post) < 8: continue
        hi, lo = float(orr["high"].max()), float(orr["low"].min())
        if hi <= lo: continue
        op, h, l, c = post["open"].to_numpy(), post["high"].to_numpy(), post["low"].to_numpy(), post["close"].to_numpy()
        sp = post["spread"].to_numpy() if "spread" in post.columns else None; idxs = post.index
        dr, ei, entry, sl_px = 0, -1, 0.0, 0.0
        for k in range(len(post)):
            if dr == 0:
                if c[k] > hi and k + 1 < len(post):
                    dr, ei, entry, sl_px = 1, k + 1, float(op[k + 1]), lo
                elif c[k] < lo and k + 1 < len(post):
                    dr, ei, entry, sl_px = -1, k + 1, float(op[k + 1]), hi
            elif k >= ei:
                hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                if hit is not None:
                    ds = d.strftime("%Y-%m-%d")
                    if dr * (entry - sl_px) > 0 and pm.request_signal_slot("DAX", ds):
                        lots, ru, er = pm.calculate_position_size("DAX", entry, sl_px, 0.01)
                        pm.log_trade_from_execution("DAX", ds, eng.execute_trade("DAX", dr, entry, hit[0], lots, idxs[ei], idxs[k], hit[1], sl_px, None, _sp_val(sp, ei, "DAX"), _sp_val(sp, k, "DAX"), risk_usd_override=ru), er, ru)
                    dr = 99; break
        if 0 < abs(dr) < 90:
            ds = d.strftime("%Y-%m-%d")
            if dr * (entry - sl_px) > 0 and pm.request_signal_slot("DAX", ds):
                lots, ru, er = pm.calculate_position_size("DAX", entry, sl_px, 0.01)
                pm.log_trade_from_execution("DAX", ds, eng.execute_trade("DAX", dr, entry, float(c[-1]), lots, idxs[ei], idxs[-1], "eod", sl_px, None, _sp_val(sp, ei, "DAX"), _sp_val(sp, -1, "DAX"), risk_usd_override=ru), er, ru)
    return pm.trades


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    results: list[dict] = []
    tests = []
    for sym in NON_US100:
        tests += [
            (f"TSMOM20_{sym}",   sym, lambda cm, s=sym: _run_tsmom(s, cm, 20, 5)),
            (f"TSMOM60_{sym}",   sym, lambda cm, s=sym: _run_tsmom(s, cm, 60, 20)),
            (f"EMA20_50_{sym}",  sym, lambda cm, s=sym: _run_ema_cross(s, cm)),
            (f"DC20_10_{sym}",   sym, lambda cm, s=sym: _run_donchian(s, cm, 20, 10, False)),
            (f"DC20_10L_{sym}",  sym, lambda cm, s=sym: _run_donchian(s, cm, 20, 10, True)),
            (f"DC55_20_{sym}",   sym, lambda cm, s=sym: _run_donchian(s, cm, 55, 20, False)),
            (f"CRSI2_{sym}",     sym, lambda cm, s=sym: _run_crsi2(s, cm, False)),
            (f"CumRSI2_{sym}",   sym, lambda cm, s=sym: _run_crsi2(s, cm, True)),
            (f"IBS_{sym}",       sym, lambda cm, s=sym: _run_ibs_solo(s, cm)),
            (f"ATRBO125_{sym}",  sym, lambda cm, s=sym: _run_atr_bo(s, cm, 1.25)),
        ]
    for sym in ("DAX", "US30", "US100"):
        tests.append((f"TOM_{sym}", sym, lambda cm, s=sym: _run_tom(s, cm)))
    for sym in ("DAX", "US30", "EURGBP", "BRENTCMDUSD"):
        tests.append((f"M15_ID_{sym}", sym, lambda cm, s=sym: _run_day_bo_m15(s, cm, "id")))
        tests.append((f"M15_NR7_{sym}", sym, lambda cm, s=sym: _run_day_bo_m15(s, cm, "nr7")))
    tests.append(("DAX_ORB_07UTC", "DAX", lambda cm: _run_dax_orb(cm)))

    print(f"\nRunning {len(tests)} canonical non-US100 tests strictly on 2018-2021 DEV...", flush=True)
    for name, sym, fn in tests:
        r = _eval(name, sym, fn)
        if r is not None:
            results.append(r)

    results.sort(key=lambda x: (x["pf2"] >= 1.08 and x["pf1"] >= 1.25 and x["cal"] >= 0.30, x["cal"]), reverse=True)
    winners = [r for r in results if r["pf1"] >= 1.25 and r["pf2"] >= 1.08 and r["cal"] >= 0.30 and r["h1"] > -2.0 and r["h2"] > -2.0]

    print(f"\n=== ROUND 5 NON-US100 WINNERS ({len(winners)} / {len(tests)} tested; H1 & H2 checked!) ===")
    for r in winners:
        print(f"  {r['name']:20s} | n={r['n']:3d} | PF1={r['pf1']:.3f} PF2={r['pf2']:.3f} | Net=${r['net1']:+6.2f} (2x=${r['net2']:+6.2f}) | DD={r['dd']:5.2f}% Cal={r['cal']:+.2f} Sh={r['sh']:+.2f} | H1=${r['h1']:+.1f} H2=${r['h2']:+.1f}")

    print("\n--- Top Runners-Up (PF >= 1.15) ---")
    for r in [x for x in results if x not in winners and x["pf1"] >= 1.15][:12]:
        print(f"  {r['name']:20s} | n={r['n']:3d} | PF1={r['pf1']:.3f} PF2={r['pf2']:.3f} | Net=${r['net1']:+6.2f} (2x=${r['net2']:+6.2f}) | DD={r['dd']:5.2f}% Cal={r['cal']:+.2f} | H1=${r['h1']:+.1f} H2=${r['h2']:+.1f}")

    REPORT_PATH.write_text(json.dumps({"n_tested": len(tests), "winners": winners, "all_pos": results}, indent=2))
    print(f"\nSAVED: {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()

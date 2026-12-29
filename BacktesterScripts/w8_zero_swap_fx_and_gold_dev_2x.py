"""WAVE 8: Mechanism & Plateau Audit — S004U_XAUUSD 3x3, H0_W1R FX/Gold, & All-Weekday Pullback vs Tuesday Placebo (DEV 2018-2021).

Key scientific check:
  If TTUE_LS_0SW works across ALL weekdays (not just Tuesday), the real edge is a generic
  zero-swap intraday 1-day-pullback reversion (5x more trades & zero calendar curve-fit!).
  Also checks S004U_XAUUSD 3x3 plateau + L/S split + zero-swap daily-flat H0_W1R on USDJPY/EURUSD/XAUUSD/US30!

STRICTLY 2018-01-01 .. 2021-12-31 UTC DEV ONLY! Zero peeking at 2022-2023! Vault >=2024 sealed!
All runs use ExecutionEngine(include_swap=True) at 1x and 2x REAL Dukascopy costs!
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
from engine.research.walk_forward import (
    compute_normalized_return,
    cost_decomposition,
    true_daily_drawdown_pct,
)
from BacktesterScripts.goal_holdout_2022_2023 import STARTING_EQ, _clip, _sp
from BacktesterScripts.promax_holdout_2022_2023 import NORM_SYMS, REAL_SPREAD_FLOOR, _trade_metrics

DEV_START = pd.Timestamp("2018-01-01 00:00:00", tz="UTC")
DEV_END = pd.Timestamp("2022-01-01 00:00:00", tz="UTC")
DAYS_DEV = pd.date_range("2018-01-01", "2021-12-31", freq="D", tz="UTC")
OUT_JSON = REPO_ROOT / "reports" / "w8_zero_swap_fx_and_gold_dev_2x.json"

_BC: dict[tuple[str, int], pd.DataFrame] = {}
_DC: dict[str, pd.DataFrame] = {}


def _bars(sym: str, tf: int = 60) -> pd.DataFrame:
    k = (sym, tf)
    if k not in _BC:
        df, _ = load_bars(sym, tf, "pre2023")
        df = df[(df.index >= pd.Timestamp("2017-01-01", tz="UTC")) & (df.index < DEV_END)].copy()
        _BC[k] = df
    return _BC[k]


def _d1(sym: str) -> pd.DataFrame:
    if sym in _DC:
        return _DC[sym]
    df = _bars(sym, 60)
    d1 = df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    bc = df["close"].resample("1D").count().reindex(d1.index).fillna(0)
    d1["sp"] = df["spread"].resample("1D").median().reindex(d1.index) if "spread" in df.columns else np.nan
    d1 = d1[bc >= 4].copy()
    tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()], axis=1).max(axis=1)
    d1["atr"] = tr.rolling(14).mean()
    d1["sma50"] = d1["close"].rolling(50).mean()
    _DC[sym] = d1
    return d1


def _bar_sp(arr_sp: np.ndarray, idx: int, sym: str) -> float | None:
    if idx < len(arr_sp) and np.isfinite(arr_sp[idx]) and arr_sp[idx] > 0:
        return float(arr_sp[idx])
    return REAL_SPREAD_FLOOR.get(sym)


def _sess_map(sym: str, use_ny_cash: bool = False) -> dict:
    df = _bars(sym, 15)
    if use_ny_cash:
        tz_i = df.index.tz_convert("America/New_York")
        mods = tz_i.hour * 60 + tz_i.minute
        sub = df[(mods >= 570) & (mods <= 960)]
        keys = sub.index.tz_convert("America/New_York").normalize().tz_localize(None).tz_localize("UTC")
    else:
        hrs = df.index.hour
        sub = df[(hrs >= 7) & (hrs < 20)]
        keys = sub.index.normalize()
    out = {}
    sp_col = "spread" in sub.columns
    for d, g in sub.groupby(keys, sort=True):
        if len(g) < 6:
            continue
        out[d] = (g.index, g["open"].to_numpy(float), g["high"].to_numpy(float), g["low"].to_numpy(float), g["close"].to_numpy(float), g["spread"].to_numpy(float) if sp_col else np.full(len(g), np.nan))
    return out


def _daily(trades: list) -> pd.Series:
    p = np.zeros(len(DAYS_DEV), dtype=float)
    imap = {d: i for i, d in enumerate(DAYS_DEV)}
    for t in trades:
        ts = pd.Timestamp(t.exit_time)
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
        i = imap.get(ts.normalize())
        if i is not None:
            p[i] += float(t.net_pnl_usd)
    return pd.Series(p, index=DAYS_DEV)


def _eval(name: str, fam: str, sym: str, fn, min_n: int = 16) -> dict | None:
    t1 = _clip(fn(1.0), DEV_START, DEV_END, True)
    if len(t1) < min_n:
        return None
    t2 = _clip(fn(2.0), DEV_START, DEV_END, True)
    m1 = _trade_metrics(t1, 1.0, 4.0)
    m2 = _trade_metrics(t2, 1.0, 4.0)
    c1 = cost_decomposition(t1)
    c2 = cost_decomposition(t2)
    d2 = _daily(t2)
    nr2 = compute_normalized_return(d2, goal_monthly_pct=3.0, starting_eq=STARTING_EQ, shave_frac=0.70)
    dd2 = true_daily_drawdown_pct(d2, STARTING_EQ)
    h1 = float(d2.loc[d2.index < pd.Timestamp("2020-01-01", tz="UTC")].sum())
    h2 = float(d2.loc[d2.index >= pd.Timestamp("2020-01-01", tz="UTC")].sum())
    pl2 = sum(float(t.net_pnl_usd) for t in t2 if t.direction == 1)
    ps2 = sum(float(t.net_pnl_usd) for t in t2 if t.direction == -1)
    return {
        "name": name, "fam": fam, "sym": sym, "n": len(t1),
        "nl": sum(1 for t in t1 if t.direction == 1),
        "ns": sum(1 for t in t1 if t.direction == -1),
        "pl2": round(pl2, 2), "ps2": round(ps2, 2),
        "pf1": round(m1["pf"], 3), "pf2": round(m2["pf"], 3),
        "net1": round(m1["net"], 2), "net2": round(m2["net"], 2),
        "sh_med_m2": nr2.shaved_above_median_mo_pct,
        "yr2": nr2.annual_pnl, "yp2": nr2.years_positive,
        "h1": round(h1, 2), "h2": round(h2, 2),
        "dd2": dd2, "fr1": c1["fric_pct_of_gross"], "swp2": c2["swap_usd"], "swp_pct": c1["swap_pct_of_fric"],
    }


def run_s004_grid(sym: str, cm: float, lb: int, tp_r: float, max_d: int = 5) -> list:
    d1 = _d1(sym)
    op, hi, lo, cl, atr, sp, days = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy(), d1["atr"].to_numpy(), d1["sp"].to_numpy(), d1.index
    hh = d1["high"].shift(1).rolling(lb).max().to_numpy()
    ll = d1["low"].shift(1).rolling(lb).min().to_numpy()
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"S004G_{sym}_{lb}_{tp_r}", 1401, "backtester", STARTING_EQ), eng)
    i, n = lb + 16, len(d1)
    while i < n - 3:
        if DEV_START <= days[i] < DEV_END and np.isfinite(atr[i]) and atr[i] > 0 and np.isfinite(hh[i]) and np.isfinite(ll[i]):
            dr, sl_px = 0, 0.0
            if hi[i] > hh[i] and cl[i] < hh[i]:
                dr, sl_px = -1, float(hi[i]) + 0.25 * float(atr[i])
            elif lo[i] < ll[i] and cl[i] > ll[i]:
                dr, sl_px = 1, float(lo[i]) - 0.25 * float(atr[i])
            if dr != 0:
                ei = i + 1
                entry = float(op[ei])
                risk = abs(entry - sl_px)
                if risk > 0.1 * float(atr[i]):
                    tp_px = entry + dr * tp_r * risk
                    xi_max = min(n - 1, ei + max_d)
                    xi, xp, rsn = xi_max, float(cl[xi_max]), f"t{max_d}d"
                    for k in range(ei, xi_max + 1):
                        hit = eng.resolve_bar_exit(dr, float(op[k]), float(hi[k]), float(lo[k]), sl_px, tp_px)
                        if hit is not None:
                            xp, xi, rsn = hit[0], k, hit[1]
                            break
                    ds = days[ei].strftime("%Y-%m-%d")
                    if pm.request_signal_slot(sym, ds):
                        lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                        pm.log_trade_from_execution(
                            sym, ds,
                            eng.execute_trade(sym, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, tp_px, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru),
                            er_r, ru,
                        )
                        i = xi + 1
                        continue
        i += 1
    return pm.trades


def run_h0_w1r(sym: str, cm: float, sess_map: dict, th_mult: float = 1.0) -> list:
    df = _bars(sym, 60)
    w = df.resample("W-FRI").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    tr = pd.concat([w["high"] - w["low"], (w["high"] - w["close"].shift(1)).abs(), (w["low"] - w["close"].shift(1)).abs()], axis=1).max(axis=1)
    w["atr"] = tr.rolling(8).mean()
    cl, a, days = w["close"].to_numpy(), w["atr"].to_numpy(), w.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"H0W1_{sym}_{th_mult}", 1402, "backtester", STARTING_EQ), eng)
    for i in range(12, len(w) - 2):
        if not (DEV_START <= days[i] < DEV_END) or not np.isfinite(a[i]) or a[i] <= 0:
            continue
        mv = cl[i] - cl[i - 1]
        if abs(mv) < th_mult * a[i]:
            continue
        dr = -1 if mv > 0 else 1
        w_start = days[i + 1] - pd.Timedelta(days=4)
        for off in range(5):
            td = (w_start + pd.Timedelta(days=off)).normalize()
            if td >= DEV_END:
                break
            sess = sess_map.get(td)
            if sess is None:
                continue
            ts_a, op_a, hi_a, lo_a, cl_a, sp_a = sess
            entry = float(op_a[0])
            sl_px = entry - dr * 0.90 * float(a[i])
            xp, tout, rsn, xi = float(cl_a[-1]), ts_a[-1], "eod", len(cl_a) - 1
            for k in range(len(op_a)):
                hit = eng.resolve_bar_exit(dr, float(op_a[k]), float(hi_a[k]), float(lo_a[k]), sl_px, None)
                if hit is not None:
                    xp, rsn, tout, xi = hit[0], hit[1], ts_a[k], k
                    break
            ds = td.strftime("%Y-%m-%d")
            if pm.request_signal_slot(sym, ds):
                lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                pm.log_trade_from_execution(
                    sym, ds,
                    eng.execute_trade(sym, dr, entry, xp, lots, ts_a[0], tout, rsn, sl_px, None, _bar_sp(sp_a, 0, sym), _bar_sp(sp_a, xi, sym), risk_usd_override=ru),
                    er_r, ru,
                )
    return pm.trades


def run_dow_pullback(sym: str, cm: float, sess_map: dict, dow: int | None = None, th_atr: float = 0.25) -> list:
    """dow=None tests ALL weekdays (generic 1d pullback reversion!); dow=0..4 checks specific weekday."""
    d1 = _d1(sym)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"DOW_{sym}_{dow}", 1403, "backtester", STARTING_EQ), eng)
    days = d1.index
    for i in range(60, len(days) - 1):
        td = days[i + 1]
        if not (DEV_START <= td < DEV_END):
            continue
        if dow is not None and td.weekday() != dow:
            continue
        atr = float(d1["atr"].iloc[i])
        s50 = float(d1["sma50"].iloc[i])
        if not (np.isfinite(atr) and atr > 0 and np.isfinite(s50)):
            continue
        prev_ret = float(d1["close"].iloc[i] - d1["open"].iloc[i])
        dr = 0
        if prev_ret < -th_atr * atr:
            dr = 1
        elif prev_ret > th_atr * atr and float(d1["close"].iloc[i]) < s50:
            dr = -1
        if dr == 0:
            continue
        sess = sess_map.get(td)
        if sess is None:
            continue
        ts_a, op_a, hi_a, lo_a, cl_a, sp_a = sess
        entry = float(op_a[0])
        sl_px = entry - dr * 1.25 * atr
        xp, tout, rsn, xi = float(cl_a[-1]), ts_a[-1], "eod", len(cl_a) - 1
        for k in range(len(op_a)):
            hit = eng.resolve_bar_exit(dr, float(op_a[k]), float(hi_a[k]), float(lo_a[k]), sl_px, None)
            if hit is not None:
                xp, rsn, tout, xi = hit[0], hit[1], ts_a[k], k
                break
        ds = td.strftime("%Y-%m-%d")
        if pm.request_signal_slot(sym, ds):
            lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
            pm.log_trade_from_execution(
                sym, ds,
                eng.execute_trade(sym, dr, entry, xp, lots, ts_a[0], tout, rsn, sl_px, None, _bar_sp(sp_a, 0, sym), _bar_sp(sp_a, xi, sym), risk_usd_override=ru),
                er_r, ru,
            )
    return pm.trades


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    results: list[dict] = []

    def add(name: str, fam: str, sym: str, fn, min_n: int = 16) -> None:
        r = _eval(name, fam, sym, fn, min_n=min_n)
        if r is not None:
            results.append(r)

    sm_ny = {s: _sess_map(s, True) for s in ["US100", "US30"]}
    sm_utc = {s: _sess_map(s, False) for s in ["USDJPY", "EURUSD", "XAUUSD"]}

    # 1. S004U_XAUUSD & EURGBP 3x3 Plateau (lb in {8, 10, 14, 20} x tp_r in {2.0, 2.5, 3.0})
    for s in ["XAUUSD", "EURGBP"]:
        for lb in [8, 10, 14, 20]:
            for tpr in [2.0, 2.5, 3.0]:
                add(f"S004G_{s}_l{lb}_r{tpr}", f"S004G_{s}", s, lambda cm, s=s, lb=lb, tpr=tpr: run_s004_grid(s, cm, lb, tpr))

    # 2. H0_W1R Zero-Swap Weekly Reversal Plateau
    for s, sm in [("US30", sm_ny["US30"]), ("US100", sm_ny["US100"]), ("USDJPY", sm_utc["USDJPY"]), ("EURUSD", sm_utc["EURUSD"]), ("XAUUSD", sm_utc["XAUUSD"])]:
        for th in [0.8, 1.0, 1.2]:
            add(f"H0W1_{s}_t{th}", f"H0W1_{s}", s, lambda cm, s=s, sm=sm, th=th: run_h0_w1r(s, cm, sm, th), min_n=40)

    # 3. Weekday Placebo Check vs ALL-WEEKDAY Generic 1d Pullback (ZERO SWAP!)
    for s in ["US100", "US30"]:
        add(f"PB1D_ALL_{s}_0.25", "PB1D_ALL", s, lambda cm, s=s: run_dow_pullback(s, cm, sm_ny[s], None, 0.25))
        add(f"PB1D_ALL_{s}_0.50", "PB1D_ALL", s, lambda cm, s=s: run_dow_pullback(s, cm, sm_ny[s], None, 0.50))
        add(f"PB1D_ALL_{s}_0.75", "PB1D_ALL", s, lambda cm, s=s: run_dow_pullback(s, cm, sm_ny[s], None, 0.75))
        for wd, nm in [(0, "Mon"), (1, "Tue"), (2, "Wed"), (3, "Thu"), (4, "Fri")]:
            add(f"PB1D_{nm}_{s}", f"PB1D_DOW_{s}", s, lambda cm, s=s, wd=wd: run_dow_pullback(s, cm, sm_ny[s], wd, 0.25))

    OUT_JSON.write_text(json.dumps({"period": "DEV_ONLY_2018_2021", "n_tests": len(results), "all_results": results}, indent=2))

    print(f"\n=== WAVE 8 PLATEAU & PLACEBO AUDIT DEV (2018-2021) | N={len(results)} ===")
    for tag in ["S004G_XAUUSD", "S004G_EURGBP", "H0W1_", "PB1D_ALL", "PB1D_DOW_US100", "PB1D_DOW_US30"]:
        rows = [r for r in results if r["fam"].startswith(tag)]
        pos2 = sum(1 for r in rows if r["pf2"] > 1.0 and r["net2"] > 0)
        print(f"\n--- {tag} ({pos2}/{len(rows)} positive @ 2x) ---")
        for r in rows:
            print(f"  {r['name']:<24} N={r['n']:3d} (L{r['nl']}/S{r['ns']}, L2={r['pl2']:+5.1f} S2={r['ps2']:+5.1f}) PF1={r['pf1']:.2f} PF2={r['pf2']:.2f} Net2={r['net2']:+5.1f} YP={r['yp2']} H1/2={r['h1']:+4.1f}/{r['h2']:+4.1f} Fr1={r['fr1']:4.1f}% Swp={r['swp_pct']:4.1f}%")


if __name__ == "__main__":
    main()

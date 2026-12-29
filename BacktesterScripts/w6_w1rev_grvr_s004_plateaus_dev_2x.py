"""WAVE 6: Deep Plateau Audit for W1_REV, GRVR Crisis, H0_STR_NY, Turnaround-Tuesday & Universal S004 (DEV 2018-2021).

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
OUT_JSON = REPO_ROOT / "reports" / "w6_w1rev_grvr_s004_plateaus_dev_2x.json"

MKTS = ["US100", "US30", "XAUUSD", "BRENTCMDUSD", "USDJPY", "EURUSD", "EURGBP"]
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
    d1["ret1"] = d1["close"].pct_change(1)
    d1["rv10"] = d1["ret1"].rolling(10).std(ddof=1)
    d1["rv60"] = d1["ret1"].rolling(60).std(ddof=1)
    d1["sma50"] = d1["close"].rolling(50).mean()
    d1["chg_atr"] = (d1["close"] - d1["close"].shift(1)) / d1["atr"].replace(0, np.nan)
    _DC[sym] = d1
    return d1


def _bar_sp(arr_sp: np.ndarray, idx: int, sym: str) -> float | None:
    if idx < len(arr_sp) and np.isfinite(arr_sp[idx]) and arr_sp[idx] > 0:
        return float(arr_sp[idx])
    return REAL_SPREAD_FLOOR.get(sym)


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
    return {
        "name": name, "fam": fam, "sym": sym, "n": len(t1),
        "nl": sum(1 for t in t1 if t.direction == 1),
        "ns": sum(1 for t in t1 if t.direction == -1),
        "pf1": round(m1["pf"], 3), "pf2": round(m2["pf"], 3),
        "net1": round(m1["net"], 2), "net2": round(m2["net"], 2),
        "raw_m2": nr2.raw_monthly_pct, "sh_med_m2": nr2.shaved_above_median_mo_pct,
        "yr2": nr2.annual_pnl, "yp2": nr2.years_positive,
        "h1": round(h1, 2), "h2": round(h2, 2),
        "dd2": dd2, "fr1": c1["fric_pct_of_gross"], "swp2": c2["swap_usd"], "swp_pct": c1["swap_pct_of_fric"],
    }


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


# 1. W1_REV Plateau (full swing + zero-swap daily-flat Mon..Fri!)
def run_w1_rev(sym: str, cm: float, th_mult: float = 1.0, sl_mult: float = 1.5, zero_swap_sess: dict | None = None) -> list:
    df = _bars(sym, 60)
    w = df.resample("W-FRI").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    w["sp"] = df["spread"].resample("W-FRI").median().reindex(w.index) if "spread" in df.columns else np.nan
    tr = pd.concat([w["high"] - w["low"], (w["high"] - w["close"].shift(1)).abs(), (w["low"] - w["close"].shift(1)).abs()], axis=1).max(axis=1)
    w["atr"] = tr.rolling(8).mean()
    op, hi, lo, cl, a, sp, days = w["open"].to_numpy(), w["high"].to_numpy(), w["low"].to_numpy(), w["close"].to_numpy(), w["atr"].to_numpy(), w["sp"].to_numpy(), w.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(True if zero_swap_sess else (sym in NORM_SYMS)))
    pm = PositionManager(PositionManagerConfig(f"W1R_{sym}_{th_mult}_{sl_mult}", 1201, "backtester", STARTING_EQ), eng)
    for i in range(12, len(w) - 2):
        if not (DEV_START <= days[i] < DEV_END) or not np.isfinite(a[i]) or a[i] <= 0:
            continue
        mv = cl[i] - cl[i - 1]
        if abs(mv) < th_mult * a[i]:
            continue
        dr = -1 if mv > 0 else 1
        ei = i + 1
        if zero_swap_sess is None:
            entry = float(op[ei])
            sl_px = entry - dr * sl_mult * float(a[i])
            xp, rsn = float(cl[ei]), "w1_e"
            hit = eng.resolve_bar_exit(dr, float(op[ei]), float(hi[ei]), float(lo[ei]), sl_px, None)
            if hit is not None:
                xp, rsn = hit[0], hit[1]
            ds = days[ei].strftime("%Y-%m-%d")
            if pm.request_signal_slot(sym, ds):
                lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                pm.log_trade_from_execution(
                    sym, ds,
                    eng.execute_trade(sym, dr, entry, xp, lots, days[ei] - pd.Timedelta(days=4), days[ei], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, ei, sym), risk_usd_override=ru),
                    er_r, ru,
                )
        else:
            # Zero-swap Mon..Fri daytime flat!
            w_start = days[ei] - pd.Timedelta(days=4)
            for off in range(5):
                td = (w_start + pd.Timedelta(days=off)).normalize()
                if td >= DEV_END:
                    break
                sess = zero_swap_sess.get(td)
                if sess is None:
                    continue
                ts_a, op_a, hi_a, lo_a, cl_a, sp_a = sess
                entry = float(op_a[0])
                sl_px = entry - dr * (sl_mult * 0.45) * float(a[i])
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


# 2. GRVR Global Vol-Ratio Crisis Hedge Plateau
def run_grvr(sym: str, dr: int, cm: float, rv_th: float = 1.20, hold_d: int = 5) -> list:
    tgt = _d1(sym)
    idx = tgt.index
    us1, us3, br = _d1("US100"), _d1("US30"), _d1("BRENTCMDUSD")
    rvr = pd.concat([(d["rv10"] / d["rv60"].replace(0, np.nan)).reindex(idx) for d in (us1, us3, br)], axis=1).mean(axis=1).to_numpy()
    # Global equity-commodity downtrend: >=2 of 3 below SMA50 (more universal than US100-only!)
    below = (
        (us1["close"] < us1["sma50"]).reindex(idx).fillna(False).astype(int)
        + (us3["close"] < us3["sma50"]).reindex(idx).fillna(False).astype(int)
        + (br["close"] < br["sma50"]).reindex(idx).fillna(False).astype(int)
    ).to_numpy()
    op, hi, lo, cl, atr, sp, days = tgt["open"].to_numpy(), tgt["high"].to_numpy(), tgt["low"].to_numpy(), tgt["close"].to_numpy(), tgt["atr"].to_numpy(), tgt["sp"].to_numpy(), idx
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"GRVR_{sym}_{rv_th}_{hold_d}", 1202, "backtester", STARTING_EQ), eng)
    i, n = 65, len(tgt)
    while i < n - 3:
        if DEV_START <= days[i] < DEV_END and np.isfinite(atr[i]) and atr[i] > 0 and np.isfinite(rvr[i]):
            if rvr[i] >= rv_th and below[i] >= 2:
                ei = i + 1
                entry = float(op[ei])
                sl_px = entry - dr * 2.5 * float(atr[i])
                xi_max = min(n - 1, ei + hold_d)
                xi, xp, rsn = xi_max, float(cl[xi_max]), f"t{hold_d}d"
                for k in range(ei, xi_max + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(hi[k]), float(lo[k]), sl_px, None)
                    if hit is not None:
                        xp, xi, rsn = hit[0], k, hit[1]
                        break
                ds = days[ei].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(
                        sym, ds,
                        eng.execute_trade(sym, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru),
                        er_r, ru,
                    )
                    i = xi + 1
                    continue
        i += 1
    return pm.trades


# 3. Universal S004 Turtle Soup Sweep & Reclaim (D1, ALL 7 markets!)
def run_s004_univ(sym: str, cm: float, lb: int = 10, tp_r: float = 2.5, max_d: int = 5) -> list:
    d1 = _d1(sym)
    op, hi, lo, cl, atr, sp, days = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy(), d1["atr"].to_numpy(), d1["sp"].to_numpy(), d1.index
    hh = d1["high"].shift(1).rolling(lb).max().to_numpy()
    ll = d1["low"].shift(1).rolling(lb).min().to_numpy()
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"S004U_{sym}_{lb}", 1203, "backtester", STARTING_EQ), eng)
    i, n = lb + 16, len(d1)
    while i < n - 3:
        if DEV_START <= days[i] < DEV_END and np.isfinite(atr[i]) and atr[i] > 0 and np.isfinite(hh[i]) and np.isfinite(ll[i]):
            dr = 0
            sl_px = 0.0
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


# 4. Turnaround Tuesday (Zero-Swap Intraday, ALL 7 markets!)
def run_turn_tue_0sw(sym: str, cm: float, sess_map: dict, two_sided: bool = False) -> list:
    d1 = _d1(sym)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"TTUE_{sym}_{int(two_sided)}", 1204, "backtester", STARTING_EQ), eng)
    days = d1.index
    for i in range(60, len(days) - 1):
        td = days[i + 1]
        if not (DEV_START <= td < DEV_END) or td.weekday() != 1:  # Tuesday only!
            continue
        atr = float(d1["atr"].iloc[i])
        s50 = float(d1["sma50"].iloc[i])
        if not (np.isfinite(atr) and atr > 0 and np.isfinite(s50)):
            continue
        mon_ret = float(d1["close"].iloc[i] - d1["open"].iloc[i])
        dr = 0
        if mon_ret < -0.25 * atr:
            dr = 1
        elif two_sided and mon_ret > 0.25 * atr and float(d1["close"].iloc[i]) < s50:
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
    sm_utc = {s: _sess_map(s, False) for s in MKTS}

    # 1. W1_REV plateau on top 4 markets + zero-swap daily-flat variant on US30 & US100
    for s in ["US30", "US100", "EURUSD", "USDJPY", "XAUUSD"]:
        for th in [0.8, 1.0, 1.2]:
            for sl in [1.5, 2.5]:
                add(f"W1R_{s}_t{th}_s{sl}", f"W1R_{s}", s, lambda cm, s=s, th=th, sl=sl: run_w1_rev(s, cm, th, sl, None), min_n=14)
    for s in ["US30", "US100"]:
        add(f"H0_W1R_{s}_t1.0", "H0_W1R", s, lambda cm, s=s: run_w1_rev(s, cm, 1.0, 2.0, sm_ny[s]), min_n=40)

    # 2. GRVR Global Crisis Hedge 3x3 Plateau (2-of-3 below SMA50!)
    for sym, dr, lbl in [("BRENTCMDUSD", -1, "BR_S"), ("EURUSD", -1, "EU_S"), ("USDJPY", 1, "UJ_L"), ("XAUUSD", 1, "AU_L")]:
        for rv in [1.10, 1.20, 1.30]:
            for hd in [3, 5, 7]:
                add(f"GRVR_{lbl}_{rv}_h{hd}", f"GRVR_{lbl}", sym, lambda cm, s=sym, dr=dr, rv=rv, hd=hd: run_grvr(s, dr, cm, rv, hd), min_n=12)

    # 3. Universal S004 Turtle Soup across ALL 7 mkts (lb in {5, 10, 20})
    for lb in [5, 10, 20]:
        for s in MKTS:
            add(f"S004U_{s}_l{lb}", f"S004U_{lb}", s, lambda cm, s=s, lb=lb: run_s004_univ(s, cm, lb, 2.5, 5))

    # 4. Turnaround Tuesday Zero-Swap (ALL 7 mkts)
    for s in MKTS:
        sm = sm_ny[s] if s in sm_ny else sm_utc[s]
        add(f"TTUE_0SW_{s}", "TTUE_0SW", s, lambda cm, s=s, sm=sm: run_turn_tue_0sw(s, cm, sm, False))
        add(f"TTUE_LS_0SW_{s}", "TTUE_LS", s, lambda cm, s=s, sm=sm: run_turn_tue_0sw(s, cm, sm, True))

    OUT_JSON.write_text(json.dumps({"period": "DEV_ONLY_2018_2021", "n_tests": len(results), "all_results": results}, indent=2))

    print(f"\n=== WAVE 6 PLATEAU AUDIT DEV (2018-2021) | N={len(results)} ===")
    for prefix in ["W1R_", "H0_W1R", "GRVR_", "S004U_", "TTUE_"]:
        rows = [r for r in results if r["fam"].startswith(prefix)]
        pos2 = sum(1 for r in rows if r["pf2"] > 1.0 and r["net2"] > 0)
        print(f"\n--- {prefix} ({pos2}/{len(rows)} positive @ 2x) ---")
        rows_s = sorted(rows, key=lambda x: x["pf2"], reverse=True)
        for r in rows_s[:16]:
            print(f"  {r['name']:<26} N={r['n']:3d} PF1={r['pf1']:.2f} PF2={r['pf2']:.2f} Net2={r['net2']:+5.1f} YP={r['yp2']} H1/2={r['h1']:+4.1f}/{r['h2']:+4.1f} Fr1={r['fr1']:4.1f}% Swp={r['swp_pct']:4.1f}%")


if __name__ == "__main__":
    main()

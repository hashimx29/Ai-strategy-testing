"""WAVE 18: Final Creative Zero-Swap Discovery — H4 Outside-Bar Fade, Body-Engulfing, & Overnight Fade (DEV 2018-2021).

STRICTLY 2018-01-01 .. 2021-12-31 UTC DEV ONLY! Zero peeking at 2022-2023! Vault >=2024 sealed!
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
from engine.research.walk_forward import compute_normalized_return, cost_decomposition
from BacktesterScripts.goal_holdout_2022_2023 import STARTING_EQ, _clip
from BacktesterScripts.promax_holdout_2022_2023 import NORM_SYMS, REAL_SPREAD_FLOOR, _trade_metrics

DEV_START = pd.Timestamp("2018-01-01 00:00:00", tz="UTC")
DEV_END = pd.Timestamp("2022-01-01 00:00:00", tz="UTC")
DAYS_DEV = pd.date_range("2018-01-01", "2021-12-31", freq="D", tz="UTC")
OUT_JSON = REPO_ROOT / "reports" / "w18_h4_outd_and_overnight_fade_dev.json"
MKTS = ["US100", "US30", "XAUUSD", "BRENTCMDUSD", "USDJPY", "EURUSD", "EURGBP"]
_BC: dict[tuple[str, int], pd.DataFrame] = {}


def _bars(sym: str, tf: int) -> pd.DataFrame:
    k = (sym, tf)
    if k not in _BC:
        df, _ = load_bars(sym, tf, "pre2023")
        df = df[(df.index >= pd.Timestamp("2017-06-01", tz="UTC")) & (df.index < DEV_END)].copy()
        _BC[k] = df
    return _BC[k]


def _bar_sp(arr_sp: np.ndarray, idx: int, sym: str) -> float | None:
    if idx < len(arr_sp) and np.isfinite(arr_sp[idx]) and arr_sp[idx] > 0:
        return float(arr_sp[idx])
    return REAL_SPREAD_FLOOR.get(sym)


def _daily(trades: list) -> pd.Series:
    p = np.zeros(len(DAYS_DEV), dtype=float)
    imap = {d: i for i, d in enumerate(DAYS_DEV)}
    for t in trades:
        ts = pd.Timestamp(t.exit_time); ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
        i = imap.get(ts.normalize())
        if i is not None:
            p[i] += float(t.net_pnl_usd)
    return pd.Series(p, index=DAYS_DEV)


def _eval(name: str, fam: str, sym: str, fn) -> dict | None:
    t1 = _clip(fn(1.0), DEV_START, DEV_END, True)
    if len(t1) < 25:
        return None
    t2 = _clip(fn(2.0), DEV_START, DEV_END, True)
    m1 = _trade_metrics(t1, 1.0, 4.0); m2 = _trade_metrics(t2, 1.0, 4.0)
    c1 = cost_decomposition(t1); d2 = _daily(t2)
    nr2 = compute_normalized_return(d2, 3.0, STARTING_EQ, 0.70)
    h1 = float(d2[d2.index < pd.Timestamp("2020-01-01", tz="UTC")].sum())
    h2 = float(d2[d2.index >= pd.Timestamp("2020-01-01", tz="UTC")].sum())
    return {
        "name": name, "fam": fam, "sym": sym, "n": len(t1),
        "pf1": round(m1["pf"], 3), "pf2": round(m2["pf"], 3), "net2": round(m2["net"], 2),
        "yp2": nr2.years_positive, "h1": round(h1, 2), "h2": round(h2, 2),
        "fr1": c1["fric_pct_of_gross"], "swp_pct": c1["swap_pct_of_fric"],
    }


def run_h4_outd(sym: str, cm: float, hold_b: int = 3) -> list:
    df = _bars(sym, 240)
    op, hi, lo, cl = df["open"].to_numpy(float), df["high"].to_numpy(float), df["low"].to_numpy(float), df["close"].to_numpy(float)
    sp = df["spread"].to_numpy(float) if "spread" in df.columns else np.full(len(df), np.nan)
    tr = np.maximum.reduce([hi - lo, np.abs(hi - np.roll(cl, 1)), np.abs(lo - np.roll(cl, 1))]); tr[0] = hi[0] - lo[0]
    atr = pd.Series(tr).rolling(14).mean().shift(1).to_numpy()
    ts = df.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"H4O_{sym}", 2201, "backtester", STARTING_EQ), eng)
    i, n = 20, len(df)
    while i < n - 3:
        if DEV_START <= ts[i] < DEV_END and np.isfinite(atr[i]) and atr[i] > 0:
            if hi[i] > hi[i - 1] and lo[i] < lo[i - 1]:
                dr = -1 if cl[i] > op[i] else 1
                ei = i + 1; ent_px = float(op[ei]); sl_px = ent_px - dr * 1.5 * float(atr[i])
                xi_max = min(n - 1, ei + hold_b); xi, xp, rsn = xi_max, float(cl[xi_max]), f"t{hold_b}"
                for k in range(ei, xi_max + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(hi[k]), float(lo[k]), sl_px, None)
                    if hit is not None:
                        xp, xi, rsn = hit[0], k, hit[1]
                        break
                ds = ts[ei].strftime("%Y-%m-%d_%H")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, ent_px, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, ent_px, xp, lots, ts[ei], ts[xi], rsn, sl_px, None, _bar_sp(sp, ei, sym), _bar_sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
                    i = xi + 1
                    continue
        i += 1
    return pm.trades


def run_body_engulf_0sw(sym: str, cm: float) -> list:
    df60 = _bars(sym, 60); df15 = _bars(sym, 15)
    d1 = df60.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    d1 = d1[df60["close"].resample("1D").count().reindex(d1.index).fillna(0) >= 4].copy()
    tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()], axis=1).max(axis=1)
    d1["atr"] = tr.rolling(14).mean()
    sub = df15[(df15.index.hour >= 7) & (df15.index.hour < 20)]
    sp_col = "spread" in sub.columns
    smap = {d: (g.index, g["open"].to_numpy(float), g["high"].to_numpy(float), g["low"].to_numpy(float), g["close"].to_numpy(float), g["spread"].to_numpy(float) if sp_col else np.full(len(g), np.nan)) for d, g in sub.groupby(sub.index.normalize(), sort=True) if len(g) >= 6}
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"BENG_{sym}", 2202, "backtester", STARTING_EQ), eng)
    days = d1.index
    for i in range(20, len(days) - 1):
        td = days[i + 1]
        if not (DEV_START <= td < DEV_END):
            continue
        atr = float(d1["atr"].iloc[i])
        if not np.isfinite(atr) or atr <= 0:
            continue
        o1, c1 = float(d1["open"].iloc[i - 1]), float(d1["close"].iloc[i - 1])
        o2, c2 = float(d1["open"].iloc[i]), float(d1["close"].iloc[i])
        lo1, hi1 = min(o1, c1), max(o1, c1)
        lo2, hi2 = min(o2, c2), max(o2, c2)
        # Body engulfing (NOT requiring wick outside!)
        if lo2 <= lo1 and hi2 >= hi1 and (hi2 - lo2) > 1.2 * (hi1 - lo1) and (c2 - o2) * (c1 - o1) < 0:
            dr = -1 if c2 > o2 else 1
            sess = smap.get(td)
            if sess is None:
                continue
            ts_a, op_a, hi_a, lo_a, cl_a, sp_a = sess
            ent_px = float(op_a[0]); sl_px = ent_px - dr * 1.0 * atr
            xp, tout, rsn, xi = float(cl_a[-1]), ts_a[-1], "eod", len(cl_a) - 1
            for k in range(len(op_a)):
                hit = eng.resolve_bar_exit(dr, float(op_a[k]), float(hi_a[k]), float(lo_a[k]), sl_px, None)
                if hit is not None:
                    xp, rsn, tout, xi = hit[0], hit[1], ts_a[k], k
                    break
            ds = td.strftime("%Y-%m-%d")
            if pm.request_signal_slot(sym, ds):
                lots, ru, er_r = pm.calculate_position_size(sym, ent_px, sl_px, 0.01)
                pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, ent_px, xp, lots, ts_a[0], tout, rsn, sl_px, None, _bar_sp(sp_a, 0, sym), _bar_sp(sp_a, xi, sym), risk_usd_override=ru), er_r, ru)
    return pm.trades


def run_overnight_fade_0sw(sym: str, cm: float) -> list:
    df15 = _bars(sym, 15)
    days = df15.index.normalize(); hrs = df15.index.hour.to_numpy()
    op, hi, lo, cl = df15["open"].to_numpy(float), df15["high"].to_numpy(float), df15["low"].to_numpy(float), df15["close"].to_numpy(float)
    sp = df15["spread"].to_numpy(float) if "spread" in df15.columns else np.full(len(df15), np.nan)
    cuts = np.flatnonzero(np.diff(days.asi8) != 0) + 1
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"ONF_{sym}", 2203, "backtester", STARTING_EQ), eng)
    hist_on: list[float] = []
    for s, e in zip(np.insert(cuts, 0, 0), np.append(cuts, len(df15))):
        d = days[s]
        if d < pd.Timestamp("2017-10-01", tz="UTC") or d >= DEV_END:
            continue
        h = hrs[s:e]
        on = np.flatnonzero(h < 7)
        dy = np.flatnonzero((h >= 7) & (h < 18))
        if len(on) < 8 or len(dy) < 12:
            continue
        mv = float(cl[s + on[-1]] - op[s + on[0]])
        rng = float(hi[s + on].max() - lo[s + on].min())
        if d >= DEV_START and len(hist_on) >= 20 and rng > 0:
            sd = float(np.std(hist_on[-20:], ddof=1))
            if sd > 0 and abs(mv) >= 1.2 * sd:
                dr = -1 if mv > 0 else 1
                ei, i_end = s + int(dy[0]), s + int(dy[-1])
                ent_px = float(op[ei]); sl_px = ent_px - dr * rng
                xp, tout, rsn, xi = float(cl[i_end]), df15.index[i_end], "eod", i_end
                for j in range(ei, i_end + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[j]), float(hi[j]), float(lo[j]), sl_px, None)
                    if hit is not None:
                        xp, rsn, tout, xi = hit[0], hit[1], df15.index[j], j
                        break
                ds = d.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, ent_px, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, ent_px, xp, lots, df15.index[ei], tout, rsn, sl_px, None, _bar_sp(sp, ei, sym), _bar_sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
        hist_on.append(mv)
    return pm.trades


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    res = []
    for s in MKTS:
        for nm, fam, fn in [
            (f"H4_OUTD_{s}", "H4_OUTD", lambda cm, s=s: run_h4_outd(s, cm, 3)),
            (f"BENG_0SW_{s}", "BENG_0SW", lambda cm, s=s: run_body_engulf_0sw(s, cm)),
            (f"ONF_0SW_{s}", "ONF_0SW", lambda cm, s=s: run_overnight_fade_0sw(s, cm)),
        ]:
            r = _eval(nm, fam, s, fn)
            if r is not None:
                res.append(r)

    print(f"\n=== WAVE 18 FINAL ZERO-SWAP DISCOVERY (2018-2021 DEV, N={len(res)}) ===")
    for fam in ["H4_OUTD", "BENG_0SW", "ONF_0SW"]:
        rows = [r for r in res if r["fam"] == fam]
        print(f"  {fam:<10}: {sum(1 for r in rows if r['pf2']>1.0)}/{len(rows)}+ @2x | AvgPF1={np.mean([r['pf1'] for r in rows]):.3f} AvgPF2={np.mean([r['pf2'] for r in rows]):.3f}")
    wins = sorted([r for r in res if r["pf2"] >= 1.15 and r["h1"] > 0 and r["h2"] > 0], key=lambda x: x["pf2"], reverse=True)
    print(f"WINNERS (PF2>=1.15, H1>0 & H2>0): {len(wins)}/{len(res)}")
    for r in wins:
        print(f"  ★{r['name']:<20} N={r['n']:3d} PF1={r['pf1']:.2f} PF2={r['pf2']:.2f} Net2={r['net2']:+5.1f} YP={r['yp2']} H1/2={r['h1']:+4.1f}/{r['h2']:+4.1f} Fr1={r['fr1']:4.1f}% Swp={r['swp_pct']:4.1f}%")
    OUT_JSON.write_text(json.dumps({"winners": wins, "all_results": res}, indent=2))
    print(f"SAVED: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

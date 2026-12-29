"""WAVE 16: Exhaustion-Bar Next-Session Fade Law (ZERO SWAP, ALL 7 MARKETS, DEV 2018-2021).

Tests the Wave 15 discovery (`OUTD_FADE`: 4/7 mkts+ @2x, 5/7 @1x, $0 swap!) across:
  1. OUTD_FADE plateau (SL in {0.75, 1.0, 1.5}*ATR x hold_d in {1, 2} daily-flat) on US30, EURGBP, USDJPY, XAUUSD
  2. Wide-Range-Bar (WRB) Exhaustion Fade (rng >= 1.5*ATR14 & strong body >= 0.6*rng -> next day 0-swap fade!)
  3. Rejection-Wick / Pin-Bar Fade (wick >= 0.60*rng -> next day 0-swap follow rejection!)
  4. 3-Consecutive-Same-Color-Days Fade (3 green -> Short; 3 red -> Long, next day 0-swap!)
  + Long vs Short balance + Zero-leak check on OUTD_FADE!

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
from engine.research.walk_forward import compute_normalized_return, cost_decomposition
from BacktesterScripts.goal_holdout_2022_2023 import STARTING_EQ, _clip
from BacktesterScripts.promax_holdout_2022_2023 import REAL_SPREAD_FLOOR, _trade_metrics

DEV_START = pd.Timestamp("2018-01-01 00:00:00", tz="UTC")
DEV_END = pd.Timestamp("2022-01-01 00:00:00", tz="UTC")
DAYS_DEV = pd.date_range("2018-01-01", "2021-12-31", freq="D", tz="UTC")
OUT_JSON = REPO_ROOT / "reports" / "w16_exhaustion_bar_zeroswap_dev_2x.json"
MKTS = ["US100", "US30", "XAUUSD", "BRENTCMDUSD", "USDJPY", "EURUSD", "EURGBP"]
_BC: dict[tuple[str, int], pd.DataFrame] = {}
_DC: dict[str, pd.DataFrame] = {}


def _bars(sym: str, tf: int = 15) -> pd.DataFrame:
    k = (sym, tf)
    if k not in _BC:
        df, _ = load_bars(sym, tf, "pre2023")
        df = df[(df.index >= pd.Timestamp("2017-06-01", tz="UTC")) & (df.index < DEV_END)].copy()
        _BC[k] = df
    return _BC[k]


def _d1(sym: str) -> pd.DataFrame:
    if sym in _DC:
        return _DC[sym]
    df = _bars(sym, 60)
    d1 = df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    bc = df["close"].resample("1D").count().reindex(d1.index).fillna(0)
    d1 = d1[bc >= 4].copy()
    tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()], axis=1).max(axis=1)
    d1["atr"] = tr.rolling(14).mean()
    d1["rng"] = d1["high"] - d1["low"]
    d1["body"] = (d1["close"] - d1["open"]).abs()
    d1["up_wick"] = d1["high"] - d1[["open", "close"]].max(axis=1)
    d1["dn_wick"] = d1[["open", "close"]].min(axis=1) - d1["low"]
    d1["is_outside"] = (d1["high"] > d1["high"].shift(1)) & (d1["low"] < d1["low"].shift(1))
    up = (d1["close"] > d1["open"]).astype(int)
    dn = (d1["close"] < d1["open"]).astype(int)
    d1["up3"] = (up.rolling(3).sum() == 3)
    d1["dn3"] = (dn.rolling(3).sum() == 3)
    _DC[sym] = d1
    return d1


def _sess_map(sym: str) -> dict:
    df = _bars(sym, 15)
    sub = df[(df.index.hour >= 7) & (df.index.hour < 20)]
    out = {}
    sp_col = "spread" in sub.columns
    for d, g in sub.groupby(sub.index.normalize(), sort=True):
        if len(g) < 6:
            continue
        out[d] = (g.index, g["open"].to_numpy(float), g["high"].to_numpy(float), g["low"].to_numpy(float), g["close"].to_numpy(float), g["spread"].to_numpy(float) if sp_col else np.full(len(g), np.nan))
    return out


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
    if len(t1) < 20:
        return None
    t2 = _clip(fn(2.0), DEV_START, DEV_END, True)
    m1 = _trade_metrics(t1, 1.0, 4.0); m2 = _trade_metrics(t2, 1.0, 4.0)
    c1 = cost_decomposition(t1); d2 = _daily(t2)
    nr2 = compute_normalized_return(d2, 3.0, STARTING_EQ, 0.70)
    h1 = float(d2[d2.index < pd.Timestamp("2020-01-01", tz="UTC")].sum())
    h2 = float(d2[d2.index >= pd.Timestamp("2020-01-01", tz="UTC")].sum())
    pl2 = sum(float(t.net_pnl_usd) for t in t2 if t.direction == 1)
    ps2 = sum(float(t.net_pnl_usd) for t in t2 if t.direction == -1)
    return {
        "name": name, "fam": fam, "sym": sym, "n": len(t1),
        "pl2": round(pl2, 2), "ps2": round(ps2, 2),
        "pf1": round(m1["pf"], 3), "pf2": round(m2["pf"], 3), "net2": round(m2["net"], 2),
        "yp2": nr2.years_positive, "h1": round(h1, 2), "h2": round(h2, 2),
        "fr1": c1["fric_pct_of_gross"], "swp_pct": c1["swap_pct_of_fric"],
    }


def run_exhaustion(sym: str, smap: dict, cm: float, kind: str, sl_atr: float = 1.0, hold_d: int = 1) -> list:
    d1 = _d1(sym); days = d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"EX_{kind}_{sym}", 1901, "backtester", STARTING_EQ), eng)
    for i in range(20, len(days) - hold_d):
        if not (DEV_START <= days[i + 1] < DEV_END):
            continue
        atr = float(d1["atr"].iloc[i]); rng = float(d1["rng"].iloc[i])
        if not (np.isfinite(atr) and atr > 0 and rng > 0):
            continue
        dr = 0
        if kind == "outd" and bool(d1["is_outside"].iloc[i]):
            dr = -1 if float(d1["close"].iloc[i]) > float(d1["open"].iloc[i]) else 1
        elif kind == "wrb" and rng >= 1.5 * atr and float(d1["body"].iloc[i]) >= 0.60 * rng:
            dr = -1 if float(d1["close"].iloc[i]) > float(d1["open"].iloc[i]) else 1
        elif kind == "pin":
            uw, dw = float(d1["up_wick"].iloc[i]), float(d1["dn_wick"].iloc[i])
            if uw >= 0.60 * rng and rng >= 0.7 * atr:
                dr = -1
            elif dw >= 0.60 * rng and rng >= 0.7 * atr:
                dr = 1
        elif kind == "c3":
            if bool(d1["up3"].iloc[i]):
                dr = -1
            elif bool(d1["dn3"].iloc[i]):
                dr = 1
        if dr == 0:
            continue
        for hd in range(1, hold_d + 1):
            td = days[i + hd]
            if td >= DEV_END:
                break
            sess = smap.get(td)
            if sess is None:
                continue
            ts_a, op_a, hi_a, lo_a, cl_a, sp_a = sess
            ent_px = float(op_a[0]); sl_px = ent_px - dr * sl_atr * atr
            xp, tout, rsn, xi = float(cl_a[-1]), ts_a[-1], "eod", len(cl_a) - 1
            for k in range(len(op_a)):
                hit = eng.resolve_bar_exit(dr, float(op_a[k]), float(hi_a[k]), float(lo_a[k]), sl_px, None)
                if hit is not None:
                    xp, rsn, tout, xi = hit[0], hit[1], ts_a[k], k
                    break
            ds = f"{td.strftime('%Y-%m-%d')}_{hd}"
            if pm.request_signal_slot(sym, ds):
                lots, ru, er_r = pm.calculate_position_size(sym, ent_px, sl_px, 0.01)
                pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, ent_px, xp, lots, ts_a[0], tout, rsn, sl_px, None, _bar_sp(sp_a, 0, sym), _bar_sp(sp_a, xi, sym), risk_usd_override=ru), er_r, ru)
    return pm.trades


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    smaps = {s: _sess_map(s) for s in MKTS}
    res = []
    def add(nm, fam, sym, fn):
        r = _eval(nm, fam, sym, fn)
        if r is not None:
            res.append(r)

    # 1. OUTD_FADE plateau (SL x hold_d) on top 4 mkts
    for s in ["US30", "EURGBP", "USDJPY", "XAUUSD"]:
        for sl in [0.75, 1.0, 1.5]:
            for hd in [1, 2]:
                add(f"OUTD_{s}_s{sl}_h{hd}", f"OUTD_{s}", s, lambda cm, s=s, sl=sl, hd=hd: run_exhaustion(s, smaps[s], cm, "outd", sl, hd))

    # 2. WRB / Pin / C3 across ALL 7 markets
    for kind in ["wrb", "pin", "c3"]:
        for s in MKTS:
            add(f"{kind.upper()}_{s}", kind.upper(), s, lambda cm, s=s, k=kind: run_exhaustion(s, smaps[s], cm, k, 1.0, 1))

    print(f"\n=== WAVE 16 EXHAUSTION-BAR ZERO-SWAP DEV (2018-2021, N={len(res)}) ===")
    for tag in ["OUTD_US30", "OUTD_EURGBP", "OUTD_USDJPY", "OUTD_XAUUSD", "WRB", "PIN", "C3"]:
        rows = [r for r in res if r["fam"] == tag]
        pos2 = sum(1 for r in rows if r["pf2"] > 1.0 and r["net2"] > 0)
        print(f"\n--- {tag} ({pos2}/{len(rows)}+ @ 2x) ---")
        for r in sorted(rows, key=lambda x: x["pf2"], reverse=True)[:8]:
            print(f"  {r['name']:<22} N={r['n']:3d} (L2={r['pl2']:+5.1f} S2={r['ps2']:+5.1f}) PF1={r['pf1']:.2f} PF2={r['pf2']:.2f} Net2={r['net2']:+5.1f} YP={r['yp2']} H1/2={r['h1']:+4.1f}/{r['h2']:+4.1f} Fr1={r['fr1']:4.1f}%")

    OUT_JSON.write_text(json.dumps({"all_results": res}, indent=2))
    print(f"\nSAVED: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

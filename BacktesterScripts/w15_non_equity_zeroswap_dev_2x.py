"""WAVE 15: Non-Equity Zero-Swap Intraday Alpha Lab (STRICTLY 2018-2021 DEV ONLY).

Tests 3 brand-new zero-swap ($0.00 overnight financing!) structural ideas across FX, Gold, Oil & Indices:
  1. Asian Range (00-06 UTC) London Breakout Expansion (all + compressed <0.85x 20d avg), flat 17:00 UTC
  2. PDH/PDL Breakout CONTINUATION (opposite of Wave 1 sweep-fade!), all + NR prior day (<0.85x ATR14)
  3. Engulfing / Outside-Bar D1 -> Zero-Swap Next-Day Continuation vs Fade across ALL 7 markets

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
from engine.research.walk_forward import compute_normalized_return, cost_decomposition, true_daily_drawdown_pct
from BacktesterScripts.goal_holdout_2022_2023 import STARTING_EQ, _clip
from BacktesterScripts.promax_holdout_2022_2023 import REAL_SPREAD_FLOOR, _trade_metrics

DEV_START = pd.Timestamp("2018-01-01 00:00:00", tz="UTC")
DEV_END = pd.Timestamp("2022-01-01 00:00:00", tz="UTC")
DAYS_DEV = pd.date_range("2018-01-01", "2021-12-31", freq="D", tz="UTC")
OUT_JSON = REPO_ROOT / "reports" / "w15_non_equity_zeroswap_dev_2x.json"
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
    d1["is_outside"] = (d1["high"] > d1["high"].shift(1)) & (d1["low"] < d1["low"].shift(1))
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
    return {
        "name": name, "fam": fam, "sym": sym, "n": len(t1),
        "pf1": round(m1["pf"], 3), "pf2": round(m2["pf"], 3),
        "net1": round(m1["net"], 2), "net2": round(m2["net"], 2),
        "yp2": nr2.years_positive, "h1": round(h1, 2), "h2": round(h2, 2),
        "fr1": c1["fric_pct_of_gross"], "swp_pct": c1["swap_pct_of_fric"],
    }


def _utc_blocks(sym: str) -> list[dict]:
    df = _bars(sym, 15)
    days = df.index.normalize()
    mods = (df.index.hour * 60 + df.index.minute).to_numpy()
    op, hi, lo, cl = df["open"].to_numpy(float), df["high"].to_numpy(float), df["low"].to_numpy(float), df["close"].to_numpy(float)
    sp = df["spread"].to_numpy(float) if "spread" in df.columns else np.full(len(df), np.nan)
    cuts = np.flatnonzero(np.diff(days.asi8) != 0) + 1
    out = []
    for s, e in zip(np.insert(cuts, 0, 0), np.append(cuts, len(df))):
        d = days[s]
        if d < pd.Timestamp("2017-10-01", tz="UTC") or d >= DEV_END or e - s < 20:
            continue
        out.append({"d": d, "ts": df.index[s:e], "mod": mods[s:e], "op": op[s:e], "hi": hi[s:e], "lo": lo[s:e], "cl": cl[s:e], "sp": sp[s:e]})
    return out


def run_asia_bo(blks: list[dict], sym: str, cm: float, comp_only: bool) -> list:
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"ABO_{sym}_{int(comp_only)}", 1801, "backtester", STARTING_EQ), eng)
    rhist: list[float] = []
    for b in blks:
        d, op, hi, lo, cl, mod, ts, sp = b["d"], b["op"], b["hi"], b["lo"], b["cl"], b["mod"], b["ts"], b["sp"]
        asia = np.flatnonzero((mod >= 0) & (mod < 360))
        ldn = np.flatnonzero((mod >= 420) & (mod <= 1020))  # 07-17 UTC
        if len(asia) < 8 or len(ldn) < 12:
            continue
        ah, al = float(hi[asia].max()), float(lo[asia].min())
        ar = ah - al
        avg_r = float(np.mean(rhist[-20:])) if len(rhist) >= 20 else np.nan
        rhist.append(ar)
        if d < DEV_START or ar <= 0:
            continue
        if comp_only and not (np.isfinite(avg_r) and ar < 0.85 * avg_r):
            continue
        for pos in range(len(ldn) - 2):
            k = int(ldn[pos])
            dr = 1 if cl[k] > ah else (-1 if cl[k] < al else 0)
            if dr != 0:
                ei, i_end = int(ldn[pos + 1]), int(ldn[-1])
                ent_px = float(op[ei]); sl_px = al if dr == 1 else ah
                xp, tout, rsn, xi = float(cl[i_end]), ts[i_end], "eod", i_end
                for j in range(ei, i_end + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[j]), float(hi[j]), float(lo[j]), sl_px, None)
                    if hit is not None:
                        xp, rsn, tout, xi = hit[0], hit[1], ts[j], j
                        break
                ds = d.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, ent_px, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, ent_px, xp, lots, ts[ei], tout, rsn, sl_px, None, _bar_sp(sp, ei, sym), _bar_sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
                break
    return pm.trades


def run_pdh_bo_cont(blks: list[dict], sym: str, cm: float, nr_only: bool) -> list:
    d1 = _d1(sym)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"PDHB_{sym}_{int(nr_only)}", 1802, "backtester", STARTING_EQ), eng)
    for b in blks:
        d, op, hi, lo, cl, mod, ts, sp = b["d"], b["op"], b["hi"], b["lo"], b["cl"], b["mod"], b["ts"], b["sp"]
        if d < DEV_START or d not in d1.index:
            continue
        di = d1.index.get_loc(d)
        if di < 1:
            continue
        pdh, pdl, pdr, atr = float(d1["high"].iloc[di - 1]), float(d1["low"].iloc[di - 1]), float(d1["rng"].iloc[di - 1]), float(d1["atr"].iloc[di - 1])
        if not (np.isfinite(atr) and atr > 0 and pdr > 0):
            continue
        if nr_only and pdr > 0.85 * atr:
            continue
        win = np.flatnonzero((mod >= 420) & (mod < 1200))  # 07-20 UTC
        if len(win) < 12:
            continue
        for pos in range(len(win) - 2):
            k = int(win[pos])
            dr = 1 if cl[k] > pdh else (-1 if cl[k] < pdl else 0)
            if dr != 0:
                ei, i_end = int(win[pos + 1]), int(win[-1])
                ent_px = float(op[ei]); sl_px = ent_px - dr * 0.75 * atr
                xp, tout, rsn, xi = float(cl[i_end]), ts[i_end], "eod", i_end
                for j in range(ei, i_end + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[j]), float(hi[j]), float(lo[j]), sl_px, None)
                    if hit is not None:
                        xp, rsn, tout, xi = hit[0], hit[1], ts[j], j
                        break
                ds = d.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, ent_px, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, ent_px, xp, lots, ts[ei], tout, rsn, sl_px, None, _bar_sp(sp, ei, sym), _bar_sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
                break
    return pm.trades


def run_outside_day_0sw(blks: list[dict], sym: str, cm: float, fade: bool) -> list:
    d1 = _d1(sym)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"OUTD_{sym}_{int(fade)}", 1803, "backtester", STARTING_EQ), eng)
    for b in blks:
        d, op, hi, lo, cl, mod, ts, sp = b["d"], b["op"], b["hi"], b["lo"], b["cl"], b["mod"], b["ts"], b["sp"]
        if d < DEV_START or d not in d1.index:
            continue
        di = d1.index.get_loc(d)
        if di < 2 or not bool(d1["is_outside"].iloc[di - 1]):
            continue
        atr = float(d1["atr"].iloc[di - 1])
        if not np.isfinite(atr) or atr <= 0:
            continue
        prev_up = float(d1["close"].iloc[di - 1]) > float(d1["open"].iloc[di - 1])
        dr = (1 if prev_up else -1) * (-1 if fade else 1)
        win = np.flatnonzero((mod >= 420) & (mod < 1200))
        if len(win) < 8:
            continue
        ei, i_end = int(win[0]), int(win[-1])
        ent_px = float(op[ei]); sl_px = ent_px - dr * 1.0 * atr
        xp, tout, rsn, xi = float(cl[i_end]), ts[i_end], "eod", i_end
        for j in range(ei, i_end + 1):
            hit = eng.resolve_bar_exit(dr, float(op[j]), float(hi[j]), float(lo[j]), sl_px, None)
            if hit is not None:
                xp, rsn, tout, xi = hit[0], hit[1], ts[j], j
                break
        ds = d.strftime("%Y-%m-%d")
        if pm.request_signal_slot(sym, ds):
            lots, ru, er_r = pm.calculate_position_size(sym, ent_px, sl_px, 0.01)
            pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, ent_px, xp, lots, ts[ei], tout, rsn, sl_px, None, _bar_sp(sp, ei, sym), _bar_sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
    return pm.trades


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    res = []
    def add(nm, fam, sym, fn):
        r = _eval(nm, fam, sym, fn)
        if r is not None:
            res.append(r)

    bmap = {s: _utc_blocks(s) for s in MKTS}
    for s in ["USDJPY", "EURUSD", "EURGBP", "XAUUSD", "BRENTCMDUSD"]:
        add(f"ABO_ALL_{s}", "ABO_ALL", s, lambda cm, s=s: run_asia_bo(bmap[s], s, cm, False))
        add(f"ABO_CMP_{s}", "ABO_CMP", s, lambda cm, s=s: run_asia_bo(bmap[s], s, cm, True))
    for s in MKTS:
        add(f"PDHB_ALL_{s}", "PDHB_ALL", s, lambda cm, s=s: run_pdh_bo_cont(bmap[s], s, cm, False))
        add(f"PDHB_NR_{s}", "PDHB_NR", s, lambda cm, s=s: run_pdh_bo_cont(bmap[s], s, cm, True))
        add(f"OUTD_CONT_{s}", "OUTD_CONT", s, lambda cm, s=s: run_outside_day_0sw(bmap[s], s, cm, False))
        add(f"OUTD_FADE_{s}", "OUTD_FADE", s, lambda cm, s=s: run_outside_day_0sw(bmap[s], s, cm, True))

    wins = sorted([r for r in res if r["pf2"] >= 1.12 and r["h1"] > 0 and r["h2"] > 0], key=lambda x: (x["yp2"], x["pf2"]), reverse=True)
    print(f"\n=== WAVE 15 NON-EQUITY ZERO-SWAP DEV (2018-2021, N={len(res)}) ===")
    for fam in ["ABO_ALL", "ABO_CMP", "PDHB_ALL", "PDHB_NR", "OUTD_CONT", "OUTD_FADE"]:
        rows = [r for r in res if r["fam"] == fam]
        print(f"  {fam:<10}: {sum(1 for r in rows if r['pf2']>1.0)}/{len(rows)}+ @2x | AvgPF1={np.mean([r['pf1'] for r in rows]):.3f} AvgPF2={np.mean([r['pf2'] for r in rows]):.3f}")
    print(f"WINNERS (PF2>=1.12, H1>0 & H2>0): {len(wins)}/{len(res)}")
    for r in wins:
        print(f"  ★{r['name']:<20} N={r['n']:3d} PF1={r['pf1']:.2f} PF2={r['pf2']:.2f} Net2={r['net2']:+5.1f} YP={r['yp2']} H1/2={r['h1']:+4.1f}/{r['h2']:+4.1f} Fr1={r['fr1']:4.1f}% Swp={r['swp_pct']:4.1f}%")

    OUT_JSON.write_text(json.dumps({"winners": wins, "all_results": res}, indent=2))
    print(f"\nSAVED: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

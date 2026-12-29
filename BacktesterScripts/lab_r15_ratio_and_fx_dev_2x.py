"""ROUND 15: Cross-Asset Ratio Rotation (Gold/US100, Oil/Gold) + Fast FX Donchian + M15/H1 Vol-Break (DEV ONLY!).

STRICTLY 2018-01-01 .. 2021-12-31 UTC DEV ONLY! Zero peeking at 2022-2023! Vault >=2024 sealed!
Tests:
  1. Cross-Asset Relative-Strength Ratio Rotation (20d/60d ratio trend, L+S, D1, low friction!):
     - XAUUSD / US100 ratio -> when Gold beats US100, Long Gold (risk-off hedge!) / Short US100
     - BRENT / XAUUSD ratio -> inflation vs deflation cycle rotation
     - US100 / US30 ratio -> growth vs value rotation
  2. Fast D1 Channel / Range Breakouts (10/5, 15/7) on USDJPY, EURUSD, EURGBP, XAUUSD, BRENT
  3. 2-Day Momentum / Reversal on XAUUSD, BRENT, USDJPY, EURUSD (exact short-term autocorr check)
  4. Multi-Horizon Mean-Reversion Z-Score (Z(5), Z(10)) on EURGBP, EURUSD, USDJPY, XAUUSD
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
from engine.data_feeder.data_loader import load_bars  # noqa: F401
from BacktesterScripts.goal_holdout_2022_2023 import STARTING_EQ, _clip, _sp
from BacktesterScripts.promax_holdout_2022_2023 import NORM_SYMS, _trade_metrics
from BacktesterScripts.step1b_exact_base6_replication_dev_2x import DEV_END, DEV_START, _daily, _dstats
from BacktesterScripts.lab_r10_causal_crabel_and_plateaus_dev_2x import _d1

OUT_JSON = REPO_ROOT / "reports" / "lab_r15_ratio_and_fx_dev_2x.json"
MKTS = ["US100", "US30", "XAUUSD", "USDJPY", "EURUSD", "EURGBP", "BRENTCMDUSD"]


def _ev(label: str, fam: str, t1: list, t2: list) -> dict | None:
    if len(t1) < 18: return None
    m1, m2 = _trade_metrics(t1, 1.0, 4.0), _trade_metrics(t2, 1.0, 4.0)
    g1 = sum(float(t.gross_pnl_usd) for t in t1)
    f1 = sum(float(t.spread_cost_usd + t.slippage_cost_usd + t.commission_usd + t.swap_cost_usd) for t in t1)
    fr = f1 / max(g1, 1.0) * 100.0 if g1 > 0 else 999.0
    st = _dstats(_daily(t2))
    nl = sum(1 for t in t1 if t.direction == 1); ns = sum(1 for t in t1 if t.direction == -1)
    pl2 = sum(float(t.net_pnl_usd) for t in t2 if t.direction == 1); ps2 = sum(float(t.net_pnl_usd) for t in t2 if t.direction == -1)
    if m2["pf"] >= 1.10:
        fl = "★" if (m2["pf"] >= 1.15 and st["h1"] > 0 and st["h2"] > 0) else "◆"
        print(f" {fl}{label:24s} [{fam:6s}] n={len(t1):3d} (L{nl:2d}/S{ns:2d} L2={pl2:+5.1f} S2={ps2:+5.1f}) PF1={m1['pf']:.2f} PF2={m2['pf']:.2f} Fr={fr:4.1f}% H1/2={st['h1']:+5.1f}/{st['h2']:+5.1f} Cal2={st['cal']:+.2f} Sh2={st['sh']:+.2f}")
    return {"name": label, "fam": fam, "n": len(t1), "nl": nl, "ns": ns, "pl2": round(pl2, 2), "ps2": round(ps2, 2), "pf1": round(m1["pf"], 2), "pf2": round(m2["pf"], 2), "fr": round(fr, 1), **st}


def r_ratio(a_sym: str, b_sym: str, mode: str, lb: int, hd: int, cm: float) -> list:
    da, db = _d1(a_sym), _d1(b_sym)
    idx = da.index.intersection(db.index)
    t, r = da.loc[idx], db.loc[idx]
    rat = (t["close"] / r["close"].replace(0, np.nan)).to_numpy()
    rat_ma = pd.Series(rat).rolling(lb).mean().to_numpy()
    op, h, l, c = t["open"].to_numpy(), t["high"].to_numpy(), t["low"].to_numpy(), t["close"].to_numpy()
    a, sp, days = t["atr"].to_numpy(), t["sp"].to_numpy(), t.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(a_sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"RAT_{a_sym}_{b_sym}", 951, "backtester", STARTING_EQ), eng)
    i, n = lb + 5, len(t)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(rat_ma[i]):
            dr = 0
            if mode == "long_out" and rat[i] > rat_ma[i] * 1.01 and rat[i - 1] <= rat_ma[i - 1] * 1.01:
                dr = 1
            elif mode == "ls" and rat[i] > rat_ma[i] * 1.01 and rat[i - 1] <= rat_ma[i - 1] * 1.01:
                dr = 1
            elif mode == "ls" and rat[i] < rat_ma[i] * 0.99 and rat[i - 1] >= rat_ma[i - 1] * 0.99:
                dr = -1
            if dr != 0:
                ei = i + 1; entry = float(op[ei]); sl_px = entry - dr * 2.5 * float(a[i])
                xi, xp, rsn = min(n - 1, ei + hd), float(c[min(n - 1, ei + hd)]), f"t{hd}d"
                for k in range(ei, xi + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
                ds = days[ei].strftime("%Y-%m-%d")
                if pm.request_signal_slot(a_sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(a_sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(a_sym, ds, eng.execute_trade(a_sym, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, a_sym), _sp(sp, xi, a_sym), risk_usd_override=ru), er_r, ru)
                    i = xi + 1; continue
        i += 1
    return pm.trades


def r_fast_don(sym: str, en_n: int, ex_n: int, cm: float) -> list:
    d1 = _d1(sym)
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    hh = pd.Series(h).rolling(en_n).max().shift(1).to_numpy()
    ll = pd.Series(l).rolling(en_n).min().shift(1).to_numpy()
    xh = pd.Series(h).rolling(ex_n).max().shift(1).to_numpy()
    xl = pd.Series(l).rolling(ex_n).min().shift(1).to_numpy()
    a, sp, days = d1["atr"].to_numpy(), d1["sp"].to_numpy(), d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"FD_{en_n}_{sym}", 952, "backtester", STARTING_EQ), eng)
    i, n = en_n + 5, len(d1)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0:
            dr = 1 if c[i] > hh[i] else (-1 if c[i] < ll[i] else 0)
            if dr != 0:
                ei = i + 1; entry = float(op[ei]); sl_px = entry - dr * 2.5 * float(a[i])
                xi, xp, rsn = min(n - 1, ei + 30), float(c[min(n - 1, ei + 30)]), "t30d"
                for k in range(ei, xi + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
                    if ((dr == 1 and c[k] < xl[k]) or (dr == -1 and c[k] > xh[k])) and k + 1 < n:
                        xi, xp, rsn = k + 1, float(op[k + 1]), "ch_x"; break
                ds = days[ei].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
                    i = xi + 1; continue
        i += 1
    return pm.trades


def r_zrev(sym: str, lb: int, zth: float, cm: float) -> list:
    d1 = _d1(sym)
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    ma = pd.Series(c).rolling(lb).mean().to_numpy()
    sd = pd.Series(c).rolling(lb).std(ddof=1).to_numpy()
    a, sp, days = d1["atr"].to_numpy(), d1["sp"].to_numpy(), d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"ZR_{lb}_{sym}", 953, "backtester", STARTING_EQ), eng)
    i, n = lb + 10, len(d1)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(sd[i]) and sd[i] > 0:
            z = (c[i] - ma[i]) / sd[i]
            dr = 1 if z <= -zth else (-1 if z >= zth else 0)
            if dr != 0:
                ei = i + 1; entry = float(op[ei]); sl_px = entry - dr * 2.5 * float(a[i])
                xi, xp, rsn = min(n - 1, ei + 5), float(c[min(n - 1, ei + 5)]), "t5d"
                for k in range(ei, xi + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
                    if ((dr == 1 and c[k] >= ma[k]) or (dr == -1 and c[k] <= ma[k])) and k + 1 < n:
                        xi, xp, rsn = k + 1, float(op[k + 1]), "mu_x"; break
                ds = days[ei].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
                    i = xi + 1; continue
        i += 1
    return pm.trades


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed: raise RuntimeError("AUDIT FAILED")
    res = []
    for a, b in (("XAUUSD", "US100"), ("BRENTCMDUSD", "XAUUSD"), ("US100", "US30"), ("EURUSD", "USDJPY"), ("US30", "US100")):
        for lb in (20, 40):
            for mode in ("long_out", "ls"):
                r = _ev(f"RAT_{a[:3]}_{b[:3]}_{mode[:2]}_{lb}", "Ratio", _clip(r_ratio(a, b, mode, lb, 10, 1.0), DEV_START, DEV_END, True), _clip(r_ratio(a, b, mode, lb, 10, 2.0), DEV_START, DEV_END, True))
                if r: res.append(r)
    for sym in MKTS:
        for en, ex in ((10, 5), (15, 7)):
            r = _ev(f"FD_{en}_{ex}_{sym[:5]}", "FastDn", _clip(r_fast_don(sym, en, ex, 1.0), DEV_START, DEV_END, True), _clip(r_fast_don(sym, en, ex, 2.0), DEV_START, DEV_END, True))
            if r: res.append(r)
    for sym in MKTS:
        for lb, zth in ((5, 1.5), (10, 1.8)):
            r = _ev(f"ZR_{lb}_{zth}_{sym[:5]}", "ZRev", _clip(r_zrev(sym, lb, zth, 1.0), DEV_START, DEV_END, True), _clip(r_zrev(sym, lb, zth, 2.0), DEV_START, DEV_END, True))
            if r: res.append(r)
    wins = [r for r in res if r["pf2"] >= 1.15 and r["h1"] > 0 and r["h2"] > 0]
    print(f"\nROUND 15 STRICT 2x WINNERS: {len(wins)} / {len(res)}")
    OUT_JSON.write_text(json.dumps({"winners": wins, "all": res}, indent=2))
    print(f"SAVED: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

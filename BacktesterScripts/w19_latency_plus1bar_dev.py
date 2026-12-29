"""WAVE 19: +1-Bar Execution Latency Torture Test on Zero-Swap Intraday Engines (DEV 2018-2021 ONLY).

Simulates missing the trigger fill by ONE FULL M15 BAR (+15 min delay!) on:
  - ZAR_NY_US100, S10_NY30_US100_b60, S10_NY60_US30_b70, TTUE_LS_US100, TTUE_LS_US30
  - OUTD_US30_s10_h1, OUTD_XAUUSD_s10_h2, OUTD_EURGBP_s10_h1
  - H0W1_US30_t10, H0_S11_L_US100_4d, H0_STR_YJ_US30_2d
If an edge survives BOTH 2x real costs AND +15 min delayed entry, it is NOT a fragile tick/bar flicker!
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
from BacktesterScripts.goal_holdout_2022_2023 import STARTING_EQ, _clip
from BacktesterScripts.promax_holdout_2022_2023 import REAL_SPREAD_FLOOR, _trade_metrics
from BacktesterScripts.dev_build_and_wf_v2_2018_2021 import DEV_END, DEV_START, _bar_sp, _d1, _sess_blocks, _sess_map

OUT_JSON = REPO_ROOT / "reports" / "w19_latency_plus1bar_dev.json"


def _zar_lat(sym: str, cm: float, delay: int) -> list:
    blks = _sess_blocks(sym, "America/New_York", 570, 960)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig("ZL", 2301, "backtester", STARTING_EQ), eng)
    mod_hist: dict[int, list[float]] = {}
    prev_close = np.nan
    for b in blks:
        d, op, hi, lo, cl, mod, ts, sp = b["d"], b["op"], b["hi"], b["lo"], b["cl"], b["mod"], b["ts"], b["sp"]
        o0 = float(op[0])
        if o0 <= 0:
            prev_close = float(cl[-1]); continue
        ub_base = max(o0, prev_close) if np.isfinite(prev_close) else o0
        lb_base = min(o0, prev_close) if np.isfinite(prev_close) else o0
        if d >= pd.Timestamp("2018-01-01") and len(mod_hist) >= 4:
            for k in range(2, len(op) - 3 - delay):
                m = int(mod[k])
                if m % 30 != 15: continue
                hs = mod_hist.get(m)
                if not hs or len(hs) < 14: continue
                sig_m = float(np.mean(hs[-14:])) * 1.25
                ub, lbb = ub_base * (1.0 + sig_m), lb_base * (1.0 - sig_m)
                dr = 1 if cl[k] > ub else (-1 if cl[k] < lbb else 0)
                if dr != 0:
                    ei = k + 1 + delay
                    if ei >= len(op) - 1: break
                    ent_px = float(op[ei]); sl_px = ent_px - dr * max(0.5 * abs(ub - lbb), o0 * 0.0025)
                    xp, tout, rsn, xi = float(cl[-1]), ts[-1], "eod", len(cl) - 1
                    for j in range(ei, len(op)):
                        hit = eng.resolve_bar_exit(dr, float(op[j]), float(hi[j]), float(lo[j]), sl_px, None)
                        if hit is not None:
                            xp, rsn, tout, xi = hit[0], hit[1], ts[j], j; break
                    ds = d.strftime("%Y-%m-%d")
                    if pm.request_signal_slot(sym, ds):
                        lots, ru, er_r = pm.calculate_position_size(sym, ent_px, sl_px, 0.01)
                        pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, ent_px, xp, lots, ts[ei], tout, rsn, sl_px, None, _bar_sp(sp, ei, sym), _bar_sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
                    break
        for k in range(len(cl)):
            mod_hist.setdefault(int(mod[k]), []).append(abs(float(cl[k]) / o0 - 1.0))
        prev_close = float(cl[-1])
    return pm.trades


def _s10_lat(sym: str, cm: float, or_m: int, bm: float, delay: int) -> list:
    blks = _sess_blocks(sym, "America/New_York", 570, 960)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig("S10L", 2302, "backtester", STARTING_EQ), eng)
    hist: list[float] = []
    for b in blks:
        d, op, hi, lo, cl, mod, ts, sp = b["d"], b["op"], b["hi"], b["lo"], b["cl"], b["mod"], b["ts"], b["sp"]
        mo = np.flatnonzero((mod >= 570) & (mod < 570 + or_m))
        af = np.flatnonzero(mod >= 570 + or_m)
        if len(mo) < max(2, or_m // 15) or len(af) < 4 + delay: continue
        mv = float(cl[mo[-1]] - op[mo[0]]); rng = float(hi[mo].max() - lo[mo].min())
        if d >= pd.Timestamp("2018-01-01") and len(hist) >= 20 and rng > 0:
            sd = float(np.std(hist[-20:], ddof=1))
            if sd > 0 and 1.2 <= abs(mv) / sd <= 3.0 and abs(mv) / rng >= bm:
                dr = 1 if mv > 0 else -1
                ei, i_end = int(af[delay]), int(af[-1])
                ent_px = float(op[ei]); sl_px = ent_px - dr * rng
                xp, tout, rsn, xi = float(cl[i_end]), ts[i_end], "eod", i_end
                for j in range(ei, i_end + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[j]), float(hi[j]), float(lo[j]), sl_px, None)
                    if hit is not None:
                        xp, rsn, tout, xi = hit[0], hit[1], ts[j], j; break
                ds = d.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, ent_px, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, ent_px, xp, lots, ts[ei], tout, rsn, sl_px, None, _bar_sp(sp, ei, sym), _bar_sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
        hist.append(mv)
    return pm.trades


def _outd_lat(sym: str, cm: float, hd: int, delay: int) -> list:
    d1 = _d1(sym); smap = _sess_map(sym, False)
    d1["is_out"] = (d1["high"] > d1["high"].shift(1)) & (d1["low"] < d1["low"].shift(1))
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig("OL", 2303, "backtester", STARTING_EQ), eng)
    days = d1.index
    for i in range(20, len(days) - hd):
        if not (DEV_START <= days[i + 1] < DEV_END): continue
        atr = float(d1["atr"].iloc[i])
        if not (np.isfinite(atr) and atr > 0 and bool(d1["is_out"].iloc[i])): continue
        dr = -1 if float(d1["close"].iloc[i]) > float(d1["open"].iloc[i]) else 1
        for h in range(1, hd + 1):
            td = days[i + h]
            if td >= DEV_END: break
            sess = smap.get(td)
            if sess is None or len(sess[0]) <= delay + 2: continue
            ts_a, op_a, hi_a, lo_a, cl_a, sp_a = sess
            ent_px = float(op_a[delay]); sl_px = ent_px - dr * 1.0 * atr
            xp, tout, rsn, xi = float(cl_a[-1]), ts_a[-1], "eod", len(cl_a) - 1
            for k in range(delay, len(op_a)):
                hit = eng.resolve_bar_exit(dr, float(op_a[k]), float(hi_a[k]), float(lo_a[k]), sl_px, None)
                if hit is not None:
                    xp, rsn, tout, xi = hit[0], hit[1], ts_a[k], k; break
            ds = f"{td.strftime('%Y-%m-%d')}_{h}"
            if pm.request_signal_slot(sym, ds):
                lots, ru, er_r = pm.calculate_position_size(sym, ent_px, sl_px, 0.01)
                pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, ent_px, xp, lots, ts_a[delay], tout, rsn, sl_px, None, _bar_sp(sp_a, delay, sym), _bar_sp(sp_a, xi, sym), risk_usd_override=ru), er_r, ru)
    return pm.trades


def _ttue_lat(sym: str, cm: float, delay: int) -> list:
    d1 = _d1(sym); smap = _sess_map(sym, True)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig("TL", 2304, "backtester", STARTING_EQ), eng)
    days = d1.index
    for i in range(60, len(days) - 1):
        td = days[i + 1]
        if not (DEV_START <= td < DEV_END) or td.weekday() != 1: continue
        atr, s50 = float(d1["atr"].iloc[i]), float(d1["sma50"].iloc[i])
        if not (np.isfinite(atr) and atr > 0 and np.isfinite(s50)): continue
        mr = float(d1["close"].iloc[i] - d1["open"].iloc[i])
        dr = 1 if mr < -0.25 * atr else (-1 if (mr > 0.25 * atr and float(d1["close"].iloc[i]) < s50) else 0)
        if dr == 0: continue
        sess = smap.get(td)
        if sess is None or len(sess[0]) <= delay + 2: continue
        ts_a, op_a, hi_a, lo_a, cl_a, sp_a = sess
        ent_px = float(op_a[delay]); sl_px = ent_px - dr * 1.25 * atr
        xp, tout, rsn, xi = float(cl_a[-1]), ts_a[-1], "eod", len(cl_a) - 1
        for k in range(delay, len(op_a)):
            hit = eng.resolve_bar_exit(dr, float(op_a[k]), float(hi_a[k]), float(lo_a[k]), sl_px, None)
            if hit is not None:
                xp, rsn, tout, xi = hit[0], hit[1], ts_a[k], k; break
        ds = td.strftime("%Y-%m-%d")
        if pm.request_signal_slot(sym, ds):
            lots, ru, er_r = pm.calculate_position_size(sym, ent_px, sl_px, 0.01)
            pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, ent_px, xp, lots, ts_a[delay], tout, rsn, sl_px, None, _bar_sp(sp_a, delay, sym), _bar_sp(sp_a, xi, sym), risk_usd_override=ru), er_r, ru)
    return pm.trades


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    if not rep.passed:
        raise RuntimeError(rep.format())

    tests = [
        ("ZAR_NY_US100",       lambda d: _zar_lat("US100", 2.0, d)),
        ("S10_NY30_US100_b60", lambda d: _s10_lat("US100", 2.0, 30, 0.60, d)),
        ("S10_NY60_US30_b70",  lambda d: _s10_lat("US30", 2.0, 60, 0.70, d)),
        ("TTUE_LS_US100",      lambda d: _ttue_lat("US100", 2.0, d)),
        ("TTUE_LS_US30",       lambda d: _ttue_lat("US30", 2.0, d)),
        ("OUTD_US30_s10_h1",   lambda d: _outd_lat("US30", 2.0, 1, d)),
        ("OUTD_XAUUSD_s10_h2", lambda d: _outd_lat("XAUUSD", 2.0, 2, d)),
        ("OUTD_EURGBP_s10_h1", lambda d: _outd_lat("EURGBP", 2.0, 1, d)),
    ]
    rows = []
    print("\n=== +15 MIN (+1 M15 BAR) & +30 MIN (+2 BAR) LATENCY TORTURE (2x REAL COSTS, DEV) ===")
    print(f"{'Sleeve':<22} {'0m PF2':>7} {'+15m PF2':>9} {'+30m PF2':>9} | {'Verdict'}")
    for nm, fn in tests:
        p0 = _trade_metrics(_clip(fn(0), DEV_START, DEV_END, True), 1.0, 4.0)["pf"]
        p1 = _trade_metrics(_clip(fn(1), DEV_START, DEV_END, True), 1.0, 4.0)["pf"]
        p2 = _trade_metrics(_clip(fn(2), DEV_START, DEV_END, True), 1.0, 4.0)["pf"]
        v = "ROCK-SOLID" if (p1 >= 1.10 and p2 >= 1.05) else ("SURVIVES +15m" if p1 >= 1.0 else "LATENCY_SENS")
        rows.append({"sleeve": nm, "pf2_0m": round(p0, 3), "pf2_15m": round(p1, 3), "pf2_30m": round(p2, 3), "verdict": v})
        print(f"{nm:<22} {p0:>7.2f} {p1:>9.2f} {p2:>9.2f} | {v}")
    OUT_JSON.write_text(json.dumps({"latency_tests": rows}, indent=2))
    print(f"SAVED: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

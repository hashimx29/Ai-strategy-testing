"""WAVE 41: Testing Exact Video Mechanics from B8aBiK7gqGY + Day 90 MT5 Reports in DEV (2020-2023) at 1x Costs.

Key clues from B8aBiK7gqGY + day90_12m18s.jpg:
1. Front-Runner: NO trend filter (Long 80.7% WR, Short 82.0% WR), quick target / aggressive trailing stop,
   and time-cut so avg loss (-$24.37) is ~0.28x of max loss (-$86.78).
2. NY Opening Momentum: enters INSIDE the first hour (09:45-10:00 NY) on extreme momentum (not stretched),
   flat by close, targeting ~70% WR, ~1.26x W/L, ~37 tr/yr.

VAL (2018-2019) and VAULT (>= 2024) remain untouched.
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
from BacktesterScripts.w38_dev2020_2023_day90_diag import DEV_END, DEV_START, STARTING_EQ, _clip, _load_dev, _sp, _summ
from BacktesterScripts.retweak_frame_grounded_day90 import _atr
from BacktesterScripts.retweak_creator_frontrunner_and_book import _causal_pivots

OUT_JSON = REPO_ROOT / "reports" / "w41_video_exact_mechanics_dev.json"


def test_fr_v2(sym: str, sid: int, piv_l: int, piv_r: int, pre: float, sl_m: float, trail_m: float, max_h: int, tp_m: float | None = None) -> list:
    df = _load_dev(sym, 60)
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"FR2_{sym}", sid, "backtester", STARTING_EQ, max_trades_per_day_per_pair=12), eng)
    atr = _atr(df, 14).shift(1).to_numpy()
    opens, highs, lows, closes = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    ph, pl = _causal_pivots(highs, lows, piv_l, piv_r)
    active_hi, active_lo = [], []
    i, n = 40, len(df)
    while i < n - 3:
        if np.isfinite(ph[i]):
            active_hi.append((float(ph[i]), i))
        if np.isfinite(pl[i]):
            active_lo.append((float(pl[i]), i))
        active_hi = [(p, ci) for (p, ci) in active_hi if (i - ci) <= 120 and highs[i] < p]
        active_lo = [(p, ci) for (p, ci) in active_lo if (i - ci) <= 120 and lows[i] > p]
        ts = idxs[i + 1]
        if ts < DEV_START:
            i += 1
            continue
        if ts >= DEV_END:
            break
        a = float(atr[i])
        if not (np.isfinite(a) and a > 0):
            i += 1
            continue
        c_now, c_prev = float(closes[i]), float(closes[i - 1])
        hi_c = [(p - c_now, p) for (p, _) in active_hi if 0.05 * a <= (p - c_now) <= 1.5 * a]
        lo_c = [(c_now - p, p) for (p, _) in active_lo if 0.05 * a <= (c_now - p) <= 1.5 * a]
        dr, lvl, entry = 0, 0.0, 0.0
        if hi_c and c_now > c_prev:
            _, lvl = min(hi_c, key=lambda x: x[0])
            trig = lvl - pre * a
            if highs[i + 1] >= trig and opens[i + 1] < lvl:
                dr, entry = 1, max(float(opens[i + 1]), trig)
        elif lo_c and c_now < c_prev:
            _, lvl = min(lo_c, key=lambda x: x[0])
            trig = lvl + pre * a
            if lows[i + 1] <= trig and opens[i + 1] > lvl:
                dr, entry = -1, min(float(opens[i + 1]), trig)
        if dr == 0:
            i += 1
            continue
        sl = entry - dr * sl_m * a
        tp = (entry + dr * tp_m * a) if tp_m is not None else None
        cur_sl, armed, peak = sl, False, entry
        x_idx = min(i + max_h, n - 1)
        x_px, rsn = float(closes[x_idx]), f"time_{max_h}h"
        for j in range(i + 1, min(i + max_h + 1, n)):
            hit = eng.resolve_bar_exit(dr, float(opens[j]), float(highs[j]), float(lows[j]), cur_sl, tp)
            if hit is not None:
                x_px, rsn = hit
                x_idx = j
                break
            fav = float(highs[j]) if dr == 1 else float(lows[j])
            if dr * (fav - peak) > 0:
                peak = fav
            # Aggressive trailing stop once price reaches/clears the swing level
            if not armed and dr * (fav - lvl) >= 0:
                armed = True
                cur_sl = max(cur_sl, entry + dr * 0.12 * a) if dr == 1 else min(cur_sl, entry - 0.12 * a)
            if armed:
                cand = peak - dr * trail_m * a
                if dr * (cand - cur_sl) > 0:
                    cur_sl = cand
        if dr == 1:
            active_hi = [(p, ci) for (p, ci) in active_hi if p != lvl]
        else:
            active_lo = [(p, ci) for (p, ci) in active_lo if p != lvl]
        if idxs[x_idx] < DEV_END and pm.request_signal_slot(f"{sym}_{ts.strftime('%Y-%m-%d_%H_%M')}", ts.strftime("%Y-%m-%d")):
            lots, ru, er = pm.calculate_position_size(sym, entry, sl, 0.01)
            res = eng.execute_trade(sym, dr, entry, x_px, lots, ts, idxs[x_idx], rsn, sl, tp, _sp(sp, i + 1), risk_usd_override=ru)
            pm.log_trade_from_execution(sym, ts.strftime("%Y-%m-%d"), res, er, ru)
        i = i + 2  # allow overlapping levels (up to 6/day) like 610-680 tr/yr
    return _clip(pm.trades)


def test_ny_open_mom_v2(or_mins: int, z_lo: float, z_hi: float, sl_atr_m: float, tp_r: float | None) -> list:
    df = _load_dev("US100", 5)
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=False)
    pm = PositionManager(PositionManagerConfig(f"NYOM_{or_mins}", 10, "backtester", STARTING_EQ), eng)
    ny = df.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    ny["day"] = ny.index.normalize().tz_localize(None)
    ny["mod"] = ny.index.hour * 60 + ny.index.minute
    hist_or: list[float] = []
    day_ranges: list[float] = []
    for d, g in ny.groupby("day", sort=True):
        sess = g[(g["mod"] >= 9 * 60 + 30) & (g["mod"] < 16 * 60)]
        if len(sess) < 20:
            continue
        op = sess[(sess["mod"] >= 9 * 60 + 30) & (sess["mod"] < 9 * 60 + 30 + or_mins)]
        rest = sess[(sess["mod"] >= 9 * 60 + 30 + or_mins) & (sess["mod"] <= 15 * 60 + 55)]
        rth_rng = float(sess["high"].max() - sess["low"].min())
        in_win = (pd.Timestamp(d, tz="UTC") >= DEV_START) and (pd.Timestamp(d, tz="UTC") < DEV_END)
        if len(op) >= max(2, or_mins // 5 - 1):
            mv = float(op["close"].iloc[-1]) - float(op["open"].iloc[0])
            if in_win and len(hist_or) >= 20 and len(day_ranges) >= 14 and len(rest) >= 10:
                sd_or = float(np.std(hist_or[-20:], ddof=1))
                atr_d = float(np.mean(day_ranges[-14:]))
                z = abs(mv) / sd_or if sd_or > 0 else 0.0
                if z_lo <= z <= z_hi and atr_d > 0:
                    dr = 1 if mv > 0 else -1
                    entry = float(rest["open"].iloc[0])
                    sl = entry - dr * sl_atr_m * atr_d
                    tp = (entry + dr * tp_r * sl_atr_m * atr_d) if tp_r else None
                    t_in = rest.index[0].tz_convert("UTC")
                    x_px, t_out, rsn = float(rest["close"].iloc[-1]), rest.index[-1].tz_convert("UTC"), "eod_flat"
                    for ts2, r2 in rest.iterrows():
                        hit = eng.resolve_bar_exit(dr, float(r2["open"]), float(r2["high"]), float(r2["low"]), sl, tp)
                        if hit is not None:
                            x_px, rsn = hit
                            t_out = ts2.tz_convert("UTC")
                            break
                    sp_v = float(rest["spread"].iloc[0]) if "spread" in rest.columns and np.isfinite(rest["spread"].iloc[0]) else None
                    if pm.request_signal_slot("US100", d.strftime("%Y-%m-%d")):
                        lots, ru, er = pm.calculate_position_size("US100", entry, sl, 0.01)
                        res = eng.execute_trade("US100", dr, entry, x_px, lots, t_in, t_out, rsn, sl, tp, sp_v, risk_usd_override=ru)
                        pm.log_trade_from_execution("US100", d.strftime("%Y-%m-%d"), res, er, ru)
            hist_or.append(abs(mv))
        day_ranges.append(rth_rng)
    return _clip(pm.trades)


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    if not rep.passed:
        raise RuntimeError(rep.format())

    days = pd.date_range(DEV_START, DEV_END - pd.Timedelta(days=1), freq="D", tz="UTC")
    rows = [
        _summ("FR_XAU_p32_t16_tr025_sl3", test_fr_v2("XAUUSD", 12, 3, 2, 0.20, 3.0, 0.25, 16), days),
        _summ("FR_XAU_p53_t16_tr025_sl3", test_fr_v2("XAUUSD", 12, 5, 3, 0.20, 3.0, 0.25, 16), days),
        _summ("FR_XAU_p53_t24_tp09_sl3", test_fr_v2("XAUUSD", 12, 5, 3, 0.20, 3.0, 0.25, 24, 0.90), days),
        _summ("FR_UJ_p32_t16_tr025_sl3", test_fr_v2("USDJPY", 13, 3, 2, 0.20, 3.0, 0.25, 16), days),
        _summ("FR_UJ_p53_t16_tr025_sl3", test_fr_v2("USDJPY", 13, 5, 3, 0.20, 3.0, 0.25, 16), days),
        _summ("FR_UJ_p53_t24_tp09_sl3", test_fr_v2("USDJPY", 13, 5, 3, 0.20, 3.0, 0.25, 24, 0.90), days),
        _summ("NYOM_15m_z15_30_eod", test_ny_open_mom_v2(15, 1.5, 3.0, 0.50, None), days),
        _summ("NYOM_20m_z14_28_eod", test_ny_open_mom_v2(20, 1.4, 2.8, 0.50, None), days),
        _summ("NYOM_20m_z14_28_tp2R", test_ny_open_mom_v2(20, 1.4, 2.8, 0.50, 2.0), days),
        _summ("NYOM_30m_z14_28_eod", test_ny_open_mom_v2(30, 1.4, 2.8, 0.50, None), days),
    ]
    print(f"{'Variant':<26} {'Tr':>5} {'Tr/Yr':>6} {'Ret%':>8} {'PF':>5} {'DD%':>6} {'WR%':>5} {'W/L':>5}")
    for r in rows:
        print(f"{r['name']:<26} {r['tr']:>5} {r['tr_yr']:>6.1f} {r['ret_pct']:>+8.2f} {r['pf']:>5.2f} {r['dd_pct']:>6.2f} {r['wr_pct']:>5.1f} {r['wl']:>5.2f}")
    OUT_JSON.write_text(json.dumps({"dev": "2020-2023", "rows": rows}, indent=2))
    print(f"SAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

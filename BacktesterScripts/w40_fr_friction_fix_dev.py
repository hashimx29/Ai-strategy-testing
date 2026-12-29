"""WAVE 40: Fixing Front-Runner Friction Drag in DEV (2020-2023) at 1x Normal Costs.

Diagnostic showed FR_XAU gross PF=1.29 (+$9,998) and FR_UJ gross PF=1.10 (+$4,028),
eaten by $11k-$17k of friction on 1,857-2,033 micro-trades.
Testing structural friction fixes (liquid hours 07-20 UTC, major pivots p8_4 / p5_3, wider trail/target).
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

OUT_JSON = REPO_ROOT / "reports" / "w40_fr_friction_fix_dev.json"


def run_fr_fix(sym: str, sid: int, piv_l: int, piv_r: int, sl_m: float, trail_m: float, lock_off: float, liq_only: bool, ema_n: int, max_h: int = 72) -> list:
    df = _load_dev(sym, 60)
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"FR_{sym}", sid, "backtester", STARTING_EQ, max_trades_per_day_per_pair=6), eng)
    atr = _atr(df, 14).shift(1).to_numpy()
    ema = df["close"].ewm(span=ema_n, adjust=False).mean().shift(1).to_numpy() if ema_n > 0 else None
    opens, highs, lows, closes = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    ph, pl = _causal_pivots(highs, lows, piv_l, piv_r)
    active_hi, active_lo = [], []
    i, n = max(60, ema_n + 5), len(df)
    while i < n - 3:
        if np.isfinite(ph[i]):
            active_hi.append((float(ph[i]), i))
        if np.isfinite(pl[i]):
            active_lo.append((float(pl[i]), i))
        active_hi = [(p, ci) for (p, ci) in active_hi if (i - ci) <= 150 and highs[i] < p]
        active_lo = [(p, ci) for (p, ci) in active_lo if (i - ci) <= 150 and lows[i] > p]
        ts = idxs[i + 1]
        if ts < DEV_START:
            i += 1
            continue
        if ts >= DEV_END:
            break
        if liq_only and not (7 <= ts.hour <= 19):
            i += 1
            continue
        a = float(atr[i])
        if not (np.isfinite(a) and a > 0):
            i += 1
            continue
        c_now, c_prev = float(closes[i]), float(closes[i - 2])
        hi_c = [(p - c_now, p) for (p, _) in active_hi if 0.20 * a <= (p - c_now) <= 2.0 * a]
        lo_c = [(c_now - p, p) for (p, _) in active_lo if 0.20 * a <= (c_now - p) <= 2.0 * a]
        ok_l = ema is None or (np.isfinite(ema[i]) and c_now > float(ema[i]))
        ok_s = ema is None or (np.isfinite(ema[i]) and c_now < float(ema[i]))
        dr, lvl, entry = 0, 0.0, 0.0
        if hi_c and c_now > c_prev and ok_l:
            _, lvl = min(hi_c, key=lambda x: x[0])
            trig = lvl - 0.25 * a
            if highs[i + 1] >= trig and opens[i + 1] < lvl:
                dr, entry = 1, max(float(opens[i + 1]), trig)
        elif lo_c and c_now < c_prev and ok_s:
            _, lvl = min(lo_c, key=lambda x: x[0])
            trig = lvl + 0.25 * a
            if lows[i + 1] <= trig and opens[i + 1] > lvl:
                dr, entry = -1, min(float(opens[i + 1]), trig)
        if dr == 0:
            i += 1
            continue
        sl = entry - dr * sl_m * a
        cur_sl, armed, peak = sl, False, entry
        x_idx = min(i + max_h, n - 1)
        x_px, rsn = float(closes[x_idx]), f"time_{max_h}h"
        for j in range(i + 1, min(i + max_h + 1, n)):
            hit = eng.resolve_bar_exit(dr, float(opens[j]), float(highs[j]), float(lows[j]), cur_sl, None)
            if hit is not None:
                x_px, rsn = hit
                x_idx = j
                break
            fav = float(highs[j]) if dr == 1 else float(lows[j])
            if dr * (fav - peak) > 0:
                peak = fav
            if not armed and dr * (fav - (lvl + dr * lock_off * a)) >= 0:
                armed = True
                cur_sl = max(cur_sl, lvl + dr * 0.10 * a) if dr == 1 else min(cur_sl, lvl - 0.10 * a)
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
            res = eng.execute_trade(sym, dr, entry, x_px, lots, ts, idxs[x_idx], rsn, sl, None, _sp(sp, i + 1), risk_usd_override=ru)
            pm.log_trade_from_execution(sym, ts.strftime("%Y-%m-%d"), res, er, ru)
        i = x_idx + 1
    return _clip(pm.trades)


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    if not rep.passed:
        raise RuntimeError(rep.format())

    days = pd.date_range(DEV_START, DEV_END - pd.Timedelta(days=1), freq="D", tz="UTC")
    configs = [
        ("XAU_p53_liq_tr06_e100", "XAUUSD", 12, 5, 3, 2.5, 0.60, 0.30, True, 100),
        ("XAU_p84_liq_tr08_e100", "XAUUSD", 12, 8, 4, 2.5, 0.80, 0.35, True, 100),
        ("XAU_p53_all_tr08_e100", "XAUUSD", 12, 5, 3, 2.5, 0.80, 0.35, False, 100),
        ("XAU_p84_all_tr10_e50", "XAUUSD", 12, 8, 4, 3.0, 1.00, 0.40, False, 50),
        ("UJ_p53_liq_tr06_e100", "USDJPY", 13, 5, 3, 2.5, 0.60, 0.30, True, 100),
        ("UJ_p84_liq_tr08_e100", "USDJPY", 13, 8, 4, 2.5, 0.80, 0.35, True, 100),
        ("UJ_p53_all_tr08_e100", "USDJPY", 13, 5, 3, 2.5, 0.80, 0.35, False, 100),
        ("UJ_p84_all_tr10_e50", "USDJPY", 13, 8, 4, 3.0, 1.00, 0.40, False, 50),
    ]
    rows = []
    print(f"{'Config':<24} {'Tr':>5} {'Tr/Yr':>6} {'Ret%':>8} {'PF':>5} {'DD%':>6} {'WR%':>5} {'W/L':>5}")
    for name, sym, sid, pl, pr, slm, trm, loff, liq, en in configs:
        r = _summ(name, run_fr_fix(sym, sid, pl, pr, slm, trm, loff, liq, en), days)
        rows.append(r)
        print(f"{r['name']:<24} {r['tr']:>5} {r['tr_yr']:>6.1f} {r['ret_pct']:>+8.2f} {r['pf']:>5.2f} {r['dd_pct']:>6.2f} {r['wr_pct']:>5.1f} {r['wl']:>5.2f}")
    OUT_JSON.write_text(json.dumps({"dev": "2020-2023", "rows": rows}, indent=2))
    print(f"SAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

"""WAVE 39: Calibrating Front-Runners + Gold BO + Nasdaq Dip + Full 7-Strategy Day 90 Book in DEV (2020-2023) at 1x Costs.

VAL (2018-2019) and VAULT (>= 2024) remain completely untouched.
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
from BacktesterScripts.w38_dev2020_2023_day90_diag import (
    DEV_END,
    DEV_START,
    STARTING_EQ,
    _clip,
    _load_dev,
    _sp,
    _summ,
    test_london_bo,
    test_ny_open_mom,
)
from BacktesterScripts.retweak_frame_grounded_day90 import _atr
from BacktesterScripts.retweak_creator_frontrunner_and_book import _causal_pivots

OUT_JSON = REPO_ROOT / "reports" / "w39_dev2020_2023_day90_book.json"


def run_fr_cal(sym: str, sid: int, sl_m: float, tp_m: float | None, trail: bool, ema_n: int, piv_l: int, piv_r: int, max_h: int, seq: bool) -> list:
    df = _load_dev(sym, 60)
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"FR_{sym}", sid, "backtester", STARTING_EQ, max_trades_per_day_per_pair=12), eng)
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
        active_hi = [(p, ci) for (p, ci) in active_hi if (i - ci) <= 100 and highs[i] < p]
        active_lo = [(p, ci) for (p, ci) in active_lo if (i - ci) <= 100 and lows[i] > p]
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
        c_now, c_prev = float(closes[i]), float(closes[i - 2])
        hi_c = [(p - c_now, p) for (p, _) in active_hi if 0.15 * a <= (p - c_now) <= 1.5 * a]
        lo_c = [(c_now - p, p) for (p, _) in active_lo if 0.15 * a <= (c_now - p) <= 1.5 * a]
        ok_l = ema is None or (np.isfinite(ema[i]) and c_now > float(ema[i]))
        ok_s = ema is None or (np.isfinite(ema[i]) and c_now < float(ema[i]))
        dr, lvl, entry = 0, 0.0, 0.0
        if hi_c and c_now > c_prev and ok_l:
            _, lvl = min(hi_c, key=lambda x: x[0])
            trig = lvl - 0.20 * a
            if highs[i + 1] >= trig and opens[i + 1] < lvl:
                dr, entry = 1, max(float(opens[i + 1]), trig)
        elif lo_c and c_now < c_prev and ok_s:
            _, lvl = min(lo_c, key=lambda x: x[0])
            trig = lvl + 0.20 * a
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
            if trail:
                fav = float(highs[j]) if dr == 1 else float(lows[j])
                if dr * (fav - peak) > 0:
                    peak = fav
                if not armed and dr * (fav - (lvl + dr * 0.30 * a)) >= 0:
                    armed = True
                    cur_sl = lvl + dr * 0.15 * a
                if armed:
                    cand = peak - dr * 0.35 * a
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
        i = x_idx + 1 if seq else i + 1
    return _clip(pm.trades)


def run_bo_cal(sym: str, tfs: tuple[int, ...], k_band: float, sl_m: float, hold_h: int, trail_m30: bool, ema_n: int = 0) -> list:
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"BO_{sym}", 7, "backtester", STARTING_EQ, max_trades_per_day_per_pair=6), eng)
    risk = 0.01 / len(tfs)
    for tf in tfs:
        df = _load_dev(sym, tf)
        a = _atr(df, 20).shift(1).to_numpy()
        mid = df["close"].rolling(20).mean().shift(1).to_numpy()
        ub = mid + k_band * a
        ema = df["close"].ewm(span=ema_n, adjust=False).mean().shift(1).to_numpy() if ema_n > 0 else None
        opens, highs, lows, closes = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
        sp = df["spread"].to_numpy() if "spread" in df.columns else None
        idxs = df.index
        max_bars = max(4, int(round(hold_h * 60 / tf)))
        i, n = max(45, ema_n + 5), len(df)
        while i < n - 2:
            ts = idxs[i + 1]
            if ts < DEV_START:
                i += 1
                continue
            if ts >= DEV_END:
                break
            ai, u = float(a[i]), float(ub[i])
            ok_e = ema is None or (np.isfinite(ema[i]) and closes[i] > float(ema[i]))
            if ok_e and np.isfinite(ai) and ai > 0 and np.isfinite(u) and closes[i] > u and closes[i - 1] <= ub[i - 1]:
                entry = float(opens[i + 1])
                sl = entry - sl_m * ai
                cur_sl, peak = sl, entry
                x_idx = min(i + max_bars, n - 1)
                x_px, rsn = float(closes[x_idx]), "time_exit"
                for j in range(i + 1, min(i + max_bars + 1, n)):
                    hit = eng.resolve_bar_exit(1, float(opens[j]), float(highs[j]), float(lows[j]), cur_sl, None)
                    if hit is not None:
                        x_px, rsn = hit
                        x_idx = j
                        break
                    if trail_m30 and tf == 30:
                        peak = max(peak, float(highs[j]))
                        cur_sl = max(cur_sl, peak - 2.0 * ai)
                if idxs[x_idx] < DEV_END and pm.request_signal_slot(f"{sym}_{tf}", ts.strftime("%Y-%m-%d")):
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl, risk)
                    res = eng.execute_trade(sym, 1, entry, x_px, lots, ts, idxs[x_idx], rsn, sl, None, _sp(sp, i + 1), risk_usd_override=ru)
                    pm.log_trade_from_execution(f"{sym}_{tf}", ts.strftime("%Y-%m-%d"), res, er, ru)
                i = x_idx + 1
            else:
                i += 1
    return _clip(pm.trades)


def run_dip_cal(drop1_atr: float, hold_d: int, ema_n: int) -> list:
    df = _load_dev("US100", 1440)
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(PositionManagerConfig("NasdaqDip", 11, "backtester", STARTING_EQ), eng)
    a14 = _atr(df, 14).shift(1).to_numpy()
    drop1 = (df["close"].shift(1) - df["close"].shift(2)).to_numpy()
    ema = df["close"].ewm(span=ema_n, adjust=False).mean().shift(1).to_numpy() if ema_n > 0 else None
    opens, highs, lows, closes = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    i, n = max(25, ema_n + 5), len(df)
    while i < n - hold_d - 1:
        ts = idxs[i]
        if ts < DEV_START:
            i += 1
            continue
        if ts >= DEV_END:
            break
        ok_e = ema is None or (np.isfinite(ema[i]) and closes[i - 1] > float(ema[i]))
        if ok_e and np.isfinite(a14[i]) and a14[i] > 0 and np.isfinite(drop1[i]) and drop1[i] <= -drop1_atr * a14[i]:
            entry = float(opens[i])
            sl = entry - 2.0 * float(a14[i])
            x_idx = min(i + hold_d, n - 1)
            x_px, rsn = float(closes[x_idx]), f"time_{hold_d}d"
            for j in range(i, min(i + hold_d + 1, n)):
                hit = eng.resolve_bar_exit(1, float(opens[j]), float(highs[j]), float(lows[j]), sl, None)
                if hit is not None:
                    x_px, rsn = hit
                    x_idx = j
                    break
            if idxs[x_idx] < DEV_END and pm.request_signal_slot("US100", ts.strftime("%Y-%m-%d")):
                lots, ru, er = pm.calculate_position_size("US100", entry, sl, 0.01)
                res = eng.execute_trade("US100", 1, entry, x_px, lots, ts, idxs[x_idx], rsn, sl, None, _sp(sp, i), risk_usd_override=ru)
                pm.log_trade_from_execution("US100", ts.strftime("%Y-%m-%d"), res, er, ru)
            i = x_idx + 1
        else:
            i += 1
    return _clip(pm.trades)


def _daily(trades: list, days: pd.DatetimeIndex) -> pd.Series:
    s = pd.Series(0.0, index=days)
    for t in trades:
        d = pd.Timestamp(t.exit_time).tz_convert("UTC").normalize()
        if d in s.index:
            s.loc[d] += float(t.net_pnl_usd)
    return s


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    if not rep.passed:
        raise RuntimeError(rep.format())

    days = pd.date_range(DEV_START, DEV_END - pd.Timedelta(days=1), freq="D", tz="UTC")
    cands = {
        "FR_XAU_sl20_tp08_ema50": run_fr_cal("XAUUSD", 12, 2.0, 0.80, False, 50, 3, 2, 48, False),
        "FR_XAU_sl25_lock_ema50": run_fr_cal("XAUUSD", 12, 2.5, None, True, 50, 3, 2, 48, False),
        "FR_XAU_sl25_lock_ema100": run_fr_cal("XAUUSD", 12, 2.5, None, True, 100, 3, 2, 48, False),
        "FR_UJ_sl20_tp08_ema50": run_fr_cal("USDJPY", 13, 2.0, 0.80, False, 50, 3, 2, 48, False),
        "FR_UJ_sl25_lock_ema50": run_fr_cal("USDJPY", 13, 2.5, None, True, 50, 3, 2, 48, False),
        "FR_UJ_sl25_lock_ema100": run_fr_cal("USDJPY", 13, 2.5, None, True, 100, 3, 2, 48, False),
        "BO_XAU_k28_sl25_h72_e100": run_bo_cal("XAUUSD", (30, 60, 240), 2.8, 2.5, 72, True, 100),
        "BO_XAU_k25_sl25_h72_e100": run_bo_cal("XAUUSD", (30, 60, 240), 2.5, 2.5, 72, True, 100),
        "BO_UJ_k25_sl25_h43": run_bo_cal("USDJPY", (60,), 2.5, 2.5, 43, False, 0),
        "LonBO_buf015_tp2R": test_london_bo(0.15, 2.0),
        "NY_OpenMom_M5": test_ny_open_mom(),
        "Dip_1d_10atr_h5_e200": run_dip_cal(1.0, 5, 200),
        "Dip_1d_08atr_h5_e200": run_dip_cal(0.8, 5, 200),
    }

    rows = [_summ(k, tr, days) for k, tr in cands.items()]
    print(f"{'Candidate':<26} {'Tr':>5} {'Tr/Yr':>6} {'Ret%':>8} {'PF':>5} {'DD%':>6} {'WR%':>5} {'W/L':>5}")
    for r in rows:
        print(f"{r['name']:<26} {r['tr']:>5} {r['tr_yr']:>6.1f} {r['ret_pct']:>+8.2f} {r['pf']:>5.2f} {r['dd_pct']:>6.2f} {r['wr_pct']:>5.1f} {r['wl']:>5.2f}")

    # Pick best variant per slot by PF in DEV (2020-2023)
    book_keys = [
        "BO_XAU_k28_sl25_h72_e100" if _summ("a", cands["BO_XAU_k28_sl25_h72_e100"], days)["pf"] >= _summ("b", cands["BO_XAU_k25_sl25_h72_e100"], days)["pf"] else "BO_XAU_k25_sl25_h72_e100",
        "BO_UJ_k25_sl25_h43",
        "LonBO_buf015_tp2R",
        "NY_OpenMom_M5",
        "Dip_1d_10atr_h5_e200" if _summ("a", cands["Dip_1d_10atr_h5_e200"], days)["pf"] >= _summ("b", cands["Dip_1d_08atr_h5_e200"], days)["pf"] else "Dip_1d_08atr_h5_e200",
        max(["FR_XAU_sl20_tp08_ema50", "FR_XAU_sl25_lock_ema50", "FR_XAU_sl25_lock_ema100"], key=lambda k: _summ(k, cands[k], days)["pf"]),
        max(["FR_UJ_sl20_tp08_ema50", "FR_UJ_sl25_lock_ema50", "FR_UJ_sl25_lock_ema100"], key=lambda k: _summ(k, cands[k], days)["pf"]),
    ]
    rmap = {r["name"]: r for r in rows}
    eq_d = sum(_daily(cands[k], days) for k in book_keys)
    inv_w = {k: 1.0 / max(rmap[k]["dd_pct"], 2.0) for k in book_keys}
    mw = sum(inv_w.values()) / len(inv_w)
    bal_w = {k: v / mw for k, v in inv_w.items()}
    bal_d = sum(_daily(cands[k], days) * bal_w[k] for k in book_keys)
    book_out = {}
    for lbl, sd in (("BOOK_EQUAL_7", eq_d), ("BOOK_BALANCED_7", bal_d)):
        eq = sd.cumsum()
        dd = float((eq.cummax().clip(lower=0) - eq).max()) / STARTING_EQ * 100.0
        ret = float(sd.sum()) / STARTING_EQ * 100.0
        ms = sd.resample("ME").sum() / STARTING_EQ * 100.0
        book_out[lbl] = {"ret_pct": round(ret, 2), "mo_pct": round(ret / 48.0, 2), "dd_pct": round(dd, 2), "calmar": round((ret / 4.0) / dd, 2) if dd > 0 else 0.0, "gr_mo_pct": round(float((ms > 0).mean() * 100), 1), "worst_mo_pct": round(float(ms.min()), 2)}
        print(f"{lbl}: Ret {ret:+.2f}% ({ret/48:+.2f}%/mo) | DD {dd:.2f}% | Calmar {book_out[lbl]['calmar']} | GrMo {book_out[lbl]['gr_mo_pct']}% | WrstMo {book_out[lbl]['worst_mo_pct']:+.2f}%")

    OUT_JSON.write_text(json.dumps({"dev": "2020-2023", "rows": rows, "selected": book_keys, "balanced_weights": bal_w, "book": book_out}, indent=2))
    print(f"SAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

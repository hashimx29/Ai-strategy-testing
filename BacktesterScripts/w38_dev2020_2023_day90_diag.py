"""WAVE 38: Day 90 Book Diagnostic & Mechanic Calibration in DEV (2020-01-01 .. 2023-12-31) at 1x Costs.

New split per user instruction:
- DEV = 2020-01-01 .. 2023-12-31 (4 years, overlapping Day 90 2021-2023)
- VAL = 2018-01-01 .. 2019-12-31 (2 years, kept untouched during DEV!)
- VAULT >= 2024-01-01 permanently untouched.

1x normal costs, static $10,000 base (1% risk = $100/trade, no compounding).
Goal: diagnose why Front-Runners turned negative & match PF, WR, and Trades/Yr to Day 90 video.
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
from BacktesterScripts.promax_holdout_2022_2023 import _load_full_pre2024
from BacktesterScripts.retweak_frame_grounded_day90 import _atr
from BacktesterScripts.retweak_creator_frontrunner_and_book import _causal_pivots

STARTING_EQ = 10000.0
DEV_START = pd.Timestamp("2020-01-01 00:00:00", tz="UTC")
DEV_END = DEV_START + pd.DateOffset(years=4)
WARM_START = pd.Timestamp("2019-06-01 00:00:00", tz="UTC")
OUT_JSON = REPO_ROOT / "reports" / "w38_dev2020_2023_day90_diag.json"

_CACHE: dict[tuple[str, int], pd.DataFrame] = {}


def _load_dev(sym: str, tf: int) -> pd.DataFrame:
    k = (sym.upper(), tf)
    if k not in _CACHE:
        df = _load_full_pre2024(sym, tf, "S008")
        _CACHE[k] = df[(df.index >= WARM_START) & (df.index < DEV_END)].copy()
    return _CACHE[k]


def _sp(sp_arr, i: int) -> float | None:
    if sp_arr is None:
        return None
    v = sp_arr[i]
    return float(v) if np.isfinite(v) and v > 0 else None


def _clip(trades: list) -> list:
    return [t for t in trades if DEV_START <= pd.Timestamp(t.entry_time) < DEV_END and pd.Timestamp(t.exit_time) < DEV_END]


def _summ(name: str, trades: list, days: pd.DatetimeIndex) -> dict:
    s = pd.Series(0.0, index=days)
    for t in trades:
        d = pd.Timestamp(t.exit_time).tz_convert("UTC").normalize()
        if d in s.index:
            s.loc[d] += float(t.net_pnl_usd)
    eq = s.cumsum()
    dd = float((eq.cummax().clip(lower=0) - eq).max()) / STARTING_EQ * 100.0
    pnls = np.array([float(t.net_pnl_usd) for t in trades], dtype=float)
    wins, losses = pnls[pnls > 0], pnls[pnls <= 0]
    gp = float(wins.sum()) if len(wins) else 0.0
    gl = float(-losses.sum()) if len(losses) else 0.0
    yrs = len(days) / 365.25
    return {
        "name": name,
        "tr": len(trades),
        "tr_yr": round(len(trades) / yrs, 1),
        "ret_pct": round(float(s.sum()) / STARTING_EQ * 100.0, 2),
        "pf": round(gp / gl, 2) if gl > 0 else 99.9,
        "dd_pct": round(dd, 2),
        "wr_pct": round(float((pnls > 0).mean() * 100) if len(pnls) else 0.0, 1),
        "wl": round(float(wins.mean() / (-losses.mean())), 2) if len(wins) and len(losses) else 0.0,
    }


def test_fr(sym: str, sid: int, variant: str) -> list:
    df = _load_dev(sym, 60)
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"FR_{sym}_{variant}", sid, "backtester", STARTING_EQ, max_trades_per_day_per_pair=12), eng)
    atr = _atr(df, 14).shift(1).to_numpy()
    sma50 = df["close"].rolling(50).mean().shift(1).to_numpy()
    opens, highs, lows, closes = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    ph, pl = _causal_pivots(highs, lows, 3 if "p32" in variant else 5, 2 if "p32" in variant else 3)
    active_hi, active_lo = [], []
    i, n = 60, len(df)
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
        hi_c = [(p - c_now, p) for (p, _) in active_hi if 0.15 * a <= (p - c_now) <= 2.0 * a]
        lo_c = [(c_now - p, p) for (p, _) in active_lo if 0.15 * a <= (c_now - p) <= 2.0 * a]
        trend_ok_l = (not "trend" in variant) or (np.isfinite(sma50[i]) and c_now > float(sma50[i]))
        trend_ok_s = (not "trend" in variant) or (np.isfinite(sma50[i]) and c_now < float(sma50[i]))

        pre = 0.25 if "pre25" in variant else 0.15
        dr, lvl, entry = 0, 0.0, 0.0
        if hi_c and c_now > c_prev and trend_ok_l:
            _, lvl = min(hi_c, key=lambda x: x[0])
            trig = lvl - pre * a
            if highs[i + 1] >= trig and opens[i + 1] < lvl:
                dr, entry = 1, max(float(opens[i + 1]), trig)
        elif lo_c and c_now < c_prev and trend_ok_s:
            _, lvl = min(lo_c, key=lambda x: x[0])
            trig = lvl + pre * a
            if lows[i + 1] <= trig and opens[i + 1] > lvl:
                dr, entry = -1, min(float(opens[i + 1]), trig)
        if dr == 0:
            i += 1
            continue

        sl_m = 3.5 if "sl35" in variant else 3.0
        sl = entry - dr * sl_m * a
        tp = (lvl + dr * 0.45 * a) if "tp45" in variant else None
        cur_sl, armed, peak = sl, False, entry
        x_idx = min(i + 48, n - 1)
        x_px, rsn = float(closes[x_idx]), "time_48h"
        for j in range(i + 1, min(i + 49, n)):
            hit = eng.resolve_bar_exit(dr, float(opens[j]), float(highs[j]), float(lows[j]), cur_sl, tp)
            if hit is not None:
                x_px, rsn = hit
                x_idx = j
                break
            fav = float(highs[j]) if dr == 1 else float(lows[j])
            if dr * (fav - peak) > 0:
                peak = fav
            if "lockprofit" in variant:
                # Lock +0.20 ATR past level once price clears level + 0.30 ATR, then trail 0.35 ATR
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
        i = x_idx + 1 if "seq" in variant else i + 1
    return _clip(pm.trades)


def test_bo(sym: str, tfs: tuple[int, ...], k_band: float, sl_m: float, hold_h: int, trail_m30: bool, use_dc: int = 0) -> list:
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"BO_{sym}_{k_band}", 7, "backtester", STARTING_EQ, max_trades_per_day_per_pair=6), eng)
    risk = 0.01 / len(tfs)
    for tf in tfs:
        df = _load_dev(sym, tf)
        a = _atr(df, 20).shift(1).to_numpy()
        mid = df["close"].rolling(20).mean().shift(1).to_numpy()
        ub = df["high"].rolling(use_dc).max().shift(1).to_numpy() if use_dc > 0 else (mid + k_band * a)
        opens, highs, lows, closes = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
        sp = df["spread"].to_numpy() if "spread" in df.columns else None
        idxs = df.index
        max_bars = max(4, int(round(hold_h * 60 / tf)))
        i, n = 45, len(df)
        while i < n - 2:
            ts = idxs[i + 1]
            if ts < DEV_START:
                i += 1
                continue
            if ts >= DEV_END:
                break
            ai, u = float(a[i]), float(ub[i])
            if np.isfinite(ai) and ai > 0 and np.isfinite(u) and closes[i] > u and closes[i - 1] <= ub[i - 1]:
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


def test_london_bo(buf_rng: float, tp_r: float | None) -> list:
    df = _load_dev("USDJPY", 15)
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=False)
    pm = PositionManager(PositionManagerConfig("LonBO", 9, "backtester", STARTING_EQ), eng)
    loc = df.copy()
    loc.index = loc.index.tz_convert("Europe/London")
    loc["day"] = loc.index.normalize().tz_localize(None)
    loc["mod"] = loc.index.hour * 60 + loc.index.minute
    for d, g in loc.groupby("day", sort=True):
        if pd.Timestamp(d, tz="UTC") < DEV_START or pd.Timestamp(d, tz="UTC") >= DEV_END:
            continue
        asia = g[(g["mod"] >= 0) & (g["mod"] < 8 * 60)]
        lon = g[(g["mod"] >= 8 * 60) & (g["mod"] < 16 * 60)]
        if len(asia) < 12 or len(lon) < 4:
            continue
        hi, lo = float(asia["high"].max()), float(asia["low"].min())
        rng = hi - lo
        if not (0.10 <= rng <= 1.20):
            continue
        trig = hi + buf_rng * rng
        sl_px = lo
        tp_px = (trig + tp_r * (trig - sl_px)) if tp_r else None
        for pos_k, (ts_l, row) in enumerate(lon.iterrows()):
            if float(row["high"]) >= trig:
                entry = max(float(row["open"]), trig)
                t_in = ts_l.tz_convert("UTC")
                x_px, t_out, rsn = float(lon["close"].iloc[-1]), lon.index[-1].tz_convert("UTC"), "eod_1600"
                for ts2, r2 in lon.iloc[pos_k:].iterrows():
                    hit = eng.resolve_bar_exit(1, float(r2["open"]), float(r2["high"]), float(r2["low"]), sl_px, tp_px)
                    if hit is not None and ts2 > ts_l:
                        x_px, rsn = hit
                        t_out = ts2.tz_convert("UTC")
                        break
                sp_v = float(row["spread"]) if "spread" in row and np.isfinite(row["spread"]) and row["spread"] > 0 else None
                if pm.request_signal_slot("USDJPY", d.strftime("%Y-%m-%d")):
                    lots, ru, er = pm.calculate_position_size("USDJPY", entry, sl_px, 0.01)
                    res = eng.execute_trade("USDJPY", 1, entry, x_px, lots, t_in, t_out, rsn, sl_px, tp_px, sp_v, risk_usd_override=ru)
                    pm.log_trade_from_execution("USDJPY", d.strftime("%Y-%m-%d"), res, er, ru)
                break
    return _clip(pm.trades)


def test_ny_open_mom() -> list:
    df = _load_dev("US100", 5)
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=False)
    pm = PositionManager(PositionManagerConfig("NYOpenMom", 10, "backtester", STARTING_EQ), eng)
    ny = df.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    ny["day"] = ny.index.normalize().tz_localize(None)
    ny["mod"] = ny.index.hour * 60 + ny.index.minute
    day_ranges: list[float] = []
    for d, g in ny.groupby("day", sort=True):
        sess = g[(g["mod"] >= 9 * 60 + 30) & (g["mod"] < 16 * 60)]
        if len(sess) < 20:
            continue
        rth_rng = float(sess["high"].max() - sess["low"].min())
        in_win = (pd.Timestamp(d, tz="UTC") >= DEV_START) and (pd.Timestamp(d, tz="UTC") < DEV_END)
        if in_win and len(day_ranges) >= 14:
            atr_d = float(np.mean(day_ranges[-14:]))
            op30 = sess[(sess["mod"] >= 9 * 60 + 30) & (sess["mod"] < 10 * 60)]
            rest = sess[(sess["mod"] >= 10 * 60) & (sess["mod"] <= 15 * 60 + 55)]
            if len(op30) >= 5 and len(rest) >= 10 and atr_d > 0:
                mv = float(op30["close"].iloc[-1]) - float(op30["open"].iloc[0])
                ext = mv / atr_d
                if 0.35 <= abs(ext) <= 0.85:
                    dr = 1 if mv > 0 else -1
                    entry = float(rest["open"].iloc[0])
                    sl = entry - dr * 0.6 * atr_d
                    tp = entry + dr * 1.2 * atr_d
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
        day_ranges.append(rth_rng)
    return _clip(pm.trades)


def test_nasdaq_dip(drop_atr: float, hold_d: int) -> list:
    df = _load_dev("US100", 1440)
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(PositionManagerConfig("NasdaqDip", 11, "backtester", STARTING_EQ), eng)
    a14 = _atr(df, 14).shift(1).to_numpy()
    drop2 = (df["close"].shift(1) - df["close"].shift(3)).to_numpy()
    opens, highs, lows, closes = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    i, n = 20, len(df)
    while i < n - hold_d - 1:
        ts = idxs[i]
        if ts < DEV_START:
            i += 1
            continue
        if ts >= DEV_END:
            break
        if np.isfinite(a14[i]) and a14[i] > 0 and np.isfinite(drop2[i]) and drop2[i] <= -drop_atr * a14[i]:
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


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    if not rep.passed:
        raise RuntimeError(rep.format())

    days = pd.date_range(DEV_START, DEV_END - pd.Timedelta(days=1), freq="D", tz="UTC")
    rows = [
        _summ("FR_XAU_A_tp45_sl30_p32", test_fr("XAUUSD", 12, "p32_pre15_tp45"), days),
        _summ("FR_XAU_B_lockprofit_p32", test_fr("XAUUSD", 12, "p32_pre25_sl35_lockprofit"), days),
        _summ("FR_XAU_C_trend_lock_p32", test_fr("XAUUSD", 12, "p32_pre25_sl35_lockprofit_trend"), days),
        _summ("FR_XAU_D_seq_tp45_trend", test_fr("XAUUSD", 12, "p32_pre15_tp45_trend_seq"), days),
        _summ("FR_UJ_A_tp45_sl30_p32", test_fr("USDJPY", 13, "p32_pre15_tp45"), days),
        _summ("FR_UJ_B_lockprofit_p32", test_fr("USDJPY", 13, "p32_pre25_sl35_lockprofit"), days),
        _summ("FR_UJ_C_trend_lock_p32", test_fr("USDJPY", 13, "p32_pre25_sl35_lockprofit_trend"), days),
        _summ("FR_UJ_D_seq_tp45_trend", test_fr("USDJPY", 13, "p32_pre15_tp45_trend_seq"), days),
        _summ("BO_XAU_k25_sl25_h48", test_bo("XAUUSD", (30, 60, 240), 2.5, 2.5, 48, True, 0), days),
        _summ("BO_XAU_dc30_sl25_h48", test_bo("XAUUSD", (30, 60, 240), 0.0, 2.5, 48, True, 30), days),
        _summ("BO_UJ_k25_sl25_h43", test_bo("USDJPY", (60,), 2.5, 2.5, 43, False, 0), days),
        _summ("BO_UJ_dc40_sl25_h43", test_bo("USDJPY", (60,), 0.0, 2.5, 43, False, 40), days),
        _summ("LonBO_buf015_eod", test_london_bo(0.15, None), days),
        _summ("LonBO_buf015_tp2R", test_london_bo(0.15, 2.0), days),
        _summ("NY_OpenMom_M5", test_ny_open_mom(), days),
        _summ("NasdaqDip_12atr_4d", test_nasdaq_dip(1.2, 4), days),
    ]
    print(f"{'Variant':<26} {'Tr':>5} {'Tr/Yr':>6} {'Ret%':>8} {'PF':>5} {'DD%':>6} {'WR%':>5} {'W/L':>5}")
    for r in rows:
        print(f"{r['name']:<26} {r['tr']:>5} {r['tr_yr']:>6.1f} {r['ret_pct']:>+8.2f} {r['pf']:>5.2f} {r['dd_pct']:>6.2f} {r['wr_pct']:>5.1f} {r['wl']:>5.2f}")
    OUT_JSON.write_text(json.dumps({"dev": "2020-2023", "val_untouched": "2018-2019", "rows": rows}, indent=2))
    print(f"SAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

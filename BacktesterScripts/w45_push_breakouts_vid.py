"""WAVE 45: Push Breakout Family (#1 Gold BO, #2 Yen BO, #3 London BO) toward Video Calmar on 2021-2026 (1x costs).

Targets (Day 90 video, 5.76y):
  1 Gold BO 3TF : Tr/Yr=185, WR=30%, W/L=3.07x, PF=1.33, Ret=+221%, DD=46.7%, Calmar=0.82
  2 Yen BO H1   : Tr/Yr=40,  WR=49%, W/L=1.89x, PF=1.84, Ret=+62%,  DD=4.5%,  Calmar=2.39
  3 London BO   : WR=45%, Ret=+108%, DD=20.4%, Calmar=0.92

Strict HOLDOUT (2018-2020) is NEVER loaded.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))

from engine.core_engine.execution_costs import ExecutionEngine
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from BacktesterScripts.day90_replication_loader import load_video_bars
from BacktesterScripts.retweak_frame_grounded_day90 import _atr

STARTING_EQ = 10000.0
OUT_JSON = REPO_ROOT / "reports" / "w45_push_breakouts_vid.json"


def _sp(arr, i: int) -> float | None:
    if arr is None:
        return None
    v = arr[i]
    return float(v) if np.isfinite(v) and v > 0 else None


def _summ(label: str, tr: list, ref: pd.DataFrame) -> dict:
    yrs = (ref.index.max() - ref.index.min()).days / 365.25
    days = pd.date_range(ref.index.min().normalize(), ref.index.max().normalize(), freq="D", tz="UTC")
    s = pd.Series(0.0, index=days)
    for t in tr:
        d = pd.Timestamp(t.exit_time).tz_convert("UTC").normalize()
        if d in s.index:
            s.loc[d] += float(t.net_pnl_usd)
    eq = s.cumsum()
    dd = float((eq.cummax().clip(lower=0) - eq).max()) / STARTING_EQ * 100.0
    ret = float(s.sum()) / STARTING_EQ * 100.0
    cal = (ret / yrs) / dd if dd > 0 else 0.0
    pnls = np.array([float(t.net_pnl_usd) for t in tr], dtype=float)
    gpnls = np.array([float(t.gross_pnl_usd) for t in tr], dtype=float)
    wins, losses = pnls[pnls > 0], pnls[pnls <= 0]
    gw, gl = gpnls[gpnls > 0], gpnls[gpnls <= 0]
    return {
        "label": label,
        "tr_yr": round(len(tr) / yrs, 1),
        "ret_pct": round(ret, 2),
        "dd_pct": round(dd, 2),
        "calmar": round(cal, 2),
        "pf": round(float(wins.sum()) / float(-losses.sum()), 2) if len(losses) and losses.sum() < 0 else 99.9,
        "g_pf": round(float(gw.sum()) / float(-gl.sum()), 2) if len(gl) and gl.sum() < 0 else 99.9,
        "wr": round(float((pnls > 0).mean() * 100) if len(pnls) else 0.0, 1),
        "wl": round(float(wins.mean() / (-losses.mean())), 2) if len(wins) and len(losses) else 0.0,
    }


def run_gold_bo(lb: int, k_band: float, sl_m: float, bars_limit: int, trail_fast: bool, ema_n: int = 0) -> dict:
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(PositionManagerConfig("GBO45", 7, "backtester", STARTING_EQ, max_trades_per_day_per_pair=6), eng)
    ref = None
    for tf in (30, 60, 240):
        df = load_video_bars("XAUUSD", tf)
        if ref is None:
            ref = df
        a = _atr(df, lb).shift(1).to_numpy()
        mid = df["close"].rolling(lb).mean().shift(1).to_numpy()
        ub = mid + k_band * a
        ema = df["close"].ewm(span=ema_n, adjust=False).mean().shift(1).to_numpy() if ema_n > 0 else None
        opens, highs, lows, closes = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
        sp = df["spread"].to_numpy() if "spread" in df.columns else None
        idxs = df.index
        i, n = max(lb + 10, ema_n + 5), len(df)
        while i < n - 2:
            ai, u = float(a[i]), float(ub[i])
            ok = ema is None or (np.isfinite(ema[i]) and closes[i] > float(ema[i]))
            if ok and np.isfinite(ai) and ai > 0 and np.isfinite(u) and closes[i] > u and closes[i - 1] <= ub[i - 1]:
                entry = float(opens[i + 1])
                sl = entry - sl_m * ai
                cur_sl, peak = sl, entry
                x_idx = min(i + bars_limit, n - 1)
                x_px, rsn = float(closes[x_idx]), "time_bars"
                for j in range(i + 1, min(i + bars_limit + 1, n)):
                    hit = eng.resolve_bar_exit(1, float(opens[j]), float(highs[j]), float(lows[j]), cur_sl, None)
                    if hit is not None:
                        x_px, rsn = hit
                        x_idx = j
                        break
                    if trail_fast and tf == 30:
                        peak = max(peak, float(highs[j]))
                        cur_sl = max(cur_sl, peak - 2.0 * ai)
                ts_in = idxs[i + 1]
                if pm.request_signal_slot(f"XAUUSD_{tf}", ts_in.strftime("%Y-%m-%d")):
                    lots, ru, er = pm.calculate_position_size("XAUUSD", entry, sl, 0.01)  # 1% per trade
                    res = eng.execute_trade("XAUUSD", 1, entry, x_px, lots, ts_in, idxs[x_idx], rsn, sl, None, _sp(sp, i + 1), risk_usd_override=ru)
                    pm.log_trade_from_execution(f"XAUUSD_{tf}", ts_in.strftime("%Y-%m-%d"), res, er, ru)
                i = x_idx + 1
            else:
                i += 1
    return _summ(f"GBO_lb{lb}_k{k_band}_sl{sl_m}_b{bars_limit}_e{ema_n}", pm.trades, ref)


def run_yen_bo(lb: int, k_band: float, sl_m: float, hold_h: int, ema_n: int = 0) -> dict:
    df = load_video_bars("USDJPY", 60)
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(PositionManagerConfig("YBO45", 8, "backtester", STARTING_EQ), eng)
    a = _atr(df, lb).shift(1).to_numpy()
    mid = df["close"].rolling(lb).mean().shift(1).to_numpy()
    ub = mid + k_band * a
    ema = df["close"].ewm(span=ema_n, adjust=False).mean().shift(1).to_numpy() if ema_n > 0 else None
    opens, highs, lows, closes = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    i, n = max(lb + 10, ema_n + 5), len(df)
    while i < n - 2:
        ai, u = float(a[i]), float(ub[i])
        ok = ema is None or (np.isfinite(ema[i]) and closes[i] > float(ema[i]))
        if ok and np.isfinite(ai) and ai > 0 and np.isfinite(u) and closes[i] > u and closes[i - 1] <= ub[i - 1]:
            entry = float(opens[i + 1])
            sl = entry - sl_m * ai
            x_idx = min(i + hold_h, n - 1)
            x_px, rsn = float(closes[x_idx]), f"time_{hold_h}h"
            for j in range(i + 1, min(i + hold_h + 1, n)):
                hit = eng.resolve_bar_exit(1, float(opens[j]), float(highs[j]), float(lows[j]), sl, None)
                if hit is not None:
                    x_px, rsn = hit
                    x_idx = j
                    break
            ts_in = idxs[i + 1]
            if pm.request_signal_slot("USDJPY", ts_in.strftime("%Y-%m-%d")):
                lots, ru, er = pm.calculate_position_size("USDJPY", entry, sl, 0.01)
                res = eng.execute_trade("USDJPY", 1, entry, x_px, lots, ts_in, idxs[x_idx], rsn, sl, None, _sp(sp, i + 1), risk_usd_override=ru)
                pm.log_trade_from_execution("USDJPY", ts_in.strftime("%Y-%m-%d"), res, er, ru)
            i = x_idx + 1
        else:
            i += 1
    return _summ(f"YBO_lb{lb}_k{k_band}_sl{sl_m}_h{hold_h}_e{ema_n}", pm.trades, df)


def run_lon_bo(buf_rng: float, exit_hr: int, max_rng: float, tp_r: float | None, sl_frac: float = 1.0) -> dict:
    df = load_video_bars("USDJPY", 15)
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=False)
    pm = PositionManager(PositionManagerConfig("LBO45", 9, "backtester", STARTING_EQ), eng)
    loc = df.copy()
    loc.index = loc.index.tz_convert("Europe/London")
    loc["day"] = loc.index.normalize().tz_localize(None)
    loc["mod"] = loc.index.hour * 60 + loc.index.minute
    for d, g in loc.groupby("day", sort=True):
        asia = g[(g["mod"] >= 0) & (g["mod"] < 8 * 60)]
        lon = g[(g["mod"] >= 8 * 60) & (g["mod"] < exit_hr * 60)]
        if len(asia) < 12 or len(lon) < 4:
            continue
        hi, lo = float(asia["high"].max()), float(asia["low"].min())
        rng = hi - lo
        if not (0.12 <= rng <= max_rng):
            continue
        trig = hi + buf_rng * rng
        sl_px = hi - sl_frac * rng
        tp_px = (trig + tp_r * (trig - sl_px)) if tp_r else None
        for pos_k, (ts_l, row) in enumerate(lon.iterrows()):
            if float(row["high"]) >= trig:
                entry = max(float(row["open"]), trig)
                t_in = ts_l.tz_convert("UTC")
                x_px, t_out, rsn = float(lon["close"].iloc[-1]), lon.index[-1].tz_convert("UTC"), f"eod_{exit_hr}h"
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
    return _summ(f"LBO_b{buf_rng}_x{exit_hr}_mr{max_rng}_tp{tp_r}_sf{sl_frac}", pm.trades, df)


def main() -> None:
    rows = [
        # Gold BO (video Calmar 0.82, W/L 3.07, Tr/Yr 185, PF 1.33)
        run_gold_bo(20, 2.5, 2.0, 48, True, 0),
        run_gold_bo(20, 2.5, 2.0, 72, True, 0),
        run_gold_bo(20, 2.8, 2.0, 72, True, 100),
        run_gold_bo(24, 3.0, 1.8, 60, True, 0),
        run_gold_bo(20, 3.0, 2.0, 96, True, 0),
        # Yen BO (video Calmar 2.39, W/L 1.89, Tr/Yr 40, PF 1.84, DD 4.5%)
        run_yen_bo(20, 3.0, 2.5, 43, 0),
        run_yen_bo(20, 3.2, 2.5, 43, 0),
        run_yen_bo(20, 3.5, 2.5, 43, 0),
        run_yen_bo(24, 3.0, 2.5, 43, 100),
        run_yen_bo(24, 3.2, 2.5, 43, 200),
        # London BO (video Calmar 0.92, WR 45%, Ret +108%, DD 20.4%)
        run_lon_bo(0.15, 17, 0.80, None, 1.0),
        run_lon_bo(0.15, 18, 0.80, None, 1.0),
        run_lon_bo(0.15, 17, 0.65, None, 0.75),
        run_lon_bo(0.15, 18, 0.80, 2.5, 0.75),
        run_lon_bo(0.20, 18, 0.70, 2.0, 0.75),
    ]
    print(f"{'Label':<30} {'Tr/Yr':>5} {'Ret%':>8} {'DD%':>6} {'Cal':>5} {'PF':>5} {'gPF':>5} {'WR%':>5} {'W/L':>5}")
    for r in rows:
        print(f"{r['label']:<30} {r['tr_yr']:>5.1f} {r['ret_pct']:>+8.2f} {r['dd_pct']:>6.2f} {r['calmar']:>5.2f} {r['pf']:>5.2f} {r['g_pf']:>5.2f} {r['wr']:>5.1f} {r['wl']:>5.2f}")
    OUT_JSON.write_text(json.dumps({"period": "2021-01-01..2026-07-16", "rows": rows}, indent=2))
    print(f"SAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

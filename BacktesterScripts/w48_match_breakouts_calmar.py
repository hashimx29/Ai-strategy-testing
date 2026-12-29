"""WAVE 48: Structural Breakout Search (#1 Gold BO, #2 Yen BO, #3 London BO) on 2021-2026 Video Period (1x Costs).

Strict HOLDOUT (2018-2020) is NEVER loaded.
Targets (Calmar ±10%):
  1 Gold BO 3TF : Calmar 0.82 [0.738, 0.902] | PF 1.33 | Tr/Yr 185 | WR 30% | W/L 3.07x
  2 Yen BO H1   : Calmar 2.39 [2.151, 2.629] | PF 1.84 | Tr/Yr 40  | WR 49% | W/L 1.89x
  3 London BO   : Calmar 0.92 [0.828, 1.012] | WR 45% | Ret +108% | DD 20.4%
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
OUT_JSON = REPO_ROOT / "reports" / "w48_match_breakouts_calmar.json"


def _sp(arr, i: int) -> float | None:
    if arr is None:
        return None
    v = arr[i]
    return float(v) if np.isfinite(v) and v > 0 else None


def _metrics(label: str, tr: list, ref: pd.DataFrame) -> dict:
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
    wins, losses = pnls[pnls > 0], pnls[pnls <= 0]
    # Split stability: 2021-2023 vs 2024-2026
    mid = pd.Timestamp("2024-01-01", tz="UTC")
    r1 = float(s[s.index < mid].sum()) / STARTING_EQ * 100.0
    r2 = float(s[s.index >= mid].sum()) / STARTING_EQ * 100.0
    return {
        "label": label,
        "tr_yr": round(len(tr) / yrs, 1),
        "ret_pct": round(ret, 2),
        "dd_pct": round(dd, 2),
        "calmar": round(cal, 2),
        "pf": round(float(wins.sum()) / float(-losses.sum()), 2) if len(losses) and losses.sum() < 0 else 99.9,
        "wr": round(float((pnls > 0).mean() * 100) if len(pnls) else 0.0, 1),
        "wl": round(float(wins.mean() / (-losses.mean())), 2) if len(wins) and len(losses) else 0.0,
        "h1_ret": round(r1, 1),
        "h2_ret": round(r2, 1),
    }


def _band(df: pd.DataFrame, kind: str, lb: int, k: float) -> tuple[np.ndarray, np.ndarray]:
    a = _atr(df, lb).shift(1).to_numpy()
    if kind == "keltner":
        mid = df["close"].ewm(span=lb, adjust=False).mean().shift(1).to_numpy()
        ub = mid + k * a
    elif kind == "bb":
        mid = df["close"].rolling(lb).mean().shift(1).to_numpy()
        sd = df["close"].rolling(lb).std(ddof=1).shift(1).to_numpy()
        ub = mid + k * sd
    elif kind == "donchian":
        ub = df["high"].rolling(lb).max().shift(1).to_numpy()
    else:  # atr_sma
        mid = df["close"].rolling(lb).mean().shift(1).to_numpy()
        ub = mid + k * a
    return a, ub


def run_gold_bo(kind: str, lb: int, k: float, sl_m: float, bars_lim: int, trail_m: float, ema_n: int = 0) -> dict:
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(PositionManagerConfig("GBO48", 7, "backtester", STARTING_EQ, max_trades_per_day_per_pair=6), eng)
    ref = None
    for tf in (30, 60, 240):
        df = load_video_bars("XAUUSD", tf)
        if ref is None:
            ref = df
        a, ub = _band(df, kind, lb, k)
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
                x_idx = min(i + bars_lim, n - 1)
                x_px, rsn = float(closes[x_idx]), "time_bars"
                for j in range(i + 1, min(i + bars_lim + 1, n)):
                    hit = eng.resolve_bar_exit(1, float(opens[j]), float(highs[j]), float(lows[j]), cur_sl, None)
                    if hit is not None:
                        x_px, rsn = hit
                        x_idx = j
                        break
                    if tf == 30 and trail_m > 0:
                        peak = max(peak, float(highs[j]))
                        cur_sl = max(cur_sl, peak - trail_m * ai)
                ts_in = idxs[i + 1]
                if pm.request_signal_slot(f"XAUUSD_{tf}", ts_in.strftime("%Y-%m-%d")):
                    lots, ru, er = pm.calculate_position_size("XAUUSD", entry, sl, 0.01)
                    res = eng.execute_trade("XAUUSD", 1, entry, x_px, lots, ts_in, idxs[x_idx], rsn, sl, None, _sp(sp, i + 1), risk_usd_override=ru)
                    pm.log_trade_from_execution(f"XAUUSD_{tf}", ts_in.strftime("%Y-%m-%d"), res, er, ru)
                i = x_idx + 1
            else:
                i += 1
    return _metrics(f"G_{kind}_l{lb}_k{k}_sl{sl_m}_b{bars_lim}_t{trail_m}_e{ema_n}", pm.trades, ref)


def run_yen_bo(kind: str, lb: int, k: float, sl_m: float, hold_h: int, ema_n: int = 0) -> dict:
    df = load_video_bars("USDJPY", 60)
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(PositionManagerConfig("YBO48", 8, "backtester", STARTING_EQ), eng)
    a, ub = _band(df, kind, lb, k)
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
    return _metrics(f"Y_{kind}_l{lb}_k{k}_sl{sl_m}_h{hold_h}_e{ema_n}", pm.trades, df)


def run_lon_bo(buf: float, exit_hr: int, min_r: float, max_r: float, tp_r: float | None, sf: float, atr_ratio_max: float = 0.0) -> dict:
    df = load_video_bars("USDJPY", 15)
    d1 = load_video_bars("USDJPY", 1440)
    d1_atr = _atr(d1, 14).shift(1)
    d1_map = {k.normalize().tz_localize(None): float(v) for k, v in d1_atr.items() if np.isfinite(v) and v > 0}
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=False)
    pm = PositionManager(PositionManagerConfig("LBO48", 9, "backtester", STARTING_EQ), eng)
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
        if not (min_r <= rng <= max_r):
            continue
        if atr_ratio_max > 0:
            da = d1_map.get(d, 0.0)
            if da <= 0 or rng > atr_ratio_max * da:
                continue
        trig = hi + buf * rng
        sl_px = hi - sf * rng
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
    return _metrics(f"L_b{buf}_x{exit_hr}_tp{tp_r}_sf{sf}_ar{atr_ratio_max}", pm.trades, df)


def main() -> None:
    gold = [
        run_gold_bo("keltner", 20, 2.5, 2.0, 60, 2.5, 0),
        run_gold_bo("keltner", 20, 2.8, 2.5, 72, 2.5, 0),
        run_gold_bo("keltner", 24, 3.0, 2.0, 80, 3.0, 0),
        run_gold_bo("bb", 20, 2.5, 2.5, 72, 2.5, 0),
        run_gold_bo("bb", 24, 2.5, 2.0, 80, 3.0, 0),
        run_gold_bo("donchian", 20, 0.0, 2.0, 72, 2.5, 0),
        run_gold_bo("donchian", 30, 0.0, 2.0, 96, 3.0, 0),
        run_gold_bo("donchian", 40, 0.0, 2.5, 96, 3.0, 0),
        run_gold_bo("atr_sma", 24, 3.0, 2.0, 80, 3.0, 0),
        run_gold_bo("atr_sma", 24, 3.2, 2.0, 96, 3.0, 0),
    ]
    yen = [
        run_yen_bo("keltner", 20, 3.0, 2.5, 43, 0),
        run_yen_bo("keltner", 20, 3.2, 2.5, 48, 0),
        run_yen_bo("keltner", 24, 3.2, 2.5, 60, 0),
        run_yen_bo("bb", 20, 3.0, 2.5, 43, 0),
        run_yen_bo("bb", 20, 3.2, 2.5, 48, 0),
        run_yen_bo("bb", 24, 3.0, 2.5, 48, 0),
        run_yen_bo("donchian", 40, 0.0, 2.5, 43, 0),
        run_yen_bo("donchian", 50, 0.0, 2.5, 48, 0),
        run_yen_bo("atr_sma", 20, 3.5, 3.0, 48, 0),
        run_yen_bo("atr_sma", 20, 3.8, 2.5, 48, 0),
        run_yen_bo("atr_sma", 20, 3.5, 2.5, 60, 0),
        run_yen_bo("atr_sma", 20, 3.5, 2.5, 72, 0),
    ]
    lon = [
        run_lon_bo(0.15, 18, 0.12, 0.90, None, 1.0, 0.50),
        run_lon_bo(0.15, 18, 0.12, 0.90, None, 1.0, 0.60),
        run_lon_bo(0.15, 19, 0.12, 0.90, None, 1.0, 0.60),
        run_lon_bo(0.15, 19, 0.12, 0.90, 3.0, 1.0, 0.60),
        run_lon_bo(0.10, 18, 0.12, 0.90, None, 0.75, 0.55),
        run_lon_bo(0.10, 19, 0.12, 0.90, 2.5, 0.75, 0.55),
        run_lon_bo(0.15, 18, 0.12, 0.90, 2.5, 0.50, 0.60),
        run_lon_bo(0.15, 19, 0.12, 0.90, None, 0.50, 0.60),
        run_lon_bo(0.10, 18, 0.10, 1.00, None, 1.0, 0.65),
        run_lon_bo(0.20, 19, 0.12, 0.90, None, 1.0, 0.65),
    ]

    for title, rows, target in (("GOLD BO (target Cal 0.82)", gold, 0.82), ("YEN BO (target Cal 2.39)", yen, 2.39), ("LONDON BO (target Cal 0.92)", lon, 0.92)):
        print(f"\n=== {title} ===")
        print(f"{'Label':<32} {'Tr/Yr':>5} {'Ret%':>7} {'DD%':>6} {'Cal':>5} {'PF':>5} {'WR%':>5} {'W/L':>5} {'H1/H2':>11}")
        for r in sorted(rows, key=lambda x: abs(x["calmar"] - target)):
            hit = " <= MATCH" if abs(r["calmar"] - target) <= 0.10 * target else ""
            print(f"{r['label']:<32} {r['tr_yr']:>5.1f} {r['ret_pct']:>+7.1f} {r['dd_pct']:>6.1f} {r['calmar']:>5.2f} {r['pf']:>5.2f} {r['wr']:>5.1f} {r['wl']:>5.2f} {r['h1_ret']:>+5.0f}/{r['h2_ret']:>+5.0f}{hit}")

    OUT_JSON.write_text(json.dumps({"period": "2021-2026", "gold": gold, "yen": yen, "london": lon}, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

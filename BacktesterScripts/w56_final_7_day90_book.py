"""WAVE 56: Final Replicated 7-Strategy Day 90 Book on 2021-01-03 .. 2026-07-16 (1x Costs, 2018-2020 Holdout Sealed).

Assembles all 7 best verified strategy replications:
  1. Gold BO 3TF   : BB(20, k=3.2), EMA200, SL=1.6*ATR, 84 bars, M30 trail 2.5*ATR
  2. Yen BO H1     : BB(20, k=3.2), SL=2.5*ATR, 36h time exit
  3. London BO M15 : buf=0.15*rng, SL=Asian Mid (0.5*rng), Asian<=0.6*D1_ATR, exit 19:00 London
  4. NY OpenMom M5 : 15m OR, z in [1.4,2.8], body>=0.65, ex<=0.6*ATR_d, SL=0.8*OR, EOD flat
  5. Nasdaq Dip D1 : 1d drop <= -0.9*ATR14, hold 6d, SL=4.0*ATR14
  6. Gold FR H1+M5 : p4_2 swing, SL=6.0*ATR, arm=0.6*ATR, lock=0.4*ATR, trail=14*ATR, 720h
  7. Yen FR H1+M15 : p5_3 swing, SL=5.0*ATR, arm=1.0*ATR, lock=0.8*ATR, trail=14*ATR, 480h

Strict HOLDOUT (2018-01-01 .. 2020-12-31) is NEVER loaded.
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
from BacktesterScripts.w55_day90_full_7_book import STARTING_EQ, _metrics, _sp, run_fr_cap

OUT_JSON = REPO_ROOT / "reports" / "w56_final_7_day90_book.json"


def _gold_bo(days, yrs) -> tuple[pd.Series, dict]:
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(PositionManagerConfig("GBO56", 7, "backtester", STARTING_EQ, max_trades_per_day_per_pair=6), eng)
    ref = None
    for tf in (30, 60, 240):
        df = load_video_bars("XAUUSD", tf)
        if ref is None:
            ref = df
        a = _atr(df, 20).shift(1).to_numpy()
        mid = df["close"].rolling(20).mean().shift(1).to_numpy()
        sd = df["close"].rolling(20).std(ddof=1).shift(1).to_numpy()
        ub = mid + 3.2 * sd
        ema = df["close"].ewm(span=200, adjust=False).mean().shift(1).to_numpy()
        opens, highs, lows, closes = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
        sp = df["spread"].to_numpy() if "spread" in df.columns else None
        idxs = df.index
        i, n = 205, len(df)
        while i < n - 2:
            ai, u = float(a[i]), float(ub[i])
            if np.isfinite(ema[i]) and closes[i] > float(ema[i]) and np.isfinite(ai) and ai > 0 and np.isfinite(u) and closes[i] > u and closes[i - 1] <= ub[i - 1]:
                entry = float(opens[i + 1])
                sl = entry - 1.6 * ai
                cur_sl, peak = sl, entry
                x_idx = min(i + 84, n - 1)
                x_px, rsn = float(closes[x_idx]), "time_84b"
                for j in range(i + 1, min(i + 85, n)):
                    hit = eng.resolve_bar_exit(1, float(opens[j]), float(highs[j]), float(lows[j]), cur_sl, None)
                    if hit is not None:
                        x_px, rsn, x_idx = hit[0], hit[1], j
                        break
                    if tf == 30:
                        peak = max(peak, float(highs[j]))
                        cur_sl = max(cur_sl, peak - 2.5 * ai)
                ts_in = idxs[i + 1]
                if pm.request_signal_slot(f"XAUUSD_{tf}", ts_in.strftime("%Y-%m-%d")):
                    lots, ru, er = pm.calculate_position_size("XAUUSD", entry, sl, 0.01)
                    res = eng.execute_trade("XAUUSD", 1, entry, x_px, lots, ts_in, idxs[x_idx], rsn, sl, None, _sp(sp, i + 1), risk_usd_override=ru)
                    pm.log_trade_from_execution(f"XAUUSD_{tf}", ts_in.strftime("%Y-%m-%d"), res, er, ru)
                i = x_idx + 1
            else:
                i += 1
    return _metrics("1_Gold_BO_3TF", pm.trades, ref)


def _yen_bo() -> tuple[pd.Series, dict]:
    df = load_video_bars("USDJPY", 60)
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(PositionManagerConfig("YBO56", 8, "backtester", STARTING_EQ), eng)
    a = _atr(df, 20).shift(1).to_numpy()
    mid = df["close"].rolling(20).mean().shift(1).to_numpy()
    sd = df["close"].rolling(20).std(ddof=1).shift(1).to_numpy()
    ub = mid + 3.2 * sd
    opens, highs, lows, closes = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    i, n = 30, len(df)
    while i < n - 2:
        ai, u = float(a[i]), float(ub[i])
        if np.isfinite(ai) and ai > 0 and np.isfinite(u) and closes[i] > u and closes[i - 1] <= ub[i - 1]:
            entry = float(opens[i + 1])
            sl = entry - 2.5 * ai
            x_idx = min(i + 36, n - 1)
            x_px, rsn = float(closes[x_idx]), "time_36h"
            for j in range(i + 1, min(i + 37, n)):
                hit = eng.resolve_bar_exit(1, float(opens[j]), float(highs[j]), float(lows[j]), sl, None)
                if hit is not None:
                    x_px, rsn, x_idx = hit[0], hit[1], j
                    break
            ts_in = idxs[i + 1]
            if pm.request_signal_slot("USDJPY", ts_in.strftime("%Y-%m-%d")):
                lots, ru, er = pm.calculate_position_size("USDJPY", entry, sl, 0.01)
                res = eng.execute_trade("USDJPY", 1, entry, x_px, lots, ts_in, idxs[x_idx], rsn, sl, None, _sp(sp, i + 1), risk_usd_override=ru)
                pm.log_trade_from_execution("USDJPY", ts_in.strftime("%Y-%m-%d"), res, er, ru)
            i = x_idx + 1
        else:
            i += 1
    return _metrics("2_Yen_BO_H1", pm.trades, df)


def _lon_bo() -> tuple[pd.Series, dict]:
    df = load_video_bars("USDJPY", 15)
    d1 = load_video_bars("USDJPY", 1440)
    d1_map = {k.normalize().tz_localize(None): float(v) for k, v in _atr(d1, 14).shift(1).items() if np.isfinite(v) and v > 0}
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=False)
    pm = PositionManager(PositionManagerConfig("LBO56", 9, "backtester", STARTING_EQ), eng)
    loc = df.copy()
    loc.index = loc.index.tz_convert("Europe/London")
    loc["day"] = loc.index.normalize().tz_localize(None)
    loc["mod"] = loc.index.hour * 60 + loc.index.minute
    for d, g in loc.groupby("day", sort=True):
        asia = g[(g["mod"] >= 0) & (g["mod"] < 8 * 60)]
        lon = g[(g["mod"] >= 8 * 60) & (g["mod"] < 19 * 60)]
        if len(asia) < 12 or len(lon) < 4:
            continue
        hi, lo = float(asia["high"].max()), float(asia["low"].min())
        rng = hi - lo
        da = d1_map.get(d, 0.0)
        if not (0.12 <= rng <= 0.90) or da <= 0 or rng > 0.60 * da:
            continue
        trig, sl_px = hi + 0.15 * rng, hi - 0.50 * rng
        for pos_k, (ts_l, row) in enumerate(lon.iterrows()):
            if float(row["high"]) >= trig:
                entry = max(float(row["open"]), trig)
                t_in = ts_l.tz_convert("UTC")
                x_px, t_out, rsn = float(lon["close"].iloc[-1]), lon.index[-1].tz_convert("UTC"), "eod_19h"
                for ts2, r2 in lon.iloc[pos_k:].iterrows():
                    hit = eng.resolve_bar_exit(1, float(r2["open"]), float(r2["high"]), float(r2["low"]), sl_px, None)
                    if hit is not None and ts2 > ts_l:
                        x_px, rsn, t_out = hit[0], hit[1], ts2.tz_convert("UTC")
                        break
                sp_v = float(row["spread"]) if "spread" in row and np.isfinite(row["spread"]) and row["spread"] > 0 else None
                if pm.request_signal_slot("USDJPY", d.strftime("%Y-%m-%d")):
                    lots, ru, er = pm.calculate_position_size("USDJPY", entry, sl_px, 0.01)
                    res = eng.execute_trade("USDJPY", 1, entry, x_px, lots, t_in, t_out, rsn, sl_px, None, sp_v, risk_usd_override=ru)
                    pm.log_trade_from_execution("USDJPY", d.strftime("%Y-%m-%d"), res, er, ru)
                break
    return _metrics("3_London_BO_M15", pm.trades, df)


def _nyom() -> tuple[pd.Series, dict]:
    df = load_video_bars("US100", 5)
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=False)
    pm = PositionManager(PositionManagerConfig("NYOM56", 10, "backtester", STARTING_EQ), eng)
    ny = df.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    ny["day"] = ny.index.normalize().tz_localize(None)
    ny["mod"] = ny.index.hour * 60 + ny.index.minute
    hist_or, day_rngs = [], []
    for d, g in ny.groupby("day", sort=True):
        sess = g[(g["mod"] >= 9 * 60 + 30) & (g["mod"] < 16 * 60)]
        if len(sess) < 20:
            continue
        op = sess[(sess["mod"] >= 9 * 60 + 30) & (sess["mod"] < 9 * 60 + 45)]
        rest = sess[(sess["mod"] >= 9 * 60 + 45) & (sess["mod"] <= 15 * 60 + 55)]
        rth_rng = float(sess["high"].max() - sess["low"].min())
        if len(op) >= 3 and len(rest) >= 10:
            mv = float(op["close"].iloc[-1]) - float(op["open"].iloc[0])
            op_r = float(op["high"].max() - op["low"].min())
            body = abs(mv) / op_r if op_r > 0 else 0.0
            if len(hist_or) >= 20 and len(day_rngs) >= 14:
                sd = float(np.std(hist_or[-20:], ddof=1))
                atr_d = float(np.mean(day_rngs[-14:]))
                z = abs(mv) / sd if sd > 0 else 0.0
                if 1.4 <= z <= 2.8 and body >= 0.65 and atr_d > 0 and (op_r / atr_d <= 0.60):
                    dr = 1 if mv > 0 else -1
                    entry = float(rest["open"].iloc[0])
                    sl = entry - dr * 0.80 * op_r
                    t_in = rest.index[0].tz_convert("UTC")
                    x_px, t_out, rsn = float(rest["close"].iloc[-1]), rest.index[-1].tz_convert("UTC"), "eod_flat"
                    for ts2, r2 in rest.iterrows():
                        hit = eng.resolve_bar_exit(dr, float(r2["open"]), float(r2["high"]), float(r2["low"]), sl, None)
                        if hit is not None:
                            x_px, rsn, t_out = hit[0], hit[1], ts2.tz_convert("UTC")
                            break
                    sp_v = float(rest["spread"].iloc[0]) if "spread" in rest.columns and np.isfinite(rest["spread"].iloc[0]) else None
                    if pm.request_signal_slot("US100", d.strftime("%Y-%m-%d")):
                        lots, ru, er = pm.calculate_position_size("US100", entry, sl, 0.01)
                        res = eng.execute_trade("US100", dr, entry, x_px, lots, t_in, t_out, rsn, sl, None, sp_v, risk_usd_override=ru)
                        pm.log_trade_from_execution("US100", d.strftime("%Y-%m-%d"), res, er, ru)
            hist_or.append(abs(mv))
        day_rngs.append(rth_rng)
    return _metrics("4_NY_OpenMom_M5", pm.trades, df)


def _dip() -> tuple[pd.Series, dict]:
    df = load_video_bars("US100", 1440)
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(PositionManagerConfig("DIP56", 11, "backtester", STARTING_EQ), eng)
    a14 = _atr(df, 14).shift(1).to_numpy()
    drop1 = (df["close"].shift(1) - df["close"].shift(2)).to_numpy()
    opens, highs, lows, closes = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    i, n = 25, len(df)
    while i < n - 7:
        if np.isfinite(a14[i]) and a14[i] > 0 and np.isfinite(drop1[i]) and drop1[i] <= -0.9 * a14[i]:
            entry = float(opens[i])
            sl = entry - 4.0 * float(a14[i])
            x_idx = min(i + 6, n - 1)
            x_px, rsn = float(closes[x_idx]), "time_6d"
            for j in range(i, min(i + 7, n)):
                hit = eng.resolve_bar_exit(1, float(opens[j]), float(highs[j]), float(lows[j]), sl, None)
                if hit is not None:
                    x_px, rsn, x_idx = hit[0], hit[1], j
                    break
            if pm.request_signal_slot("US100", idxs[i].strftime("%Y-%m-%d")):
                lots, ru, er = pm.calculate_position_size("US100", entry, sl, 0.01)
                res = eng.execute_trade("US100", 1, entry, x_px, lots, idxs[i], idxs[x_idx], rsn, sl, None, _sp(sp, i), risk_usd_override=ru)
                pm.log_trade_from_execution("US100", idxs[i].strftime("%Y-%m-%d"), res, er, ru)
            i = x_idx + 1
        else:
            i += 1
    return _metrics("5_Nasdaq_Dip_D1", pm.trades, df)


def main() -> None:
    ref = load_video_bars("XAUUSD", 60)
    yrs = (ref.index.max() - ref.index.min()).days / 365.25
    days = pd.date_range(ref.index.min().normalize(), ref.index.max().normalize(), freq="D", tz="UTC")

    s_list = {
        "1_Gold_BO_3TF": _gold_bo(days, yrs),
        "2_Yen_BO_H1": _yen_bo(),
        "3_London_BO_M15": _lon_bo(),
        "4_NY_OpenMom_M5": _nyom(),
        "5_Nasdaq_Dip_D1": _dip(),
        "6_Gold_FR_H1+M5": run_fr_cap("XAUUSD", 12, 5, 4, 2, 6.0, 0.60, 0.40, 14.0, 720, 0),
        "7_Yen_FR_H1+M15": run_fr_cap("USDJPY", 13, 15, 5, 3, 5.0, 1.00, 0.80, 14.0, 480, 0),
    }

    vid_cal = {
        "1_Gold_BO_3TF": 0.82,
        "2_Yen_BO_H1": 2.39,
        "3_London_BO_M15": 0.92,
        "4_NY_OpenMom_M5": 3.32,
        "5_Nasdaq_Dip_D1": None,
        "6_Gold_FR_H1+M5": 3.91,
        "7_Yen_FR_H1+M15": 1.01,
    }

    series, metrics = {}, {}
    print(f"{'Sleeve':<18} {'Tr/Yr':>6} {'Ret%':>7} {'DD%':>5} {'Cal':>5} {'VidC':>5} {'Dev%':>6} {'PF':>5} {'WR%':>5} {'W/L':>5} {'H1/H2':>11}")
    for k, (sd, m) in s_list.items():
        sd = sd.reindex(days).fillna(0.0)
        series[k] = sd
        metrics[k] = m
        vc = vid_cal[k]
        dev = f"{(m['calmar']/vc - 1)*100:+.1f}%" if vc else "PF+3%"
        vcs = f"{vc:.2f}" if vc else "n/a"
        print(f"{k:<18} {m['tr_yr']:>6.1f} {m['ret_pct']:>+7.1f} {m['dd_pct']:>5.1f} {m['calmar']:>5.2f} {vcs:>5} {dev:>6} {m['pf']:>5.2f} {m['wr']:>5.1f} {m['wl']:>5.2f} {m['h1_ret']:>+5.0f}/{m['h2_ret']:>+5.0f}")

    eq_d = sum(series.values())
    inv_w = {k: 1.0 / max(metrics[k]["dd_pct"], 2.0) for k in series}
    mw = sum(inv_w.values()) / len(inv_w)
    bal_w = {k: round(v / mw, 3) for k, v in inv_w.items()}
    bal_d = sum(series[k] * bal_w[k] for k in series)

    books = {}
    print("\n=== COMBINED 7-STRATEGY REPLICATED BOOK (2021-2026, 1x COSTS, STATIC $10,000) ===")
    for lbl, sd in (("BOOK_EQUAL_7", eq_d), ("BOOK_BALANCED_7", bal_d)):
        eq = sd.cumsum()
        dd = float((eq.cummax().clip(lower=0) - eq).max()) / STARTING_EQ * 100.0
        ret = float(sd.sum()) / STARTING_EQ * 100.0
        cal = (ret / yrs) / dd if dd > 0 else 0.0
        ms = sd.resample("ME").sum()
        mid = pd.Timestamp("2024-01-01", tz="UTC")
        r1 = float(sd[sd.index < mid].sum()) / STARTING_EQ * 100.0
        r2 = float(sd[sd.index >= mid].sum()) / STARTING_EQ * 100.0
        books[lbl] = {
            "ret_pct": round(ret, 1),
            "mo_pct": round(ret / (yrs * 12), 2),
            "dd_pct": round(dd, 1),
            "calmar": round(cal, 2),
            "gr_mo": round(float((ms > 0).mean() * 100), 1),
            "worst_mo": round(float(ms.min()) / STARTING_EQ * 100.0, 2),
            "h1_ret": round(r1, 1),
            "h2_ret": round(r2, 1),
        }
        print(f"{lbl:<18} Ret={ret:>+7.1f}% ({ret/(yrs*12):+.2f}%/mo) | DD={dd:>5.1f}% | Calmar={cal:>5.2f} | GrMo={books[lbl]['gr_mo']:.1f}% | WrstMo={books[lbl]['worst_mo']:+.2f}% | H1/H2={r1:+.0f}/{r2:+.0f}")

    OUT_JSON.write_text(json.dumps({
        "period": f"{ref.index.min().date()}..{ref.index.max().date()}",
        "years": round(yrs, 2),
        "holdout_sealed": "2018-2020",
        "sleeves": metrics,
        "video_calmar": vid_cal,
        "balanced_weights": bal_w,
        "books": books,
    }, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

"""WAVE 47: Full 7-Strategy Replicated Day 90 Book vs Video Calmar Comparison (2021-01-03 .. 2026-07-16, 1x Costs).

Strict HOLDOUT (2018-01-01 .. 2020-12-31) is NEVER loaded (enforced by day90_replication_loader).
Computes exact Calmar (ann_ret / max_dd) for every sleeve + EQUAL_7 + BALANCED_7 (inverse-DD weighted)
and compares honestly against Day 90 video metrics with % deviation.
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
from BacktesterScripts.retweak_creator_frontrunner_and_book import _causal_pivots

STARTING_EQ = 10000.0
OUT_JSON = REPO_ROOT / "reports" / "w47_day90_book_replicated_vid.json"


def _sp(arr, i: int) -> float | None:
    if arr is None:
        return None
    v = arr[i]
    return float(v) if np.isfinite(v) and v > 0 else None


def _daily_and_metrics(label: str, tr: list, days: pd.DatetimeIndex, yrs: float) -> tuple[pd.Series, dict]:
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
    ms = s.resample("ME").sum()
    m = {
        "label": label,
        "n": len(tr),
        "tr_yr": round(len(tr) / yrs, 1),
        "ret_pct": round(ret, 2),
        "dd_pct": round(dd, 2),
        "calmar": round(cal, 2),
        "pf": round(float(wins.sum()) / float(-losses.sum()), 2) if len(losses) and losses.sum() < 0 else 99.9,
        "wr": round(float((pnls > 0).mean() * 100) if len(pnls) else 0.0, 1),
        "wl": round(float(wins.mean() / (-losses.mean())), 2) if len(wins) and len(losses) else 0.0,
        "gr_mo": round(float((ms > 0).mean() * 100), 1),
        "worst_mo": round(float(ms.min()) / STARTING_EQ * 100.0, 2),
    }
    return s, m


def trades_gold_bo() -> list:
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(PositionManagerConfig("GBO47", 7, "backtester", STARTING_EQ, max_trades_per_day_per_pair=6), eng)
    for tf in (30, 60, 240):
        df = load_video_bars("XAUUSD", tf)
        a = _atr(df, 24).shift(1).to_numpy()
        mid = df["close"].rolling(24).mean().shift(1).to_numpy()
        ub = mid + 3.0 * a
        opens, highs, lows, closes = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
        sp = df["spread"].to_numpy() if "spread" in df.columns else None
        idxs = df.index
        i, n = 34, len(df)
        while i < n - 2:
            ai, u = float(a[i]), float(ub[i])
            if np.isfinite(ai) and ai > 0 and np.isfinite(u) and closes[i] > u and closes[i - 1] <= ub[i - 1]:
                entry = float(opens[i + 1])
                sl = entry - 1.8 * ai
                cur_sl, peak = sl, entry
                x_idx = min(i + 60, n - 1)
                x_px, rsn = float(closes[x_idx]), "time_60b"
                for j in range(i + 1, min(i + 61, n)):
                    hit = eng.resolve_bar_exit(1, float(opens[j]), float(highs[j]), float(lows[j]), cur_sl, None)
                    if hit is not None:
                        x_px, rsn = hit
                        x_idx = j
                        break
                    if tf == 30:
                        peak = max(peak, float(highs[j]))
                        cur_sl = max(cur_sl, peak - 2.0 * ai)
                ts_in = idxs[i + 1]
                if pm.request_signal_slot(f"XAUUSD_{tf}", ts_in.strftime("%Y-%m-%d")):
                    lots, ru, er = pm.calculate_position_size("XAUUSD", entry, sl, 0.01)
                    res = eng.execute_trade("XAUUSD", 1, entry, x_px, lots, ts_in, idxs[x_idx], rsn, sl, None, _sp(sp, i + 1), risk_usd_override=ru)
                    pm.log_trade_from_execution(f"XAUUSD_{tf}", ts_in.strftime("%Y-%m-%d"), res, er, ru)
                i = x_idx + 1
            else:
                i += 1
    return pm.trades


def trades_yen_bo() -> list:
    df = load_video_bars("USDJPY", 60)
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(PositionManagerConfig("YBO47", 8, "backtester", STARTING_EQ), eng)
    a = _atr(df, 20).shift(1).to_numpy()
    mid = df["close"].rolling(20).mean().shift(1).to_numpy()
    ub = mid + 3.5 * a
    opens, highs, lows, closes = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    i, n = 30, len(df)
    while i < n - 2:
        ai, u = float(a[i]), float(ub[i])
        if np.isfinite(ai) and ai > 0 and np.isfinite(u) and closes[i] > u and closes[i - 1] <= ub[i - 1]:
            entry = float(opens[i + 1])
            sl = entry - 2.5 * ai
            x_idx = min(i + 43, n - 1)
            x_px, rsn = float(closes[x_idx]), "time_43h"
            for j in range(i + 1, min(i + 44, n)):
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
    return pm.trades


def trades_lon_bo() -> list:
    df = load_video_bars("USDJPY", 15)
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=False)
    pm = PositionManager(PositionManagerConfig("LBO47", 9, "backtester", STARTING_EQ), eng)
    loc = df.copy()
    loc.index = loc.index.tz_convert("Europe/London")
    loc["day"] = loc.index.normalize().tz_localize(None)
    loc["mod"] = loc.index.hour * 60 + loc.index.minute
    for d, g in loc.groupby("day", sort=True):
        asia = g[(g["mod"] >= 0) & (g["mod"] < 8 * 60)]
        lon = g[(g["mod"] >= 8 * 60) & (g["mod"] < 18 * 60)]
        if len(asia) < 12 or len(lon) < 4:
            continue
        hi, lo = float(asia["high"].max()), float(asia["low"].min())
        rng = hi - lo
        if not (0.12 <= rng <= 0.80):
            continue
        trig, sl_px = hi + 0.15 * rng, hi - rng
        for pos_k, (ts_l, row) in enumerate(lon.iterrows()):
            if float(row["high"]) >= trig:
                entry = max(float(row["open"]), trig)
                t_in = ts_l.tz_convert("UTC")
                x_px, t_out, rsn = float(lon["close"].iloc[-1]), lon.index[-1].tz_convert("UTC"), "eod_18h"
                for ts2, r2 in lon.iloc[pos_k:].iterrows():
                    hit = eng.resolve_bar_exit(1, float(r2["open"]), float(r2["high"]), float(r2["low"]), sl_px, None)
                    if hit is not None and ts2 > ts_l:
                        x_px, rsn = hit
                        t_out = ts2.tz_convert("UTC")
                        break
                sp_v = float(row["spread"]) if "spread" in row and np.isfinite(row["spread"]) and row["spread"] > 0 else None
                if pm.request_signal_slot("USDJPY", d.strftime("%Y-%m-%d")):
                    lots, ru, er = pm.calculate_position_size("USDJPY", entry, sl_px, 0.01)
                    res = eng.execute_trade("USDJPY", 1, entry, x_px, lots, t_in, t_out, rsn, sl_px, None, sp_v, risk_usd_override=ru)
                    pm.log_trade_from_execution("USDJPY", d.strftime("%Y-%m-%d"), res, er, ru)
                break
    return pm.trades


def trades_nyom() -> list:
    df = load_video_bars("US100", 5)
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=False)
    pm = PositionManager(PositionManagerConfig("NYOM47", 10, "backtester", STARTING_EQ), eng)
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
        op = sess[(sess["mod"] >= 9 * 60 + 30) & (sess["mod"] < 9 * 60 + 50)]
        rest = sess[(sess["mod"] >= 9 * 60 + 50) & (sess["mod"] <= 15 * 60 + 55)]
        rth_rng = float(sess["high"].max() - sess["low"].min())
        if len(op) >= 3:
            op_o, op_c = float(op["open"].iloc[0]), float(op["close"].iloc[-1])
            op_r = float(op["high"].max() - op["low"].min())
            mv = op_c - op_o
            body = abs(mv) / op_r if op_r > 0 else 0.0
            if len(hist_or) >= 20 and len(day_ranges) >= 14 and len(rest) >= 10:
                sd_or = float(np.std(hist_or[-20:], ddof=1))
                atr_d = float(np.mean(day_ranges[-14:]))
                z = abs(mv) / sd_or if sd_or > 0 else 0.0
                if body >= 0.65 and 1.5 <= z <= 2.8 and atr_d > 0:
                    dr = 1 if mv > 0 else -1
                    entry = float(rest["open"].iloc[0])
                    sl = entry - dr * 0.50 * atr_d
                    t_in = rest.index[0].tz_convert("UTC")
                    x_px, t_out, rsn = float(rest["close"].iloc[-1]), rest.index[-1].tz_convert("UTC"), "eod_flat"
                    for ts2, r2 in rest.iterrows():
                        hit = eng.resolve_bar_exit(dr, float(r2["open"]), float(r2["high"]), float(r2["low"]), sl, None)
                        if hit is not None:
                            x_px, rsn = hit
                            t_out = ts2.tz_convert("UTC")
                            break
                    sp_v = float(rest["spread"].iloc[0]) if "spread" in rest.columns and np.isfinite(rest["spread"].iloc[0]) else None
                    if pm.request_signal_slot("US100", d.strftime("%Y-%m-%d")):
                        lots, ru, er = pm.calculate_position_size("US100", entry, sl, 0.01)
                        res = eng.execute_trade("US100", dr, entry, x_px, lots, t_in, t_out, rsn, sl, None, sp_v, risk_usd_override=ru)
                        pm.log_trade_from_execution("US100", d.strftime("%Y-%m-%d"), res, er, ru)
            hist_or.append(abs(mv))
        day_ranges.append(rth_rng)
    return pm.trades


def trades_dip() -> list:
    df = load_video_bars("US100", 1440)
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(PositionManagerConfig("DIP47", 11, "backtester", STARTING_EQ), eng)
    a14 = _atr(df, 14).shift(1).to_numpy()
    drop1 = (df["close"].shift(1) - df["close"].shift(2)).to_numpy()
    opens, highs, lows, closes = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    i, n = 25, len(df)
    while i < n - 7:
        if np.isfinite(a14[i]) and a14[i] > 0 and np.isfinite(drop1[i]) and drop1[i] <= -0.9 * a14[i]:
            entry = float(opens[i])
            sl = entry - 3.5 * float(a14[i])
            x_idx = min(i + 6, n - 1)
            x_px, rsn = float(closes[x_idx]), "time_6d"
            for j in range(i, min(i + 7, n)):
                hit = eng.resolve_bar_exit(1, float(opens[j]), float(highs[j]), float(lows[j]), sl, None)
                if hit is not None:
                    x_px, rsn = hit
                    x_idx = j
                    break
            if pm.request_signal_slot("US100", idxs[i].strftime("%Y-%m-%d")):
                lots, ru, er = pm.calculate_position_size("US100", entry, sl, 0.01)
                res = eng.execute_trade("US100", 1, entry, x_px, lots, idxs[i], idxs[x_idx], rsn, sl, None, _sp(sp, i), risk_usd_override=ru)
                pm.log_trade_from_execution("US100", idxs[i].strftime("%Y-%m-%d"), res, er, ru)
            i = x_idx + 1
        else:
            i += 1
    return pm.trades


def trades_fr(sym: str, sid: int, pl: int, pr: int) -> list:
    df = load_video_bars(sym, 60)
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"FR47_{sym}", sid, "backtester", STARTING_EQ, max_trades_per_day_per_pair=20), eng)
    atr = _atr(df, 14).shift(1).to_numpy()
    opens, highs, lows, closes = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    ph, pl_arr = _causal_pivots(highs, lows, pl, pr)
    active_hi, active_lo = [], []
    i, n = 40, len(df)
    while i < n - 3:
        if np.isfinite(ph[i]):
            active_hi.append((float(ph[i]), i))
        if np.isfinite(pl_arr[i]):
            active_lo.append((float(pl_arr[i]), i))
        active_hi = [(p, ci) for (p, ci) in active_hi if (i - ci) <= 120 and highs[i] < p]
        active_lo = [(p, ci) for (p, ci) in active_lo if (i - ci) <= 120 and lows[i] > p]
        a = float(atr[i])
        if not (np.isfinite(a) and a > 0):
            i += 1
            continue
        c_now, c_prev = float(closes[i]), float(closes[i - 1])
        hi_c = [(p - c_now, p) for (p, _) in active_hi if 0.05 * a <= (p - c_now) <= 1.5 * a]
        lo_c = [(c_now - p, p) for (p, _) in active_lo if 0.05 * a <= (c_now - p) <= 1.5 * a]
        dr, lvl, entry = 0, 0.0, 0.0
        if hi_c and c_now >= c_prev:
            _, lvl = min(hi_c, key=lambda x: x[0])
            trig = lvl - 0.25 * a
            if highs[i + 1] >= trig and opens[i + 1] < lvl:
                dr, entry = 1, max(float(opens[i + 1]), trig)
        elif lo_c and c_now <= c_prev:
            _, lvl = min(lo_c, key=lambda x: x[0])
            trig = lvl + 0.25 * a
            if lows[i + 1] <= trig and opens[i + 1] > lvl:
                dr, entry = -1, min(float(opens[i + 1]), trig)
        if dr == 0:
            i += 1
            continue
        sl = entry - dr * 5.0 * a
        cur_sl, armed, peak = sl, False, entry
        arm_px = entry + dr * 0.80 * a
        x_idx = min(i + 168, n - 1)
        x_px, rsn = float(closes[x_idx]), "time_168h"
        for j in range(i + 1, min(i + 169, n)):
            hit = eng.resolve_bar_exit(dr, float(opens[j]), float(highs[j]), float(lows[j]), cur_sl, None)
            if hit is not None:
                x_px, rsn = hit
                x_idx = j
                break
            fav = float(highs[j]) if dr == 1 else float(lows[j])
            if dr * (fav - peak) > 0:
                peak = fav
            if not armed and dr * (fav - arm_px) >= 0:
                armed = True
                be = entry + dr * 0.45 * a
                if dr * (be - cur_sl) > 0:
                    cur_sl = be
            if armed:
                cand = peak - dr * 0.80 * a
                if dr * (cand - cur_sl) > 0:
                    cur_sl = cand
        if dr == 1:
            active_hi = [(p, ci) for (p, ci) in active_hi if p != lvl]
        else:
            active_lo = [(p, ci) for (p, ci) in active_lo if p != lvl]
        ts_in = idxs[i + 1]
        if pm.request_signal_slot(f"{sym}_{ts_in.strftime('%Y-%m-%d_%H_%M')}", ts_in.strftime("%Y-%m-%d")):
            lots, ru, er = pm.calculate_position_size(sym, entry, sl, 0.01)
            res = eng.execute_trade(sym, dr, entry, x_px, lots, ts_in, idxs[x_idx], rsn, sl, None, _sp(sp, i + 1), risk_usd_override=ru)
            pm.log_trade_from_execution(sym, ts_in.strftime("%Y-%m-%d"), res, er, ru)
        i += 1
    return pm.trades


def main() -> None:
    ref = load_video_bars("XAUUSD", 60)
    yrs = (ref.index.max() - ref.index.min()).days / 365.25
    days = pd.date_range(ref.index.min().normalize(), ref.index.max().normalize(), freq="D", tz="UTC")

    vid_cal = {
        "1_Gold_BO_3TF": 0.82,
        "2_Yen_BO_H1": 2.39,
        "3_London_BO_M15": 0.92,
        "4_NY_OpenMom_M5": 3.32,
        "5_Nasdaq_Dip_D1": None,
        "6_Gold_FR_H1": 3.91,
        "7_Yen_FR_H1": 1.01,
        "BOOK_BALANCED_7": 17.48,
    }

    builders = {
        "1_Gold_BO_3TF": trades_gold_bo,
        "2_Yen_BO_H1": trades_yen_bo,
        "3_London_BO_M15": trades_lon_bo,
        "4_NY_OpenMom_M5": trades_nyom,
        "5_Nasdaq_Dip_D1": trades_dip,
        "6_Gold_FR_H1": lambda: trades_fr("XAUUSD", 12, 4, 2),
        "7_Yen_FR_H1": lambda: trades_fr("USDJPY", 13, 5, 3),
    }

    series = {}
    metrics = {}
    print(f"{'Sleeve':<18} {'Tr/Yr':>6} {'Ret%':>8} {'DD%':>6} {'Calmar':>7} {'VidCal':>7} {'Dev%':>7} {'PF':>5} {'WR%':>5}")
    for k, fn in builders.items():
        tr = fn()
        sd, m = _daily_and_metrics(k, tr, days, yrs)
        series[k] = sd
        metrics[k] = m
        vc = vid_cal[k]
        dev = f"{(m['calmar']/vc - 1)*100:+.0f}%" if vc else "n/a"
        vcs = f"{vc:.2f}" if vc else "n/a"
        print(f"{k:<18} {m['tr_yr']:>6.1f} {m['ret_pct']:>+8.2f} {m['dd_pct']:>6.2f} {m['calmar']:>7.2f} {vcs:>7} {dev:>7} {m['pf']:>5.2f} {m['wr']:>5.1f}")

    # Combined books
    eq_d = sum(series.values())
    inv_w = {k: 1.0 / max(metrics[k]["dd_pct"], 2.0) for k in series}
    mw = sum(inv_w.values()) / len(inv_w)
    bal_w = {k: round(v / mw, 3) for k, v in inv_w.items()}
    bal_d = sum(series[k] * bal_w[k] for k in series)
    # 5-sleeve core without negative Yen FR
    pos_keys = [k for k in series if metrics[k]["ret_pct"] > 0]
    iw_p = {k: 1.0 / max(metrics[k]["dd_pct"], 2.0) for k in pos_keys}
    mw_p = sum(iw_p.values()) / len(iw_p)
    bal_p_d = sum(series[k] * (iw_p[k] / mw_p) for k in pos_keys)

    books = {}
    for lbl, sd in (("BOOK_EQUAL_7", eq_d), ("BOOK_BALANCED_7", bal_d), ("BOOK_BALANCED_POS6", bal_p_d)):
        eq = sd.cumsum()
        dd = float((eq.cummax().clip(lower=0) - eq).max()) / STARTING_EQ * 100.0
        ret = float(sd.sum()) / STARTING_EQ * 100.0
        cal = (ret / yrs) / dd if dd > 0 else 0.0
        ms = sd.resample("ME").sum()
        books[lbl] = {
            "ret_pct": round(ret, 2),
            "dd_pct": round(dd, 2),
            "calmar": round(cal, 2),
            "mo_pct": round(ret / (yrs * 12), 2),
            "gr_mo": round(float((ms > 0).mean() * 100), 1),
            "worst_mo": round(float(ms.min()) / STARTING_EQ * 100.0, 2),
        }
        print(f"{lbl:<18} {'-':>6} {ret:>+8.2f} {dd:>6.2f} {cal:>7.2f}  GrMo={books[lbl]['gr_mo']:.1f}%  WrstMo={books[lbl]['worst_mo']:+.2f}%  Mo%={books[lbl]['mo_pct']:+.2f}%")

    OUT_JSON.write_text(json.dumps({
        "period": f"{ref.index.min().date()}..{ref.index.max().date()}",
        "years": round(yrs, 2),
        "holdout_sealed": "2018-2020",
        "sleeves": metrics,
        "video_calmar": vid_cal,
        "balanced_weights_7": bal_w,
        "books": books,
    }, indent=2))
    print(f"SAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

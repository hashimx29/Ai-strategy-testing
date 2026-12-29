"""WAVE 37: Frame-Grounded Day 90 7-Strategy Book Replication in DEV ONLY (2018-2021) at 1x Normal Costs.

Strict rules:
- DEV ONLY: 2018-01-01 <= entry/exit < 2022-01-01 UTC (2017 warmup allowed for indicators only).
- 1x normal costs (ExecutionEngine cost_multiplier=1.0, real spreads, swap included on overnight trades).
- Static lots ($100 base, 1% risk per trade = $1.00 risk, NO compounding), matching Day 90 "Fixed, profits never reinvested".
- Note: Day 90 video withheld exact parameters ("Parameters withheld") and ran 2021-2026 on IC Markets MT5;
  this script runs the closest frame-grounded implementations on 2018-2021 DEV at 1x costs.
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
from BacktesterScripts.retweak_frame_grounded_day90 import _atr, _adx
from BacktesterScripts.retweak_creator_frontrunner_and_book import _causal_pivots

STARTING_EQ = 10000.0
DEV_START = pd.Timestamp("2018-01-01 00:00:00", tz="UTC")
DEV_END = pd.Timestamp("2022-01-01 00:00:00", tz="UTC")
WARM_START = pd.Timestamp("2017-01-01 00:00:00", tz="UTC")
OUT_JSON = REPO_ROOT / "reports" / "w37_day90_book_dev_1x.json"

_CACHE: dict[tuple[str, int], pd.DataFrame] = {}


def _load_dev(sym: str, tf: int) -> pd.DataFrame:
    k = (sym.upper(), tf)
    if k not in _CACHE:
        df, _ = load_bars(sym, tf_minutes=tf, split="pre2023")
        _CACHE[k] = df[(df.index >= WARM_START) & (df.index < DEV_END)].copy()
    return _CACHE[k]


def _sp(sp_arr, i: int) -> float | None:
    if sp_arr is None:
        return None
    v = sp_arr[i]
    return float(v) if np.isfinite(v) and v > 0 else None


def _clip_dev(trades: list) -> list:
    return [t for t in trades if DEV_START <= pd.Timestamp(t.entry_time) < DEV_END and pd.Timestamp(t.exit_time) < DEV_END]


def run_s007_gold_bo_dev() -> list:
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(PositionManagerConfig("S007_Gold_BO_3TF", 7, "backtester", STARTING_EQ, max_trades_per_day_per_pair=6), eng)
    for tf in (30, 60, 240):
        df = _load_dev("XAUUSD", tf)
        a = _atr(df, 20).shift(1).to_numpy()
        mid = df["close"].rolling(20).mean().shift(1).to_numpy()
        hi_band = mid + 1.8 * a
        opens, highs, lows, closes = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
        sp = df["spread"].to_numpy() if "spread" in df.columns else None
        idxs = df.index
        max_bars = max(4, int(round(36 * 60 / tf)))
        i, n = 30, len(df)
        while i < n - 2:
            ts = idxs[i + 1]
            if ts < DEV_START:
                i += 1
                continue
            if ts >= DEV_END:
                break
            ai, ub = float(a[i]), float(hi_band[i])
            if not (np.isfinite(ai) and ai > 0 and np.isfinite(ub)):
                i += 1
                continue
            if closes[i] > ub and closes[i - 1] <= hi_band[i - 1]:
                entry = float(opens[i + 1])
                sl = entry - (2.0 if tf == 30 else 2.5) * ai
                trail_px = sl
                peak = entry
                x_idx = min(i + max_bars, n - 1)
                x_px, rsn = float(closes[x_idx]), "time_exit"
                for j in range(i + 1, min(i + max_bars + 1, n)):
                    hit = eng.resolve_bar_exit(1, float(opens[j]), float(highs[j]), float(lows[j]), trail_px, None)
                    if hit is not None:
                        x_px, rsn = hit
                        x_idx = j
                        break
                    if tf == 30:
                        peak = max(peak, float(highs[j]))
                        trail_px = max(trail_px, peak - 2.0 * ai)
                if idxs[x_idx] < DEV_END and pm.request_signal_slot(f"XAUUSD_{tf}", ts.strftime("%Y-%m-%d")):
                    lots, ru, er = pm.calculate_position_size("XAUUSD", entry, sl, 0.01 / 3.0)
                    res = eng.execute_trade("XAUUSD", 1, entry, x_px, lots, ts, idxs[x_idx], rsn, sl, None, _sp(sp, i + 1), risk_usd_override=ru)
                    pm.log_trade_from_execution(f"XAUUSD_{tf}", ts.strftime("%Y-%m-%d"), res, er, ru)
                i = x_idx + 1
            else:
                i += 1
    return _clip_dev(pm.trades)


def run_s008_yen_bo_dev() -> list:
    df = _load_dev("USDJPY", 60)
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(PositionManagerConfig("S008_Yen_BO_H1", 8, "backtester", STARTING_EQ), eng)
    a = _atr(df, 20).shift(1).to_numpy()
    mid = df["close"].rolling(20).mean().shift(1).to_numpy()
    hi_band = mid + 2.2 * a
    opens, highs, lows, closes = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    i, n = 30, len(df)
    while i < n - 2:
        ts = idxs[i + 1]
        if ts < DEV_START:
            i += 1
            continue
        if ts >= DEV_END:
            break
        ai, ub = float(a[i]), float(hi_band[i])
        if not (np.isfinite(ai) and ai > 0 and np.isfinite(ub)):
            i += 1
            continue
        if closes[i] > ub and closes[i - 1] <= hi_band[i - 1]:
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
            if idxs[x_idx] < DEV_END and pm.request_signal_slot("USDJPY", ts.strftime("%Y-%m-%d")):
                lots, ru, er = pm.calculate_position_size("USDJPY", entry, sl, 0.01)
                res = eng.execute_trade("USDJPY", 1, entry, x_px, lots, ts, idxs[x_idx], rsn, sl, None, _sp(sp, i + 1), risk_usd_override=ru)
                pm.log_trade_from_execution("USDJPY", ts.strftime("%Y-%m-%d"), res, er, ru)
            i = x_idx + 1
        else:
            i += 1
    return _clip_dev(pm.trades)


def run_s009_london_bo_dev() -> list:
    df = _load_dev("USDJPY", 15)
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=False)
    pm = PositionManager(PositionManagerConfig("S009_London_BO", 9, "backtester", STARTING_EQ), eng)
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
        if not (0.05 <= (hi - lo) <= 1.20):
            continue
        trig, sl_px = hi + 0.005, lo
        for pos_k, (ts_l, row) in enumerate(lon.iterrows()):
            if float(row["high"]) >= trig:
                entry = max(float(row["open"]), trig)
                t_in = ts_l.tz_convert("UTC")
                x_px, t_out, rsn = float(lon["close"].iloc[-1]), lon.index[-1].tz_convert("UTC"), "eod_1600"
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
    return _clip_dev(pm.trades)


def run_s010_ny_open_mom_dev() -> list:
    df = _load_dev("US100", 5)
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=False)
    pm = PositionManager(PositionManagerConfig("S010_NY_OpenMom", 10, "backtester", STARTING_EQ), eng)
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
    return _clip_dev(pm.trades)


def run_s011_nasdaq_dip_dev() -> list:
    df = _load_dev("US100", 1440)
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(PositionManagerConfig("S011_Nasdaq_Dip", 11, "backtester", STARTING_EQ), eng)
    a14 = _atr(df, 14).shift(1).to_numpy()
    drop2 = (df["close"].shift(1) - df["close"].shift(3)).to_numpy()
    opens, highs, lows, closes = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    i, n = 20, len(df)
    while i < n - 6:
        ts = idxs[i]
        if ts < DEV_START:
            i += 1
            continue
        if ts >= DEV_END:
            break
        if np.isfinite(a14[i]) and a14[i] > 0 and np.isfinite(drop2[i]) and drop2[i] <= -1.8 * a14[i]:
            entry = float(opens[i])
            sl = entry - 2.0 * float(a14[i])
            x_idx = min(i + 5, n - 1)
            x_px, rsn = float(closes[x_idx]), "time_5d"
            for j in range(i, min(i + 5 + 1, n)):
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
    return _clip_dev(pm.trades)


def run_fr_dev(sym: str, sid_num: int) -> list:
    df = _load_dev(sym, 60)
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"S0{sid_num}_{sym}_FR", sid_num, "backtester", STARTING_EQ, max_trades_per_day_per_pair=12), eng)
    atr = _atr(df, 14).shift(1).to_numpy()
    opens, highs, lows, closes = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    ph, pl = _causal_pivots(highs, lows, 5, 3)
    active_hi, active_lo = [], []
    i, n = 40, len(df)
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
        hi_c = [(p - c_now, p) for (p, _) in active_hi if 0.25 * a <= (p - c_now) <= 2.0 * a]
        lo_c = [(c_now - p, p) for (p, _) in active_lo if 0.25 * a <= (c_now - p) <= 2.0 * a]
        dr, lvl, entry = 0, 0.0, 0.0
        if hi_c and c_now > c_prev:
            _, lvl = min(hi_c, key=lambda x: x[0])
            trig = lvl - 0.25 * a
            if highs[i + 1] >= trig and opens[i + 1] < lvl:
                dr, entry = 1, max(float(opens[i + 1]), trig)
        elif lo_c and c_now < c_prev:
            _, lvl = min(lo_c, key=lambda x: x[0])
            trig = lvl + 0.25 * a
            if lows[i + 1] <= trig and opens[i + 1] > lvl:
                dr, entry = -1, min(float(opens[i + 1]), trig)
        if dr == 0:
            i += 1
            continue
        sl = entry - dr * 4.0 * a
        cur_sl, armed, peak = sl, False, entry
        x_idx = min(i + 120, n - 1)
        x_px, rsn = float(closes[x_idx]), "time_exit"
        for j in range(i + 1, min(i + 121, n)):
            hit = eng.resolve_bar_exit(dr, float(opens[j]), float(highs[j]), float(lows[j]), cur_sl, None)
            if hit is not None:
                x_px, rsn = hit
                x_idx = j
                break
            fav = float(highs[j]) if dr == 1 else float(lows[j])
            if dr * (fav - peak) > 0:
                peak = fav
            if not armed and dr * (fav - lvl) >= 0:
                armed = True
                be = entry + dr * 0.08 * a
                if dr * (be - cur_sl) > 0:
                    cur_sl = be
            if armed and dr * (peak - lvl) > 0.3 * a:
                cand = max(lvl - 0.05 * a, peak - 0.5 * a) if dr == 1 else min(lvl + 0.05 * a, peak + 0.5 * a)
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
    return _clip_dev(pm.trades)


def _daily(trades: list, days: pd.DatetimeIndex) -> pd.Series:
    s = pd.Series(0.0, index=days)
    for t in trades:
        d = pd.Timestamp(t.exit_time).tz_convert("UTC").normalize()
        if d in s.index:
            s.loc[d] += float(t.net_pnl_usd)
    return s


def _metrics(trades: list, days: pd.DatetimeIndex, mult: float = 1.0) -> dict:
    s = _daily(trades, days) * mult
    eq = s.cumsum()
    dd = float((eq.cummax().clip(lower=0) - eq).max()) / STARTING_EQ * 100.0
    pnls = np.array([float(t.net_pnl_usd) * mult for t in trades], dtype=float)
    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]
    gp = float(wins.sum()) if len(wins) else 0.0
    gl = float(-losses.sum()) if len(losses) else 0.0
    ms = s.resample("ME").sum()
    yrs = len(days) / 365.25
    return {
        "trades": len(trades),
        "trades_per_yr": round(len(trades) / yrs, 1),
        "return_pct": round(float(s.sum()) / STARTING_EQ * 100.0, 2),
        "pf": round(gp / gl, 2) if gl > 0 else 99.9,
        "max_dd_pct": round(dd, 2),
        "win_rate_pct": round(float((pnls > 0).mean() * 100) if len(pnls) else 0.0, 1),
        "avg_win_loss": round(float(wins.mean() / (-losses.mean())), 2) if len(wins) and len(losses) else 0.0,
        "green_months_pct": round(float((ms > 0).mean() * 100), 1),
    }


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    if not rep.passed:
        raise RuntimeError(rep.format())

    days = pd.date_range("2018-01-01", "2021-12-31", freq="D", tz="UTC")
    strats = {
        "1_Gold_BO_3TF": run_s007_gold_bo_dev(),
        "2_Yen_BO_H1": run_s008_yen_bo_dev(),
        "3_London_BO_M15": run_s009_london_bo_dev(),
        "4_NY_OpenMom_M5": run_s010_ny_open_mom_dev(),
        "5_Nasdaq_Dip_D1": run_s011_nasdaq_dip_dev(),
        "6_Gold_FR_H1": run_fr_dev("XAUUSD", 12),
        "7_Yen_FR_H1": run_fr_dev("USDJPY", 13),
    }

    res = {k: _metrics(tr, days) for k, tr in strats.items()}
    # Book combinations (1% equal risk, and Balanced inverse-DD scaled to 1% avg)
    eq_daily = sum(_daily(tr, days) for tr in strats.values())
    inv_w = {k: 1.0 / max(res[k]["max_dd_pct"], 1.0) for k in strats}
    mean_w = sum(inv_w.values()) / len(inv_w)
    bal_w = {k: v / mean_w for k, v in inv_w.items()}
    bal_daily = sum(_daily(tr, days) * bal_w[k] for k, tr in strats.items())

    for lbl, sd in (("BOOK_EQUAL_7", eq_daily), ("BOOK_BALANCED_7", bal_daily)):
        eq = sd.cumsum()
        dd = float((eq.cummax().clip(lower=0) - eq).max()) / STARTING_EQ * 100.0
        ret_pct = float(sd.sum()) / STARTING_EQ * 100.0
        ms = sd.resample("ME").sum() / STARTING_EQ * 100.0
        res[lbl] = {
            "trades": sum(len(tr) for tr in strats.values()),
            "return_pct": round(ret_pct, 2),
            "max_dd_pct": round(dd, 2),
            "calmar": round((ret_pct / 4.0) / dd, 2) if dd > 0 else 0.0,
            "green_months_pct": round(float((ms > 0).mean() * 100), 1),
            "worst_month_pct": round(float(ms.min()), 2),
        }

    print(f"{'Strategy':<18} {'Tr':>5} {'Tr/Yr':>6} {'Ret%':>8} {'PF':>5} {'MaxDD%':>7} {'WR%':>5} {'W/L':>5} {'GrMo%':>6}")
    for k, m in res.items():
        if k.startswith("BOOK_"):
            print(f"{k:<18} {m['trades']:>5} {'-':>6} {m['return_pct']:>+8.2f} {'-':>5} {m['max_dd_pct']:>7.2f} {'-':>5} {'-':>5} {m['green_months_pct']:>6.1f} (Calmar {m['calmar']})")
        else:
            print(f"{k:<18} {m['trades']:>5} {m['trades_per_yr']:>6.1f} {m['return_pct']:>+8.2f} {m['pf']:>5.2f} {m['max_dd_pct']:>7.2f} {m['win_rate_pct']:>5.1f} {m['avg_win_loss']:>5.2f} {m['green_months_pct']:>6.1f}")
    OUT_JSON.write_text(json.dumps({"dev_period": "2018-01-01..2021-12-31", "cost_mult": 1.0, "static_base_usd": 100.0, "results": res, "balanced_weights": bal_w}, indent=2))
    print(f"SAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

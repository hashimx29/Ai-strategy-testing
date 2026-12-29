"""SINGLE-SHOT BLIND HOLDOUT TEST: Frozen W66 Day 90 Replicated 7-Strategy Book v3 on 2018-01-01 .. 2020-12-31.

ZERO edits to any rule, parameter, or weight from w66_final_7_book_v3.py.
Weights are loaded verbatim from reports/w66_final_7_book_v3.json.
Hard guard ensures NO bar >= 2021-01-01 UTC is ever loaded.
Runs BOTH 1x normal costs AND 2x double costs on static $10,000 base (no compounding).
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
from BacktesterScripts.retweak_frame_grounded_day90 import _atr
from BacktesterScripts.retweak_creator_frontrunner_and_book import _causal_pivots

STARTING_EQ = 10000.0
HO_START = pd.Timestamp("2018-01-01 00:00:00", tz="UTC")
HO_END = pd.Timestamp("2021-01-01 00:00:00", tz="UTC")
OUT_JSON = REPO_ROOT / "reports" / "holdout_2018_2020_day90_book_v3_ONCE.json"

_CACHE: dict[tuple[str, int], pd.DataFrame] = {}


def _load_ho(sym: str, tf: int) -> pd.DataFrame:
    k = (sym.upper(), tf)
    if k not in _CACHE:
        df, _ = load_bars(sym, tf_minutes=tf, split="pre2023")
        df = df.loc[(df.index >= HO_START) & (df.index < HO_END)].copy()
        if len(df) and df.index.max() >= HO_END:
            raise RuntimeError(f"HOLDOUT VIOLATION in {sym}_{tf}: max={df.index.max()}")
        _CACHE[k] = df
    return _CACHE[k]


def _sp(arr, i: int) -> float | None:
    if arr is None:
        return None
    v = arr[i]
    return float(v) if np.isfinite(v) and v > 0 else None


def _clip(trades: list) -> list:
    return [t for t in trades if HO_START <= pd.Timestamp(t.entry_time) < HO_END and pd.Timestamp(t.exit_time) < HO_END]


def _metrics(label: str, trades: list, days: pd.DatetimeIndex, yrs: float) -> tuple[pd.Series, dict]:
    s = pd.Series(0.0, index=days)
    for t in trades:
        d = pd.Timestamp(t.exit_time).tz_convert("UTC").normalize()
        if d in s.index:
            s.loc[d] += float(t.net_pnl_usd)
    eq = s.cumsum()
    dd = float((eq.cummax().clip(lower=0) - eq).max()) / STARTING_EQ * 100.0
    ret = float(s.sum()) / STARTING_EQ * 100.0
    cal = (ret / yrs) / dd if dd > 0 else 0.0
    pnls = np.array([float(t.net_pnl_usd) for t in trades], dtype=float)
    wins, losses = pnls[pnls > 0], pnls[pnls <= 0]
    y_ret = {str(y): round(float(s[s.index.year == y].sum()) / STARTING_EQ * 100.0, 1) for y in (2018, 2019, 2020)}
    return s, {
        "label": label,
        "tr_yr": round(len(trades) / yrs, 1),
        "ret_pct": round(ret, 1),
        "dd_pct": round(dd, 1),
        "calmar": round(cal, 2),
        "pf": round(float(wins.sum()) / float(-losses.sum()), 2) if len(losses) and losses.sum() < 0 else (99.9 if len(wins) else 0.0),
        "wr": round(float((pnls > 0).mean() * 100) if len(pnls) else 0.0, 1),
        "wl": round(float(wins.mean() / (-losses.mean())), 2) if len(wins) and len(losses) else 0.0,
        "by_year": y_ret,
    }


def _gold_bo(cm: float, days: pd.DatetimeIndex, yrs: float) -> tuple[pd.Series, dict]:
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig("GBO_HO", 7, "backtester", STARTING_EQ, max_trades_per_day_per_pair=6), eng)
    for tf in (30, 60, 240):
        df = _load_ho("XAUUSD", tf)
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
    return _metrics("1_Gold_BO_3TF", _clip(pm.trades), days, yrs)


def _yen_bo(cm: float, days: pd.DatetimeIndex, yrs: float) -> tuple[pd.Series, dict]:
    df = _load_ho("USDJPY", 60)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig("YBO_HO", 8, "backtester", STARTING_EQ), eng)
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
    return _metrics("2_Yen_BO_H1", _clip(pm.trades), days, yrs)


def _lon_bo(cm: float, days: pd.DatetimeIndex, yrs: float) -> tuple[pd.Series, dict]:
    df = _load_ho("USDJPY", 15)
    d1 = _load_ho("USDJPY", 1440)
    d1_map = {k.normalize().tz_localize(None): float(v) for k, v in _atr(d1, 14).shift(1).items() if np.isfinite(v) and v > 0}
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False)
    pm = PositionManager(PositionManagerConfig("LBO_HO", 9, "backtester", STARTING_EQ), eng)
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
    return _metrics("3_London_BO_M15", _clip(pm.trades), days, yrs)


def _nyom(cm: float, days: pd.DatetimeIndex, yrs: float) -> tuple[pd.Series, dict]:
    df = _load_ho("US100", 5)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False)
    pm = PositionManager(PositionManagerConfig("NYOM_HO", 10, "backtester", STARTING_EQ), eng)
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
                if pd.Timestamp(d).weekday() != 0 and 1.4 <= z <= 2.8 and body >= 0.65 and atr_d > 0 and (op_r / atr_d <= 0.55):
                    dr = 1 if mv > 0 else -1
                    entry = float(rest["open"].iloc[0])
                    rdist = 0.80 * op_r
                    if rdist > 0:
                        sl = entry - dr * rdist
                        cur_sl, armed = sl, False
                        t_in = rest.index[0].tz_convert("UTC")
                        x_px, t_out, rsn = float(rest["close"].iloc[-1]), rest.index[-1].tz_convert("UTC"), "eod"
                        for ts2, r2 in rest.iterrows():
                            hit = eng.resolve_bar_exit(dr, float(r2["open"]), float(r2["high"]), float(r2["low"]), cur_sl, None)
                            if hit is not None:
                                x_px, rsn, t_out = hit[0], hit[1], ts2.tz_convert("UTC")
                                break
                            if not armed:
                                fav = float(r2["high"]) if dr == 1 else float(r2["low"])
                                if dr * (fav - entry) >= 1.5 * rdist:
                                    armed = True
                                    cur_sl = entry + dr * 0.30 * rdist
                        sp_v = float(rest["spread"].iloc[0]) if "spread" in rest.columns and np.isfinite(rest["spread"].iloc[0]) else None
                        if pm.request_signal_slot("US100", d.strftime("%Y-%m-%d")):
                            lots, ru, er = pm.calculate_position_size("US100", entry, sl, 0.01)
                            res = eng.execute_trade("US100", dr, entry, x_px, lots, t_in, t_out, rsn, sl, None, sp_v, risk_usd_override=ru)
                            pm.log_trade_from_execution("US100", d.strftime("%Y-%m-%d"), res, er, ru)
            hist_or.append(abs(mv))
        day_rngs.append(rth_rng)
    return _metrics("4_NY_OpenMom_M5", _clip(pm.trades), days, yrs)


def _dip(cm: float, days: pd.DatetimeIndex, yrs: float) -> tuple[pd.Series, dict]:
    df = _load_ho("US100", 1440)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig("DIP_HO", 11, "backtester", STARTING_EQ), eng)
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
    return _metrics("5_Nasdaq_Dip_D1", _clip(pm.trades), days, yrs)


def _fr_shared(sym: str, sid: int, exec_tf: int, pl: int, pr: int, max_age: int, pre_atr: float, sl_atr: float, arm_atr: float, be_lock: float, trail_atr: float, max_h: int, cm: float, days: pd.DatetimeIndex, yrs: float) -> tuple[pd.Series, dict]:
    h1 = _load_ho(sym, 60)
    mt = _load_ho(sym, exec_tf)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"FR_HO_{sym}", sid, "backtester", STARTING_EQ, max_trades_per_day_per_pair=20), eng)
    atr = _atr(h1, 14).shift(1).to_numpy()
    h_o, h_h, h_l, h_c, h_ns = h1["open"].to_numpy(), h1["high"].to_numpy(), h1["low"].to_numpy(), h1["close"].to_numpy(), h1.index.asi8
    ph, pl_arr = _causal_pivots(h_h, h_l, pl, pr)
    m_o, m_h, m_l, m_c = mt["open"].to_numpy(), mt["high"].to_numpy(), mt["low"].to_numpy(), mt["close"].to_numpy()
    m_sp = mt["spread"].to_numpy() if "spread" in mt.columns else None
    m_idx, m_ns = mt.index, mt.index.asi8

    active_hi, active_lo = [], []
    i, n = max(40, pl + pr + 2), len(h1)
    while i < n - 3:
        if np.isfinite(ph[i]):
            active_hi.append((float(ph[i]), i))
        if np.isfinite(pl_arr[i]):
            active_lo.append((float(pl_arr[i]), i))
        active_hi = [(p, ci) for (p, ci) in active_hi if (i - ci) <= max_age and h_h[i] < p]
        active_lo = [(p, ci) for (p, ci) in active_lo if (i - ci) <= max_age and h_l[i] > p]
        a = float(atr[i])
        if not (np.isfinite(a) and a > 0):
            i += 1
            continue
        c_now, c_prev = float(h_c[i]), float(h_c[i - 1])
        hi_c = [(p - c_now, p) for (p, _) in active_hi if 0.05 * a <= (p - c_now) <= 1.5 * a]
        lo_c = [(c_now - p, p) for (p, _) in active_lo if 0.05 * a <= (c_now - p) <= 1.5 * a]
        dr, lvl, trig = 0, 0.0, 0.0
        if hi_c and c_now >= c_prev:
            _, lvl = min(hi_c, key=lambda x: x[0])
            trig = lvl - pre_atr * a
            if h_h[i + 1] >= trig and h_o[i + 1] < lvl:
                dr = 1
        elif lo_c and c_now <= c_prev:
            _, lvl = min(lo_c, key=lambda x: x[0])
            trig = lvl + pre_atr * a
            if h_l[i + 1] <= trig and h_o[i + 1] > lvl:
                dr = -1
        if dr == 0:
            i += 1
            continue
        t0 = h_ns[i + 1]
        j0 = int(np.searchsorted(m_ns, t0, side="left"))
        j1 = int(np.searchsorted(m_ns, t0 + 3600 * 10**9, side="left"))
        ent_j, entry = -1, 0.0
        for j in range(j0, min(j1, len(m_o))):
            if dr == 1 and m_h[j] >= trig and m_o[j] < lvl:
                ent_j, entry = j, max(float(m_o[j]), trig)
                break
            if dr == -1 and m_l[j] <= trig and m_o[j] > lvl:
                ent_j, entry = j, min(float(m_o[j]), trig)
                break
        if ent_j < 0:
            i += 1
            continue
        sl = entry - dr * sl_atr * a
        cur_sl, armed, peak = sl, False, entry
        arm_px = entry + dr * arm_atr * a
        end_j = min(int(np.searchsorted(m_ns, m_ns[ent_j] + max_h * 3600 * 10**9, side="right")), len(m_o) - 1)
        x_j, x_px, rsn = end_j, float(m_c[end_j]), f"time_{max_h}h"
        for k in range(ent_j, end_j + 1):
            hit = eng.resolve_bar_exit(dr, float(m_o[k]), float(m_h[k]), float(m_l[k]), cur_sl, None)
            if hit is not None:
                x_px, rsn, x_j = hit[0], hit[1], k
                break
            fav = float(m_h[k]) if dr == 1 else float(m_l[k])
            if dr * (fav - peak) > 0:
                peak = fav
            if not armed and dr * (fav - arm_px) >= 0:
                armed = True
                be = entry + dr * be_lock * a
                if dr * (be - cur_sl) > 0:
                    cur_sl = be
            if armed:
                cand = peak - dr * trail_atr * a
                if dr * (cand - cur_sl) > 0:
                    cur_sl = cand
        if dr == 1:
            active_hi = [(p, ci) for (p, ci) in active_hi if p != lvl]
        else:
            active_lo = [(p, ci) for (p, ci) in active_lo if p != lvl]
        ts_in, ts_out = m_idx[ent_j], m_idx[x_j]
        if pm.request_signal_slot(f"{sym}_{ts_in.strftime('%Y-%m-%d_%H_%M')}", ts_in.strftime("%Y-%m-%d")):
            sp_v = float(m_sp[ent_j]) if m_sp is not None and np.isfinite(m_sp[ent_j]) and m_sp[ent_j] > 0 else None
            lots, ru, er = pm.calculate_position_size(sym, entry, sl, 0.01)
            res = eng.execute_trade(sym, dr, entry, x_px, lots, ts_in, ts_out, rsn, sl, None, sp_v, risk_usd_override=ru)
            pm.log_trade_from_execution(sym, ts_in.strftime("%Y-%m-%d"), res, er, ru)
        i += 1
    lbl = "6_Gold_FR_H1+M5" if sym == "XAUUSD" else "7_Yen_FR_H1+M15"
    return _metrics(lbl, _clip(pm.trades), days, yrs)


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    if not rep.passed:
        raise RuntimeError(rep.format())

    frozen = json.loads((REPO_ROOT / "reports" / "w66_final_7_book_v3.json").read_text())
    bal_w = frozen["balanced_weights"]
    days = pd.date_range(HO_START, HO_END - pd.Timedelta(days=1), freq="D", tz="UTC")
    yrs = len(days) / 365.25

    out = {"holdout_period": "2018-01-01..2020-12-31", "years": round(yrs, 2), "frozen_weights": bal_w, "costs": {}}
    for cm in (1.0, 2.0):
        print(f"\n================ BLIND HOLDOUT 2018-2020 @ {cm:g}x COSTS ================")
        s_list = {
            "1_Gold_BO_3TF": _gold_bo(cm, days, yrs),
            "2_Yen_BO_H1": _yen_bo(cm, days, yrs),
            "3_London_BO_M15": _lon_bo(cm, days, yrs),
            "4_NY_OpenMom_M5": _nyom(cm, days, yrs),
            "5_Nasdaq_Dip_D1": _dip(cm, days, yrs),
            "6_Gold_FR_H1+M5": _fr_shared("XAUUSD", 12, 5, 13, 6, 200, 0.25, 6.0, 0.50, 0.30, 36.0, 960, cm, days, yrs),
            "7_Yen_FR_H1+M15": _fr_shared("USDJPY", 13, 15, 8, 4, 200, 0.25, 6.0, 1.00, 0.80, 36.0, 960, cm, days, yrs),
        }
        series, metrics = {}, {}
        print(f"{'Sleeve':<18} {'Tr/Yr':>6} {'Ret%':>7} {'DD%':>5} {'Cal':>6} {'PF':>5} {'WR%':>5} {'W/L':>5}  {'2018/2019/2020':>18}")
        for k, (sd, m) in s_list.items():
            series[k] = sd
            metrics[k] = m
            yb = f"{m['by_year']['2018']:+5.0f}/{m['by_year']['2019']:+5.0f}/{m['by_year']['2020']:+5.0f}"
            print(f"{k:<18} {m['tr_yr']:>6.1f} {m['ret_pct']:>+7.1f} {m['dd_pct']:>5.1f} {m['calmar']:>6.2f} {m['pf']:>5.2f} {m['wr']:>5.1f} {m['wl']:>5.2f}  {yb:>18}")

        books = {}
        for lbl, sd in (("BOOK_EQUAL_7", sum(series.values())), ("BOOK_BALANCED_7", sum(series[k] * bal_w[k] for k in series))):
            eq = sd.cumsum()
            dd = float((eq.cummax().clip(lower=0) - eq).max()) / STARTING_EQ * 100.0
            ret = float(sd.sum()) / STARTING_EQ * 100.0
            cal = (ret / yrs) / dd if dd > 0 else 0.0
            ms = sd.resample("ME").sum()
            yb = {str(y): round(float(sd[sd.index.year == y].sum()) / STARTING_EQ * 100.0, 1) for y in (2018, 2019, 2020)}
            books[lbl] = {
                "ret_pct": round(ret, 1),
                "mo_pct": round(ret / (yrs * 12), 2),
                "dd_pct": round(dd, 1),
                "calmar": round(cal, 2),
                "gr_mo": round(float((ms > 0).mean() * 100), 1),
                "worst_mo": round(float(ms.min()) / STARTING_EQ * 100.0, 2),
                "by_year": yb,
            }
            print(f"{lbl:<18} Ret={ret:>+7.1f}% ({ret/(yrs*12):+.2f}%/mo) | DD={dd:>5.1f}% | Cal={cal:>5.2f} | GrMo={books[lbl]['gr_mo']:.1f}% | WrstMo={books[lbl]['worst_mo']:+.2f}% | {yb['2018']:+.1f}/{yb['2019']:+.1f}/{yb['2020']:+.1f}")
        out["costs"][f"{cm:g}x"] = {"sleeves": metrics, "books": books}

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

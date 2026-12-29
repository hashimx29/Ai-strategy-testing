"""W76: Combined 11-Strategy Master Book (6 matched Non-Day-90 + 5 matched Day 90)
STRICTLY on DEV (2021-2023) and VAL (2024-Jul 2026) — HOLDOUT (2018-2020) EXCLUDED!
Static $10,000 base (NO compounding), at BOTH 1x and 2x costs.

Earlier 6 (W72, exact replicated rules):
  1. S001_TokyoCoil       (USDJPY M5, events.csv HIGH USD news exit, 1.0% risk)
  2. S002_Gotobi_UJ       (USDJPY M1, 03:00->09:55->10:30 JST, 0.15 lot)
  3. S003_Apollo_NQ       (US100 M5, Wilder ATR10, Appendix A, $10k notional)
  4. S004_Turtle_3R       (US100 M5->M15, literal 10pt, 3R/5s, 1.0% risk)
  5. S005_ORB30_24h       (US100 M5, 30m OR + 24h daily SMA20, 1.0% risk)
  6. S014a_Gold_LBO       (XAUUSD M5, 20:00-05:00 box, 1.8x TP, real spread, 1.0% risk)

5 Matched Day 90 (frozen W74/W75 params):
  7. D90_1_Gold_BO_3TF    (XAUUSD M30/H1/H4, BB 20 k=3.2, EMA200, SL=1.6, 84b, M30 trl 2.5, 1.0% risk)
  8. D90_2_Yen_BO_H1      (USDJPY H1, BB 20 k=3.6, SL=2.5, h=36, 0.60% risk)
  9. D90_3_London_BO_M15  (USDJPY M15, buf=0.15, SL=Asian Mid, <=0.6*D1_ATR, exit 19:00 Lon, 1.0% risk)
 10. D90_5_Nasdaq_Dip_D1  (US100 D1, 1d drop<=-0.9*ATR14, h=6d, SL=4.0*ATR14, 1.0% risk)
 11. D90_7_Yen_FR_H1+M15  (USDJPY H1+M15, p8_4, age=200, pre=0.25, app=1.5, SL=6, arm=1.0, lck=0.8, trl=36, h=960, 0.12% risk)

Weights for INVDD_11 are fit strictly on 2021-2023 DEV (zero lookahead into 2018-2020 or 2024-2026).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "BacktesterScripts"))

from engine.core_engine.execution_costs import ExecutionEngine
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from BacktesterScripts.retweak_frame_grounded_day90 import _atr
from BacktesterScripts.retweak_creator_frontrunner_and_book import _causal_pivots
from w68_match_s001_s003 import load_bidask_concat
from w71_s001_exact_events_and_s005_sma20 import load_usd_events
from w72_other6_book_2018_2026 import (
    BASE,
    START_DATE,
    END_DATE,
    build_s001_daily,
    build_s002_daily,
    build_s003_daily,
    build_s004_daily,
    build_s005_daily,
    build_s014a_daily,
)

REPORTS = REPO_ROOT / "reports"
OUT_JSON = REPORTS / "w76_combined_11_book_dev_val_2021_2026.json"
DV_START = pd.Timestamp("2021-01-01")
DEV_END = pd.Timestamp("2023-12-31")
VAL_START = pd.Timestamp("2024-01-01")
DV_END = END_DATE  # 2026-07-16


def _sp(arr, idx):
    if arr is None:
        return None
    v = float(arr[idx])
    return v if (np.isfinite(v) and v > 0) else None


def _trades_to_daily(trades) -> pd.Series:
    if not trades:
        return pd.Series(dtype=float)
    ts = pd.to_datetime([t.exit_time for t in trades], utc=True).tz_convert(None).normalize()
    pnls = [float(t.net_pnl_usd) for t in trades]
    s = pd.Series(pnls, index=ts).groupby(level=0).sum()
    return s[(s.index >= START_DATE) & (s.index <= END_DATE)]


def _resamp(df: pd.DataFrame, tf_min: int) -> pd.DataFrame:
    rule = f"{tf_min}min" if tf_min < 1440 else "1D"
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    if "spread" in df.columns:
        agg["spread"] = "median"
    return df.resample(rule, label="left", closed="left").agg(agg).dropna(subset=["open", "close"])


def build_d90_1_gold_bo(au_m5: pd.DataFrame, cost_mult: float = 1.0) -> pd.Series:
    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=True)
    pm = PositionManager(PositionManagerConfig("GBO76", 7, "backtester", BASE, max_trades_per_day_per_pair=6), eng)
    for tf in (30, 60, 240):
        df = _resamp(au_m5, tf)
        a = _atr(df, 20).shift(1).to_numpy()
        mid = df["close"].rolling(20).mean().shift(1).to_numpy()
        sd = df["close"].rolling(20).std(ddof=1).shift(1).to_numpy()
        ub = mid + 3.2 * sd
        ema = df["close"].ewm(span=200, adjust=False).mean().shift(1).to_numpy()
        o, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
        sp = df["spread"].to_numpy() if "spread" in df.columns else None
        idxs = df.index
        i, n = 205, len(df)
        while i < n - 2:
            ai, u = float(a[i]), float(ub[i])
            if np.isfinite(ema[i]) and c[i] > float(ema[i]) and np.isfinite(ai) and ai > 0 and np.isfinite(u) and c[i] > u and c[i - 1] <= ub[i - 1]:
                entry = float(o[i + 1]); sl = entry - 1.6 * ai
                cur_sl, peak = sl, entry
                x_idx = min(i + 84, n - 1); x_px, rsn = float(c[x_idx]), "time_84b"
                for j in range(i + 1, min(i + 85, n)):
                    hit = eng.resolve_bar_exit(1, float(o[j]), float(h[j]), float(l[j]), cur_sl, None)
                    if hit is not None:
                        x_px, rsn, x_idx = hit[0], hit[1], j; break
                    if tf == 30:
                        peak = max(peak, float(h[j]))
                        cur_sl = max(cur_sl, peak - 2.5 * ai)
                ts_in = idxs[i + 1]
                if pm.request_signal_slot(f"XAUUSD_{tf}", ts_in.strftime("%Y-%m-%d")):
                    lots, ru, er = pm.calculate_position_size("XAUUSD", entry, sl, 0.01)
                    res = eng.execute_trade("XAUUSD", 1, entry, x_px, lots, ts_in, idxs[x_idx], rsn, sl, None, _sp(sp, i + 1), risk_usd_override=ru)
                    pm.log_trade_from_execution(f"XAUUSD_{tf}", ts_in.strftime("%Y-%m-%d"), res, er, ru)
                i = x_idx + 1
            else:
                i += 1
    return _trades_to_daily(pm.trades)


def build_d90_2_yen_bo(uj_h1: pd.DataFrame, cost_mult: float = 1.0) -> pd.Series:
    # W75 exact match: BB 20 k=3.6, SL=2.5*ATR, h=36, 0.60% risk
    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=True)
    pm = PositionManager(PositionManagerConfig("YBO76", 8, "backtester", BASE), eng)
    a = _atr(uj_h1, 20).shift(1).to_numpy()
    mid = uj_h1["close"].rolling(20).mean().shift(1).to_numpy()
    sd = uj_h1["close"].rolling(20).std(ddof=1).shift(1).to_numpy()
    ub = mid + 3.6 * sd
    o, h, l, c = uj_h1["open"].to_numpy(), uj_h1["high"].to_numpy(), uj_h1["low"].to_numpy(), uj_h1["close"].to_numpy()
    sp = uj_h1["spread"].to_numpy() if "spread" in uj_h1.columns else None
    idxs = uj_h1.index
    i, n = 30, len(uj_h1)
    while i < n - 2:
        ai, u = float(a[i]), float(ub[i])
        if np.isfinite(ai) and ai > 0 and np.isfinite(u) and c[i] > u and c[i - 1] <= ub[i - 1]:
            entry = float(o[i + 1]); sl = entry - 2.5 * ai
            x_idx = min(i + 36, n - 1); x_px, rsn = float(c[x_idx]), "time_36h"
            for j in range(i + 1, min(i + 37, n)):
                hit = eng.resolve_bar_exit(1, float(o[j]), float(h[j]), float(l[j]), sl, None)
                if hit is not None:
                    x_px, rsn, x_idx = hit[0], hit[1], j; break
            ts_in = idxs[i + 1]
            if pm.request_signal_slot("USDJPY", ts_in.strftime("%Y-%m-%d")):
                lots, ru, er = pm.calculate_position_size("USDJPY", entry, sl, 0.006)
                res = eng.execute_trade("USDJPY", 1, entry, x_px, lots, ts_in, idxs[x_idx], rsn, sl, None, _sp(sp, i + 1), risk_usd_override=ru)
                pm.log_trade_from_execution("USDJPY", ts_in.strftime("%Y-%m-%d"), res, er, ru)
            i = x_idx + 1
        else:
            i += 1
    return _trades_to_daily(pm.trades)


def build_d90_3_lon_bo(uj_m15: pd.DataFrame, cost_mult: float = 1.0) -> pd.Series:
    d1 = _resamp(uj_m15, 1440)
    d1_map = {k.normalize().tz_localize(None): float(v) for k, v in _atr(d1, 14).shift(1).items() if np.isfinite(v) and v > 0}
    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=False)
    pm = PositionManager(PositionManagerConfig("LBO76", 9, "backtester", BASE), eng)
    loc = uj_m15.copy()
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
                        x_px, rsn, t_out = hit[0], hit[1], ts2.tz_convert("UTC"); break
                sp_v = float(row["spread"]) if "spread" in row and np.isfinite(row["spread"]) and row["spread"] > 0 else None
                if pm.request_signal_slot("USDJPY", d.strftime("%Y-%m-%d")):
                    lots, ru, er = pm.calculate_position_size("USDJPY", entry, sl_px, 0.01)
                    res = eng.execute_trade("USDJPY", 1, entry, x_px, lots, t_in, t_out, rsn, sl_px, None, sp_v, risk_usd_override=ru)
                    pm.log_trade_from_execution("USDJPY", d.strftime("%Y-%m-%d"), res, er, ru)
                break
    return _trades_to_daily(pm.trades)


def build_d90_5_dip(nq_m5: pd.DataFrame, cost_mult: float = 1.0) -> pd.Series:
    d1 = _resamp(nq_m5, 1440)
    d1 = d1[d1.index.day_of_week < 5]
    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=True)
    pm = PositionManager(PositionManagerConfig("DIP76", 11, "backtester", BASE), eng)
    a = _atr(d1, 14).shift(1).to_numpy()
    o, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    idxs = d1.index
    i, n = 20, len(d1)
    while i < n - 8:
        ai = float(a[i])
        if np.isfinite(ai) and ai > 0 and (c[i] - c[i - 1]) <= -0.9 * ai:
            entry = float(o[i + 1]); sl = entry - 4.0 * ai
            x_idx = i + 1 + 6; x_px, rsn = float(c[x_idx]), "time_6d"
            for j in range(i + 1, x_idx + 1):
                hit = eng.resolve_bar_exit(1, float(o[j]), float(h[j]), float(l[j]), sl, None)
                if hit is not None:
                    x_px, rsn, x_idx = hit[0], hit[1], j; break
            ts_in = idxs[i + 1]
            if pm.request_signal_slot("US100", ts_in.strftime("%Y-%m-%d")):
                lots, ru, er = pm.calculate_position_size("US100", entry, sl, 0.01)
                res = eng.execute_trade("US100", 1, entry, x_px, lots, ts_in, idxs[x_idx], rsn, sl, None, None, risk_usd_override=ru)
                pm.log_trade_from_execution("US100", ts_in.strftime("%Y-%m-%d"), res, er, ru)
            i = x_idx + 1
        else:
            i += 1
    return _trades_to_daily(pm.trades)


def build_d90_7_yen_fr(uj_h1: pd.DataFrame, uj_m15: pd.DataFrame, cost_mult: float = 1.0) -> pd.Series:
    # W74/W75 exact video sizing: 0.12% risk
    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=True)
    pm = PositionManager(PositionManagerConfig("YFR76", 13, "backtester", BASE, max_trades_per_day_per_pair=20), eng)
    atr = _atr(uj_h1, 14).shift(1).to_numpy()
    h_o, h_h, h_l, h_c, h_ns = uj_h1["open"].to_numpy(), uj_h1["high"].to_numpy(), uj_h1["low"].to_numpy(), uj_h1["close"].to_numpy(), uj_h1.index.asi8
    ph, pl_arr = _causal_pivots(h_h, h_l, 8, 4)
    m_o, m_h, m_l, m_c = uj_m15["open"].to_numpy(), uj_m15["high"].to_numpy(), uj_m15["low"].to_numpy(), uj_m15["close"].to_numpy()
    m_sp = uj_m15["spread"].to_numpy() if "spread" in uj_m15.columns else None
    m_idx, m_ns = uj_m15.index, uj_m15.index.asi8

    active_hi, active_lo = [], []
    i, n = 40, len(uj_h1)
    while i < n - 3:
        if np.isfinite(ph[i]): active_hi.append((float(ph[i]), i))
        if np.isfinite(pl_arr[i]): active_lo.append((float(pl_arr[i]), i))
        active_hi = [(p, ci) for (p, ci) in active_hi if (i - ci) <= 200 and h_h[i] < p]
        active_lo = [(p, ci) for (p, ci) in active_lo if (i - ci) <= 200 and h_l[i] > p]
        a = float(atr[i])
        if not (np.isfinite(a) and a > 0): i += 1; continue
        c_now, c_prev = float(h_c[i]), float(h_c[i - 1])
        hi_c = [(p - c_now, p) for (p, _) in active_hi if 0.05 * a <= (p - c_now) <= 1.5 * a]
        lo_c = [(c_now - p, p) for (p, _) in active_lo if 0.05 * a <= (c_now - p) <= 1.5 * a]
        dr, lvl, trig = 0, 0.0, 0.0
        if hi_c and c_now >= c_prev:
            _, lvl = min(hi_c, key=lambda x: x[0]); trig = lvl - 0.25 * a
            if h_h[i + 1] >= trig and h_o[i + 1] < lvl: dr = 1
        elif lo_c and c_now <= c_prev:
            _, lvl = min(lo_c, key=lambda x: x[0]); trig = lvl + 0.25 * a
            if h_l[i + 1] <= trig and h_o[i + 1] > lvl: dr = -1
        if dr == 0: i += 1; continue
        t0 = h_ns[i + 1]
        j0 = int(np.searchsorted(m_ns, t0, side="left"))
        j1 = int(np.searchsorted(m_ns, t0 + 3600 * 10**9, side="left"))
        ent_j, entry = -1, 0.0
        for j in range(j0, min(j1, len(m_o))):
            if dr == 1 and m_h[j] >= trig and m_o[j] < lvl: ent_j, entry = j, max(float(m_o[j]), trig); break
            if dr == -1 and m_l[j] <= trig and m_o[j] > lvl: ent_j, entry = j, min(float(m_o[j]), trig); break
        if ent_j < 0: i += 1; continue
        sl = entry - dr * 6.0 * a
        cur_sl, armed, peak = sl, False, entry
        arm_px = entry + dr * 1.00 * a
        end_j = min(int(np.searchsorted(m_ns, m_ns[ent_j] + 960 * 3600 * 10**9, side="right")), len(m_o) - 1)
        x_j, x_px, rsn = end_j, float(m_c[end_j]), "time_960h"
        for k in range(ent_j, end_j + 1):
            hit = eng.resolve_bar_exit(dr, float(m_o[k]), float(m_h[k]), float(m_l[k]), cur_sl, None)
            if hit is not None: x_px, rsn, x_j = hit[0], hit[1], k; break
            fav = float(m_h[k]) if dr == 1 else float(m_l[k])
            if dr * (fav - peak) > 0: peak = fav
            if not armed and dr * (fav - arm_px) >= 0:
                armed = True
                be = entry + dr * 0.80 * a
                if dr * (be - cur_sl) > 0: cur_sl = be
            if armed:
                cand = peak - dr * 36.0 * a
                if dr * (cand - cur_sl) > 0: cur_sl = cand
        if dr == 1: active_hi = [(p, ci) for (p, ci) in active_hi if p != lvl]
        else: active_lo = [(p, ci) for (p, ci) in active_lo if p != lvl]
        ts_in, ts_out = m_idx[ent_j], m_idx[x_j]
        if pm.request_signal_slot(f"USDJPY_{ts_in.strftime('%Y-%m-%d_%H_%M')}", ts_in.strftime("%Y-%m-%d")):
            lots, ru, er = pm.calculate_position_size("USDJPY", entry, sl, 0.0012)
            res = eng.execute_trade("USDJPY", dr, entry, x_px, lots, ts_in, ts_out, rsn, sl, None, _sp(m_sp, ent_j), risk_usd_override=ru)
            pm.log_trade_from_execution("USDJPY", ts_in.strftime("%Y-%m-%d"), res, er, ru)
        i += 1
    return _trades_to_daily(pm.trades)


def eval_s(s: pd.Series, name: str, d0=DV_START, d1=DV_END) -> dict:
    sub = s.loc[(s.index >= d0) & (s.index <= d1)].fillna(0.0)
    yrs = (d1 - d0).days / 365.25
    ret = float(sub.sum()) / BASE * 100.0
    mo_pct = ret / (yrs * 12.0)
    cum = sub.cumsum().to_numpy()
    pk = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    dd = float(np.max(pk - cum)) / BASE * 100.0
    cal = (ret / yrs) / dd if dd > 0 else 999.0
    nz = sub[sub != 0]
    w, l = nz[nz > 0], nz[nz <= 0]
    pf = float(w.sum() / abs(l.sum())) if len(l) and l.sum() != 0 else 999.0
    ms = sub.resample("ME").sum() / BASE * 100.0
    gr = float((ms > 0).mean() * 100.0) if len(ms) else 0.0
    wm = float(ms.min()) if len(ms) else 0.0
    by_yr = {str(y): round(float(sub[sub.index.year == y].sum() / BASE * 100.0), 1) for y in range(2021, 2027)}
    return {
        "name": name, "ret_pct": round(ret, 1), "mo_pct": round(mo_pct, 2),
        "dd_pct": round(dd, 1), "cal": round(cal, 2), "pf": round(pf, 2),
        "gr_mo": round(gr, 1), "worst_mo": round(wm, 2), "by_year": by_yr,
    }


def _clip_dv(df: pd.DataFrame, label: str) -> pd.DataFrame:
    cut = pd.Timestamp("2021-01-01 00:00:00", tz="UTC")
    out = df.loc[df.index >= cut].copy()
    assert out.index.min() >= cut, f"HOLDOUT_VIOLATION in {label}: {out.index.min()}"
    return out


def main():
    print("Loading DEV+VAL ONLY (2021-01-01 .. 2026-07-16) — HOLDOUT (2018-2020) EXCLUDED...")
    uj_m1 = _clip_dv(load_bidask_concat("usdjpy_m1", tf_min=None), "USDJPY_M1")
    uj_m5 = _resamp(uj_m1, 5)
    uj_m15 = _resamp(uj_m1, 15)
    uj_h1 = _resamp(uj_m1, 60)
    nq_m5 = _clip_dv(load_bidask_concat("usatechidxusd_m5"), "US100_M5")
    au_m5 = _clip_dv(load_bidask_concat("xauusd_m5"), "XAUUSD_M5")
    ev_high = load_usd_events(("HIGH",))

    idx = pd.date_range(DV_START, DV_END, freq="D")
    out = {"period": "2021-01-01..2026-07-16", "holdout_excluded": "2018-2020"}
    dev_wts = None

    for cm in (1.0, 2.0):
        print(f"\n================ COMBINED 11-STRATEGY BOOK @ {cm:.0f}x COSTS (DEV+VAL 2021-Jul 2026, static $10k) ================")
        df = pd.DataFrame(index=idx)
        df["S001_TokyoCoil"] = build_s001_daily(uj_m5, ev_high, cm).reindex(idx, fill_value=0.0)
        df["S002_Gotobi_UJ"] = build_s002_daily(uj_m1, cm).reindex(idx, fill_value=0.0)
        df["S003_Apollo_NQ"] = build_s003_daily(nq_m5, cm).reindex(idx, fill_value=0.0)
        df["S004_Turtle_3R"] = build_s004_daily(nq_m5, cm).reindex(idx, fill_value=0.0)
        df["S005_ORB30_24h"] = build_s005_daily(nq_m5, cm).reindex(idx, fill_value=0.0)
        df["S014a_Gold_LBO"] = build_s014a_daily(au_m5, cm).reindex(idx, fill_value=0.0)
        df["D90_1_Gold_BO"]  = build_d90_1_gold_bo(au_m5, cm).reindex(idx, fill_value=0.0)
        df["D90_2_Yen_BO"]   = build_d90_2_yen_bo(uj_h1, cm).reindex(idx, fill_value=0.0)
        df["D90_3_Lon_BO"]   = build_d90_3_lon_bo(uj_m15, cm).reindex(idx, fill_value=0.0)
        df["D90_5_NQ_Dip"]   = build_d90_5_dip(nq_m5, cm).reindex(idx, fill_value=0.0)
        df["D90_7_Yen_FR"]   = build_d90_7_yen_fr(uj_h1, uj_m15, cm).reindex(idx, fill_value=0.0)

        print("\nIndividual sleeves (DEV+VAL 2021-Jul 2026 | DEV / VAL):")
        slv = {}
        for c in df.columns:
            m = eval_s(df[c], c)
            m_dev = eval_s(df[c], c, DV_START, DEV_END)["ret_pct"]
            m_val = eval_s(df[c], c, VAL_START, DV_END)["ret_pct"]
            slv[c] = m
            print(f"  {c:<16} Ret={m['ret_pct']:>+6.1f}% | DD={m['dd_pct']:>5.1f}% | Cal={m['cal']:>5.2f} | PF={m['pf']:>4.2f} | DEV/VAL={m_dev:>+5.1f}/{m_val:>+5.1f}")

        # DEV-only (2021-2023) inverse-DD weights (zero lookahead into VAL 2024-2026!)
        if cm == 1.0:
            dds = {}
            for c in df.columns:
                md = eval_s(df[c], c, DV_START, DEV_END)["dd_pct"]
                dds[c] = max(md, 2.0)
            inv = {c: 1.0 / dds[c] for c in df.columns}
            mi = sum(inv.values()) / len(inv)
            dev_wts = {c: round(v / mi, 3) for c, v in inv.items()}
            print("\nFrozen 2021-2023 DEV inverse-DD weights (mean=1.0):", dev_wts)

        books_s = {
            "EQUAL_11": df.sum(axis=1),
            "INVDD_11_DEV": sum(df[c] * dev_wts[c] for c in df.columns),
            "CLEAN_10_NO_LBO": df.drop(columns=["S014a_Gold_LBO"]).sum(axis=1),
            "NO_USDJPY_5": df[["S003_Apollo_NQ", "S004_Turtle_3R", "S005_ORB30_24h", "D90_1_Gold_BO", "D90_5_NQ_Dip"]].sum(axis=1),
        }

        print("\nBooks (DEV / VAL / DEV+VAL):")
        b_out = {}
        for bn, bs in books_s.items():
            m_all = eval_s(bs, bn)
            m_dev = eval_s(bs, f"{bn}_DEV", DV_START, DEV_END)
            m_val = eval_s(bs, f"{bn}_VAL", VAL_START, DV_END)
            b_out[bn] = {"combined": m_all, "dev": m_dev, "val": m_val}
            print(f"  {bn:<16} DEV: Ret={m_dev['ret_pct']:>+6.1f}% DD={m_dev['dd_pct']:>4.1f}% Cal={m_dev['cal']:>4.2f} | VAL: Ret={m_val['ret_pct']:>+6.1f}% DD={m_val['dd_pct']:>4.1f}% Cal={m_val['cal']:>4.2f} | ALL: Ret={m_all['ret_pct']:>+6.1f}% ({m_all['mo_pct']:>+5.2f}%/mo) DD={m_all['dd_pct']:>4.1f}% Cal={m_all['cal']:>4.2f} GrMo={m_all['gr_mo']:>4.1f}% WrstMo={m_all['worst_mo']:>+6.2f}%")

        print("\nYear-by-year (% of static $10k):")
        for bn in ("EQUAL_11", "INVDD_11_DEV", "CLEAN_10_NO_LBO", "NO_USDJPY_5"):
            ys = " | ".join(f"{y}:{v:+5.1f}%" for y, v in b_out[bn]["combined"]["by_year"].items())
            print(f"  {bn:<16}: {ys}")

        if cm == 1.0:
            corr = df.resample("ME").sum().corr().round(2)
            print("\nMonthly Correlation Matrix (1x costs, DEV+VAL 2021-2026):")
            print(corr.to_string())
            out["monthly_corr_1x"] = corr.to_dict()
            out["dev_invdd_weights"] = dev_wts

        out[f"{int(cm)}x"] = {"sleeves": slv, "books": b_out}

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

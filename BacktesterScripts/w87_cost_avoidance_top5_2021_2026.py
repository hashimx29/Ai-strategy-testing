"""W87: Systematic Cost-Avoidance Experiments on the Top 5 Most Cost-Prone Sleeves
strictly on 2021-01-01 .. 2026-07-16 (2018-2020 strictly LOCKED).

All 5 routed through FULL ExecutionEngine costs (real spread + $3.50/lot/side comm + 2x slippage + swap).
Tests BOTH 1x and 2x costs for every variant to prove genuine robustness.

Levers tested:
  1. S014a_Gold_LBO : min box range ($1, $3, $5, $8, $10), max spread filter, TP mult (1.8, 2.5, 3.0)
  2. S002_Gotobi_UJ : both legs vs Long-only vs Short-only, max spread filter
  3. D90_7_Yen_FR   : close before rollover (0 swap), cap max_h (24/48/72/120h), max trades/day (1/2/3), spread cap, skip Wed triple-swap
  4. D90_3_Lon_BO   : min box range (0.12, 0.20, 0.25, 0.30, 0.35), max spread cap, entry window
  5. D90_1_Gold_BO  : close before rollover (0 swap), drop M30 (H1+H4), H1 only, max 1 trade/day, cap hold 24h/48h, max spread cap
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
from w68_match_s001_s003 import load_bidask_concat, gotobi_days
from w72_other6_book_2018_2026 import BASE
from w76_combined_11_book_2018_2026 import _resamp, _sp

OUT_JSON = REPO_ROOT / "reports" / "w87_cost_avoidance_top5_2021_2026.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")
YRS = (END - START).days / 365.25


def _eval(label: str, trades_1x, trades_2x) -> dict:
    def _agg(ts):
        ts = [t for t in ts if START <= pd.Timestamp(t.exit_time) <= END]
        n = len(ts)
        if n == 0:
            return {"n": 0, "gross": 0.0, "cost": 0.0, "net": 0.0, "swap": 0.0, "pf": 0.0, "dd": 0.0, "cal": 0.0, "cg": 0.0}
        gross = sum(float(t.gross_pnl_usd) for t in ts)
        cost = sum(float(t.spread_cost_usd + t.commission_usd + t.slippage_cost_usd + t.swap_cost_usd) for t in ts)
        swap = sum(float(t.swap_cost_usd) for t in ts)
        net = sum(float(t.net_pnl_usd) for t in ts)
        pnls = np.array([float(t.net_pnl_usd) for t in ts])
        w, l = pnls[pnls > 0], pnls[pnls <= 0]
        pf = float(w.sum() / abs(l.sum())) if len(l) and l.sum() != 0 else (99.0 if len(w) else 0.0)
        ex_d = pd.to_datetime([t.exit_time for t in ts], utc=True).normalize()
        daily = pd.Series(pnls, index=ex_d).groupby(level=0).sum()
        eq = daily.cumsum()
        dd = float((eq.cummax().clip(lower=0.0) - eq).max()) / BASE * 100.0
        cal = ((net / BASE * 100.0) / YRS) / dd if dd > 0 else 0.0
        cg = (cost / gross * 100.0) if gross > 0 else 999.0
        return {"n": n, "gross": round(gross, 0), "cost": round(cost, 0), "swap": round(swap, 0),
                "net": round(net, 0), "pf": round(pf, 2), "dd": round(dd, 1), "cal": round(cal, 2), "cg": round(cg, 1)}

    a1, a2 = _agg(trades_1x), _agg(trades_2x)
    print(
        f"  {label:<32} N={a1['n']:>4d} | Grs={a1['gross']:>+7.0f} Fee={a1['cost']:>6.0f} (Swp={a1['swap']:>4.0f}) "
        f"Fee/G={a1['cg']:>5.1f}% | N1={a1['net']:>+7.0f} PF1={a1['pf']:>4.2f} DD1={a1['dd']:>4.1f}% Cal1={a1['cal']:>4.2f} | "
        f"N2={a2['net']:>+7.0f} PF2={a2['pf']:>4.2f}"
    )
    return {"label": label, "1x": a1, "2x": a2}


# -------------------- 1. S014a_Gold_LBO --------------------
def run_s014a(au_m5: pd.DataFrame, cm: float, min_rng: float = 1.0, tp_mult: float = 1.8, max_sp: float | None = None):
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False)
    pm = PositionManager(PositionManagerConfig("S14A87", 14, "backtester", BASE), eng)
    x = au_m5[au_m5.index >= START].copy()
    x["sess"] = (x.index - pd.Timedelta(hours=20)).normalize().tz_localize(None)
    x["hr"] = x.index.hour
    has_sp = "spread" in x.columns
    for sess, g in x.groupby("sess", sort=True):
        if sess.weekday() >= 5: continue
        box = g[(g["hr"] >= 20) | (g["hr"] < 5)]
        win = g[(g["hr"] >= 5) & (g["hr"] < 18)]
        if len(box) < 20 or len(win) < 10: continue
        bh, bl = float(box["high"].max()), float(box["low"].min())
        rng = bh - bl
        if rng < min_rng: continue
        pos = 0; e_px = sl_px = tp_px = 0.0; t_in = sp_in = x_px = t_out = sp_out = None; rsn = "eod_18h"
        for ts, b in win.iterrows():
            bo, bhi, blo = float(b["open"]), float(b["high"]), float(b["low"])
            bsp = float(b["spread"]) if (has_sp and np.isfinite(b["spread"]) and b["spread"] > 0) else None
            if pos == 0:
                if max_sp is not None and bsp is not None and bsp > max_sp:
                    continue
                if bhi >= bh:
                    pos = 1; e_px = max(bo, bh); sl_px = bl; tp_px = e_px + tp_mult * rng; t_in = ts; sp_in = bsp
                elif blo <= bl:
                    pos = -1; e_px = min(bo, bl); sl_px = bh; tp_px = e_px - tp_mult * rng; t_in = ts; sp_in = bsp
            else:
                if pos == 1:
                    if blo <= sl_px: x_px = sl_px; t_out = ts; sp_out = bsp; rsn = "sl"; break
                    if bhi >= tp_px: x_px = tp_px; t_out = ts; sp_out = bsp; rsn = "tp"; break
                else:
                    if bhi >= sl_px: x_px = sl_px; t_out = ts; sp_out = bsp; rsn = "sl"; break
                    if blo <= tp_px: x_px = tp_px; t_out = ts; sp_out = bsp; rsn = "tp"; break
        if pos != 0:
            if x_px is None:
                x_px = float(win["close"].iloc[-1]); t_out = win.index[-1]
                sp_out = float(win["spread"].iloc[-1]) if (has_sp and np.isfinite(win["spread"].iloc[-1]) and win["spread"].iloc[-1] > 0) else None
            ds = sess.strftime("%Y-%m-%d")
            if pm.request_signal_slot("XAUUSD", ds):
                lots, ru, er = pm.calculate_position_size("XAUUSD", e_px, sl_px, 0.01)
                res = eng.execute_trade("XAUUSD", pos, e_px, x_px, lots, t_in, t_out, rsn, sl_px, tp_px, sp_in, sp_out, risk_usd_override=ru)
                pm.log_trade_from_execution("XAUUSD", ds, res, er, ru)
    return pm.trades


# -------------------- 2. S002_Gotobi_UJ --------------------
def run_gotobi(uj_m1: pd.DataFrame, cm: float, mode: str = "both", max_sp_pips: float | None = None):
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False)
    pm = PositionManager(PositionManagerConfig("GOT87", 2, "backtester", BASE, max_trades_per_day_per_pair=2), eng)
    tk = uj_m1[uj_m1.index >= START].copy()
    tk.index = tk.index.tz_convert("Asia/Tokyo")
    tk["jdate"] = tk.index.date
    tk["mod"] = tk.index.hour * 60 + tk.index.minute
    gd = gotobi_days(2021, 2026)
    lot = 0.15
    for d, g in tk.groupby("jdate", sort=True):
        if d not in gd: continue
        b0 = g[g["mod"] == 180]; b1 = g[g["mod"] == 595]; b2 = g[g["mod"] == 630]
        if not (len(b0) and len(b1) and len(b2)): continue
        m0 = 0.5 * (float(b0["open"].iloc[0]) + float(b0["ask_open"].iloc[0]))
        m1 = 0.5 * (float(b1["open"].iloc[0]) + float(b1["ask_open"].iloc[0]))
        m2 = 0.5 * (float(b2["open"].iloc[0]) + float(b2["ask_open"].iloc[0]))
        sp0 = max(float(b0["ask_open"].iloc[0]) - float(b0["open"].iloc[0]), 0.0)
        sp1 = max(float(b1["ask_open"].iloc[0]) - float(b1["open"].iloc[0]), 0.0)
        sp2 = max(float(b2["ask_open"].iloc[0]) - float(b2["open"].iloc[0]), 0.0)
        t0, t1, t2 = b0.index[0].tz_convert("UTC"), b1.index[0].tz_convert("UTC"), b2.index[0].tz_convert("UTC")
        ds = d.isoformat()
        if mode in ("both", "long_only"):
            if max_sp_pips is None or sp0 * 100.0 <= max_sp_pips:
                r1 = eng.execute_trade("USDJPY", 1, m0, m1, lot, t0, t1, "gotobi_fix", None, None, sp0, sp1, risk_usd_override=100.0)
                pm.log_trade_from_execution("USDJPY", ds, r1, 0.0, 100.0)
        if mode in ("both", "short_only"):
            if max_sp_pips is None or sp1 * 100.0 <= max_sp_pips:
                r2 = eng.execute_trade("USDJPY", -1, m1, m2, lot, t1, t2, "gotobi_flat", None, None, sp1, sp2, risk_usd_override=100.0)
                pm.log_trade_from_execution("USDJPY", ds, r2, 0.0, 100.0)
    return pm.trades


# -------------------- 3. D90_7_Yen_FR --------------------
def run_yen_fr(
    uj_h1: pd.DataFrame, uj_m15: pd.DataFrame, cm: float,
    max_h: int = 960, close_before_roll: bool = False, max_per_day: int = 20,
    max_sp: float | None = None, skip_wed: bool = False,
):
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig("YFR87", 13, "backtester", BASE, max_trades_per_day_per_pair=max_per_day), eng)
    atr = _atr(uj_h1, 14).shift(1).to_numpy()
    h_o, h_h, h_l, h_c, h_ns = uj_h1["open"].to_numpy(), uj_h1["high"].to_numpy(), uj_h1["low"].to_numpy(), uj_h1["close"].to_numpy(), uj_h1.index.asi8
    ph, pl_arr = _causal_pivots(h_h, h_l, 8, 4)
    m_o, m_h, m_l, m_c = uj_m15["open"].to_numpy(), uj_m15["high"].to_numpy(), uj_m15["low"].to_numpy(), uj_m15["close"].to_numpy()
    m_sp = uj_m15["spread"].to_numpy() if "spread" in uj_m15.columns else None
    m_idx, m_ns = uj_m15.index, uj_m15.index.asi8
    # Precompute NY hour for rollover close (16:45 NY)
    m_ny = m_idx.tz_convert("America/New_York")
    m_ny_mod = (m_ny.hour * 60 + m_ny.minute).to_numpy()
    m_ny_day = m_ny.normalize().tz_localize(None).to_numpy()
    daily_count: dict[str, int] = {}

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

        ts_in = m_idx[ent_j]
        ds = ts_in.strftime("%Y-%m-%d")
        sp_in = _sp(m_sp, ent_j)
        if max_sp is not None and sp_in is not None and sp_in > max_sp:
            i += 1; continue
        if skip_wed and ts_in.tz_convert("America/New_York").weekday() == 2:
            i += 1; continue
        if daily_count.get(ds, 0) >= max_per_day:
            i += 1; continue

        sl = entry - dr * 6.0 * a
        cur_sl, armed, peak = sl, False, entry
        arm_px = entry + dr * 1.00 * a
        end_j = min(int(np.searchsorted(m_ns, m_ns[ent_j] + max_h * 3600 * 10**9, side="right")), len(m_o) - 1)
        x_j, x_px, rsn = end_j, float(m_c[end_j]), f"time_{max_h}h"
        ent_day = m_ny_day[ent_j]
        for k in range(ent_j, end_j + 1):
            if close_before_roll and k > ent_j:
                # Close at 16:45 NY before 17:00 NY swap rollover (or if crossed to next NY day)
                if m_ny_day[k] != ent_day or (m_ny_mod[k] >= 16 * 60 + 45 and m_ny_mod[ent_j] < 16 * 60 + 45):
                    x_px, rsn, x_j = float(m_o[k]), "pre_roll", k; break
            hit = eng.resolve_bar_exit(dr, float(m_o[k]), float(m_h[k]), float(m_l[k]), cur_sl, None)
            if hit is not None: x_px, rsn, x_j = hit[0], hit[1], k; break
            fav = float(m_h[k]) if dr == 1 else float(m_l[k])
            if dr * (fav - peak) > 0: peak = fav
            if not armed and dr * (fav - arm_px) >= 0:
                armed = True; be = entry + dr * 0.80 * a
                if dr * (be - cur_sl) > 0: cur_sl = be
            if armed:
                cand = peak - dr * 36.0 * a
                if dr * (cand - cur_sl) > 0: cur_sl = cand
        if dr == 1: active_hi = [(p, ci) for (p, ci) in active_hi if p != lvl]
        else: active_lo = [(p, ci) for (p, ci) in active_lo if p != lvl]
        ts_out = m_idx[x_j]
        if pm.request_signal_slot(f"USDJPY_{ts_in.strftime('%Y-%m-%d_%H_%M')}", ds):
            lots, ru, er = pm.calculate_position_size("USDJPY", entry, sl, 0.0012)
            res = eng.execute_trade("USDJPY", dr, entry, x_px, lots, ts_in, ts_out, rsn, sl, None, sp_in, risk_usd_override=ru)
            pm.log_trade_from_execution("USDJPY", ds, res, er, ru)
            daily_count[ds] = daily_count.get(ds, 0) + 1
        i += 1
    return pm.trades


# -------------------- 4. D90_3_Lon_BO --------------------
def run_lon_bo(uj_m15: pd.DataFrame, cm: float, min_rng: float = 0.12, max_sp: float | None = None, start_mod: int = 8 * 60, end_mod: int = 19 * 60):
    d1 = _resamp(uj_m15, 1440)
    d1_map = {k.normalize().tz_localize(None): float(v) for k, v in _atr(d1, 14).shift(1).items() if np.isfinite(v) and v > 0}
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False)
    pm = PositionManager(PositionManagerConfig("LBO87", 9, "backtester", BASE), eng)
    loc = uj_m15.copy()
    loc.index = loc.index.tz_convert("Europe/London")
    loc["day"] = loc.index.normalize().tz_localize(None)
    loc["mod"] = loc.index.hour * 60 + loc.index.minute
    for d, g in loc.groupby("day", sort=True):
        asia = g[(g["mod"] >= 0) & (g["mod"] < 8 * 60)]
        lon = g[(g["mod"] >= start_mod) & (g["mod"] < end_mod)]
        if len(asia) < 12 or len(lon) < 4: continue
        hi, lo = float(asia["high"].max()), float(asia["low"].min())
        rng = hi - lo; da = d1_map.get(d, 0.0)
        if not (min_rng <= rng <= 0.90) or da <= 0 or rng > 0.60 * da: continue
        trig, sl_px = hi + 0.15 * rng, hi - 0.50 * rng
        for pos_k, (ts_l, row) in enumerate(lon.iterrows()):
            if float(row["high"]) >= trig:
                sp_v = float(row["spread"]) if "spread" in row and np.isfinite(row["spread"]) and row["spread"] > 0 else None
                if max_sp is not None and sp_v is not None and sp_v > max_sp:
                    break
                entry = max(float(row["open"]), trig); t_in = ts_l.tz_convert("UTC")
                x_px, t_out, rsn = float(lon["close"].iloc[-1]), lon.index[-1].tz_convert("UTC"), "eod"
                for ts2, r2 in lon.iloc[pos_k:].iterrows():
                    hit = eng.resolve_bar_exit(1, float(r2["open"]), float(r2["high"]), float(r2["low"]), sl_px, None)
                    if hit is not None and ts2 > ts_l: x_px, rsn, t_out = hit[0], hit[1], ts2.tz_convert("UTC"); break
                if pm.request_signal_slot("USDJPY", d.strftime("%Y-%m-%d")):
                    lots, ru, er = pm.calculate_position_size("USDJPY", entry, sl_px, 0.01)
                    res = eng.execute_trade("USDJPY", 1, entry, x_px, lots, t_in, t_out, rsn, sl_px, None, sp_v, risk_usd_override=ru)
                    pm.log_trade_from_execution("USDJPY", d.strftime("%Y-%m-%d"), res, er, ru)
                break
    return pm.trades


# -------------------- 5. D90_1_Gold_BO --------------------
def run_gold_bo(
    au_m5: pd.DataFrame, cm: float, tfs=(30, 60, 240),
    close_before_roll: bool = False, max_hold_h: int | None = None,
    max_per_day: int = 6, max_sp: float | None = None, skip_wed: bool = False,
):
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig("GBO87", 7, "backtester", BASE, max_trades_per_day_per_pair=max_per_day), eng)
    daily_cnt: dict[str, int] = {}
    for tf in tfs:
        df = _resamp(au_m5, tf)
        a = _atr(df, 20).shift(1).to_numpy()
        mid = df["close"].rolling(20).mean().shift(1).to_numpy()
        sd = df["close"].rolling(20).std(ddof=1).shift(1).to_numpy()
        ub = mid + 3.2 * sd
        ema = df["close"].ewm(span=200, adjust=False).mean().shift(1).to_numpy()
        o, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
        sp = df["spread"].to_numpy() if "spread" in df.columns else None
        idxs = df.index
        ny_idx = idxs.tz_convert("America/New_York")
        ny_day = ny_idx.normalize().tz_localize(None).to_numpy()
        ny_mod = (ny_idx.hour * 60 + ny_idx.minute).to_numpy()
        max_b = 84 if max_hold_h is None else min(84, max(1, int(max_hold_h * 60 // tf)))
        i, n = 205, len(df)
        while i < n - 2:
            ai, u = float(a[i]), float(ub[i])
            if np.isfinite(ema[i]) and c[i] > float(ema[i]) and np.isfinite(ai) and ai > 0 and np.isfinite(u) and c[i] > u and c[i - 1] <= ub[i - 1]:
                ts_in = idxs[i + 1]
                ds = ts_in.strftime("%Y-%m-%d")
                sp_in = _sp(sp, i + 1)
                if (max_sp is not None and sp_in is not None and sp_in > max_sp) or (skip_wed and ny_idx[i + 1].weekday() == 2) or (daily_cnt.get(ds, 0) >= max_per_day):
                    i += 1; continue
                entry = float(o[i + 1]); sl = entry - 1.6 * ai
                cur_sl, peak = sl, entry
                x_idx = min(i + max_b, n - 1); x_px, rsn = float(c[x_idx]), f"time_{max_b}b"
                ent_day = ny_day[i + 1]
                for j in range(i + 1, min(i + max_b + 1, n)):
                    if close_before_roll and j > i + 1:
                        if ny_day[j] != ent_day or (ny_mod[j] >= 16 * 60 and ny_mod[i + 1] < 16 * 60):
                            x_px, rsn, x_idx = float(o[j]), "pre_roll", j; break
                    hit = eng.resolve_bar_exit(1, float(o[j]), float(h[j]), float(l[j]), cur_sl, None)
                    if hit is not None: x_px, rsn, x_idx = hit[0], hit[1], j; break
                    if tf == 30:
                        peak = max(peak, float(h[j]))
                        cur_sl = max(cur_sl, peak - 2.5 * ai)
                if pm.request_signal_slot(f"XAUUSD_{tf}", ds):
                    lots, ru, er = pm.calculate_position_size("XAUUSD", entry, sl, 0.01)
                    res = eng.execute_trade("XAUUSD", 1, entry, x_px, lots, ts_in, idxs[x_idx], rsn, sl, None, sp_in, risk_usd_override=ru)
                    pm.log_trade_from_execution(f"XAUUSD_{tf}", ds, res, er, ru)
                    daily_cnt[ds] = daily_cnt.get(ds, 0) + 1
                i = x_idx + 1
            else:
                i += 1
    return pm.trades


def main():
    print("Loading 2021-2026 bars (2018-2020 LOCKED)...")
    uj_m1 = load_bidask_concat("usdjpy_m1", tf_min=None)
    uj_m1 = uj_m1[uj_m1.index >= START].copy()
    uj_m15 = _resamp(uj_m1, 15)
    uj_h1 = _resamp(uj_m1, 60)
    au_m5 = load_bidask_concat("xauusd_m5")
    au_m5 = au_m5[au_m5.index >= START].copy()

    out = {"period": "2021-01-01..2026-07-16", "holdout_locked": "2018-2020"}

    print("\n[1. S014a_Gold_LBO] — baseline Fee/Gross = 97.6%")
    out["S014a_Gold_LBO"] = [
        _eval("BASE (rng>=1, TP=1.8)", run_s014a(au_m5, 1.0, 1.0, 1.8, None), run_s014a(au_m5, 2.0, 1.0, 1.8, None)),
        _eval("min_rng>=5.0", run_s014a(au_m5, 1.0, 5.0, 1.8, None), run_s014a(au_m5, 2.0, 5.0, 1.8, None)),
        _eval("min_rng>=8.0", run_s014a(au_m5, 1.0, 8.0, 1.8, None), run_s014a(au_m5, 2.0, 8.0, 1.8, None)),
        _eval("min_rng>=10.0", run_s014a(au_m5, 1.0, 10.0, 1.8, None), run_s014a(au_m5, 2.0, 10.0, 1.8, None)),
        _eval("TP=2.5 (rng>=5)", run_s014a(au_m5, 1.0, 5.0, 2.5, None), run_s014a(au_m5, 2.0, 5.0, 2.5, None)),
        _eval("TP=3.0 (rng>=8)", run_s014a(au_m5, 1.0, 8.0, 3.0, None), run_s014a(au_m5, 2.0, 8.0, 3.0, None)),
        _eval("sp<=0.40 (rng>=5)", run_s014a(au_m5, 1.0, 5.0, 1.8, 0.40), run_s014a(au_m5, 2.0, 5.0, 1.8, 0.40)),
    ]

    print("\n[2. S002_Gotobi_UJ] — baseline Fee/Gross = 70.9%")
    out["S002_Gotobi_UJ"] = [
        _eval("BASE (both legs)", run_gotobi(uj_m1, 1.0, "both", None), run_gotobi(uj_m1, 2.0, "both", None)),
        _eval("LONG only (03:00->09:55)", run_gotobi(uj_m1, 1.0, "long_only", None), run_gotobi(uj_m1, 2.0, "long_only", None)),
        _eval("SHORT only (09:55->10:30)", run_gotobi(uj_m1, 1.0, "short_only", None), run_gotobi(uj_m1, 2.0, "short_only", None)),
        _eval("both + sp<=0.6p", run_gotobi(uj_m1, 1.0, "both", 0.6), run_gotobi(uj_m1, 2.0, "both", 0.6)),
        _eval("both + sp<=0.4p", run_gotobi(uj_m1, 1.0, "both", 0.4), run_gotobi(uj_m1, 2.0, "both", 0.4)),
    ]

    print("\n[3. D90_7_Yen_FR] — baseline Fee/Gross = 45.5% (Swap = 40.9%)")
    out["D90_7_Yen_FR"] = [
        _eval("BASE (h=960, max20/d)", run_yen_fr(uj_h1, uj_m15, 1.0), run_yen_fr(uj_h1, uj_m15, 2.0)),
        _eval("CLOSE pre-rollover (0 swap)", run_yen_fr(uj_h1, uj_m15, 1.0, close_before_roll=True), run_yen_fr(uj_h1, uj_m15, 2.0, close_before_roll=True)),
        _eval("cap max_h=48h", run_yen_fr(uj_h1, uj_m15, 1.0, max_h=48), run_yen_fr(uj_h1, uj_m15, 2.0, max_h=48)),
        _eval("cap max_h=24h", run_yen_fr(uj_h1, uj_m15, 1.0, max_h=24), run_yen_fr(uj_h1, uj_m15, 2.0, max_h=24)),
        _eval("max 1 trade/day", run_yen_fr(uj_h1, uj_m15, 1.0, max_per_day=1), run_yen_fr(uj_h1, uj_m15, 2.0, max_per_day=1)),
        _eval("max 2 trades/day", run_yen_fr(uj_h1, uj_m15, 1.0, max_per_day=2), run_yen_fr(uj_h1, uj_m15, 2.0, max_per_day=2)),
        _eval("skip Wed (triple swap)", run_yen_fr(uj_h1, uj_m15, 1.0, skip_wed=True), run_yen_fr(uj_h1, uj_m15, 2.0, skip_wed=True)),
        _eval("sp<=0.008 (0.8p)", run_yen_fr(uj_h1, uj_m15, 1.0, max_sp=0.008), run_yen_fr(uj_h1, uj_m15, 2.0, max_sp=0.008)),
    ]

    print("\n[4. D90_3_Lon_BO] — baseline Fee/Gross = 45.2% (0 swap)")
    out["D90_3_Lon_BO"] = [
        _eval("BASE (rng>=0.12, 08-19)", run_lon_bo(uj_m15, 1.0, 0.12, None, 8*60, 19*60), run_lon_bo(uj_m15, 2.0, 0.12, None, 8*60, 19*60)),
        _eval("min_rng>=0.20", run_lon_bo(uj_m15, 1.0, 0.20, None, 8*60, 19*60), run_lon_bo(uj_m15, 2.0, 0.20, None, 8*60, 19*60)),
        _eval("min_rng>=0.25", run_lon_bo(uj_m15, 1.0, 0.25, None, 8*60, 19*60), run_lon_bo(uj_m15, 2.0, 0.25, None, 8*60, 19*60)),
        _eval("min_rng>=0.30", run_lon_bo(uj_m15, 1.0, 0.30, None, 8*60, 19*60), run_lon_bo(uj_m15, 2.0, 0.30, None, 8*60, 19*60)),
        _eval("sp<=0.008 (0.8p)", run_lon_bo(uj_m15, 1.0, 0.12, 0.008, 8*60, 19*60), run_lon_bo(uj_m15, 2.0, 0.12, 0.008, 8*60, 19*60)),
        _eval("rng>=0.25 + sp<=0.008", run_lon_bo(uj_m15, 1.0, 0.25, 0.008, 8*60, 19*60), run_lon_bo(uj_m15, 2.0, 0.25, 0.008, 8*60, 19*60)),
        _eval("entry 08:15-16:00", run_lon_bo(uj_m15, 1.0, 0.12, None, 8*60+15, 16*60), run_lon_bo(uj_m15, 2.0, 0.12, None, 8*60+15, 16*60)),
    ]

    print("\n[5. D90_1_Gold_BO] — baseline Fee/Gross = 39.1% (Spread 44%, Slip 28%, Swap 19%)")
    out["D90_1_Gold_BO"] = [
        _eval("BASE (3TF, 84b, swapON)", run_gold_bo(au_m5, 1.0), run_gold_bo(au_m5, 2.0)),
        _eval("CLOSE pre-rollover (0 swap)", run_gold_bo(au_m5, 1.0, close_before_roll=True), run_gold_bo(au_m5, 2.0, close_before_roll=True)),
        _eval("DROP M30 (H1+H4 only)", run_gold_bo(au_m5, 1.0, tfs=(60, 240)), run_gold_bo(au_m5, 2.0, tfs=(60, 240))),
        _eval("H1 ONLY", run_gold_bo(au_m5, 1.0, tfs=(60,)), run_gold_bo(au_m5, 2.0, tfs=(60,))),
        _eval("max 1 trade/day", run_gold_bo(au_m5, 1.0, max_per_day=1), run_gold_bo(au_m5, 2.0, max_per_day=1)),
        _eval("cap hold 48h", run_gold_bo(au_m5, 1.0, max_hold_h=48), run_gold_bo(au_m5, 2.0, max_hold_h=48)),
        _eval("sp<=0.45", run_gold_bo(au_m5, 1.0, max_sp=0.45), run_gold_bo(au_m5, 2.0, max_sp=0.45)),
        _eval("H1+H4 + sp<=0.45 + skipWed", run_gold_bo(au_m5, 1.0, tfs=(60, 240), max_sp=0.45, skip_wed=True), run_gold_bo(au_m5, 2.0, tfs=(60, 240), max_sp=0.45, skip_wed=True)),
    ]

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

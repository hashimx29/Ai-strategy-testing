"""W73: Strict DEV-ONLY (2021-01-01 .. 2023-12-31) All-Metric Replication Audit
for Day 90's 7 Strategies.

HARD DATA ISOLATION:
- DEV ONLY: 2021-01-01 .. 2023-12-31 UTC (3.00 years).
- VAL (2024-01-01 .. 2026-10-05) is NEVER loaded or touched.
- HOLDOUT (2018-01-01 .. 2020-12-31) is NEVER loaded or touched.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))

import BacktesterScripts.day90_replication_loader as d90
from engine.core_engine.execution_costs import ExecutionEngine
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from BacktesterScripts.retweak_frame_grounded_day90 import _atr
from BacktesterScripts.retweak_creator_frontrunner_and_book import _causal_pivots

DEV_START = pd.Timestamp("2021-01-01 00:00:00", tz="UTC")
DEV_END = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
DEV_YRS = 3.0
STARTING_EQ = 10000.0
OUT_JSON = REPO_ROOT / "reports" / "w73_day90_dev_only_all_metrics.json"

# Hard-seal VAL (>= 2024) AND HOLDOUT (< 2021)
_DEV_CACHE: dict[tuple[str, int], pd.DataFrame] = {}


def load_dev_only(sym: str, tf_min: int) -> pd.DataFrame:
    k = (sym.upper(), tf_min)
    if k not in _DEV_CACHE:
        df = d90.load_video_bars(sym, tf_min)
        dev = df.loc[(df.index >= DEV_START) & (df.index < DEV_END)].copy()
        assert dev.index.min() >= DEV_START and dev.index.max() < DEV_END, f"DEV guard violated: {sym} {tf_min}"
        _DEV_CACHE[k] = dev
    return _DEV_CACHE[k]


VIDEO_TARGETS = {
    "1_Gold_BO_3TF":   {"cal": 0.82, "pf": 1.33, "tr_yr": 185, "wr": 30.0, "wl": 3.07, "ret_yr": 221/5.76, "dd": 46.7},
    "2_Yen_BO_H1":     {"cal": 2.39, "pf": 1.84, "tr_yr":  40, "wr": 49.0, "wl": 1.89, "ret_yr":  62/5.76, "dd":  4.5},
    "3_London_BO_M15": {"cal": 0.92, "pf": None, "tr_yr": None,"wr": 45.0, "wl": None, "ret_yr": 108/5.76, "dd": 20.4},
    "4_NY_OpenMom_M5": {"cal": 3.32, "pf": 2.88, "tr_yr":  37, "wr": 70.0, "wl": 1.26, "ret_yr":  67/5.76, "dd":  3.5},
    "5_Nasdaq_Dip_D1": {"cal": None, "pf": 1.69, "tr_yr":  22, "wr": None, "wl": None, "ret_yr":  12/5.76, "dd": None},
    "6_Gold_FR_H1":    {"cal": 3.91, "pf": 1.98, "tr_yr": 682, "wr": 81.3, "wl": 0.46, "ret_yr": 178/5.76, "dd":  7.9},
    "7_Yen_FR_H1":     {"cal": 1.01, "pf": 1.49, "tr_yr": 609, "wr": 81.6, "wl": 0.35, "ret_yr":20.3/5.76, "dd": 3.48},
}


def eval_trades(label: str, trades, yrs: float = DEV_YRS, risk_scale: float = 1.0) -> dict:
    if not trades:
        return {"label": label, "n": 0, "tr_yr": 0, "ret_pct": 0, "ret_yr": 0, "dd_pct": 0, "cal": 0, "pf": 0, "wr": 0, "wl": 0}
    pnls = np.array([t.net_pnl_usd * risk_scale for t in trades], dtype=float)
    ts = pd.to_datetime([t.exit_time for t in trades], utc=True)
    order = np.argsort(ts)
    pnls = pnls[order]
    ts = ts[order]
    daily = pd.Series(pnls, index=ts.normalize()).groupby(level=0).sum()
    cum = daily.cumsum()
    dd = float((cum.cummax().clip(lower=0) - cum).max()) / STARTING_EQ * 100.0
    ret = float(pnls.sum()) / STARTING_EQ * 100.0
    ret_yr = ret / yrs
    cal = ret_yr / dd if dd > 0 else 0.0
    w = pnls[pnls > 0]
    l = pnls[pnls <= 0]
    wr = len(w) / len(pnls) * 100.0
    pf = float(w.sum() / abs(l.sum())) if len(l) and l.sum() != 0 else 999.0
    wl = float(w.mean() / abs(l.mean())) if len(w) and len(l) else 0.0
    return {
        "label": label, "n": len(pnls), "tr_yr": round(len(pnls) / yrs, 1),
        "ret_pct": round(ret, 1), "ret_yr": round(ret_yr, 1), "dd_pct": round(dd, 1),
        "cal": round(cal, 2), "pf": round(pf, 2), "wr": round(wr, 1), "wl": round(wl, 2),
    }


def run_fr_dev(sym: str, exec_tf: int, pl: int, pr: int, max_age: int, pre_atr: float, app_max: float, sl_atr: float, arm_atr: float, be_lock: float, trail_atr: float, max_h: int, mom_req: bool = True, risk_pct: float = 0.01) -> dict:
    h1 = load_dev_only(sym, 60)
    mt = load_dev_only(sym, exec_tf)
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"FR_{sym}", 12 if sym == "XAUUSD" else 13, "backtester", STARTING_EQ, max_trades_per_day_per_pair=20), eng)
    atr = _atr(h1, 14).shift(1).to_numpy()
    h_o, h_h, h_l, h_c, h_ns = h1["open"].to_numpy(), h1["high"].to_numpy(), h1["low"].to_numpy(), h1["close"].to_numpy(), h1.index.asi8
    ph, pl_arr = _causal_pivots(h_h, h_l, pl, pr)
    m_o, m_h, m_l, m_c = mt["open"].to_numpy(), mt["high"].to_numpy(), mt["low"].to_numpy(), mt["close"].to_numpy()
    m_sp = mt["spread"].to_numpy() if "spread" in mt.columns else None
    m_idx, m_ns = mt.index, mt.index.asi8

    active_hi, active_lo = [], []
    i, n = max(40, pl + pr + 2), len(h1)
    while i < n - 3:
        if np.isfinite(ph[i]): active_hi.append((float(ph[i]), i))
        if np.isfinite(pl_arr[i]): active_lo.append((float(pl_arr[i]), i))
        active_hi = [(p, ci) for (p, ci) in active_hi if (i - ci) <= max_age and h_h[i] < p]
        active_lo = [(p, ci) for (p, ci) in active_lo if (i - ci) <= max_age and h_l[i] > p]
        a = float(atr[i])
        if not (np.isfinite(a) and a > 0): i += 1; continue
        c_now, c_prev = float(h_c[i]), float(h_c[i - 1])
        hi_c = [(p - c_now, p) for (p, _) in active_hi if 0.05 * a <= (p - c_now) <= app_max * a]
        lo_c = [(c_now - p, p) for (p, _) in active_lo if 0.05 * a <= (c_now - p) <= app_max * a]
        dr, lvl, trig = 0, 0.0, 0.0
        ok_up = (c_now >= c_prev) if mom_req else True
        ok_dn = (c_now <= c_prev) if mom_req else True
        if hi_c and ok_up:
            _, lvl = min(hi_c, key=lambda x: x[0]); trig = lvl - pre_atr * a
            if h_h[i + 1] >= trig and h_o[i + 1] < lvl: dr = 1
        elif lo_c and ok_dn:
            _, lvl = min(lo_c, key=lambda x: x[0]); trig = lvl + pre_atr * a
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
        sl = entry - dr * sl_atr * a
        cur_sl, armed, peak = sl, False, entry
        arm_px = entry + dr * arm_atr * a
        end_j = min(int(np.searchsorted(m_ns, m_ns[ent_j] + max_h * 3600 * 10**9, side="right")), len(m_o) - 1)
        x_j, x_px, rsn = end_j, float(m_c[end_j]), f"time_{max_h}h"
        for k in range(ent_j, end_j + 1):
            hit = eng.resolve_bar_exit(dr, float(m_o[k]), float(m_h[k]), float(m_l[k]), cur_sl, None)
            if hit is not None: x_px, rsn, x_j = hit[0], hit[1], k; break
            fav = float(m_h[k]) if dr == 1 else float(m_l[k])
            if dr * (fav - peak) > 0: peak = fav
            if not armed and dr * (fav - arm_px) >= 0:
                armed = True
                be = entry + dr * be_lock * a
                if dr * (be - cur_sl) > 0: cur_sl = be
            if armed:
                cand = peak - dr * trail_atr * a
                if dr * (cand - cur_sl) > 0: cur_sl = cand
        if dr == 1: active_hi = [(p, ci) for (p, ci) in active_hi if p != lvl]
        else: active_lo = [(p, ci) for (p, ci) in active_lo if p != lvl]
        ts_in, ts_out = m_idx[ent_j], m_idx[x_j]
        if pm.request_signal_slot(f"{sym}_{ts_in.strftime('%Y-%m-%d_%H_%M')}", ts_in.strftime("%Y-%m-%d")):
            sp_v = float(m_sp[ent_j]) if m_sp is not None and np.isfinite(m_sp[ent_j]) and m_sp[ent_j] > 0 else None
            lots, ru, er = pm.calculate_position_size(sym, entry, sl, risk_pct)
            res = eng.execute_trade(sym, dr, entry, x_px, lots, ts_in, ts_out, rsn, sl, None, sp_v, risk_usd_override=ru)
            pm.log_trade_from_execution(sym, ts_in.strftime("%Y-%m-%d"), res, er, ru)
        i += 1
    return eval_trades(f"{sym}_p{pl}_{pr}_age{max_age}_pre{pre_atr}_app{app_max}_a{arm_atr}_l{be_lock}_m{int(mom_req)}", pm.trades)


def run_yen_bo_dev(bb_k: float, sl_atr: float, hold_h: int, risk_pct: float = 0.01) -> dict:
    h1 = load_dev_only("USDJPY", 60)
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(PositionManagerConfig("YenBO", 8, "backtester", STARTING_EQ), eng)
    c = h1["close"]
    mid = c.rolling(20).mean().shift(1).to_numpy()
    sd = c.rolling(20).std().shift(1).to_numpy()
    atr = _atr(h1, 14).shift(1).to_numpy()
    o, h, l, cl = h1["open"].to_numpy(), h1["high"].to_numpy(), h1["low"].to_numpy(), c.to_numpy()
    sp = h1["spread"].to_numpy() if "spread" in h1.columns else None
    idx = h1.index
    i, n = 30, len(h1)
    while i < n - hold_h - 2:
        a = float(atr[i]); m = float(mid[i]); s = float(sd[i])
        if not (np.isfinite(a) and a > 0 and np.isfinite(s) and s > 0): i += 1; continue
        up, dn = m + bb_k * s, m - bb_k * s
        dr = 1 if (cl[i] > up and cl[i - 1] <= up) else (-1 if (cl[i] < dn and cl[i - 1] >= dn) else 0)
        if dr == 0: i += 1; continue
        entry = float(o[i + 1]); sl = entry - dr * sl_atr * a
        x_j, x_px, rsn = i + 1 + hold_h, float(cl[i + 1 + hold_h]), f"time_{hold_h}h"
        for k in range(i + 1, i + 1 + hold_h + 1):
            hit = eng.resolve_bar_exit(dr, float(o[k]), float(h[k]), float(l[k]), sl, None)
            if hit is not None: x_px, rsn, x_j = hit[0], hit[1], k; break
        ts_in, ts_out = idx[i + 1], idx[x_j]
        if pm.request_signal_slot("USDJPY", ts_in.strftime("%Y-%m-%d")):
            sp_v = float(sp[i + 1]) if sp is not None and np.isfinite(sp[i + 1]) else None
            lots, ru, er = pm.calculate_position_size("USDJPY", entry, sl, risk_pct)
            res = eng.execute_trade("USDJPY", dr, entry, x_px, lots, ts_in, ts_out, rsn, sl, None, sp_v, risk_usd_override=ru)
            pm.log_trade_from_execution("USDJPY", ts_in.strftime("%Y-%m-%d"), res, er, ru)
        i = x_j + 1
    return eval_trades(f"YenBO_k{bb_k}_sl{sl_atr}_h{hold_h}_r{risk_pct*100:.1f}", pm.trades)


def run_dip_dev(drop_atr: float, hold_d: int = 6, sl_atr: float = 4.0) -> dict:
    m5 = load_dev_only("US100", 5)
    d1 = m5.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    d1 = d1[d1.index.weekday < 5]
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(PositionManagerConfig("Dip", 11, "backtester", STARTING_EQ), eng)
    atr = _atr(d1, 14).shift(1).to_numpy()
    o, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    idx = d1.index
    i, n = 20, len(d1)
    while i < n - hold_d - 2:
        a = float(atr[i])
        if not (np.isfinite(a) and a > 0): i += 1; continue
        if (c[i] - c[i - 1]) <= -drop_atr * a:
            entry = float(o[i + 1]); sl = entry - sl_atr * a
            x_j, x_px, rsn = i + 1 + hold_d, float(c[i + 1 + hold_d]), f"time_{hold_d}d"
            for k in range(i + 1, i + 1 + hold_d + 1):
                hit = eng.resolve_bar_exit(1, float(o[k]), float(h[k]), float(l[k]), sl, None)
                if hit is not None: x_px, rsn, x_j = hit[0], hit[1], k; break
            ts_in, ts_out = idx[i + 1], idx[x_j]
            if pm.request_signal_slot("US100", ts_in.strftime("%Y-%m-%d")):
                lots, ru, er = pm.calculate_position_size("US100", entry, sl, 0.01)
                res = eng.execute_trade("US100", 1, entry, x_px, lots, ts_in, ts_out, rsn, sl, None, None, risk_usd_override=ru)
                pm.log_trade_from_execution("US100", ts_in.strftime("%Y-%m-%d"), res, er, ru)
            i = x_j + 1
            continue
        i += 1
    return eval_trades(f"Dip_drop{drop_atr}_h{hold_d}_sl{sl_atr}", pm.trades)


def run_nyom_dev(z_lo=1.4, z_hi=2.8, body_min=0.65, ex_max=0.55, sl_or=0.8, be_arm=1.5, be_lock=0.3, tp_r=None) -> dict:
    m5 = load_dev_only("US100", 5)
    ny = m5.copy(); ny.index = ny.index.tz_convert("America/New_York")
    rth = ny.between_time("09:30", "15:55", inclusive="both").copy()
    rth["day"] = rth.index.normalize().tz_localize(None)
    rth["mod"] = rth.index.hour * 60 + rth.index.minute
    d1 = rth.groupby("day").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), n=("close", "count"))
    d1 = d1[d1["n"] >= 50]
    atr = _atr(d1, 14).shift(1)
    by_day = {d: g for d, g in rth.groupby("day", sort=True)}
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(PositionManagerConfig("NYOM", 10, "backtester", STARTING_EQ), eng)
    or_hist = []
    for d, row in d1.iterrows():
        a = float(atr.loc[d]) if pd.notna(atr.loc[d]) else np.nan
        bars = by_day[d]
        orb = bars[(bars["mod"] >= 570) & (bars["mod"] < 585)]
        after = bars[(bars["mod"] >= 585) & (bars["mod"] < 15 * 60 + 50)]
        if len(orb) < 3 or len(after) < 5: continue
        oh, ol = float(orb["high"].max()), float(orb["low"].min())
        oo, oc = float(orb["open"].iloc[0]), float(orb["close"].iloc[-1])
        orng = oh - ol
        if orng <= 1.0: continue
        z = (orng - np.mean(or_hist[-20:])) / max(np.std(or_hist[-20:]), 1e-6) if len(or_hist) >= 15 else 0.0
        or_hist.append(orng)
        if not np.isfinite(a) or a <= 0 or d.weekday() == 0: continue
        body = abs(oc - oo) / orng
        if not (z_lo <= z <= z_hi and body >= body_min and orng <= ex_max * a): continue
        dr = 1 if oc > oo else -1
        entry = float(after["open"].iloc[0])
        risk = sl_or * orng
        sl = entry - dr * risk
        cur_sl = sl
        tp = (entry + dr * tp_r * risk) if tp_r is not None else None
        armed = False
        x_px, rsn, x_ts = float(after["close"].iloc[-1]), "eod", after.index[-1].tz_convert("UTC")
        for ts_b, b in after.iterrows():
            bo, bh, bl = float(b["open"]), float(b["high"]), float(b["low"])
            hit = eng.resolve_bar_exit(dr, bo, bh, bl, cur_sl, tp)
            if hit is not None: x_px, rsn, x_ts = hit[0], hit[1], ts_b.tz_convert("UTC"); break
            fav = (bh - entry) if dr == 1 else (entry - bl)
            if not armed and be_arm is not None and fav >= be_arm * risk:
                armed = True
                be = entry + dr * be_lock * risk
                if dr * (be - cur_sl) > 0: cur_sl = be
        ts_in = after.index[0].tz_convert("UTC")
        if pm.request_signal_slot("US100", d.strftime("%Y-%m-%d")):
            lots, ru, er = pm.calculate_position_size("US100", entry, sl, 0.01)
            res = eng.execute_trade("US100", dr, entry, x_px, lots, ts_in, x_ts, rsn, sl, tp, None, risk_usd_override=ru)
            pm.log_trade_from_execution("US100", d.strftime("%Y-%m-%d"), res, er, ru)
    return eval_trades(f"NYOM_z{z_lo}-{z_hi}_b{body_min}_ex{ex_max}_sl{sl_or}_be{be_arm}/{be_lock}_tp{tp_r}", pm.trades)


def fmt_row(m: dict) -> str:
    return f"  {m['label']:<42} Tr/Yr={m['tr_yr']:>5.1f} | PF={m['pf']:>4.2f} | WR={m['wr']:>4.1f}% | W/L={m['wl']:>4.2f}x | Ret/Yr={m['ret_yr']:>+5.1f}% | DD={m['dd_pct']:>4.1f}% | Cal={m['cal']:>4.2f}"


def main():
    print("=== W73 STRICT DEV-ONLY (2021-2023, 3.00 yrs) — VAL & HOLDOUT SEALED ===\n")
    out = {}

    print("[6_Gold_FR_H1+M5] TARGET: Tr/Yr=682 | PF=1.98 | WR=81.3% | W/L=0.46x | Ret/Yr=+30.9% | DD=7.9% | Cal=3.91")
    g_res = []
    for pl, pr, age, pre, app, arm, lock, mom in [
        (13, 6, 200, 0.25, 1.5, 0.50, 0.30, True),   # W66 baseline
        (6, 3, 200, 0.25, 1.5, 0.50, 0.30, True),
        (5, 2, 200, 0.25, 1.5, 0.50, 0.30, True),
        (4, 2, 200, 0.25, 1.5, 0.50, 0.30, True),
        (3, 2, 200, 0.25, 2.5, 0.50, 0.30, True),
        (3, 2, 200, 0.25, 2.5, 0.50, 0.30, False),
        (4, 2, 120, 0.25, 2.5, 0.40, 0.20, False),
        (5, 2, 120, 0.25, 2.5, 0.50, 0.30, False),
        (5, 3, 200, 0.25, 2.5, 0.50, 0.30, False),
        (6, 3, 200, 0.25, 2.5, 0.45, 0.25, False),
    ]:
        m = run_fr_dev("XAUUSD", 5, pl, pr, age, pre, app, 6.0, arm, lock, 36.0, 960, mom_req=mom)
        print(fmt_row(m)); g_res.append(m)
    out["gold_fr"] = g_res

    print("\n[7_Yen_FR_H1+M15] TARGET: Tr/Yr=609 | PF=1.49 | WR=81.6% | W/L=0.35x | Ret/Yr=+3.5% | DD=3.48% | Cal=1.01 (video ~0.1% risk!)")
    y_res = []
    for pl, pr, age, pre, app, arm, lock, mom, rp in [
        (8, 4, 200, 0.25, 1.5, 1.00, 0.80, True, 0.01),    # W66 baseline (1% risk)
        (8, 4, 200, 0.25, 1.5, 1.00, 0.80, True, 0.0012),  # W66 at video ~0.12% risk
        (5, 2, 200, 0.25, 1.5, 1.00, 0.80, True, 0.0012),
        (4, 2, 200, 0.25, 2.0, 1.00, 0.80, True, 0.0012),
        (5, 2, 200, 0.25, 2.5, 0.80, 0.55, False, 0.0012),
        (6, 3, 200, 0.25, 2.5, 0.80, 0.55, False, 0.0012),
        (8, 4, 200, 0.25, 2.5, 0.80, 0.55, False, 0.0012),
    ]:
        m = run_fr_dev("USDJPY", 15, pl, pr, age, pre, app, 6.0, arm, lock, 36.0, 960, mom_req=mom, risk_pct=rp)
        print(fmt_row(m)); y_res.append(m)
    out["yen_fr"] = y_res

    print("\n[4_NY_OpenMom_M5] TARGET: Tr/Yr=37 | PF=2.88 | WR=70.0% | W/L=1.26x | Ret/Yr=+11.6% | DD=3.5% | Cal=3.32")
    n_res = []
    for zlo, zhi, bm, ex, sl_or, arm, lck, tp in [
        (1.4, 2.8, 0.65, 0.55, 0.8, 1.5, 0.3, None),   # W66 baseline
        (1.3, 2.8, 0.60, 0.60, 0.8, 1.0, 0.5, 2.0),
        (1.3, 2.8, 0.60, 0.60, 1.0, 1.0, 0.4, 1.5),
        (1.3, 2.8, 0.60, 0.60, 1.0, 0.8, 0.3, 1.5),
        (1.2, 2.8, 0.60, 0.60, 0.8, 0.8, 0.3, 1.8),
        (1.3, 3.0, 0.60, 0.65, 1.0, 1.2, 0.4, 1.8),
    ]:
        m = run_nyom_dev(zlo, zhi, bm, ex, sl_or, arm, lck, tp)
        print(fmt_row(m)); n_res.append(m)
    out["nyom"] = n_res

    print("\n[2_Yen_BO_H1] TARGET: Tr/Yr=40 | PF=1.84 | WR=49.0% | W/L=1.89x | Ret/Yr=+10.8% | DD=4.5% | Cal=2.39")
    yb_res = []
    for k, sl, h, rp in [
        (3.2, 2.5, 36, 0.01),
        (3.2, 2.5, 36, 0.006),
        (3.4, 2.5, 36, 0.006),
        (3.5, 2.5, 36, 0.006),
        (3.6, 2.5, 36, 0.006),
        (3.4, 2.5, 48, 0.006),
    ]:
        m = run_yen_bo_dev(k, sl, h, rp)
        print(fmt_row(m)); yb_res.append(m)
    out["yen_bo"] = yb_res

    print("\n[5_Nasdaq_Dip_D1] TARGET: Tr/Yr=22 | PF=1.69 | Ret/Yr=+2.1% | hold=6.0d")
    d_res = []
    for drp in [0.90, 0.80, 0.75, 0.70, 0.65]:
        m = run_dip_dev(drp, 6, 4.0)
        print(fmt_row(m)); d_res.append(m)
    out["dip"] = d_res

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

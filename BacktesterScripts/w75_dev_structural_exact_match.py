"""W75: Strict DEV-ONLY (2021-2023) Structural Exact-Match Exploration for Day 90's
7 Strategies:
  - 6_Gold_FR_H1+M5: test M30/M15 multi-TF swing pools, re-entry (keep level), and momentum/arm rules
  - 7_Yen_FR_H1+M15: same structural check at 0.12x video risk
  - 4_NY_OpenMom_M5: exact W62 _nyom_v2 sweep (z, body, sl, BE lock, TP)
  - 2_Yen_BO_H1:     exact W56 _yen_bo sweep (BB k, EMA filter, SL, hold) at 0.60x video risk
  - 5_Nasdaq_Dip_D1: exact W56 _dip sweep (drop threshold, hold)

HARD DATA ISOLATION: VAL (2024-2026) and HOLDOUT (2018-2020) are NEVER loaded.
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
STARTING_EQ = 10000.0
OUT_JSON = REPO_ROOT / "reports" / "w75_dev_structural_exact_match.json"

_CACHE: dict[tuple[str, int], pd.DataFrame] = {}


def load_dev(sym: str, tf: int) -> pd.DataFrame:
    k = (sym.upper(), tf)
    if k not in _CACHE:
        df = d90.load_video_bars(sym, tf)
        dev = df.loc[(df.index >= DEV_START) & (df.index < DEV_END)].copy()
        assert dev.index.min() >= DEV_START and dev.index.max() < DEV_END
        _CACHE[k] = dev
    return _CACHE[k]


def eval_tr(label: str, trades, yrs: float, scale: float = 1.0) -> dict:
    if not trades:
        return {"label": label, "tr_yr": 0, "pf": 0, "wr": 0, "wl": 0, "ret_yr": 0, "dd": 0, "cal": 0}
    pnls = np.array([t.net_pnl_usd * scale for t in trades], dtype=float)
    ts = pd.to_datetime([t.exit_time for t in trades], utc=True)
    order = np.argsort(ts)
    pnls, ts = pnls[order], ts[order]
    daily = pd.Series(pnls, index=ts.normalize()).groupby(level=0).sum()
    cum = daily.cumsum()
    dd = float((cum.cummax().clip(lower=0) - cum).max()) / STARTING_EQ * 100.0
    ret = float(pnls.sum()) / STARTING_EQ * 100.0
    ret_yr = ret / yrs
    cal = ret_yr / dd if dd > 0 else 0.0
    w, l = pnls[pnls > 0], pnls[pnls <= 0]
    pf = float(w.sum() / abs(l.sum())) if len(l) and l.sum() != 0 else 999.0
    wr = len(w) / len(pnls) * 100.0
    wl = float(w.mean() / abs(l.mean())) if len(w) and len(l) else 0.0
    return {
        "label": label, "tr_yr": round(len(pnls) / yrs, 1), "pf": round(pf, 2),
        "wr": round(wr, 1), "wl": round(wl, 2), "ret_yr": round(ret_yr, 1),
        "dd": round(dd, 1), "cal": round(cal, 2),
    }


def fmt(m: dict) -> str:
    return (
        f"  {m['label']:<42} Tr/Yr={m['tr_yr']:>5.1f} | PF={m['pf']:>4.2f} | "
        f"WR={m['wr']:>4.1f}% | W/L={m['wl']:>4.2f}x | Ret/Yr={m['ret_yr']:>+5.1f}% | "
        f"DD={m['dd']:>4.1f}% | Cal={m['cal']:>4.2f}"
    )


def run_fr_struct(
    sym: str, sig_tf: int, exec_tf: int, pl: int, pr: int, max_age: int,
    pre_atr: float, app_max: float, sl_atr: float, arm_atr: float, be_lock: float,
    trail_atr: float, max_h: int, delete_after_trade: bool = True,
    max_per_day: int = 20, risk_pct: float = 0.01, tag: str = "",
) -> dict:
    sig = load_dev(sym, sig_tf)
    mt = load_dev(sym, exec_tf)
    yrs = (sig.index.max() - sig.index.min()).days / 365.25
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"FR_{sym}", 12, "backtester", STARTING_EQ, max_trades_per_day_per_pair=max_per_day), eng)
    atr = _atr(sig, 14).shift(1).to_numpy()
    h_o, h_h, h_l, h_c, h_ns = sig["open"].to_numpy(), sig["high"].to_numpy(), sig["low"].to_numpy(), sig["close"].to_numpy(), sig.index.asi8
    ph, pl_arr = _causal_pivots(h_h, h_l, pl, pr)
    m_o, m_h, m_l, m_c = mt["open"].to_numpy(), mt["high"].to_numpy(), mt["low"].to_numpy(), mt["close"].to_numpy()
    m_sp = mt["spread"].to_numpy() if "spread" in mt.columns else None
    m_idx, m_ns = mt.index, mt.index.asi8
    sig_ns_step = sig_tf * 60 * 10**9

    active_hi, active_lo = [], []
    i, n = max(40, pl + pr + 2), len(sig)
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
        if hi_c and c_now >= c_prev:
            _, lvl = min(hi_c, key=lambda x: x[0]); trig = lvl - pre_atr * a
            if h_h[i + 1] >= trig and h_o[i + 1] < lvl: dr = 1
        elif lo_c and c_now <= c_prev:
            _, lvl = min(lo_c, key=lambda x: x[0]); trig = lvl + pre_atr * a
            if h_l[i + 1] <= trig and h_o[i + 1] > lvl: dr = -1
        if dr == 0: i += 1; continue
        t0 = h_ns[i + 1]
        j0 = int(np.searchsorted(m_ns, t0, side="left"))
        j1 = int(np.searchsorted(m_ns, t0 + sig_ns_step, side="left"))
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
        if delete_after_trade:
            if dr == 1: active_hi = [(p, ci) for (p, ci) in active_hi if p != lvl]
            else: active_lo = [(p, ci) for (p, ci) in active_lo if p != lvl]
        ts_in, ts_out = m_idx[ent_j], m_idx[x_j]
        if pm.request_signal_slot(f"{sym}_{ts_in.strftime('%Y-%m-%d_%H_%M')}", ts_in.strftime("%Y-%m-%d")):
            sp_v = float(m_sp[ent_j]) if m_sp is not None and np.isfinite(m_sp[ent_j]) and m_sp[ent_j] > 0 else None
            lots, ru, er = pm.calculate_position_size(sym, entry, sl, risk_pct)
            res = eng.execute_trade(sym, dr, entry, x_px, lots, ts_in, ts_out, rsn, sl, None, sp_v, risk_usd_override=ru)
            pm.log_trade_from_execution(sym, ts_in.strftime("%Y-%m-%d"), res, er, ru)
        i += 1
    return eval_tr(tag or f"{sym}_tf{sig_tf}_p{pl}_{pr}_del{int(delete_after_trade)}", pm.trades, yrs)


def run_nyom_sweep(z_lo=1.4, z_hi=2.8, body_min=0.65, ex_max=0.55, r_mult=0.8, be_arm=1.5, be_lock=0.3, tp_r=None, skip_mon=True) -> dict:
    df = load_dev("US100", 5)
    yrs = (df.index.max() - df.index.min()).days / 365.25
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=False)
    pm = PositionManager(PositionManagerConfig("NYOM", 10, "backtester", STARTING_EQ), eng)
    ny = df.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    ny["day"] = ny.index.normalize().tz_localize(None)
    ny["mod"] = ny.index.hour * 60 + ny.index.minute
    hist_or, day_rngs = [], []
    for d, g in ny.groupby("day", sort=True):
        sess = g[(g["mod"] >= 9 * 60 + 30) & (g["mod"] < 16 * 60)]
        if len(sess) < 20: continue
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
                day_ok = (pd.Timestamp(d).weekday() != 0) if skip_mon else True
                if day_ok and z_lo <= z <= z_hi and body >= body_min and atr_d > 0 and (op_r / atr_d <= ex_max):
                    dr = 1 if mv > 0 else -1
                    entry = float(rest["open"].iloc[0])
                    rdist = r_mult * op_r
                    if rdist > 0:
                        sl = entry - dr * rdist
                        cur_sl, armed = sl, False
                        tp = (entry + dr * tp_r * rdist) if tp_r is not None else None
                        t_in = rest.index[0].tz_convert("UTC")
                        x_px, t_out, rsn = float(rest["close"].iloc[-1]), rest.index[-1].tz_convert("UTC"), "eod"
                        for ts2, r2 in rest.iterrows():
                            hit = eng.resolve_bar_exit(dr, float(r2["open"]), float(r2["high"]), float(r2["low"]), cur_sl, tp)
                            if hit is not None: x_px, rsn, t_out = hit[0], hit[1], ts2.tz_convert("UTC"); break
                            if not armed and be_arm is not None:
                                fav = float(r2["high"]) if dr == 1 else float(r2["low"])
                                if dr * (fav - entry) >= be_arm * rdist:
                                    armed = True; cur_sl = entry + dr * be_lock * rdist
                        sp_v = float(rest["spread"].iloc[0]) if "spread" in rest.columns and np.isfinite(rest["spread"].iloc[0]) else None
                        if pm.request_signal_slot("US100", d.strftime("%Y-%m-%d")):
                            lots, ru, er = pm.calculate_position_size("US100", entry, sl, 0.01)
                            res = eng.execute_trade("US100", dr, entry, x_px, lots, t_in, t_out, rsn, sl, tp, sp_v, risk_usd_override=ru)
                            pm.log_trade_from_execution("US100", d.strftime("%Y-%m-%d"), res, er, ru)
            hist_or.append(abs(mv))
        day_rngs.append(rth_rng)
    return eval_tr(f"z{z_lo}-{z_hi}_b{body_min}_ex{ex_max}_r{r_mult}_be{be_arm}/{be_lock}_tp{tp_r}", pm.trades, yrs)


def run_yen_bo_sweep(bb_k=3.2, sl_atr=2.5, hold_h=36, ema_len=0, risk_pct=0.006) -> dict:
    df = load_dev("USDJPY", 60)
    yrs = (df.index.max() - df.index.min()).days / 365.25
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(PositionManagerConfig("YBO", 8, "backtester", STARTING_EQ), eng)
    a = _atr(df, 20).shift(1).to_numpy()
    mid = df["close"].rolling(20).mean().shift(1).to_numpy()
    sd = df["close"].rolling(20).std(ddof=1).shift(1).to_numpy()
    ub = mid + bb_k * sd
    ema = df["close"].ewm(span=ema_len, adjust=False).mean().shift(1).to_numpy() if ema_len > 0 else None
    o, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    i, n = max(30, ema_len + 2), len(df)
    while i < n - 2:
        ai, u = float(a[i]), float(ub[i])
        ema_ok = True if ema is None else (np.isfinite(ema[i]) and c[i] > ema[i])
        if ema_ok and np.isfinite(ai) and ai > 0 and np.isfinite(u) and c[i] > u and c[i - 1] <= ub[i - 1]:
            entry = float(o[i + 1]); sl = entry - sl_atr * ai
            x_idx = min(i + hold_h, n - 1); x_px, rsn = float(c[x_idx]), f"time_{hold_h}h"
            for j in range(i + 1, min(i + hold_h + 1, n)):
                hit = eng.resolve_bar_exit(1, float(o[j]), float(h[j]), float(l[j]), sl, None)
                if hit is not None: x_px, rsn, x_idx = hit[0], hit[1], j; break
            ts_in = idxs[i + 1]
            if pm.request_signal_slot("USDJPY", ts_in.strftime("%Y-%m-%d")):
                sp_v = float(sp[i + 1]) if sp is not None and np.isfinite(sp[i + 1]) and sp[i + 1] > 0 else None
                lots, ru, er = pm.calculate_position_size("USDJPY", entry, sl, risk_pct)
                res = eng.execute_trade("USDJPY", 1, entry, x_px, lots, ts_in, idxs[x_idx], rsn, sl, None, sp_v, risk_usd_override=ru)
                pm.log_trade_from_execution("USDJPY", ts_in.strftime("%Y-%m-%d"), res, er, ru)
            i = x_idx + 1
        else:
            i += 1
    return eval_tr(f"k{bb_k}_sl{sl_atr}_h{hold_h}_ema{ema_len}_r{risk_pct*100:.1f}", pm.trades, yrs)


def main():
    print("=== W75 STRICT DEV-ONLY (2021-2023) STRUCTURAL EXACT-MATCH ===\n")
    out = {}

    print("[6_Gold_FR] TARGET: Tr/Yr=682 | PF=1.98 | WR=81.3% | W/L=0.46x | Ret/Yr=+30.9% | DD=7.9% | Cal=3.91")
    g = [
        run_fr_struct("XAUUSD", 60, 5, 13, 6, 200, 0.25, 1.5, 6.0, 0.50, 0.30, 36.0, 960, True,  20, 0.01, "H1 p13_6 del=1 (W66)"),
        run_fr_struct("XAUUSD", 60, 5, 13, 6, 200, 0.25, 1.5, 6.0, 0.50, 0.30, 36.0, 960, False, 20, 0.01, "H1 p13_6 del=0 RE-ENTRY"),
        run_fr_struct("XAUUSD", 60, 5, 13, 6, 200, 0.25, 1.5, 6.0, 0.50, 0.30, 36.0, 960, False, 20, 0.005,"H1 p13_6 del=0 r=0.5%"),
        run_fr_struct("XAUUSD", 60, 5, 10, 5, 200, 0.25, 1.5, 6.0, 0.50, 0.30, 36.0, 960, False, 20, 0.005,"H1 p10_5 del=0 r=0.5%"),
        run_fr_struct("XAUUSD", 30, 5, 13, 6, 200, 0.25, 1.5, 6.0, 0.50, 0.30, 36.0, 960, True,  20, 0.01, "M30 p13_6 del=1"),
        run_fr_struct("XAUUSD", 30, 5, 13, 6, 200, 0.25, 1.5, 6.0, 0.50, 0.30, 36.0, 960, False, 20, 0.005,"M30 p13_6 del=0 r=0.5%"),
        run_fr_struct("XAUUSD", 15, 5, 13, 6, 200, 0.25, 1.5, 6.0, 0.50, 0.30, 36.0, 960, True,  20, 0.01, "M15 p13_6 del=1"),
    ]
    for m in g: print(fmt(m))
    out["gold_fr"] = g

    print("\n[7_Yen_FR] TARGET: Tr/Yr=609 | PF=1.49 | WR=81.6% | W/L=0.35x | Ret/Yr=+3.5% | DD=3.48% | Cal=1.01")
    y = [
        run_fr_struct("USDJPY", 60, 15, 8, 4, 200, 0.25, 1.5, 6.0, 1.00, 0.80, 36.0, 960, True,  20, 0.0012, "H1 p8_4 del=1 r=0.12% (W74)"),
        run_fr_struct("USDJPY", 60, 15, 8, 4, 200, 0.25, 1.5, 6.0, 1.00, 0.80, 36.0, 960, False, 20, 0.0012, "H1 p8_4 del=0 RE-ENTRY"),
        run_fr_struct("USDJPY", 60, 15, 10, 5, 200, 0.25, 1.5, 6.0, 1.00, 0.80, 36.0, 960, False, 20, 0.0012,"H1 p10_5 del=0 RE-ENTRY"),
        run_fr_struct("USDJPY", 60, 15, 13, 6, 200, 0.25, 1.5, 6.0, 1.00, 0.80, 36.0, 960, False, 20, 0.0012,"H1 p13_6 del=0 RE-ENTRY"),
        run_fr_struct("USDJPY", 30, 15, 13, 6, 200, 0.25, 1.5, 6.0, 1.00, 0.80, 36.0, 960, True,  20, 0.0012,"M30 p13_6 del=1 r=0.12%"),
    ]
    for m in y: print(fmt(m))
    out["yen_fr"] = y

    print("\n[4_NY_OpenMom] TARGET: Tr/Yr=37 | PF=2.88 | WR=70.0% | W/L=1.26x | Ret/Yr=+11.6% | DD=3.5% | Cal=3.32")
    nm = [
        run_nyom_sweep(1.4, 2.8, 0.65, 0.55, 0.8, 1.5, 0.3, None, True),
        run_nyom_sweep(1.2, 2.8, 0.60, 0.60, 0.8, 1.0, 0.4, 1.8, True),
        run_nyom_sweep(1.2, 2.8, 0.60, 0.60, 1.0, 1.0, 0.4, 1.5, True),
        run_nyom_sweep(1.2, 2.8, 0.60, 0.60, 1.0, 0.8, 0.3, 1.5, True),
        run_nyom_sweep(1.2, 2.8, 0.60, 0.60, 1.2, 0.8, 0.3, 1.5, True),
        run_nyom_sweep(1.1, 2.8, 0.60, 0.60, 1.0, 1.0, 0.5, 1.8, True),
        run_nyom_sweep(1.3, 2.8, 0.65, 0.60, 1.0, 1.0, 0.5, 1.5, True),
        run_nyom_sweep(1.2, 2.8, 0.65, 0.55, 0.8, 1.0, 0.5, None, False),
    ]
    for m in nm: print(fmt(m))
    out["nyom"] = nm

    print("\n[2_Yen_BO_H1] TARGET: Tr/Yr=40 | PF=1.84 | WR=49.0% | W/L=1.89x | Ret/Yr=+10.8% | DD=4.5% | Cal=2.39")
    yb = [
        run_yen_bo_sweep(3.2, 2.5, 36, 0,   0.006),
        run_yen_bo_sweep(3.4, 2.5, 36, 0,   0.006),
        run_yen_bo_sweep(3.6, 2.5, 36, 0,   0.006),
        run_yen_bo_sweep(3.8, 2.5, 36, 0,   0.006),
        run_yen_bo_sweep(3.2, 2.5, 36, 200, 0.006),
        run_yen_bo_sweep(3.4, 2.5, 36, 200, 0.006),
        run_yen_bo_sweep(3.4, 2.5, 36, 100, 0.006),
        run_yen_bo_sweep(3.6, 2.5, 36, 200, 0.006),
    ]
    for m in yb: print(fmt(m))
    out["yen_bo"] = yb

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

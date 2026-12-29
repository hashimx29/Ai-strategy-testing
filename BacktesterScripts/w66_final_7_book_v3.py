"""WAVE 66: Rebuilt Final 7-Strategy Day 90 Book v3 (with W63-W65 Shared Front-Runner Engine Upgrades) on 2021-2026 (1x Costs).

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
from BacktesterScripts.retweak_creator_frontrunner_and_book import _causal_pivots
from BacktesterScripts.w55_day90_full_7_book import STARTING_EQ, _metrics
from BacktesterScripts.w56_final_7_day90_book import _dip, _gold_bo, _lon_bo, _yen_bo
from BacktesterScripts.w62_final_7_book_v2 import _nyom_v2

OUT_JSON = REPO_ROOT / "reports" / "w66_final_7_book_v3.json"


def _fr_shared(sym: str, sid: int, exec_tf: int, pl: int, pr: int, max_age: int, pre_atr: float, sl_atr: float, arm_atr: float, be_lock: float, trail_atr: float, max_h: int) -> tuple[pd.Series, dict]:
    h1 = load_video_bars(sym, 60)
    mt = load_video_bars(sym, exec_tf)
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"FR66_{sym}", sid, "backtester", STARTING_EQ, max_trades_per_day_per_pair=20), eng)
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
    return _metrics(lbl, pm.trades, h1)


def main() -> None:
    ref = load_video_bars("XAUUSD", 60)
    yrs = (ref.index.max() - ref.index.min()).days / 365.25
    days = pd.date_range(ref.index.min().normalize(), ref.index.max().normalize(), freq="D", tz="UTC")

    s_list = {
        "1_Gold_BO_3TF": _gold_bo(days, yrs),
        "2_Yen_BO_H1": _yen_bo(),
        "3_London_BO_M15": _lon_bo(),
        "4_NY_OpenMom_M5": _nyom_v2(),
        "5_Nasdaq_Dip_D1": _dip(),
        "6_Gold_FR_H1+M5": _fr_shared("XAUUSD", 12, 5, 13, 6, 200, 0.25, 6.0, 0.50, 0.30, 36.0, 960),
        "7_Yen_FR_H1+M15": _fr_shared("USDJPY", 13, 15, 8, 4, 200, 0.25, 6.0, 1.00, 0.80, 36.0, 960),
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
    print("\n=== COMBINED 7-STRATEGY REPLICATED BOOK v3 (2021-2026, 1x COSTS, STATIC $10,000) ===")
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

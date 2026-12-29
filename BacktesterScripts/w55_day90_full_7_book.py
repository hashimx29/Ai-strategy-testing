"""WAVE 55: Full 7-Strategy Day 90 Replicated Book with Concurrent-Trade Cap Test on Front-Runners (#6 Gold, #7 Yen).

Strict HOLDOUT (2018-01-01 .. 2020-12-31) is NEVER loaded. 1x normal costs ALWAYS ON.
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
OUT_JSON = REPO_ROOT / "reports" / "w55_day90_full_7_book.json"


def _sp(arr, i: int) -> float | None:
    if arr is None:
        return None
    v = arr[i]
    return float(v) if np.isfinite(v) and v > 0 else None


def _metrics(label: str, tr: list, ref: pd.DataFrame) -> tuple[pd.Series, dict]:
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
    mid = pd.Timestamp("2024-01-01", tz="UTC")
    return s, {
        "label": label,
        "tr_yr": round(len(tr) / yrs, 1),
        "ret_pct": round(ret, 1),
        "dd_pct": round(dd, 1),
        "calmar": round(cal, 2),
        "pf": round(float(wins.sum()) / float(-losses.sum()), 2) if len(losses) and losses.sum() < 0 else 99.9,
        "wr": round(float((pnls > 0).mean() * 100) if len(pnls) else 0.0, 1),
        "wl": round(float(wins.mean() / (-losses.mean())), 2) if len(wins) and len(losses) else 0.0,
        "h1_ret": round(float(s[s.index < mid].sum()) / STARTING_EQ * 100.0, 1),
        "h2_ret": round(float(s[s.index >= mid].sum()) / STARTING_EQ * 100.0, 1),
    }


def run_fr_cap(sym: str, sid: int, exec_tf: int, pl: int, pr: int, sl_m: float, arm_m: float, be_m: float, trail_m: float, max_h: int, max_conc: int) -> tuple[pd.Series, dict]:
    h1 = load_video_bars(sym, 60)
    mt = load_video_bars(sym, exec_tf)
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"FR55_{sym}", sid, "backtester", STARTING_EQ, max_trades_per_day_per_pair=20), eng)
    atr = _atr(h1, 14).shift(1).to_numpy()
    h_o, h_h, h_l, h_c = h1["open"].to_numpy(), h1["high"].to_numpy(), h1["low"].to_numpy(), h1["close"].to_numpy()
    h_ns = h1.index.asi8
    ph, pl_arr = _causal_pivots(h_h, h_l, pl, pr)
    m_o, m_h, m_l, m_c = mt["open"].to_numpy(), mt["high"].to_numpy(), mt["low"].to_numpy(), mt["close"].to_numpy()
    m_sp = mt["spread"].to_numpy() if "spread" in mt.columns else None
    m_idx, m_ns = mt.index, mt.index.asi8

    active_hi, active_lo = [], []
    open_exits: list[int] = []  # asi8 exit timestamps of currently open trades
    i, n = 40, len(h1)
    while i < n - 3:
        if np.isfinite(ph[i]):
            active_hi.append((float(ph[i]), i))
        if np.isfinite(pl_arr[i]):
            active_lo.append((float(pl_arr[i]), i))
        active_hi = [(p, ci) for (p, ci) in active_hi if (i - ci) <= 120 and h_h[i] < p]
        active_lo = [(p, ci) for (p, ci) in active_lo if (i - ci) <= 120 and h_l[i] > p]

        now_ns = h_ns[i + 1]
        open_exits = [e for e in open_exits if e > now_ns]
        if max_conc > 0 and len(open_exits) >= max_conc:
            i += 1
            continue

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
            trig = lvl - 0.25 * a
            if h_h[i + 1] >= trig and h_o[i + 1] < lvl:
                dr = 1
        elif lo_c and c_now <= c_prev:
            _, lvl = min(lo_c, key=lambda x: x[0])
            trig = lvl + 0.25 * a
            if h_l[i + 1] <= trig and h_o[i + 1] > lvl:
                dr = -1
        if dr == 0:
            i += 1
            continue
        j0 = int(np.searchsorted(m_ns, now_ns, side="left"))
        j1 = int(np.searchsorted(m_ns, now_ns + 3600 * 10**9, side="left"))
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
        sl = entry - dr * sl_m * a
        cur_sl, armed, peak = sl, False, entry
        arm_px = entry + dr * arm_m * a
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
                be = entry + dr * be_m * a
                if dr * (be - cur_sl) > 0:
                    cur_sl = be
            if armed:
                cand = peak - dr * trail_m * a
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
            open_exits.append(int(m_ns[x_j]))
        i += 1
    return _metrics(f"{sym}_mc{max_conc}", pm.trades, h1)


def main() -> None:
    print("=== FRONT-RUNNER CONCURRENT CAP TEST ===")
    for sym, sid, tf, pl, pr, sl, am, bm, tm, mh in [
        ("XAUUSD", 12, 5, 4, 2, 6.0, 0.60, 0.40, 14.0, 720),
        ("USDJPY", 13, 15, 5, 3, 5.0, 1.00, 0.80, 14.0, 480),
    ]:
        for mc in (1, 2, 3, 5, 0):
            _, m = run_fr_cap(sym, sid, tf, pl, pr, sl, am, bm, tm, mh, mc)
            print(f"{m['label']:<14} Tr/Yr={m['tr_yr']:>5.1f} Ret={m['ret_pct']:>+7.1f}% DD={m['dd_pct']:>5.1f}% Cal={m['calmar']:>5.2f} PF={m['pf']:>4.2f} WR={m['wr']:>4.1f}% W/L={m['wl']:>4.2f} H1/H2={m['h1_ret']:>+5.0f}/{m['h2_ret']:>+5.0f}")


if __name__ == "__main__":
    main()

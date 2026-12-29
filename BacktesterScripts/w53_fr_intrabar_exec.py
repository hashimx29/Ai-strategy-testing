"""WAVE 53: Intra-bar M5/M15 execution for Front-Runners (#6 Gold, #7 Yen) matching MT5 '1-minute OHLC model',
plus final #4 NY OpenMom Calmar check.

Strict HOLDOUT (2018-2020) is NEVER loaded. 1x normal costs ALWAYS ON.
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
OUT_JSON = REPO_ROOT / "reports" / "w53_fr_intrabar_exec.json"


def run_fr_intrabar(
    sym: str,
    sid: int,
    exec_tf: int,
    piv_l: int,
    piv_r: int,
    pre_atr: float,
    sl_atr: float,
    arm_atr: float,
    be_lock_atr: float,
    trail_atr: float,
    max_h: int,
    app_min: float = 0.05,
    app_max: float = 1.5,
) -> dict:
    h1 = load_video_bars(sym, 60)
    mt = load_video_bars(sym, exec_tf)
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(
        PositionManagerConfig(f"FR53_{sym}", sid, "backtester", STARTING_EQ, max_trades_per_day_per_pair=20),
        eng,
    )
    atr = _atr(h1, 14).shift(1).to_numpy()
    h_o, h_h, h_l, h_c = h1["open"].to_numpy(), h1["high"].to_numpy(), h1["low"].to_numpy(), h1["close"].to_numpy()
    h_idx = h1.index
    ph, pl = _causal_pivots(h_h, h_l, piv_l, piv_r)

    m_o, m_h, m_l, m_c = mt["open"].to_numpy(), mt["high"].to_numpy(), mt["low"].to_numpy(), mt["close"].to_numpy()
    m_sp = mt["spread"].to_numpy() if "spread" in mt.columns else None
    m_idx = mt.index
    m_ns = m_idx.asi8
    h_ns = h_idx.asi8

    active_hi: list[tuple[float, int]] = []
    active_lo: list[tuple[float, int]] = []
    i, n = 40, len(h1)
    while i < n - 3:
        if np.isfinite(ph[i]):
            active_hi.append((float(ph[i]), i))
        if np.isfinite(pl[i]):
            active_lo.append((float(pl[i]), i))
        active_hi = [(p, ci) for (p, ci) in active_hi if (i - ci) <= 120 and h_h[i] < p]
        active_lo = [(p, ci) for (p, ci) in active_lo if (i - ci) <= 120 and h_l[i] > p]

        a = float(atr[i])
        if not (np.isfinite(a) and a > 0):
            i += 1
            continue
        c_now, c_prev = float(h_c[i]), float(h_c[i - 1])
        hi_c = [(p - c_now, p) for (p, _) in active_hi if app_min * a <= (p - c_now) <= app_max * a]
        lo_c = [(c_now - p, p) for (p, _) in active_lo if app_min * a <= (c_now - p) <= app_max * a]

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

        # Find exact M5/M15 entry bar inside H1 bar i+1
        t0 = h_ns[i + 1]
        t1 = t0 + 3600 * 10**9
        j0 = int(np.searchsorted(m_ns, t0, side="left"))
        j1 = int(np.searchsorted(m_ns, t1, side="left"))
        ent_j = -1
        entry = 0.0
        for j in range(j0, min(j1, len(m_o))):
            if dr == 1 and m_h[j] >= trig and m_o[j] < lvl:
                ent_j = j
                entry = max(float(m_o[j]), trig)
                break
            if dr == -1 and m_l[j] <= trig and m_o[j] > lvl:
                ent_j = j
                entry = min(float(m_o[j]), trig)
                break
        if ent_j < 0:
            i += 1
            continue

        sl = entry - dr * sl_atr * a
        cur_sl = sl
        armed = False
        peak = entry
        arm_px = entry + dr * arm_atr * a
        end_ns = m_ns[ent_j] + max_h * 3600 * 10**9
        end_j = int(np.searchsorted(m_ns, end_ns, side="right"))
        end_j = min(end_j, len(m_o) - 1)
        x_j = end_j
        x_px, rsn = float(m_c[end_j]), f"time_{max_h}h"
        for k in range(ent_j, end_j + 1):
            hit = eng.resolve_bar_exit(dr, float(m_o[k]), float(m_h[k]), float(m_l[k]), cur_sl, None)
            if hit is not None:
                x_px, rsn = hit
                x_j = k
                break
            fav = float(m_h[k]) if dr == 1 else float(m_l[k])
            if dr * (fav - peak) > 0:
                peak = fav
            if not armed and dr * (fav - arm_px) >= 0:
                armed = True
                be = entry + dr * be_lock_atr * a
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

        ts_in = m_idx[ent_j]
        ts_out = m_idx[x_j]
        if pm.request_signal_slot(f"{sym}_{ts_in.strftime('%Y-%m-%d_%H_%M')}", ts_in.strftime("%Y-%m-%d")):
            sp_v = float(m_sp[ent_j]) if m_sp is not None and np.isfinite(m_sp[ent_j]) and m_sp[ent_j] > 0 else None
            lots, ru, er = pm.calculate_position_size(sym, entry, sl, 0.01)
            res = eng.execute_trade(sym, dr, entry, x_px, lots, ts_in, ts_out, rsn, sl, None, sp_v, risk_usd_override=ru)
            pm.log_trade_from_execution(sym, ts_in.strftime("%Y-%m-%d"), res, er, ru)
        i += 1

    tr = pm.trades
    yrs = (h1.index.max() - h1.index.min()).days / 365.25
    days = pd.date_range(h1.index.min().normalize(), h1.index.max().normalize(), freq="D", tz="UTC")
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
    gpnls = np.array([float(t.gross_pnl_usd) for t in tr], dtype=float)
    wins, losses = pnls[pnls > 0], pnls[pnls <= 0]
    gw, gl = gpnls[gpnls > 0], gpnls[gpnls <= 0]
    mid = pd.Timestamp("2024-01-01", tz="UTC")
    return {
        "tr_yr": round(len(tr) / yrs, 1),
        "ret_pct": round(ret, 1),
        "dd_pct": round(dd, 1),
        "calmar": round(cal, 2),
        "pf": round(float(wins.sum()) / float(-losses.sum()), 2) if len(losses) and losses.sum() < 0 else 99.9,
        "g_pf": round(float(gw.sum()) / float(-gl.sum()), 2) if len(gl) and gl.sum() < 0 else 99.9,
        "wr": round(float((pnls > 0).mean() * 100) if len(pnls) else 0.0, 1),
        "g_wr": round(float((gpnls > 0).mean() * 100) if len(gpnls) else 0.0, 1),
        "wl": round(float(wins.mean() / (-losses.mean())), 2) if len(wins) and len(losses) else 0.0,
        "h1_ret": round(float(s[s.index < mid].sum()) / STARTING_EQ * 100.0, 1),
        "h2_ret": round(float(s[s.index >= mid].sum()) / STARTING_EQ * 100.0, 1),
    }


def main() -> None:
    tests = [
        ("XAU_M5_p42_sl5_a08_b045_t08", "XAUUSD", 12, 5, 4, 2, 0.25, 5.0, 0.80, 0.45, 0.80, 168),
        ("XAU_M5_p42_sl5_a06_b040_t05", "XAUUSD", 12, 5, 4, 2, 0.25, 5.0, 0.60, 0.40, 0.50, 168),
        ("XAU_M5_p42_sl6_a08_b050_t08", "XAUUSD", 12, 5, 4, 2, 0.25, 6.0, 0.80, 0.50, 0.80, 200),
        ("XAU_M5_p42_sl5_a10_b060_t10", "XAUUSD", 12, 5, 4, 2, 0.25, 5.0, 1.00, 0.60, 1.00, 200),
        ("UJ_M15_p53_sl5_a08_b045_t08", "USDJPY", 13, 15, 5, 3, 0.25, 5.0, 0.80, 0.45, 0.80, 168),
        ("UJ_M15_p53_sl6_a08_b050_t08", "USDJPY", 13, 15, 5, 3, 0.25, 6.0, 0.80, 0.50, 0.80, 200),
        ("UJ_M15_p53_sl5_a10_b060_t10", "USDJPY", 13, 15, 5, 3, 0.25, 5.0, 1.00, 0.60, 1.00, 200),
        ("UJ_M15_p42_sl5_a08_b045_t08", "USDJPY", 13, 15, 4, 2, 0.25, 5.0, 0.80, 0.45, 0.80, 168),
    ]
    rows = []
    print(f"{'Label':<30} {'Tr/Yr':>5} {'Ret%':>7} {'DD%':>5} {'Cal':>5} {'PF':>5} {'gPF':>5} {'WR%':>5} {'W/L':>5} {'H1/H2':>11}")
    for lbl, *args in tests:
        r = run_fr_intrabar(*args)
        r["label"] = lbl
        rows.append(r)
        print(f"{lbl:<30} {r['tr_yr']:>5.1f} {r['ret_pct']:>+7.1f} {r['dd_pct']:>5.1f} {r['calmar']:>5.2f} {r['pf']:>5.2f} {r['g_pf']:>5.2f} {r['wr']:>5.1f} {r['wl']:>5.2f} {r['h1_ret']:>+5.0f}/{r['h2_ret']:>+5.0f}")
    OUT_JSON.write_text(json.dumps(rows, indent=2))
    print(f"SAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

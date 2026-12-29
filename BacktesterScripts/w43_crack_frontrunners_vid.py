"""WAVE 43: Systematic Front-Runner Mechanic Test on Day 90 Video Period (2021-01-01 .. 2026-07-16) at 1x Costs.

Strict HOLDOUT (2018-2020) is NEVER loaded (enforced by day90_replication_loader).
Video targets:
  Gold FR (XAUUSD H1): Tr/Yr=682, WR=81.3% (L=80.7%, S=82.0%), PF=1.98, W/L=0.46x, MaxDD=-7.90%
  Yen  FR (USDJPY H1): Tr/Yr=609, WR=81.6% (L=87.0%, S=72.8%), PF=1.49, W/L=0.35x, MaxDD=-3.48%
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
from BacktesterScripts.day90_replication_loader import VID_DEV_START, VID_END, load_video_bars
from BacktesterScripts.retweak_frame_grounded_day90 import _atr
from BacktesterScripts.retweak_creator_frontrunner_and_book import _causal_pivots

STARTING_EQ = 10000.0
OUT_JSON = REPO_ROOT / "reports" / "w43_crack_frontrunners_vid.json"


def _run_fr(
    sym: str,
    sid: int,
    piv_l: int,
    piv_r: int,
    pre_atr: float,
    sl_atr: float,
    arm_mode: str,   # "swing" | "entry_p015" | "entry_p025" | "entry_p030"
    trail_atr: float,
    max_h: int,
    allow_overlap: bool,
    approach_min: float = 0.05,
    approach_max: float = 1.5,
    be_lock_atr: float = 0.12,
    use_m_bars: bool = False,
    cost_mult: float = 1.0,
) -> dict:
    df = load_video_bars(sym, 60)
    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=True)
    pm = PositionManager(
        PositionManagerConfig(f"FR43_{sym}", sid, "backtester", STARTING_EQ, max_trades_per_day_per_pair=20),
        eng,
    )
    atr = _atr(df, 14).shift(1).to_numpy()
    opens = df["open"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    ph, pl = _causal_pivots(highs, lows, piv_l, piv_r)

    active_hi: list[tuple[float, int]] = []
    active_lo: list[tuple[float, int]] = []
    i, n = 40, len(df)
    while i < n - 3:
        if np.isfinite(ph[i]):
            active_hi.append((float(ph[i]), i))
        if np.isfinite(pl[i]):
            active_lo.append((float(pl[i]), i))
        active_hi = [(p, ci) for (p, ci) in active_hi if (i - ci) <= 120 and highs[i] < p]
        active_lo = [(p, ci) for (p, ci) in active_lo if (i - ci) <= 120 and lows[i] > p]

        a = float(atr[i])
        if not (np.isfinite(a) and a > 0):
            i += 1
            continue
        c_now, c_prev = float(closes[i]), float(closes[i - 1])
        hi_c = [(p - c_now, p) for (p, _) in active_hi if approach_min * a <= (p - c_now) <= approach_max * a]
        lo_c = [(c_now - p, p) for (p, _) in active_lo if approach_min * a <= (c_now - p) <= approach_max * a]

        dr, lvl, entry = 0, 0.0, 0.0
        if hi_c and c_now >= c_prev:
            _, lvl = min(hi_c, key=lambda x: x[0])
            trig = lvl - pre_atr * a
            if highs[i + 1] >= trig and opens[i + 1] < lvl:
                dr, entry = 1, max(float(opens[i + 1]), trig)
        elif lo_c and c_now <= c_prev:
            _, lvl = min(lo_c, key=lambda x: x[0])
            trig = lvl + pre_atr * a
            if lows[i + 1] <= trig and opens[i + 1] > lvl:
                dr, entry = -1, min(float(opens[i + 1]), trig)

        if dr == 0:
            i += 1
            continue

        sl = entry - dr * sl_atr * a
        cur_sl = sl
        armed = False
        peak = entry
        arm_px = (
            lvl
            if arm_mode == "swing"
            else (entry + dr * float(arm_mode.split("_p")[1]) * a)
        )
        x_idx = min(i + max_h, n - 1)
        x_px, rsn = float(closes[x_idx]), f"time_{max_h}h"
        for j in range(i + 1, min(i + max_h + 1, n)):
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

        ts_in = idxs[i + 1]
        ts_out = idxs[x_idx]
        if pm.request_signal_slot(f"{sym}_{ts_in.strftime('%Y-%m-%d_%H_%M')}", ts_in.strftime("%Y-%m-%d")):
            sp_v = float(sp[i + 1]) if sp is not None and np.isfinite(sp[i + 1]) and sp[i + 1] > 0 else None
            lots, ru, er = pm.calculate_position_size(sym, entry, sl, 0.01)
            res = eng.execute_trade(sym, dr, entry, x_px, lots, ts_in, ts_out, rsn, sl, None, sp_v, risk_usd_override=ru)
            pm.log_trade_from_execution(sym, ts_in.strftime("%Y-%m-%d"), res, er, ru)

        i = (i + 1) if allow_overlap else (x_idx + 1)

    tr = pm.trades
    yrs = (df.index.max() - df.index.min()).days / 365.25
    pnls = np.array([float(t.net_pnl_usd) for t in tr], dtype=float)
    gpnls = np.array([float(t.gross_pnl_usd) for t in tr], dtype=float)
    wins, losses = pnls[pnls > 0], pnls[pnls <= 0]
    gw, gl = gpnls[gpnls > 0], gpnls[gpnls <= 0]
    days = pd.date_range(df.index.min().normalize(), df.index.max().normalize(), freq="D", tz="UTC")
    s = pd.Series(0.0, index=days)
    for t in tr:
        d = pd.Timestamp(t.exit_time).tz_convert("UTC").normalize()
        if d in s.index:
            s.loc[d] += float(t.net_pnl_usd)
    eq = s.cumsum()
    dd = float((eq.cummax().clip(lower=0) - eq).max()) / STARTING_EQ * 100.0
    l_tr = [t for t in tr if t.direction == 1]
    s_tr = [t for t in tr if t.direction == -1]
    return {
        "n": len(tr),
        "tr_yr": round(len(tr) / yrs, 1),
        "ret_pct": round(float(pnls.sum()) / STARTING_EQ * 100.0, 2),
        "pf": round(float(wins.sum()) / float(-losses.sum()), 2) if len(losses) and losses.sum() < 0 else 99.9,
        "g_pf": round(float(gw.sum()) / float(-gl.sum()), 2) if len(gl) and gl.sum() < 0 else 99.9,
        "dd_pct": round(dd, 2),
        "wr": round(float((pnls > 0).mean() * 100) if len(pnls) else 0.0, 1),
        "g_wr": round(float((gpnls > 0).mean() * 100) if len(gpnls) else 0.0, 1),
        "l_wr": round(float(np.mean([t.net_pnl_usd > 0 for t in l_tr]) * 100) if l_tr else 0.0, 1),
        "s_wr": round(float(np.mean([t.net_pnl_usd > 0 for t in s_tr]) * 100) if s_tr else 0.0, 1),
        "wl": round(float(wins.mean() / (-losses.mean())), 2) if len(wins) and len(losses) else 0.0,
    }


def main() -> None:
    tests = [
        # (label, sym, sid, piv_l, piv_r, pre, sl, arm_mode, trail, max_h, overlap)
        ("XAU_p32_sw_sl4_t03_ov", "XAUUSD", 12, 3, 2, 0.25, 4.0, "swing", 0.30, 72, True),
        ("XAU_p32_p025_sl4_t03_ov", "XAUUSD", 12, 3, 2, 0.30, 4.0, "entry_p025", 0.30, 72, True),
        ("XAU_p32_p030_sl4_t04_ov", "XAUUSD", 12, 3, 2, 0.30, 4.0, "entry_p030", 0.40, 72, True),
        ("XAU_p32_p025_sl5_t05_ov", "XAUUSD", 12, 3, 2, 0.25, 5.0, "entry_p025", 0.50, 72, True),
        ("XAU_p21_p025_sl4_t04_ov", "XAUUSD", 12, 2, 1, 0.25, 4.0, "entry_p025", 0.40, 48, True),
        ("XAU_p32_sw_sl4_t05_seq", "XAUUSD", 12, 3, 2, 0.25, 4.0, "swing", 0.50, 72, False),
        ("XAU_p32_p025_sl4_t05_seq", "XAUUSD", 12, 3, 2, 0.25, 4.0, "entry_p025", 0.50, 72, False),
        ("UJ_p32_sw_sl4_t03_ov", "USDJPY", 13, 3, 2, 0.25, 4.0, "swing", 0.30, 72, True),
        ("UJ_p32_p025_sl4_t03_ov", "USDJPY", 13, 3, 2, 0.30, 4.0, "entry_p025", 0.30, 72, True),
        ("UJ_p32_p030_sl4_t04_ov", "USDJPY", 13, 3, 2, 0.30, 4.0, "entry_p030", 0.40, 72, True),
        ("UJ_p32_p025_sl5_t05_ov", "USDJPY", 13, 3, 2, 0.25, 5.0, "entry_p025", 0.50, 72, True),
        ("UJ_p21_p025_sl4_t04_ov", "USDJPY", 13, 2, 1, 0.25, 4.0, "entry_p025", 0.40, 48, True),
        ("UJ_p32_p025_sl4_t05_seq", "USDJPY", 13, 3, 2, 0.25, 4.0, "entry_p025", 0.50, 72, False),
    ]
    rows = []
    print(f"{'Label':<26} {'Tr/Yr':>6} {'Ret%':>8} {'PF':>5} {'gPF':>5} {'DD%':>6} {'WR%':>5} {'gWR%':>5} {'L/S WR':>11} {'W/L':>5}")
    for lbl, sym, sid, pl, pr, pre, sl, am, trm, mh, ov in tests:
        r = _run_fr(sym, sid, pl, pr, pre, sl, am, trm, mh, ov)
        r["label"] = lbl
        rows.append(r)
        print(f"{lbl:<26} {r['tr_yr']:>6.1f} {r['ret_pct']:>+8.2f} {r['pf']:>5.2f} {r['g_pf']:>5.2f} {r['dd_pct']:>6.2f} {r['wr']:>5.1f} {r['g_wr']:>5.1f} {r['l_wr']:>4.1f}/{r['s_wr']:>4.1f} {r['wl']:>5.2f}")
    OUT_JSON.write_text(json.dumps({"period": "2021-01-01..2026-07-16", "holdout_sealed": "2018-2020", "rows": rows}, indent=2))
    print(f"SAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

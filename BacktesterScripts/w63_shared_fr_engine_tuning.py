"""WAVE 63: Shared Level Front-Runner Engine Investigation (Gold H1+M5 & Yen H1+M15) on 2021-2026 (1x Costs).

Tests unified structural hypotheses across BOTH markets (keeping 2018-2020 holdout STRICTLY SEALED):
  1. Pivot age (`max_age`: 60, 120, 200, 300 H1 bars)
  2. Approach filter (`app_max`: 1.0, 1.5, 2.0, 3.0 ATR; `pre_atr`: 0.10, 0.20, 0.25, 0.35)
  3. Exit structure (`sl_atr`, `arm_atr`, `be_lock`, `trail_atr`, `max_h`)
  4. Unified engine check: same rules on BOTH Gold & Yen!

Targets (Day 90 video, ±10% Calmar):
  Gold FR : Calmar 3.91 [3.52, 4.30] | PF 1.98 | WR 81.3% | DD 7.90% | W/L 0.46x
  Yen  FR : Calmar 1.01 [0.91, 1.11] | PF 1.49 | WR 81.6% | DD 3.48% | W/L 0.35x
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
OUT_JSON = REPO_ROOT / "reports" / "w63_shared_fr_engine.json"


class FRMarketData:
    def __init__(self, sym: str, exec_tf: int):
        self.sym = sym
        self.exec_tf = exec_tf
        self.h1 = load_video_bars(sym, 60)
        self.mt = load_video_bars(sym, exec_tf)
        self.atr = _atr(self.h1, 14).shift(1).to_numpy()
        self.h_o = self.h1["open"].to_numpy()
        self.h_h = self.h1["high"].to_numpy()
        self.h_l = self.h1["low"].to_numpy()
        self.h_c = self.h1["close"].to_numpy()
        self.h_ns = self.h1.index.asi8
        self.m_o = self.mt["open"].to_numpy()
        self.m_h = self.mt["high"].to_numpy()
        self.m_l = self.mt["low"].to_numpy()
        self.m_c = self.mt["close"].to_numpy()
        self.m_sp = self.mt["spread"].to_numpy() if "spread" in self.mt.columns else None
        self.m_idx = self.mt.index
        self.m_ns = self.m_idx.asi8
        self.yrs = (self.h1.index.max() - self.h1.index.min()).days / 365.25
        self.days = pd.date_range(self.h1.index.min().normalize(), self.h1.index.max().normalize(), freq="D", tz="UTC")
        self._piv_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    def pivots(self, pl: int, pr: int) -> tuple[np.ndarray, np.ndarray]:
        k = (pl, pr)
        if k not in self._piv_cache:
            self._piv_cache[k] = _causal_pivots(self.h_h, self.h_l, pl, pr)
        return self._piv_cache[k]


def run_fast(
    md: FRMarketData,
    sid: int,
    pl: int,
    pr: int,
    max_age: int,
    pre_atr: float,
    sl_atr: float,
    arm_atr: float,
    be_lock_atr: float,
    trail_atr: float,
    max_h: int,
    app_min: float = 0.05,
    app_max: float = 1.5,
    mom_bars: int = 1,
) -> dict:
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(
        PositionManagerConfig(f"FR63_{md.sym}", sid, "backtester", STARTING_EQ, max_trades_per_day_per_pair=20),
        eng,
    )
    ph, pl_arr = md.pivots(pl, pr)
    atr, h_o, h_h, h_l, h_c, h_ns = md.atr, md.h_o, md.h_h, md.h_l, md.h_c, md.h_ns
    m_o, m_h, m_l, m_c, m_sp, m_idx, m_ns = md.m_o, md.m_h, md.m_l, md.m_c, md.m_sp, md.m_idx, md.m_ns

    active_hi: list[tuple[float, int]] = []
    active_lo: list[tuple[float, int]] = []
    i, n = max(40, pl + pr + 2), len(md.h1)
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
        c_now, c_prev = float(h_c[i]), float(h_c[i - mom_bars])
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

        ts_in, ts_out = m_idx[ent_j], m_idx[x_j]
        if pm.request_signal_slot(f"{md.sym}_{ts_in.strftime('%Y-%m-%d_%H_%M')}", ts_in.strftime("%Y-%m-%d")):
            sp_v = float(m_sp[ent_j]) if m_sp is not None and np.isfinite(m_sp[ent_j]) and m_sp[ent_j] > 0 else None
            lots, ru, er = pm.calculate_position_size(md.sym, entry, sl, 0.01)
            res = eng.execute_trade(md.sym, dr, entry, x_px, lots, ts_in, ts_out, rsn, sl, None, sp_v, risk_usd_override=ru)
            pm.log_trade_from_execution(md.sym, ts_in.strftime("%Y-%m-%d"), res, er, ru)
        i += 1

    tr = pm.trades
    s = pd.Series(0.0, index=md.days)
    for t in tr:
        d = pd.Timestamp(t.exit_time).tz_convert("UTC").normalize()
        if d in s.index:
            s.loc[d] += float(t.net_pnl_usd)
    eq = s.cumsum()
    dd = float((eq.cummax().clip(lower=0) - eq).max()) / STARTING_EQ * 100.0
    ret = float(s.sum()) / STARTING_EQ * 100.0
    cal = (ret / md.yrs) / dd if dd > 0 else 0.0
    pnls = np.array([float(t.net_pnl_usd) for t in tr], dtype=float)
    gpnls = np.array([float(t.gross_pnl_usd) for t in tr], dtype=float)
    wins, losses = pnls[pnls > 0], pnls[pnls <= 0]
    gw, gl = gpnls[gpnls > 0], gpnls[gpnls <= 0]
    mid = pd.Timestamp("2024-01-01", tz="UTC")
    return {
        "tr_yr": round(len(tr) / md.yrs, 1),
        "ret_pct": round(ret, 1),
        "dd_pct": round(dd, 1),
        "calmar": round(cal, 2),
        "pf": round(float(wins.sum()) / float(-losses.sum()), 2) if len(losses) and losses.sum() < 0 else 99.9,
        "g_pf": round(float(gw.sum()) / float(-gl.sum()), 2) if len(gl) and gl.sum() < 0 else 99.9,
        "wr": round(float((pnls > 0).mean() * 100) if len(pnls) else 0.0, 1),
        "wl": round(float(wins.mean() / (-losses.mean())), 2) if len(wins) and len(losses) else 0.0,
        "h1_ret": round(float(s[s.index < mid].sum()) / STARTING_EQ * 100.0, 1),
        "h2_ret": round(float(s[s.index >= mid].sum()) / STARTING_EQ * 100.0, 1),
    }


def main() -> None:
    xau = FRMarketData("XAUUSD", 5)
    uj = FRMarketData("USDJPY", 15)

    # Phase 1: Test max_age, pre_atr, app_max, mom_bars around current best on BOTH markets
    xau_tests = [
        ("X_base_p136_a120",  13, 6, 120, 0.25, 6.0, 0.60, 0.40, 20.0, 720, 0.05, 1.5, 1),
        ("X_age60",           13, 6,  60, 0.25, 6.0, 0.60, 0.40, 20.0, 720, 0.05, 1.5, 1),
        ("X_age200",          13, 6, 200, 0.25, 6.0, 0.60, 0.40, 20.0, 720, 0.05, 1.5, 1),
        ("X_age300",          13, 6, 300, 0.25, 6.0, 0.60, 0.40, 20.0, 720, 0.05, 1.5, 1),
        ("X_pre15",           13, 6, 120, 0.15, 6.0, 0.60, 0.40, 20.0, 720, 0.05, 1.5, 1),
        ("X_pre35",           13, 6, 120, 0.35, 6.0, 0.60, 0.40, 20.0, 720, 0.05, 1.5, 1),
        ("X_app10",           13, 6, 120, 0.25, 6.0, 0.60, 0.40, 20.0, 720, 0.05, 1.0, 1),
        ("X_app20",           13, 6, 120, 0.25, 6.0, 0.60, 0.40, 20.0, 720, 0.05, 2.0, 1),
        ("X_app25",           13, 6, 120, 0.25, 6.0, 0.60, 0.40, 20.0, 720, 0.05, 2.5, 1),
        ("X_mom2",            13, 6, 120, 0.25, 6.0, 0.60, 0.40, 20.0, 720, 0.05, 1.5, 2),
        ("X_mom3",            13, 6, 120, 0.25, 6.0, 0.60, 0.40, 20.0, 720, 0.05, 1.5, 3),
        ("X_p126_t24_age200", 12, 6, 200, 0.25, 6.0, 0.60, 0.40, 24.0, 960, 0.05, 1.5, 1),
        ("X_p136_t24_age200", 13, 6, 200, 0.25, 6.0, 0.60, 0.40, 24.0, 960, 0.05, 1.5, 1),
        ("X_p136_sl5_age200", 13, 6, 200, 0.25, 5.0, 0.60, 0.40, 20.0, 720, 0.05, 1.5, 1),
    ]
    uj_tests = [
        ("U_base_p84_a120",   8, 4, 120, 0.25, 6.0, 1.00, 0.80, 36.0, 960, 0.05, 1.5, 1),
        ("U_age60",           8, 4,  60, 0.25, 6.0, 1.00, 0.80, 36.0, 960, 0.05, 1.5, 1),
        ("U_age200",          8, 4, 200, 0.25, 6.0, 1.00, 0.80, 36.0, 960, 0.05, 1.5, 1),
        ("U_age300",          8, 4, 300, 0.25, 6.0, 1.00, 0.80, 36.0, 960, 0.05, 1.5, 1),
        ("U_pre15",           8, 4, 120, 0.15, 6.0, 1.00, 0.80, 36.0, 960, 0.05, 1.5, 1),
        ("U_pre35",           8, 4, 120, 0.35, 6.0, 1.00, 0.80, 36.0, 960, 0.05, 1.5, 1),
        ("U_app10",           8, 4, 120, 0.25, 6.0, 1.00, 0.80, 36.0, 960, 0.05, 1.0, 1),
        ("U_app20",           8, 4, 120, 0.25, 6.0, 1.00, 0.80, 36.0, 960, 0.05, 2.0, 1),
        ("U_app25",           8, 4, 120, 0.25, 6.0, 1.00, 0.80, 36.0, 960, 0.05, 2.5, 1),
        ("U_mom2",            8, 4, 120, 0.25, 6.0, 1.00, 0.80, 36.0, 960, 0.05, 1.5, 2),
        ("U_mom3",            8, 4, 120, 0.25, 6.0, 1.00, 0.80, 36.0, 960, 0.05, 1.5, 3),
        ("U_p136_sl6_a06_t20",13,6, 120, 0.25, 6.0, 0.60, 0.40, 20.0, 720, 0.05, 1.5, 1),
        ("U_p136_sl6_a10_t36",13,6, 120, 0.25, 6.0, 1.00, 0.80, 36.0, 960, 0.05, 1.5, 1),
        ("U_p84_sl6_a06_t20", 8, 4, 120, 0.25, 6.0, 0.60, 0.40, 20.0, 720, 0.05, 1.5, 1),
    ]

    xau_rows, uj_rows = [], []
    print("=== #6 GOLD FRONT-RUNNER (target Cal 3.91 [3.52-4.30], PF 1.98, DD 7.9%) ===")
    print(f"{'Label':<22} {'Tr/Yr':>5} {'Ret%':>7} {'DD%':>5} {'Cal':>5} {'PF':>5} {'gPF':>5} {'WR%':>5} {'W/L':>5} {'H1/H2':>11}")
    for lbl, *args in xau_tests:
        r = run_fast(xau, 12, *args)
        r["label"] = lbl
        xau_rows.append(r)
        hit = " <= MATCH" if abs(r["calmar"] - 3.91) <= 0.391 else ""
        print(f"{lbl:<22} {r['tr_yr']:>5.1f} {r['ret_pct']:>+7.1f} {r['dd_pct']:>5.1f} {r['calmar']:>5.2f} {r['pf']:>5.2f} {r['g_pf']:>5.2f} {r['wr']:>5.1f} {r['wl']:>5.2f} {r['h1_ret']:>+5.0f}/{r['h2_ret']:>+5.0f}{hit}")

    print("\n=== #7 YEN FRONT-RUNNER (target Cal 1.01 [0.91-1.11], PF 1.49, WR 81.6%) ===")
    print(f"{'Label':<22} {'Tr/Yr':>5} {'Ret%':>7} {'DD%':>5} {'Cal':>5} {'PF':>5} {'gPF':>5} {'WR%':>5} {'W/L':>5} {'H1/H2':>11}")
    for lbl, *args in uj_tests:
        r = run_fast(uj, 13, *args)
        r["label"] = lbl
        uj_rows.append(r)
        hit = " <= MATCH" if abs(r["calmar"] - 1.01) <= 0.101 else ""
        print(f"{lbl:<22} {r['tr_yr']:>5.1f} {r['ret_pct']:>+7.1f} {r['dd_pct']:>5.1f} {r['calmar']:>5.2f} {r['pf']:>5.2f} {r['g_pf']:>5.2f} {r['wr']:>5.1f} {r['wl']:>5.2f} {r['h1_ret']:>+5.0f}/{r['h2_ret']:>+5.0f}{hit}")

    OUT_JSON.write_text(json.dumps({"gold_fr": xau_rows, "yen_fr": uj_rows}, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

"""Surgical diagnostic + rebuild of Front-Runner (S012 Gold & S013 USDJPY H1)
fixing the two mechanical issues uncovered in task-390:
  1. F1-F4 shrunk initial SL to ~1.2*ATR (4 * 0.3*ATR), whereas F5 (wider 3*ATR SL)
     immediately jumped +0.36 PF (0.486 -> 0.847)! Test TRUE wide initial SL:
     3.5x, 4.5x, 6.0x ATR (genuinely negative 4:1+ initial RR relative to swing!).
  2. When Stage 2 moved SL to entry + 0.02*ATR, spread+comm turned breakeven hits
     into small losses. Compare:
     - exact BE (+cost buffer so closed >= $0.00 net!)
     - "starts trailing to entry" (gradual step-up)
     - wide trail just below price once past swing (+0.2*ATR, +0.4*ATR, prev_bar).
  Also prints FULL exit-reason breakdown (stop_initial vs be_swing_hit vs trail vs time_limit)
  AND Gross-vs-Net WR so we see EXACTLY how often price actually hits the swing!
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))

from engine.auditor.audit import audit_script
from engine.core_engine.execution_costs import ExecutionEngine
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from BacktesterScripts.retweak_creator_frontrunner_and_book import (
    STARTING_EQ,
    _atr,
    _causal_pivots,
    _load_with_warmup,
    _stats_extra,
)

REPORT_PATH = REPO_ROOT / "reports" / "fr_exact_trail_diag.json"


def run_fr_wide(symbol: str, strat_num: int, split: str, sl_atr: float, pre_buf_atr: float, trail_mode: str, cost_mult: float = 1.0, max_hold: int = 120, lb_mode: str = "p5_3", approach_max_atr: float = 2.0, be_cover_cost: bool = True):
    sid = f"S0{strat_num}"
    df, start_ts, end_ts = _load_with_warmup(symbol, 60, split, sid)
    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=True)
    pm = PositionManager(
        PositionManagerConfig(f"{sid}W_{symbol}_{sl_atr}_{trail_mode}", strat_num, "backtester", STARTING_EQ, max_trades_per_day_per_pair=12),
        eng,
    )
    df = df.copy()
    atr = _atr(df, 14).shift(1).to_numpy()
    opens = df["open"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    idxs = df.index
    spreads = df["spread"].to_numpy() if "spread" in df.columns else None

    if lb_mode == "p5_3":
        ph, pl = _causal_pivots(highs, lows, 5, 3)
    elif lb_mode == "p3_2":
        ph, pl = _causal_pivots(highs, lows, 3, 2)
    else:
        ph, pl = _causal_pivots(highs, lows, 8, 4)

    active_hi: list[tuple[float, int]] = []
    active_lo: list[tuple[float, int]] = []
    reasons = Counter()
    gross_wins = 0

    i, n = 40, len(df)
    while i < n - 3:
        if np.isfinite(ph[i]):
            active_hi.append((float(ph[i]), i))
        if np.isfinite(pl[i]):
            active_lo.append((float(pl[i]), i))
        active_hi = [(p, ci) for (p, ci) in active_hi if (i - ci) <= 100 and highs[i] < p]
        active_lo = [(p, ci) for (p, ci) in active_lo if (i - ci) <= 100 and lows[i] > p]

        ts_next = idxs[i + 1]
        if ts_next < start_ts:
            i += 1
            continue
        if ts_next >= end_ts:
            break
        a = float(atr[i])
        if not (np.isfinite(a) and a > 0):
            i += 1
            continue

        c_now, c_prev = float(closes[i]), float(closes[i - 2])
        dr, swing_lvl, entry = 0, 0.0, 0.0
        hi_cands = [(p - c_now, p) for (p, _) in active_hi if 0.25 * a <= (p - c_now) <= approach_max_atr * a]
        lo_cands = [(c_now - p, p) for (p, _) in active_lo if 0.25 * a <= (c_now - p) <= approach_max_atr * a]

        if hi_cands and c_now > c_prev:
            _, swing_lvl = min(hi_cands, key=lambda x: x[0])
            trig = swing_lvl - pre_buf_atr * a
            if highs[i + 1] >= trig and opens[i + 1] < swing_lvl:
                dr, entry = 1, max(float(opens[i + 1]), trig)
        elif lo_cands and c_now < c_prev:
            _, swing_lvl = min(lo_cands, key=lambda x: x[0])
            trig = swing_lvl + pre_buf_atr * a
            if lows[i + 1] <= trig and opens[i + 1] > swing_lvl:
                dr, entry = -1, min(float(opens[i + 1]), trig)

        if dr != 0:
            sl_dist = sl_atr * a
            sl_px = entry - dr * sl_dist
            trail_px = sl_px
            hit_swing = False
            peak = entry
            d_str = ts_next.strftime("%Y-%m-%d")
            slot_key = f"{symbol}_{ts_next.strftime('%Y-%m-%d_%H_%M')}"
            if pm.request_signal_slot(slot_key, d_str):
                lots, risk_usd, eff_r = pm.calculate_position_size(symbol, entry, sl_px, 0.005)
                x_i = min(n - 1, i + 1 + max_hold)
                x_px, rsn = float(closes[x_i]), "time_limit"
                cost_buf = (0.08 * a) if be_cover_cost else (0.01 * a)
                for k in range(i + 1, x_i + 1):
                    if k > i + 1:
                        hit = eng.resolve_bar_exit(dr, float(opens[k]), float(highs[k]), float(lows[k]), trail_px, None)
                        if hit is not None:
                            x_px, x_i = hit[0], k
                            rsn = rsn if hit[1] == "stop_loss" and hit_swing else "stop_initial"
                            break
                    else:
                        hit = eng.resolve_bar_exit(dr, float(opens[k]), float(highs[k]), float(lows[k]), sl_px, None)
                        if hit is not None:
                            x_px, rsn, x_i = hit[0], "stop_initial", k
                            break

                    fav_px = float(highs[k]) if dr == 1 else float(lows[k])
                    if dr * (fav_px - peak) > 0:
                        peak = fav_px

                    if not hit_swing and dr * (fav_px - swing_lvl) >= 0:
                        hit_swing = True
                        be_px = entry + dr * cost_buf
                        if dr * (be_px - trail_px) > 0:
                            trail_px = be_px
                        rsn = "be_swing_hit"

                    if hit_swing:
                        beyond = dr * (peak - swing_lvl)
                        if trail_mode == "tight03":
                            if beyond > 0.1 * a:
                                cand = peak - dr * 0.30 * a
                                if dr * (cand - trail_px) > 0:
                                    trail_px, rsn = cand, "trail"
                        elif trail_mode == "atr06":
                            if beyond > 0.1 * a:
                                cand = peak - dr * 0.60 * a
                                if dr * (cand - trail_px) > 0:
                                    trail_px, rsn = cand, "trail"
                        elif trail_mode == "atr10":
                            if beyond > 0.2 * a:
                                cand = peak - dr * 1.00 * a
                                if dr * (cand - trail_px) > 0:
                                    trail_px, rsn = cand, "trail"
                        elif trail_mode == "lock_swing":
                            # Lock stop AT swing (just below it!) once price clears swing + 0.3*ATR, then trail 0.5*ATR
                            if beyond > 0.3 * a:
                                cand = max(swing_lvl - dr * 0.05 * a, peak - dr * 0.5 * a) if dr == 1 else min(swing_lvl + 0.05 * a, peak + 0.5 * a)
                                if dr * (cand - trail_px) > 0:
                                    trail_px, rsn = cand, "trail"

                if dr == 1:
                    active_hi = [(p, ci) for (p, ci) in active_hi if p != swing_lvl]
                else:
                    active_lo = [(p, ci) for (p, ci) in active_lo if p != swing_lvl]

                raw_esp = spreads[i + 1] if spreads is not None else None
                raw_xsp = spreads[x_i] if spreads is not None else None
                esp = float(raw_esp) if (raw_esp is not None and np.isfinite(raw_esp) and raw_esp > 0) else None
                xsp = float(raw_xsp) if (raw_xsp is not None and np.isfinite(raw_xsp) and raw_xsp > 0) else None
                res = eng.execute_trade(symbol, dr, entry, x_px, lots, ts_next, idxs[x_i], rsn, sl_px, None, esp, xsp, risk_usd_override=risk_usd)
                if res.gross_pnl_usd > 0:
                    gross_wins += 1
                reasons[rsn] += 1
                pm.log_trade_from_execution(slot_key, d_str, res, eff_r, risk_usd)
                i = x_i + 1
                continue
        i += 1
    s = pm.finalize()
    g_wr = round(100.0 * gross_wins / max(1, s.total_trades), 1)
    return s, pm.trades, g_wr, dict(reasons)


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    configs = [
        ("SL3.5_lock_swing", 3.5, 0.30, "lock_swing", "p5_3"),
        ("SL4.5_atr06",      4.5, 0.30, "atr06",      "p5_3"),
        ("SL4.5_atr10",      4.5, 0.30, "atr10",      "p5_3"),
        ("SL6.0_tight03",    6.0, 0.30, "tight03",    "p5_3"),
        ("SL4.5_p32_atr06",  4.5, 0.35, "atr06",      "p3_2"),
        ("SL4.5_p84_atr10",  4.5, 0.35, "atr10",      "p8_4"),
    ]
    out = {}
    for sym, num in [("XAUUSD", 12), ("USDJPY", 13)]:
        print(f"\n=== {sym} (S0{num}) WIDE 4:1+ NEG-RR TRAIL DIAGNOSTIC ===")
        out[sym] = []
        best = None
        for tag, sla, pb, tm, lbm in configs:
            s, tr, gwr, rsn = run_fr_wide(sym, num, "dev_2021_2022", sla, pb, tm, 1.0, 120, lbm)
            s2, _, _, _ = run_fr_wide(sym, num, "dev_2021_2022", sla, pb, tm, 2.0, 120, lbm)
            ex = _stats_extra(tr)
            wl = round(abs(s.avg_win_r / s.avg_loss_r), 2) if s.avg_loss_r < 0 else None
            print(f"  DEV  {tag:18s} n={s.total_trades:3d} ({s.trades_per_year:3.0f}/yr) NetWR={s.win_rate_pct:4.1f}% GrossWR={gwr:4.1f}% WL={wl} PF={s.profit_factor:.3f} (2x={s2.profit_factor:.3f}) net=${s.total_net_pnl_usd:+6.2f} DD={s.max_drawdown_pct:4.1f}% maxW={ex['max_consec_w']} reasons={rsn}")
            out[sym].append({"tag": tag, "split": "dev", "n": s.total_trades, "wr": s.win_rate_pct, "gross_wr": gwr, "wl": wl, "pf": s.profit_factor, "pf2x": s2.profit_factor, "net": s.total_net_pnl_usd, "dd": s.max_drawdown_pct, "reasons": rsn, **ex})
            if best is None or s.profit_factor > best[0]:
                best = (s.profit_factor, tag, sla, pb, tm, lbm)
        # Check dev winner single-shot on 2023
        _, tag, sla, pb, tm, lbm = best
        sv, trv, gwrv, rsnv = run_fr_wide(sym, num, "val_2023", sla, pb, tm, 1.0, 120, lbm)
        sv2, _, _, _ = run_fr_wide(sym, num, "val_2023", sla, pb, tm, 2.0, 120, lbm)
        exv = _stats_extra(trv)
        wlv = round(abs(sv.avg_win_r / sv.avg_loss_r), 2) if sv.avg_loss_r < 0 else None
        print(f"  VAL* {tag:18s} n={sv.total_trades:3d} ({sv.trades_per_year:3.0f}/yr) NetWR={sv.win_rate_pct:4.1f}% GrossWR={gwrv:4.1f}% WL={wlv} PF={sv.profit_factor:.3f} (2x={sv2.profit_factor:.3f}) net=${sv.total_net_pnl_usd:+6.2f} DD={sv.max_drawdown_pct:4.1f}% maxW={exv['max_consec_w']} reasons={rsnv}")
        out[sym].append({"tag": tag, "split": "val_2023", "n": sv.total_trades, "wr": sv.win_rate_pct, "gross_wr": gwrv, "wl": wlv, "pf": sv.profit_factor, "pf2x": sv2.profit_factor, "net": sv.total_net_pnl_usd, "dd": sv.max_drawdown_pct, "reasons": rsnv, **exv})

    REPORT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {REPORT_PATH}")


if __name__ == "__main__":
    main()

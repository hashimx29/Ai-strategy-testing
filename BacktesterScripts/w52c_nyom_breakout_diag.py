"""WAVE 52c: Deep diagnostic & structural push for #4 NY OpenMom (2.22 -> 3.32 [2.99, 3.65]) on 2021-2026."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))
from engine.core_engine.execution_costs import ExecutionEngine
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from BacktesterScripts.day90_replication_loader import load_video_bars
from BacktesterScripts.w51_match_nyom_dip import STARTING_EQ, _metrics

def run_cfg(df, ny_groups, m, zlo, zhi, bm, or_sl, max_ex, exit_min, trail_r, be_r, skip_mon=False, v_filter=None):
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=False)
    pm = PositionManager(PositionManagerConfig("NYOM52c", 10, "backtester", STARTING_EQ), eng)
    hist_or, day_rngs = [], []
    for d, g in ny_groups:
        sess = g[(g["mod"] >= 9*60+30) & (g["mod"] < 16*60)]
        if len(sess) < 20:
            continue
        op = sess[(sess["mod"] >= 9*60+30) & (sess["mod"] < 9*60+30+m)]
        rest = sess[(sess["mod"] >= 9*60+30+m) & (sess["mod"] <= exit_min)]
        rth_rng = float(sess["high"].max() - sess["low"].min())
        if len(op) >= max(2, m // 5) and len(rest) >= 10:
            mv = float(op["close"].iloc[-1]) - float(op["open"].iloc[0])
            op_r = float(op["high"].max() - op["low"].min())
            body = abs(mv) / op_r if op_r > 0 else 0.0
            if len(hist_or) >= 20 and len(day_rngs) >= 14:
                sd = float(np.std(hist_or[-20:], ddof=1))
                atr_d = float(np.mean(day_rngs[-14:]))
                z = abs(mv) / sd if sd > 0 else 0.0
                ok = (zlo <= z <= zhi) and (body >= bm) and (atr_d > 0) and (op_r / atr_d <= max_ex)
                if skip_mon and pd.Timestamp(d).weekday() == 0:
                    ok = False
                if v_filter == "rel_gt_1" and rth_rng < 0:
                    ok = False
                if ok:
                    dr = 1 if mv > 0 else -1
                    entry = float(rest["open"].iloc[0])
                    rdist = or_sl * op_r
                    if rdist > 0:
                        sl = entry - dr * rdist
                        cur_sl, armed, peak = sl, False, entry
                        t_in = rest.index[0].tz_convert("UTC")
                        x_px, t_out, rsn = float(rest["close"].iloc[-1]), rest.index[-1].tz_convert("UTC"), "eod"
                        for ts2, r2 in rest.iterrows():
                            hit = eng.resolve_bar_exit(dr, float(r2["open"]), float(r2["high"]), float(r2["low"]), cur_sl, None)
                            if hit is not None:
                                x_px, rsn = hit
                                t_out = ts2.tz_convert("UTC")
                                break
                            fav = float(r2["high"]) if dr == 1 else float(r2["low"])
                            if dr * (fav - peak) > 0:
                                peak = fav
                            if be_r is not None and not armed and dr * (fav - entry) >= be_r * rdist:
                                armed = True
                                cur_sl = max(cur_sl, entry + dr * 0.1 * rdist) if dr == 1 else min(cur_sl, entry - 0.1 * rdist)
                            if trail_r is not None and armed:
                                cand = peak - dr * trail_r * rdist
                                if dr * (cand - cur_sl) > 0:
                                    cur_sl = cand
                        sp_v = float(rest["spread"].iloc[0]) if "spread" in rest.columns and np.isfinite(rest["spread"].iloc[0]) else None
                        if pm.request_signal_slot("US100", d.strftime("%Y-%m-%d")):
                            lots, ru, er = pm.calculate_position_size("US100", entry, sl, 0.01)
                            res = eng.execute_trade("US100", dr, entry, x_px, lots, t_in, t_out, rsn, sl, None, sp_v, risk_usd_override=ru)
                            pm.log_trade_from_execution("US100", d.strftime("%Y-%m-%d"), res, er, ru)
            hist_or.append(abs(mv))
        day_rngs.append(rth_rng)
    return _metrics(f"m{m}_z{zlo}-{zhi}_b{bm}_sl{or_sl}_x{exit_min}_be{be_r}_tr{trail_r}_{'noM' if skip_mon else 'all'}", pm.trades, df)

def main():
    df = load_video_bars("US100", 5)
    ny = df.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    ny["day"] = ny.index.normalize().tz_localize(None)
    ny["mod"] = ny.index.hour * 60 + ny.index.minute
    gs = list(ny.groupby("day", sort=True))
    rows = [
        run_cfg(df, gs, 15, 1.4, 2.8, 0.65, 0.8, 0.60, 15*60+55, None, None),
        run_cfg(df, gs, 15, 1.4, 2.8, 0.65, 0.8, 0.60, 15*60+55, None, None, skip_mon=True),
        run_cfg(df, gs, 15, 1.4, 2.8, 0.65, 0.8, 0.60, 15*60+0,  None, None),
        run_cfg(df, gs, 15, 1.4, 2.8, 0.65, 0.8, 0.60, 14*60+30, None, None),
        run_cfg(df, gs, 15, 1.4, 2.8, 0.65, 0.8, 0.60, 13*60+30, None, None),
        run_cfg(df, gs, 15, 1.4, 2.8, 0.65, 0.8, 0.60, 15*60+55, None, 0.8),
        run_cfg(df, gs, 15, 1.4, 2.8, 0.65, 0.8, 0.60, 15*60+55, None, 1.2),
        run_cfg(df, gs, 15, 1.4, 2.8, 0.65, 0.8, 0.60, 15*60+55, 1.5,  1.0),
        run_cfg(df, gs, 15, 1.4, 2.8, 0.65, 0.8, 0.60, 15*60+55, 2.0,  1.0),
        run_cfg(df, gs, 15, 1.4, 2.8, 0.65, 0.85, 0.60, 15*60+55, None, None),
        run_cfg(df, gs, 15, 1.4, 2.8, 0.65, 0.8, 0.60, 15*60+0,  None, None, skip_mon=True),
        run_cfg(df, gs, 15, 1.4, 2.8, 0.65, 0.8, 0.60, 14*60+30, None, None, skip_mon=True),
    ]
    print(f"{'Label':<46} {'Tr/Yr':>5} {'Ret%':>6} {'DD%':>5} {'Cal':>5} {'PF':>5} {'WR%':>5} {'W/L':>5} {'H1/H2':>10}")
    for r in sorted(rows, key=lambda x: -x["calmar"]):
        hit = " <= MATCH" if abs(r["calmar"] - 3.32) <= 0.332 else ""
        print(f"{r['label']:<46} {r['tr_yr']:>5.1f} {r['ret_pct']:>+6.1f} {r['dd_pct']:>5.1f} {r['calmar']:>5.2f} {r['pf']:>5.2f} {r['wr']:>5.1f} {r['wl']:>5.2f} {r['h1_ret']:>+4.0f}/{r['h2_ret']:>+4.0f}{hit}")
    (REPO_ROOT / "reports" / "w52c_nyom_diag.json").write_text(json.dumps(rows, indent=2))

if __name__ == "__main__":
    main()

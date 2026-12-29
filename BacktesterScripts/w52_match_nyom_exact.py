"""WAVE 52: Push #4 NY OpenMom M5 toward Video Calmar 3.32 [2.99, 3.65], PF 2.88, WR 70%, Tr/Yr 37, DD 3.5%, W/L 1.26x.

Testing earlier entry inside the first hour (10m, 15m, 20m), OR-relative stops, body efficiency,
z-score extreme-not-stretched bands, and trailing/BE management on 2021-2026 (1x costs).
Strict HOLDOUT (2018-2020) is NEVER loaded.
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
from BacktesterScripts.w51_match_nyom_dip import STARTING_EQ, _metrics

OUT_JSON = REPO_ROOT / "reports" / "w52_match_nyom_exact.json"


def _prep() -> tuple[list[dict], pd.DataFrame]:
    df = load_video_bars("US100", 5)
    ny = df.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    ny["day"] = ny.index.normalize().tz_localize(None)
    ny["mod"] = ny.index.hour * 60 + ny.index.minute
    recs = []
    hist_or: dict[int, list[float]] = {m: [] for m in (10, 15, 20, 30)}
    day_rngs: list[float] = []
    for d, g in ny.groupby("day", sort=True):
        sess = g[(g["mod"] >= 9 * 60 + 30) & (g["mod"] < 16 * 60)]
        if len(sess) < 20:
            continue
        rth_rng = float(sess["high"].max() - sess["low"].min())
        rec = {"d": d, "atr_d": float(np.mean(day_rngs[-14:])) if len(day_rngs) >= 14 else 0.0, "or": {}}
        for m in (10, 15, 20, 30):
            op = sess[(sess["mod"] >= 9 * 60 + 30) & (sess["mod"] < 9 * 60 + 30 + m)]
            rest = sess[(sess["mod"] >= 9 * 60 + 30 + m) & (sess["mod"] <= 15 * 60 + 55)]
            if len(op) >= max(2, m // 5) and len(rest) >= 10:
                mv = float(op["close"].iloc[-1]) - float(op["open"].iloc[0])
                op_r = float(op["high"].max() - op["low"].min())
                sd = float(np.std(hist_or[m][-20:], ddof=1)) if len(hist_or[m]) >= 20 else 0.0
                rec["or"][m] = (mv, mv / sd if sd > 0 else 0.0, abs(mv) / op_r if op_r > 0 else 0.0, op_r, rest)
                hist_or[m].append(abs(mv))
        day_rngs.append(rth_rng)
        recs.append(rec)
    return recs, df


def run_one(recs, ref, m: int, zlo: float, zhi: float, bmin: float, sl_mode: str, sl_val: float, max_ext: float, tp_r: float | None = None, be_r: float | None = None) -> dict:
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=False)
    pm = PositionManager(PositionManagerConfig("NYOM52", 10, "backtester", STARTING_EQ), eng)
    for rec in recs:
        if m not in rec["or"] or rec["atr_d"] <= 0:
            continue
        mv, z_s, body, op_r, rest = rec["or"][m]
        z = abs(z_s)
        if not (zlo <= z <= zhi and body >= bmin):
            continue
        if max_ext > 0 and (op_r / rec["atr_d"]) > max_ext:
            continue
        dr = 1 if mv > 0 else -1
        entry = float(rest["open"].iloc[0])
        risk_dist = (sl_val * rec["atr_d"]) if sl_mode == "atr" else (sl_val * op_r)
        if risk_dist <= 0:
            continue
        sl = entry - dr * risk_dist
        tp = (entry + dr * tp_r * risk_dist) if tp_r else None
        cur_sl = sl
        armed = False
        t_in = rest.index[0].tz_convert("UTC")
        x_px, t_out, rsn = float(rest["close"].iloc[-1]), rest.index[-1].tz_convert("UTC"), "eod_flat"
        for ts2, r2 in rest.iterrows():
            hit = eng.resolve_bar_exit(dr, float(r2["open"]), float(r2["high"]), float(r2["low"]), cur_sl, tp)
            if hit is not None:
                x_px, rsn = hit
                t_out = ts2.tz_convert("UTC")
                break
            if be_r is not None and not armed:
                fav = float(r2["high"]) if dr == 1 else float(r2["low"])
                if dr * (fav - entry) >= be_r * risk_dist:
                    armed = True
                    cur_sl = entry + dr * 0.05 * risk_dist
        sp_v = float(rest["spread"].iloc[0]) if "spread" in rest.columns and np.isfinite(rest["spread"].iloc[0]) else None
        if pm.request_signal_slot("US100", rec["d"].strftime("%Y-%m-%d")):
            lots, ru, er = pm.calculate_position_size("US100", entry, sl, 0.01)
            res = eng.execute_trade("US100", dr, entry, x_px, lots, t_in, t_out, rsn, sl, tp, sp_v, risk_usd_override=ru)
            pm.log_trade_from_execution("US100", rec["d"].strftime("%Y-%m-%d"), res, er, ru)
    return _metrics(f"N_{m}m_z{zlo}-{zhi}_b{bmin}_{sl_mode}{sl_val}_ex{max_ext}_tp{tp_r}_be{be_r}", pm.trades, ref)


def main() -> None:
    recs, ref = _prep()
    rows = []
    for m, zlo, zhi, bm, sm, sv, ex, tp, be in [
        (10, 1.4, 2.8, 0.60, "atr", 0.50, 0.55, None, None),
        (10, 1.5, 2.8, 0.65, "atr", 0.60, 0.55, None, None),
        (10, 1.5, 3.0, 0.70, "atr", 0.60, 0.55, None, None),
        (15, 1.5, 2.8, 0.65, "atr", 0.50, 0.60, None, None),
        (15, 1.5, 2.8, 0.65, "atr", 0.60, 0.55, None, None),
        (15, 1.5, 2.8, 0.65, "atr", 0.75, 0.55, None, None),
        (15, 1.5, 2.8, 0.65, "atr", 0.80, 0.60, None, None),
        (15, 1.5, 2.8, 0.65, "atr", 0.60, 0.60, None, 1.0),
        (15, 1.5, 2.8, 0.65, "atr", 0.60, 0.60, 2.0,  None),
        (15, 1.4, 2.8, 0.65, "or",  1.00, 0.60, None, None),
        (15, 1.5, 2.8, 0.65, "or",  1.20, 0.60, None, None),
        (15, 1.5, 2.8, 0.65, "or",  1.50, 0.60, None, None),
        (15, 1.6, 3.0, 0.65, "atr", 0.60, 0.60, None, None),
        (15, 1.7, 3.0, 0.65, "atr", 0.60, 0.60, None, None),
        (15, 1.8, 3.0, 0.65, "atr", 0.60, 0.60, None, None),
        (15, 1.5, 2.8, 0.70, "atr", 0.60, 0.60, None, None),
        (15, 1.5, 2.8, 0.75, "atr", 0.60, 0.60, None, None),
    ]:
        rows.append(run_one(recs, ref, m, zlo, zhi, bm, sm, sv, ex, tp, be))

    target = 3.32
    print(f"=== NY OPENMOM (target Cal {target} [2.99-3.65], PF 2.88, WR 70%, Tr/Yr 37, DD 3.5%) ===")
    print(f"{'Label':<46} {'Tr/Yr':>5} {'Ret%':>6} {'DD%':>5} {'Cal':>5} {'PF':>5} {'WR%':>5} {'W/L':>5} {'H1/H2':>10}")
    for r in sorted(rows, key=lambda x: -x["calmar"])[:12]:
        hit = " <= MATCH" if abs(r["calmar"] - target) <= 0.10 * target else ""
        print(f"{r['label']:<46} {r['tr_yr']:>5.1f} {r['ret_pct']:>+6.1f} {r['dd_pct']:>5.1f} {r['calmar']:>5.2f} {r['pf']:>5.2f} {r['wr']:>5.1f} {r['wl']:>5.2f} {r['h1_ret']:>+4.0f}/{r['h2_ret']:>+4.0f}{hit}")
    OUT_JSON.write_text(json.dumps({"period": "2021-2026", "rows": rows}, indent=2))
    print(f"SAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

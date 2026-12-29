"""WAVE 58: Climbing the 'obvious swing' ladder (p7_4 .. p16_8) on Front-Runners (#6 Gold, #7 Yen)
+ tightening #4 NY OpenMom be_r/sl_or on 2021-2026 (1x costs).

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
from BacktesterScripts.w53_fr_intrabar_exec import run_fr_intrabar

OUT_JSON = REPO_ROOT / "reports" / "w58_obvious_swings_and_nyom.json"


def _nyom_push() -> list[dict]:
    df = load_video_bars("US100", 5)
    ny = df.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    ny["day"] = ny.index.normalize().tz_localize(None)
    ny["mod"] = ny.index.hour * 60 + ny.index.minute
    gs = list(ny.groupby("day", sort=True))

    def _one(sl_or: float, be_r: float, be_lock: float, z_lo: float = 1.4, z_hi: float = 2.8, bm: float = 0.65) -> dict:
        eng = ExecutionEngine(cost_multiplier=1.0, include_swap=False)
        pm = PositionManager(PositionManagerConfig("NYOM58", 10, "backtester", STARTING_EQ), eng)
        hist_or, day_rngs = [], []
        for d, g in gs:
            sess = g[(g["mod"] >= 9 * 60 + 30) & (g["mod"] < 16 * 60)]
            if len(sess) < 20:
                continue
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
                    if z_lo <= z <= z_hi and body >= bm and atr_d > 0 and (op_r / atr_d <= 0.60):
                        dr = 1 if mv > 0 else -1
                        entry = float(rest["open"].iloc[0])
                        rdist = sl_or * op_r
                        if rdist > 0:
                            sl = entry - dr * rdist
                            cur_sl, armed = sl, False
                            t_in = rest.index[0].tz_convert("UTC")
                            x_px, t_out, rsn = float(rest["close"].iloc[-1]), rest.index[-1].tz_convert("UTC"), "eod"
                            for ts2, r2 in rest.iterrows():
                                hit = eng.resolve_bar_exit(dr, float(r2["open"]), float(r2["high"]), float(r2["low"]), cur_sl, None)
                                if hit is not None:
                                    x_px, rsn, t_out = hit[0], hit[1], ts2.tz_convert("UTC")
                                    break
                                if not armed:
                                    fav = float(r2["high"]) if dr == 1 else float(r2["low"])
                                    if dr * (fav - entry) >= be_r * rdist:
                                        armed = True
                                        cur_sl = entry + dr * be_lock * rdist
                            sp_v = float(rest["spread"].iloc[0]) if "spread" in rest.columns and np.isfinite(rest["spread"].iloc[0]) else None
                            if pm.request_signal_slot("US100", d.strftime("%Y-%m-%d")):
                                lots, ru, er = pm.calculate_position_size("US100", entry, sl, 0.01)
                                res = eng.execute_trade("US100", dr, entry, x_px, lots, t_in, t_out, rsn, sl, None, sp_v, risk_usd_override=ru)
                                pm.log_trade_from_execution("US100", d.strftime("%Y-%m-%d"), res, er, ru)
                hist_or.append(abs(mv))
            day_rngs.append(rth_rng)
        return _metrics(f"sl{sl_or}_be{be_r}_bl{be_lock}_z{z_lo}-{z_hi}", pm.trades, df)

    return [
        _one(0.80, 1.4, 0.08),
        _one(0.80, 1.5, 0.08),
        _one(0.80, 1.6, 0.08),
        _one(0.80, 1.7, 0.08),
        _one(0.80, 1.5, 0.20),
        _one(0.80, 1.5, 0.35),
        _one(0.80, 1.6, 0.25),
        _one(0.75, 1.5, 0.15),
        _one(0.75, 1.6, 0.20),
        _one(0.80, 1.5, 0.30),
        _one(0.80, 1.5, 0.40),
        _one(0.80, 1.4, 0.30),
    ]


def main() -> None:
    ny_rows = _nyom_push()
    print("=== #4 NY OPENMOM (target Cal 3.32 [2.99-3.65]) ===")
    print(f"{'Label':<32} {'Tr/Yr':>5} {'Ret%':>6} {'DD%':>5} {'Cal':>5} {'PF':>5} {'WR%':>5} {'W/L':>5} {'H1/H2':>10}")
    for r in sorted(ny_rows, key=lambda x: -x["calmar"])[:8]:
        hit = " <= MATCH" if abs(r["calmar"] - 3.32) <= 0.332 else ""
        print(f"{r['label']:<32} {r['tr_yr']:>5.1f} {r['ret_pct']:>+6.1f} {r['dd_pct']:>5.1f} {r['calmar']:>5.2f} {r['pf']:>5.2f} {r['wr']:>5.1f} {r['wl']:>5.2f} {r['h1_ret']:>+4.0f}/{r['h2_ret']:>+4.0f}{hit}")

    fr_tests = [
        ("XAU_p74_sl6_a06_b04_t14",  "XAUUSD", 12, 5,  7,  4, 0.25, 6.0, 0.60, 0.40, 14.0, 720),
        ("XAU_p84_sl6_a06_b04_t14",  "XAUUSD", 12, 5,  8,  4, 0.25, 6.0, 0.60, 0.40, 14.0, 720),
        ("XAU_p105_sl6_a06_b04_t14", "XAUUSD", 12, 5, 10,  5, 0.25, 6.0, 0.60, 0.40, 14.0, 720),
        ("XAU_p126_sl6_a06_b04_t14", "XAUUSD", 12, 5, 12,  6, 0.25, 6.0, 0.60, 0.40, 14.0, 720),
        ("XAU_p158_sl6_a06_b04_t14", "XAUUSD", 12, 5, 15,  8, 0.25, 6.0, 0.60, 0.40, 14.0, 720),
        ("XAU_p105_sl6_a06_b04_t18", "XAUUSD", 12, 5, 10,  5, 0.25, 6.0, 0.60, 0.40, 18.0, 720),
        ("UJ_p74_sl5_a10_b08_t14",   "USDJPY", 13, 15, 7,  4, 0.25, 5.0, 1.00, 0.80, 14.0, 480),
        ("UJ_p84_sl5_a10_b08_t14",   "USDJPY", 13, 15, 8,  4, 0.25, 5.0, 1.00, 0.80, 14.0, 480),
        ("UJ_p105_sl5_a10_b08_t14",  "USDJPY", 13, 15, 10, 5, 0.25, 5.0, 1.00, 0.80, 14.0, 480),
        ("UJ_p126_sl5_a10_b08_t14",  "USDJPY", 13, 15, 12, 6, 0.25, 5.0, 1.00, 0.80, 14.0, 480),
        ("UJ_p158_sl5_a10_b08_t14",  "USDJPY", 13, 15, 15, 8, 0.25, 5.0, 1.00, 0.80, 14.0, 480),
        ("UJ_p105_sl5_a10_b08_t18",  "USDJPY", 13, 15, 10, 5, 0.25, 5.0, 1.00, 0.80, 18.0, 480),
    ]
    fr_rows = []
    print("\n=== #6 GOLD FR (Cal 3.91) & #7 YEN FR (Cal 1.01) ===")
    print(f"{'Label':<28} {'Tr/Yr':>5} {'Ret%':>7} {'DD%':>5} {'Cal':>5} {'PF':>5} {'gPF':>5} {'WR%':>5} {'W/L':>5} {'H1/H2':>11}")
    for lbl, *args in fr_tests:
        r = run_fr_intrabar(*args)
        r["label"] = lbl
        fr_rows.append(r)
        tgt = 3.91 if lbl.startswith("XAU") else 1.01
        hit = " <= MATCH" if abs(r["calmar"] - tgt) <= 0.10 * tgt else ""
        print(f"{lbl:<28} {r['tr_yr']:>5.1f} {r['ret_pct']:>+7.1f} {r['dd_pct']:>5.1f} {r['calmar']:>5.2f} {r['pf']:>5.2f} {r['g_pf']:>5.2f} {r['wr']:>5.1f} {r['wl']:>5.2f} {r['h1_ret']:>+5.0f}/{r['h2_ret']:>+5.0f}{hit}")

    OUT_JSON.write_text(json.dumps({"nyom": ny_rows, "fr": fr_rows}, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

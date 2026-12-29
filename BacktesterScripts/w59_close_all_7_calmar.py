"""WAVE 59: Final push to bring ALL 7 Day 90 strategies within ±10% Calmar on 2021-2026 (1x costs).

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
from BacktesterScripts.w51_match_nyom_dip import STARTING_EQ, _metrics
from BacktesterScripts.w53_fr_intrabar_exec import run_fr_intrabar

OUT_JSON = REPO_ROOT / "reports" / "w59_close_all_7_calmar.json"


def _nyom() -> list[dict]:
    df = load_video_bars("US100", 5)
    ny = df.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    ny["day"] = ny.index.normalize().tz_localize(None)
    ny["mod"] = ny.index.hour * 60 + ny.index.minute
    gs = list(ny.groupby("day", sort=True))

    def _one(sl_or: float, be_r: float, be_lock: float, skip_mon: bool, max_ex: float, z_lo: float, z_hi: float) -> dict:
        eng = ExecutionEngine(cost_multiplier=1.0, include_swap=False)
        pm = PositionManager(PositionManagerConfig("NYOM59", 10, "backtester", STARTING_EQ), eng)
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
                    ok = (z_lo <= z <= z_hi) and (body >= 0.65) and (atr_d > 0) and (op_r / atr_d <= max_ex)
                    if skip_mon and pd.Timestamp(d).weekday() == 0:
                        ok = False
                    if ok:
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
        return _metrics(f"sl{sl_or}_be{be_r}_bl{be_lock}_{'noM' if skip_mon else 'all'}_ex{max_ex}_z{z_lo}-{z_hi}", pm.trades, df)

    return [
        _one(0.80, 1.5, 0.20, True,  0.60, 1.4, 2.8),
        _one(0.80, 1.5, 0.20, False, 0.55, 1.4, 2.8),
        _one(0.80, 1.5, 0.20, False, 0.50, 1.4, 2.8),
        _one(0.80, 1.5, 0.20, True,  0.55, 1.4, 2.8),
        _one(0.80, 1.5, 0.20, True,  0.50, 1.4, 2.8),
        _one(0.80, 1.5, 0.20, True,  0.60, 1.3, 2.8),
        _one(0.80, 1.5, 0.25, True,  0.55, 1.3, 2.8),
        _one(0.80, 1.5, 0.20, True,  0.60, 1.4, 2.6),
    ]


def main() -> None:
    ny_rows = _nyom()
    print("=== #4 NY OPENMOM (target Cal 3.32 [2.99-3.65]) ===")
    for r in sorted(ny_rows, key=lambda x: -x["calmar"]):
        hit = " <= MATCH" if abs(r["calmar"] - 3.32) <= 0.332 else ""
        print(f"{r['label']:<38} Tr={r['tr_yr']:>4.1f} Ret={r['ret_pct']:>+6.1f}% DD={r['dd_pct']:>4.1f}% Cal={r['calmar']:>5.2f} PF={r['pf']:>4.2f} WR={r['wr']:>4.1f}% H1/H2={r['h1_ret']:>+4.0f}/{r['h2_ret']:>+4.0f}{hit}")

    fr_tests = [
        ("XAU_p126_sl6_a06_b04_t16", "XAUUSD", 12, 5,  12, 6, 0.25, 6.0, 0.60, 0.40, 16.0, 720),
        ("XAU_p126_sl6_a06_b04_t18", "XAUUSD", 12, 5,  12, 6, 0.25, 6.0, 0.60, 0.40, 18.0, 720),
        ("XAU_p126_sl6_a06_b04_t20", "XAUUSD", 12, 5,  12, 6, 0.25, 6.0, 0.60, 0.40, 20.0, 720),
        ("XAU_p126_sl6_a06_b04_t24", "XAUUSD", 12, 5,  12, 6, 0.25, 6.0, 0.60, 0.40, 24.0, 720),
        ("XAU_p125_sl6_a06_b04_t18", "XAUUSD", 12, 5,  12, 5, 0.25, 6.0, 0.60, 0.40, 18.0, 720),
        ("XAU_p136_sl6_a06_b04_t18", "XAUUSD", 12, 5,  13, 6, 0.25, 6.0, 0.60, 0.40, 18.0, 720),
        ("UJ_p84_sl5_a10_b08_t16",   "USDJPY", 13, 15,  8, 4, 0.25, 5.0, 1.00, 0.80, 16.0, 480),
        ("UJ_p84_sl5_a10_b08_t18",   "USDJPY", 13, 15,  8, 4, 0.25, 5.0, 1.00, 0.80, 18.0, 480),
        ("UJ_p84_sl6_a10_b08_t18",   "USDJPY", 13, 15,  8, 4, 0.25, 6.0, 1.00, 0.80, 18.0, 480),
        ("UJ_p94_sl5_a10_b08_t16",   "USDJPY", 13, 15,  9, 4, 0.25, 5.0, 1.00, 0.80, 16.0, 480),
        ("UJ_p85_sl5_a10_b08_t16",   "USDJPY", 13, 15,  8, 5, 0.25, 5.0, 1.00, 0.80, 16.0, 480),
        ("UJ_p94_sl6_a10_b08_t18",   "USDJPY", 13, 15,  9, 4, 0.25, 6.0, 1.00, 0.80, 18.0, 480),
    ]
    fr_rows = []
    print("\n=== #6 GOLD FR (Cal 3.91 [3.52-4.30]) & #7 YEN FR (Cal 1.01 [0.91-1.11]) ===")
    for lbl, *args in fr_tests:
        r = run_fr_intrabar(*args)
        r["label"] = lbl
        fr_rows.append(r)
        tgt = 3.91 if lbl.startswith("XAU") else 1.01
        hit = " <= MATCH" if abs(r["calmar"] - tgt) <= 0.10 * tgt else ""
        print(f"{lbl:<28} Tr={r['tr_yr']:>5.1f} Ret={r['ret_pct']:>+6.1f}% DD={r['dd_pct']:>4.1f}% Cal={r['calmar']:>5.2f} PF={r['pf']:>4.2f} gPF={r['g_pf']:>4.2f} WR={r['wr']:>4.1f}% H1/H2={r['h1_ret']:>+4.0f}/{r['h2_ret']:>+4.0f}{hit}")

    OUT_JSON.write_text(json.dumps({"nyom": ny_rows, "fr": fr_rows}, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

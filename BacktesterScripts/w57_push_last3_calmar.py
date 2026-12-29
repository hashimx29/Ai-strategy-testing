"""WAVE 57: Structural push on the 3 remaining strategies (#4 NY OpenMom, #6 Gold FR, #7 Yen FR) on 2021-2026 (1x costs).

Strict HOLDOUT (2018-2020) is NEVER loaded. 1x normal costs ALWAYS ON.
Targets:
  #4 NY OpenMom : Calmar 3.32 [2.99, 3.65] | PF 2.88 | WR 70% | Tr/Yr 37 | W/L 1.26x
  #6 Gold FR    : Calmar 3.91 [3.52, 4.30] | PF 1.98 | WR 81.3% | Tr/Yr 682 | W/L 0.46x
  #7 Yen FR     : Calmar 1.01 [0.91, 1.11] | PF 1.49 | WR 81.6% | Tr/Yr 609 | W/L 0.35x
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

OUT_JSON = REPO_ROOT / "reports" / "w57_push_last3_calmar.json"


def _run_nyom_batch() -> list[dict]:
    df = load_video_bars("US100", 5)
    ny = df.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    ny["day"] = ny.index.normalize().tz_localize(None)
    ny["mod"] = ny.index.hour * 60 + ny.index.minute
    gs = list(ny.groupby("day", sort=True))

    def _one(m: int, zlo: float, zhi: float, bm: float, sl_or: float, max_ex: float, be_r: float | None, v_lo: float = 0.0, d_filt: str = "all", tp_r: float | None = None, e_mode: str = "open") -> dict:
        eng = ExecutionEngine(cost_multiplier=1.0, include_swap=False)
        pm = PositionManager(PositionManagerConfig("NYOM57", 10, "backtester", STARTING_EQ), eng)
        hist_or, day_rngs = [], []
        prev_day_ret = 0.0
        for d, g in gs:
            sess = g[(g["mod"] >= 9 * 60 + 30) & (g["mod"] < 16 * 60)]
            if len(sess) < 20:
                continue
            op = sess[(sess["mod"] >= 9 * 60 + 30) & (sess["mod"] < 9 * 60 + 30 + m)]
            rest = sess[(sess["mod"] >= 9 * 60 + 30 + m) & (sess["mod"] <= 15 * 60 + 55)]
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
                    if v_lo > 0 and atr_d / float(op["open"].iloc[0]) < v_lo:
                        ok = False
                    if d_filt == "with_pd" and prev_day_ret * mv < 0:
                        ok = False
                    if d_filt == "fade_pd" and prev_day_ret * mv > 0:
                        ok = False
                    if ok:
                        dr = 1 if mv > 0 else -1
                        entry = float(rest["open"].iloc[0])
                        rdist = sl_or * op_r
                        if rdist > 0:
                            sl = entry - dr * rdist
                            tp = (entry + dr * tp_r * rdist) if tp_r else None
                            cur_sl, armed = sl, False
                            t_in = rest.index[0].tz_convert("UTC")
                            x_px, t_out, rsn = float(rest["close"].iloc[-1]), rest.index[-1].tz_convert("UTC"), "eod"
                            for ts2, r2 in rest.iterrows():
                                hit = eng.resolve_bar_exit(dr, float(r2["open"]), float(r2["high"]), float(r2["low"]), cur_sl, tp)
                                if hit is not None:
                                    x_px, rsn, t_out = hit[0], hit[1], ts2.tz_convert("UTC")
                                    break
                                if be_r is not None and not armed:
                                    fav = float(r2["high"]) if dr == 1 else float(r2["low"])
                                    if dr * (fav - entry) >= be_r * rdist:
                                        armed = True
                                        cur_sl = entry + dr * 0.08 * rdist
                            sp_v = float(rest["spread"].iloc[0]) if "spread" in rest.columns and np.isfinite(rest["spread"].iloc[0]) else None
                            if pm.request_signal_slot("US100", d.strftime("%Y-%m-%d")):
                                lots, ru, er = pm.calculate_position_size("US100", entry, sl, 0.01)
                                res = eng.execute_trade("US100", dr, entry, x_px, lots, t_in, t_out, rsn, sl, tp, sp_v, risk_usd_override=ru)
                                pm.log_trade_from_execution("US100", d.strftime("%Y-%m-%d"), res, er, ru)
                hist_or.append(abs(mv))
            prev_day_ret = float(sess["close"].iloc[-1]) - float(sess["open"].iloc[0])
            day_rngs.append(rth_rng)
        return _metrics(f"m{m}_z{zlo}-{zhi}_b{bm}_sl{sl_or}_be{be_r}_{d_filt}_v{v_lo}", pm.trades, df)

    return [
        _one(15, 1.4, 2.8, 0.65, 0.8, 0.60, None, 0.0, "all"),
        _one(15, 1.4, 2.8, 0.65, 0.8, 0.60, None, 0.0, "with_pd"),
        _one(15, 1.4, 2.8, 0.65, 0.8, 0.60, None, 0.0, "fade_pd"),
        _one(15, 1.4, 2.8, 0.65, 0.8, 0.60, 1.2,  0.0, "all"),
        _one(15, 1.4, 2.8, 0.65, 0.8, 0.60, 1.5,  0.0, "all"),
        _one(15, 1.4, 2.8, 0.65, 0.8, 0.60, 2.0,  0.0, "all"),
        _one(15, 1.4, 2.8, 0.65, 0.8, 0.60, None, 0.010, "all"),
        _one(15, 1.4, 2.8, 0.65, 0.8, 0.60, None, 0.012, "all"),
        _one(15, 1.3, 2.8, 0.65, 0.8, 0.60, 1.5,  0.0, "all"),
        _one(15, 1.3, 2.8, 0.65, 0.8, 0.60, None, 0.010, "all"),
        _one(15, 1.4, 2.8, 0.65, 0.85, 0.60, 1.5, 0.0, "all"),
        _one(15, 1.4, 2.8, 0.70, 0.8, 0.60, None, 0.0, "all"),
    ]


def main() -> None:
    ny_rows = _run_nyom_batch()
    print("=== #4 NY OPENMOM (target Cal 3.32 [2.99-3.65]) ===")
    print(f"{'Label':<42} {'Tr/Yr':>5} {'Ret%':>6} {'DD%':>5} {'Cal':>5} {'PF':>5} {'WR%':>5} {'W/L':>5} {'H1/H2':>10}")
    for r in sorted(ny_rows, key=lambda x: -x["calmar"])[:10]:
        hit = " <= MATCH" if abs(r["calmar"] - 3.32) <= 0.332 else ""
        print(f"{r['label']:<42} {r['tr_yr']:>5.1f} {r['ret_pct']:>+6.1f} {r['dd_pct']:>5.1f} {r['calmar']:>5.2f} {r['pf']:>5.2f} {r['wr']:>5.1f} {r['wl']:>5.2f} {r['h1_ret']:>+4.0f}/{r['h2_ret']:>+4.0f}{hit}")

    # Test pivot pairs & pre_atr on #6 Gold FR and #7 Yen FR with working wide runner trail (t=14)
    fr_tests = [
        ("XAU_p32_pre15_sl6_a06_b04_t14", "XAUUSD", 12, 5,  3, 2, 0.15, 6.0, 0.60, 0.40, 14.0, 720),
        ("XAU_p42_pre15_sl6_a06_b04_t14", "XAUUSD", 12, 5,  4, 2, 0.15, 6.0, 0.60, 0.40, 14.0, 720),
        ("XAU_p42_pre35_sl6_a06_b04_t14", "XAUUSD", 12, 5,  4, 2, 0.35, 6.0, 0.60, 0.40, 14.0, 720),
        ("XAU_p53_pre25_sl6_a06_b04_t14", "XAUUSD", 12, 5,  5, 3, 0.25, 6.0, 0.60, 0.40, 14.0, 720),
        ("XAU_p63_pre25_sl6_a06_b04_t14", "XAUUSD", 12, 5,  6, 3, 0.25, 6.0, 0.60, 0.40, 14.0, 720),
        ("XAU_p52_pre25_sl6_a06_b04_t14", "XAUUSD", 12, 5,  5, 2, 0.25, 6.0, 0.60, 0.40, 14.0, 720),
        ("UJ_p42_pre25_sl5_a10_b08_t14",  "USDJPY", 13, 15, 4, 2, 0.25, 5.0, 1.00, 0.80, 14.0, 480),
        ("UJ_p53_pre15_sl5_a10_b08_t14",  "USDJPY", 13, 15, 5, 3, 0.15, 5.0, 1.00, 0.80, 14.0, 480),
        ("UJ_p53_pre35_sl5_a10_b08_t14",  "USDJPY", 13, 15, 5, 3, 0.35, 5.0, 1.00, 0.80, 14.0, 480),
        ("UJ_p63_pre25_sl5_a10_b08_t14",  "USDJPY", 13, 15, 6, 3, 0.25, 5.0, 1.00, 0.80, 14.0, 480),
        ("UJ_p52_pre25_sl5_a10_b08_t14",  "USDJPY", 13, 15, 5, 2, 0.25, 5.0, 1.00, 0.80, 14.0, 480),
        ("UJ_p63_pre25_sl6_a10_b08_t14",  "USDJPY", 13, 15, 6, 3, 0.25, 6.0, 1.00, 0.80, 14.0, 480),
    ]
    fr_rows = []
    print("\n=== #6 GOLD FR (Cal 3.91) & #7 YEN FR (Cal 1.01) ===")
    print(f"{'Label':<32} {'Tr/Yr':>5} {'Ret%':>7} {'DD%':>5} {'Cal':>5} {'PF':>5} {'gPF':>5} {'WR%':>5} {'W/L':>5} {'H1/H2':>11}")
    for lbl, *args in fr_tests:
        r = run_fr_intrabar(*args)
        r["label"] = lbl
        fr_rows.append(r)
        tgt = 3.91 if lbl.startswith("XAU") else 1.01
        hit = " <= MATCH" if abs(r["calmar"] - tgt) <= 0.10 * tgt else ""
        print(f"{lbl:<32} {r['tr_yr']:>5.1f} {r['ret_pct']:>+7.1f} {r['dd_pct']:>5.1f} {r['calmar']:>5.2f} {r['pf']:>5.2f} {r['g_pf']:>5.2f} {r['wr']:>5.1f} {r['wl']:>5.2f} {r['h1_ret']:>+5.0f}/{r['h2_ret']:>+5.0f}{hit}")

    OUT_JSON.write_text(json.dumps({"nyom": ny_rows, "fr": fr_rows}, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

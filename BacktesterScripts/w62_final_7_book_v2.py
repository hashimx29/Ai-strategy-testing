"""WAVE 62: Rebuilt Final 7-Strategy Day 90 Book (W60/W61 upgrades for #4, #6, #7) on 2021-2026 (1x Costs).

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
from BacktesterScripts.w55_day90_full_7_book import STARTING_EQ, _metrics, run_fr_cap
from BacktesterScripts.w56_final_7_day90_book import _dip, _gold_bo, _lon_bo, _yen_bo

OUT_JSON = REPO_ROOT / "reports" / "w62_final_7_book_v2.json"


def _nyom_v2() -> tuple[pd.Series, dict]:
    df = load_video_bars("US100", 5)
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=False)
    pm = PositionManager(PositionManagerConfig("NYOM62", 10, "backtester", STARTING_EQ), eng)
    ny = df.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    ny["day"] = ny.index.normalize().tz_localize(None)
    ny["mod"] = ny.index.hour * 60 + ny.index.minute
    hist_or, day_rngs = [], []
    for d, g in ny.groupby("day", sort=True):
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
                if pd.Timestamp(d).weekday() != 0 and 1.4 <= z <= 2.8 and body >= 0.65 and atr_d > 0 and (op_r / atr_d <= 0.55):
                    dr = 1 if mv > 0 else -1
                    entry = float(rest["open"].iloc[0])
                    rdist = 0.80 * op_r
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
                                if dr * (fav - entry) >= 1.5 * rdist:
                                    armed = True
                                    cur_sl = entry + dr * 0.30 * rdist
                        sp_v = float(rest["spread"].iloc[0]) if "spread" in rest.columns and np.isfinite(rest["spread"].iloc[0]) else None
                        if pm.request_signal_slot("US100", d.strftime("%Y-%m-%d")):
                            lots, ru, er = pm.calculate_position_size("US100", entry, sl, 0.01)
                            res = eng.execute_trade("US100", dr, entry, x_px, lots, t_in, t_out, rsn, sl, None, sp_v, risk_usd_override=ru)
                            pm.log_trade_from_execution("US100", d.strftime("%Y-%m-%d"), res, er, ru)
            hist_or.append(abs(mv))
        day_rngs.append(rth_rng)
    return _metrics("4_NY_OpenMom_M5", pm.trades, df)


def main() -> None:
    ref = load_video_bars("XAUUSD", 60)
    yrs = (ref.index.max() - ref.index.min()).days / 365.25
    days = pd.date_range(ref.index.min().normalize(), ref.index.max().normalize(), freq="D", tz="UTC")

    s_list = {
        "1_Gold_BO_3TF": _gold_bo(days, yrs),
        "2_Yen_BO_H1": _yen_bo(),
        "3_London_BO_M15": _lon_bo(),
        "4_NY_OpenMom_M5": _nyom_v2(),
        "5_Nasdaq_Dip_D1": _dip(),
        "6_Gold_FR_H1+M5": run_fr_cap("XAUUSD", 12, 5, 13, 6, 6.0, 0.60, 0.40, 20.0, 720, 0),
        "7_Yen_FR_H1+M15": run_fr_cap("USDJPY", 13, 15, 8, 4, 6.0, 1.00, 0.80, 36.0, 960, 0),
    }

    vid_cal = {
        "1_Gold_BO_3TF": 0.82,
        "2_Yen_BO_H1": 2.39,
        "3_London_BO_M15": 0.92,
        "4_NY_OpenMom_M5": 3.32,
        "5_Nasdaq_Dip_D1": None,
        "6_Gold_FR_H1+M5": 3.91,
        "7_Yen_FR_H1+M15": 1.01,
    }

    series, metrics = {}, {}
    print(f"{'Sleeve':<18} {'Tr/Yr':>6} {'Ret%':>7} {'DD%':>5} {'Cal':>5} {'VidC':>5} {'Dev%':>6} {'PF':>5} {'WR%':>5} {'W/L':>5} {'H1/H2':>11}")
    for k, (sd, m) in s_list.items():
        sd = sd.reindex(days).fillna(0.0)
        series[k] = sd
        metrics[k] = m
        vc = vid_cal[k]
        dev = f"{(m['calmar']/vc - 1)*100:+.1f}%" if vc else "PF+3%"
        vcs = f"{vc:.2f}" if vc else "n/a"
        print(f"{k:<18} {m['tr_yr']:>6.1f} {m['ret_pct']:>+7.1f} {m['dd_pct']:>5.1f} {m['calmar']:>5.2f} {vcs:>5} {dev:>6} {m['pf']:>5.2f} {m['wr']:>5.1f} {m['wl']:>5.2f} {m['h1_ret']:>+5.0f}/{m['h2_ret']:>+5.0f}")

    eq_d = sum(series.values())
    inv_w = {k: 1.0 / max(metrics[k]["dd_pct"], 2.0) for k in series}
    mw = sum(inv_w.values()) / len(inv_w)
    bal_w = {k: round(v / mw, 3) for k, v in inv_w.items()}
    bal_d = sum(series[k] * bal_w[k] for k in series)

    books = {}
    print("\n=== COMBINED 7-STRATEGY REPLICATED BOOK v2 (2021-2026, 1x COSTS, STATIC $10,000) ===")
    for lbl, sd in (("BOOK_EQUAL_7", eq_d), ("BOOK_BALANCED_7", bal_d)):
        eq = sd.cumsum()
        dd = float((eq.cummax().clip(lower=0) - eq).max()) / STARTING_EQ * 100.0
        ret = float(sd.sum()) / STARTING_EQ * 100.0
        cal = (ret / yrs) / dd if dd > 0 else 0.0
        ms = sd.resample("ME").sum()
        mid = pd.Timestamp("2024-01-01", tz="UTC")
        r1 = float(sd[sd.index < mid].sum()) / STARTING_EQ * 100.0
        r2 = float(sd[sd.index >= mid].sum()) / STARTING_EQ * 100.0
        books[lbl] = {
            "ret_pct": round(ret, 1),
            "mo_pct": round(ret / (yrs * 12), 2),
            "dd_pct": round(dd, 1),
            "calmar": round(cal, 2),
            "gr_mo": round(float((ms > 0).mean() * 100), 1),
            "worst_mo": round(float(ms.min()) / STARTING_EQ * 100.0, 2),
            "h1_ret": round(r1, 1),
            "h2_ret": round(r2, 1),
        }
        print(f"{lbl:<18} Ret={ret:>+7.1f}% ({ret/(yrs*12):+.2f}%/mo) | DD={dd:>5.1f}% | Calmar={cal:>5.2f} | GrMo={books[lbl]['gr_mo']:.1f}% | WrstMo={books[lbl]['worst_mo']:+.2f}% | H1/H2={r1:+.0f}/{r2:+.0f}")

    OUT_JSON.write_text(json.dumps({
        "period": f"{ref.index.min().date()}..{ref.index.max().date()}",
        "years": round(yrs, 2),
        "holdout_sealed": "2018-2020",
        "sleeves": metrics,
        "video_calmar": vid_cal,
        "balanced_weights": bal_w,
        "books": books,
    }, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

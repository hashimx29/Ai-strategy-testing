"""WAVE 42: Final Front-Runner (quick target + aggressive trail, strong approach, 72h) + Full 7-Strategy Day 90 Book in DEV (2020-2023) at 1x Costs.

VAL (2018-2019) and VAULT (>= 2024) remain untouched.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))

from engine.auditor.audit import audit_script
from engine.core_engine.execution_costs import ExecutionEngine
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from engine.data_feeder.data_loader import load_bars  # noqa: F401
from BacktesterScripts.w38_dev2020_2023_day90_diag import DEV_END, DEV_START, STARTING_EQ, _clip, _load_dev, _sp, _summ, test_london_bo
from BacktesterScripts.w39_dev2020_2023_day90_book import _daily, run_bo_cal, run_dip_cal
from BacktesterScripts.w41_video_exact_mechanics_dev import test_ny_open_mom_v2
from BacktesterScripts.retweak_frame_grounded_day90 import _atr
from BacktesterScripts.retweak_creator_frontrunner_and_book import _causal_pivots

OUT_JSON = REPO_ROOT / "reports" / "w42_day90_book_final_dev.json"


def run_fr_w42(sym: str, sid: int, piv_l: int, piv_r: int, sl_m: float, lock_trig: float, lock_lvl: float, trail_m: float, strong_bar: bool, ema_n: int = 0) -> list:
    df = _load_dev(sym, 60)
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"FR42_{sym}", sid, "backtester", STARTING_EQ, max_trades_per_day_per_pair=12), eng)
    atr = _atr(df, 14).shift(1).to_numpy()
    ema = df["close"].ewm(span=ema_n, adjust=False).mean().shift(1).to_numpy() if ema_n > 0 else None
    opens, highs, lows, closes = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    ph, pl = _causal_pivots(highs, lows, piv_l, piv_r)
    active_hi, active_lo = [], []
    i, n = max(60, ema_n + 5), len(df)
    while i < n - 3:
        if np.isfinite(ph[i]):
            active_hi.append((float(ph[i]), i))
        if np.isfinite(pl[i]):
            active_lo.append((float(pl[i]), i))
        active_hi = [(p, ci) for (p, ci) in active_hi if (i - ci) <= 150 and highs[i] < p]
        active_lo = [(p, ci) for (p, ci) in active_lo if (i - ci) <= 150 and lows[i] > p]
        ts = idxs[i + 1]
        if ts < DEV_START:
            i += 1
            continue
        if ts >= DEV_END:
            break
        a = float(atr[i])
        if not (np.isfinite(a) and a > 0):
            i += 1
            continue
        c_now, c_prev = float(closes[i]), float(closes[i - 2])
        bar_up = (not strong_bar) or (closes[i] > opens[i])
        bar_dn = (not strong_bar) or (closes[i] < opens[i])
        ok_l = ema is None or (np.isfinite(ema[i]) and c_now > float(ema[i]))
        ok_s = ema is None or (np.isfinite(ema[i]) and c_now < float(ema[i]))
        hi_c = [(p - c_now, p) for (p, _) in active_hi if 0.15 * a <= (p - c_now) <= 1.8 * a]
        lo_c = [(c_now - p, p) for (p, _) in active_lo if 0.15 * a <= (c_now - p) <= 1.8 * a]
        dr, lvl, entry = 0, 0.0, 0.0
        if hi_c and c_now > c_prev and bar_up and ok_l:
            _, lvl = min(hi_c, key=lambda x: x[0])
            trig = lvl - 0.25 * a
            if highs[i + 1] >= trig and opens[i + 1] < lvl:
                dr, entry = 1, max(float(opens[i + 1]), trig)
        elif lo_c and c_now < c_prev and bar_dn and ok_s:
            _, lvl = min(lo_c, key=lambda x: x[0])
            trig = lvl + 0.25 * a
            if lows[i + 1] <= trig and opens[i + 1] > lvl:
                dr, entry = -1, min(float(opens[i + 1]), trig)
        if dr == 0:
            i += 1
            continue
        sl = entry - dr * sl_m * a
        cur_sl, armed, peak = sl, False, entry
        x_idx = min(i + 72, n - 1)
        x_px, rsn = float(closes[x_idx]), "time_72h"
        for j in range(i + 1, min(i + 73, n)):
            hit = eng.resolve_bar_exit(dr, float(opens[j]), float(highs[j]), float(lows[j]), cur_sl, None)
            if hit is not None:
                x_px, rsn = hit
                x_idx = j
                break
            fav = float(highs[j]) if dr == 1 else float(lows[j])
            if dr * (fav - peak) > 0:
                peak = fav
            if not armed and dr * (fav - (lvl + dr * lock_trig * a)) >= 0:
                armed = True
                cur_sl = lvl + dr * lock_lvl * a
            if armed:
                cand = peak - dr * trail_m * a
                if dr * (cand - cur_sl) > 0:
                    cur_sl = cand
        if dr == 1:
            active_hi = [(p, ci) for (p, ci) in active_hi if p != lvl]
        else:
            active_lo = [(p, ci) for (p, ci) in active_lo if p != lvl]
        if idxs[x_idx] < DEV_END and pm.request_signal_slot(f"{sym}_{ts.strftime('%Y-%m-%d_%H_%M')}", ts.strftime("%Y-%m-%d")):
            lots, ru, er = pm.calculate_position_size(sym, entry, sl, 0.01)
            res = eng.execute_trade(sym, dr, entry, x_px, lots, ts, idxs[x_idx], rsn, sl, None, _sp(sp, i + 1), risk_usd_override=ru)
            pm.log_trade_from_execution(sym, ts.strftime("%Y-%m-%d"), res, er, ru)
        i = x_idx + 1
    return _clip(pm.trades)


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    if not rep.passed:
        raise RuntimeError(rep.format())

    days = pd.date_range(DEV_START, DEV_END - pd.Timedelta(days=1), freq="D", tz="UTC")
    fr_cands = {
        "XAU_p84_sb_tr06_e0": run_fr_w42("XAUUSD", 12, 8, 4, 2.5, 0.30, 0.15, 0.60, True, 0),
        "XAU_p84_sb_tr08_e50": run_fr_w42("XAUUSD", 12, 8, 4, 3.0, 0.35, 0.15, 0.80, True, 50),
        "UJ_p84_sb_tr06_e0": run_fr_w42("USDJPY", 13, 8, 4, 2.5, 0.30, 0.15, 0.60, True, 0),
        "UJ_p84_sb_tr08_e50": run_fr_w42("USDJPY", 13, 8, 4, 3.0, 0.35, 0.15, 0.80, True, 50),
        "UJ_p105_sb_tr10_e50": run_fr_w42("USDJPY", 13, 10, 5, 3.0, 0.40, 0.20, 1.00, True, 50),
    }
    for k, tr in fr_cands.items():
        r = _summ(k, tr, days)
        print(f"{k:<24} Tr={r['tr']:>4} ({r['tr_yr']:>5.1f}/yr) Ret={r['ret_pct']:>+7.2f}% PF={r['pf']:.2f} DD={r['dd_pct']:.2f}% WR={r['wr_pct']:.1f}% W/L={r['wl']:.2f}")

    best_xau_fr = max(("XAU_p84_sb_tr06_e0", "XAU_p84_sb_tr08_e50"), key=lambda k: _summ(k, fr_cands[k], days)["pf"])
    best_uj_fr = max(("UJ_p84_sb_tr06_e0", "UJ_p84_sb_tr08_e50", "UJ_p105_sb_tr10_e50"), key=lambda k: _summ(k, fr_cands[k], days)["pf"])

    book = {
        "1_Gold_BO_3TF": run_bo_cal("XAUUSD", (30, 60, 240), 2.8, 2.5, 72, True, 100),
        "2_Yen_BO_H1": run_bo_cal("USDJPY", (60,), 2.5, 2.5, 43, False, 0),
        "3_London_BO_M15": test_london_bo(0.15, 2.0),
        "4_NY_OpenMom_M5": test_ny_open_mom_v2(20, 1.4, 2.8, 0.50, 2.0),
        "5_Nasdaq_Dip_D1": run_dip_cal(1.0, 5, 200),
        "6_Gold_FR_H1": fr_cands[best_xau_fr],
        "7_Yen_FR_H1": fr_cands[best_uj_fr],
    }
    srows = {k: _summ(k, tr, days) for k, tr in book.items()}
    inv_w = {k: 1.0 / max(srows[k]["dd_pct"], 2.0) for k in book}
    mw = sum(inv_w.values()) / len(inv_w)
    bal_w = {k: v / mw for k, v in inv_w.items()}
    bal_d = sum(_daily(book[k], days) * bal_w[k] for k in book)
    eq = bal_d.cumsum()
    dd = float((eq.cummax().clip(lower=0) - eq).max()) / STARTING_EQ * 100.0
    ret = float(bal_d.sum()) / STARTING_EQ * 100.0
    ms = bal_d.resample("ME").sum() / STARTING_EQ * 100.0
    print(f"\nBOOK_BALANCED_7 (DEV 2020-2023, 1x): Ret {ret:+.2f}% ({ret/48:+.2f}%/mo) | DD {dd:.2f}% | Calmar {(ret/4)/dd:.2f} | GrMo {float((ms>0).mean()*100):.1f}% | WrstMo {float(ms.min()):+.2f}%")
    OUT_JSON.write_text(json.dumps({"dev": "2020-2023", "sleeves": srows, "balanced_weights": bal_w, "book_bal": {"ret_pct": round(ret, 2), "mo_pct": round(ret/48, 2), "dd_pct": round(dd, 2), "calmar": round((ret/4)/dd, 2), "gr_mo_pct": round(float((ms>0).mean()*100), 1), "worst_mo_pct": round(float(ms.min()), 2)}}, indent=2))


if __name__ == "__main__":
    main()

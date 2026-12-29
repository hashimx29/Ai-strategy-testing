"""WAVE 67: Frozen 4-Sleeve Non-USDJPY Day 90 Book (US100 + Gold only) across 2018-2026.

Drops all 3 USDJPY sleeves (2_Yen_BO_H1, 3_London_BO_M15, 7_Yen_FR_H1+M15).
Keeps exact frozen W66 parameters for:
  - 1_Gold_BO_3TF
  - 4_NY_OpenMom_M5
  - 5_Nasdaq_Dip_D1
  - 6_Gold_FR_H1+M5

Uses frozen W66 2021-2026 inverse-DD weights (NO 2018-2020 lookahead for weights).
Note: Dropping USDJPY after seeing 2018-2020 is post-hoc selection — treat as diagnostic.
Reports static $10,000 base (no compounding), 1x AND 2x costs, for:
  - 2021-2026 (video period)
  - 2018-2020 (holdout)
  - 2018-2026 (full 8.54 yrs)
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
from BacktesterScripts.holdout_2018_2020_day90_book_v3_ONCE import (
    HO_END,
    HO_START,
    STARTING_EQ,
    _dip as ho_dip,
    _fr_shared as ho_fr,
    _gold_bo as ho_gbo,
    _nyom as ho_nyom,
)
from BacktesterScripts.retweak_frame_grounded_day90 import _atr
from BacktesterScripts.retweak_creator_frontrunner_and_book import _causal_pivots
from BacktesterScripts.w55_day90_full_7_book import _metrics, _sp

OUT_JSON = REPO_ROOT / "reports" / "w67_no_usdjpy_4sleeve_book.json"
KEEP = ("1_Gold_BO_3TF", "4_NY_OpenMom_M5", "5_Nasdaq_Dip_D1", "6_Gold_FR_H1+M5")


def _vid_gold_bo(cm: float) -> tuple[pd.Series, dict]:
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig("GBO67", 7, "backtester", STARTING_EQ, max_trades_per_day_per_pair=6), eng)
    ref = None
    for tf in (30, 60, 240):
        df = load_video_bars("XAUUSD", tf)
        if ref is None:
            ref = df
        a = _atr(df, 20).shift(1).to_numpy()
        mid = df["close"].rolling(20).mean().shift(1).to_numpy()
        sd = df["close"].rolling(20).std(ddof=1).shift(1).to_numpy()
        ub = mid + 3.2 * sd
        ema = df["close"].ewm(span=200, adjust=False).mean().shift(1).to_numpy()
        opens, highs, lows, closes = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
        sp = df["spread"].to_numpy() if "spread" in df.columns else None
        idxs = df.index
        i, n = 205, len(df)
        while i < n - 2:
            ai, u = float(a[i]), float(ub[i])
            if np.isfinite(ema[i]) and closes[i] > float(ema[i]) and np.isfinite(ai) and ai > 0 and np.isfinite(u) and closes[i] > u and closes[i - 1] <= ub[i - 1]:
                entry = float(opens[i + 1])
                sl = entry - 1.6 * ai
                cur_sl, peak = sl, entry
                x_idx = min(i + 84, n - 1)
                x_px, rsn = float(closes[x_idx]), "time_84b"
                for j in range(i + 1, min(i + 85, n)):
                    hit = eng.resolve_bar_exit(1, float(opens[j]), float(highs[j]), float(lows[j]), cur_sl, None)
                    if hit is not None:
                        x_px, rsn, x_idx = hit[0], hit[1], j
                        break
                    if tf == 30:
                        peak = max(peak, float(highs[j]))
                        cur_sl = max(cur_sl, peak - 2.5 * ai)
                ts_in = idxs[i + 1]
                if pm.request_signal_slot(f"XAUUSD_{tf}", ts_in.strftime("%Y-%m-%d")):
                    lots, ru, er = pm.calculate_position_size("XAUUSD", entry, sl, 0.01)
                    res = eng.execute_trade("XAUUSD", 1, entry, x_px, lots, ts_in, idxs[x_idx], rsn, sl, None, _sp(sp, i + 1), risk_usd_override=ru)
                    pm.log_trade_from_execution(f"XAUUSD_{tf}", ts_in.strftime("%Y-%m-%d"), res, er, ru)
                i = x_idx + 1
            else:
                i += 1
    return _metrics("1_Gold_BO_3TF", pm.trades, ref)


def _vid_nyom(cm: float) -> tuple[pd.Series, dict]:
    df = load_video_bars("US100", 5)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False)
    pm = PositionManager(PositionManagerConfig("NYOM67", 10, "backtester", STARTING_EQ), eng)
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


def _vid_dip(cm: float) -> tuple[pd.Series, dict]:
    df = load_video_bars("US100", 1440)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig("DIP67", 11, "backtester", STARTING_EQ), eng)
    a14 = _atr(df, 14).shift(1).to_numpy()
    drop1 = (df["close"].shift(1) - df["close"].shift(2)).to_numpy()
    opens, highs, lows, closes = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    i, n = 25, len(df)
    while i < n - 7:
        if np.isfinite(a14[i]) and a14[i] > 0 and np.isfinite(drop1[i]) and drop1[i] <= -0.9 * a14[i]:
            entry = float(opens[i])
            sl = entry - 4.0 * float(a14[i])
            x_idx = min(i + 6, n - 1)
            x_px, rsn = float(closes[x_idx]), "time_6d"
            for j in range(i, min(i + 7, n)):
                hit = eng.resolve_bar_exit(1, float(opens[j]), float(highs[j]), float(lows[j]), sl, None)
                if hit is not None:
                    x_px, rsn, x_idx = hit[0], hit[1], j
                    break
            if pm.request_signal_slot("US100", idxs[i].strftime("%Y-%m-%d")):
                lots, ru, er = pm.calculate_position_size("US100", entry, sl, 0.01)
                res = eng.execute_trade("US100", 1, entry, x_px, lots, idxs[i], idxs[x_idx], rsn, sl, None, _sp(sp, i), risk_usd_override=ru)
                pm.log_trade_from_execution("US100", idxs[i].strftime("%Y-%m-%d"), res, er, ru)
            i = x_idx + 1
        else:
            i += 1
    return _metrics("5_Nasdaq_Dip_D1", pm.trades, df)


def _vid_gold_fr(cm: float) -> tuple[pd.Series, dict]:
    h1 = load_video_bars("XAUUSD", 60)
    mt = load_video_bars("XAUUSD", 5)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig("FR67_XAU", 12, "backtester", STARTING_EQ, max_trades_per_day_per_pair=20), eng)
    atr = _atr(h1, 14).shift(1).to_numpy()
    h_o, h_h, h_l, h_c, h_ns = h1["open"].to_numpy(), h1["high"].to_numpy(), h1["low"].to_numpy(), h1["close"].to_numpy(), h1.index.asi8
    ph, pl_arr = _causal_pivots(h_h, h_l, 13, 6)
    m_o, m_h, m_l, m_c = mt["open"].to_numpy(), mt["high"].to_numpy(), mt["low"].to_numpy(), mt["close"].to_numpy()
    m_sp = mt["spread"].to_numpy() if "spread" in mt.columns else None
    m_idx, m_ns = mt.index, mt.index.asi8

    active_hi, active_lo = [], []
    i, n = 40, len(h1)
    while i < n - 3:
        if np.isfinite(ph[i]):
            active_hi.append((float(ph[i]), i))
        if np.isfinite(pl_arr[i]):
            active_lo.append((float(pl_arr[i]), i))
        active_hi = [(p, ci) for (p, ci) in active_hi if (i - ci) <= 200 and h_h[i] < p]
        active_lo = [(p, ci) for (p, ci) in active_lo if (i - ci) <= 200 and h_l[i] > p]
        a = float(atr[i])
        if not (np.isfinite(a) and a > 0):
            i += 1
            continue
        c_now, c_prev = float(h_c[i]), float(h_c[i - 1])
        hi_c = [(p - c_now, p) for (p, _) in active_hi if 0.05 * a <= (p - c_now) <= 1.5 * a]
        lo_c = [(c_now - p, p) for (p, _) in active_lo if 0.05 * a <= (c_now - p) <= 1.5 * a]
        dr, lvl, trig = 0, 0.0, 0.0
        if hi_c and c_now >= c_prev:
            _, lvl = min(hi_c, key=lambda x: x[0])
            trig = lvl - 0.25 * a
            if h_h[i + 1] >= trig and h_o[i + 1] < lvl:
                dr = 1
        elif lo_c and c_now <= c_prev:
            _, lvl = min(lo_c, key=lambda x: x[0])
            trig = lvl + 0.25 * a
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
        sl = entry - dr * 6.0 * a
        cur_sl, armed, peak = sl, False, entry
        arm_px = entry + dr * 0.50 * a
        end_j = min(int(np.searchsorted(m_ns, m_ns[ent_j] + 960 * 3600 * 10**9, side="right")), len(m_o) - 1)
        x_j, x_px, rsn = end_j, float(m_c[end_j]), "time_960h"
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
                be = entry + dr * 0.30 * a
                if dr * (be - cur_sl) > 0:
                    cur_sl = be
            if armed:
                cand = peak - dr * 36.0 * a
                if dr * (cand - cur_sl) > 0:
                    cur_sl = cand
        if dr == 1:
            active_hi = [(p, ci) for (p, ci) in active_hi if p != lvl]
        else:
            active_lo = [(p, ci) for (p, ci) in active_lo if p != lvl]
        ts_in, ts_out = m_idx[ent_j], m_idx[x_j]
        if pm.request_signal_slot(f"XAUUSD_{ts_in.strftime('%Y-%m-%d_%H_%M')}", ts_in.strftime("%Y-%m-%d")):
            sp_v = float(m_sp[ent_j]) if m_sp is not None and np.isfinite(m_sp[ent_j]) and m_sp[ent_j] > 0 else None
            lots, ru, er = pm.calculate_position_size("XAUUSD", entry, sl, 0.01)
            res = eng.execute_trade("XAUUSD", dr, entry, x_px, lots, ts_in, ts_out, rsn, sl, None, sp_v, risk_usd_override=ru)
            pm.log_trade_from_execution("XAUUSD", ts_in.strftime("%Y-%m-%d"), res, er, ru)
        i += 1
    return _metrics("6_Gold_FR_H1+M5", pm.trades, h1)


def _book_stats(s: pd.Series) -> dict:
    yrs = len(s) / 365.25
    eq = s.cumsum()
    dd = float((eq.cummax().clip(lower=0) - eq).max()) / STARTING_EQ * 100.0
    ret = float(s.sum()) / STARTING_EQ * 100.0
    cal = (ret / yrs) / dd if dd > 0 else 0.0
    ms = s.resample("ME").sum()
    by_year = {str(y): round(float(s[s.index.year == y].sum()) / STARTING_EQ * 100.0, 1) for y in sorted(s.index.year.unique())}
    return {
        "years": round(yrs, 2),
        "ret_pct": round(ret, 1),
        "mo_pct": round(ret / (yrs * 12), 2),
        "dd_pct": round(dd, 1),
        "calmar": round(cal, 2),
        "gr_mo_pct": round(float((ms > 0).mean() * 100), 1),
        "worst_mo_pct": round(float(ms.min()) / STARTING_EQ * 100.0, 2),
        "by_year": by_year,
    }


def main() -> None:
    frozen = json.loads((REPO_ROOT / "reports" / "w66_final_7_book_v3.json").read_text())
    # Re-normalize frozen 2021-2026 inverse-DD weights across the 4 kept sleeves (average = 1.0)
    raw_w = {k: frozen["balanced_weights"][k] for k in KEEP}
    mean_w = sum(raw_w.values()) / len(raw_w)
    bal_w = {k: round(v / mean_w, 3) for k, v in raw_w.items()}
    print("Frozen W66 balanced_weights (4 non-USDJPY sleeves, mean=1.0):", bal_w)

    days_ho = pd.date_range(HO_START, HO_END - pd.Timedelta(days=1), freq="D", tz="UTC")
    yrs_ho = len(days_ho) / 365.25
    ref_v = load_video_bars("XAUUSD", 60)
    days_v = pd.date_range(ref_v.index.min().normalize(), ref_v.index.max().normalize(), freq="D", tz="UTC")

    out = {"sleeves_kept": list(KEEP), "frozen_weights_4": bal_w, "results": {}}
    for cm in (1.0, 2.0):
        print(f"\n================ NO-USDJPY 4-SLEEVE BOOK @ {cm:g}x COSTS ================")
        s_ho = {
            "1_Gold_BO_3TF": ho_gbo(cm, days_ho, yrs_ho)[0],
            "4_NY_OpenMom_M5": ho_nyom(cm, days_ho, yrs_ho)[0],
            "5_Nasdaq_Dip_D1": ho_dip(cm, days_ho, yrs_ho)[0],
            "6_Gold_FR_H1+M5": ho_fr("XAUUSD", 12, 5, 13, 6, 200, 0.25, 6.0, 0.50, 0.30, 36.0, 960, cm, days_ho, yrs_ho)[0],
        }
        s_vid = {
            "1_Gold_BO_3TF": _vid_gold_bo(cm)[0].reindex(days_v).fillna(0.0),
            "4_NY_OpenMom_M5": _vid_nyom(cm)[0].reindex(days_v).fillna(0.0),
            "5_Nasdaq_Dip_D1": _vid_dip(cm)[0].reindex(days_v).fillna(0.0),
            "6_Gold_FR_H1+M5": _vid_gold_fr(cm)[0].reindex(days_v).fillna(0.0),
        }
        s_full = {k: pd.concat([s_ho[k], s_vid[k]]).sort_index() for k in KEEP}

        out["results"][f"{cm:g}x"] = {}
        for p_lbl, sdict in (("2018-2020_HO", s_ho), ("2021-2026_VID", s_vid), ("2018-2026_FULL", s_full)):
            eq_s = sum(sdict.values())
            bal_s = sum(sdict[k] * bal_w[k] for k in KEEP)
            st_eq, st_bal = _book_stats(eq_s), _book_stats(bal_s)
            out["results"][f"{cm:g}x"][p_lbl] = {"EQUAL_4": st_eq, "BALANCED_4": st_bal}
            for b_lbl, st in (("EQUAL_4", st_eq), ("BALANCED_4", st_bal)):
                print(f"{p_lbl:<15} {b_lbl:<11} Ret={st['ret_pct']:>+7.1f}% ({st['mo_pct']:+.2f}%/mo) | DD={st['dd_pct']:>5.1f}% | Cal={st['calmar']:>5.2f} | GrMo={st['gr_mo_pct']:>4.1f}% | WrstMo={st['worst_mo_pct']:>+6.2f}%")
            if p_lbl == "2018-2026_FULL":
                print("  BALANCED_4 by year:", " | ".join(f"{y}:{v:+.1f}%" for y, v in st_bal["by_year"].items()))
                print("  EQUAL_4    by year:", " | ".join(f"{y}:{v:+.1f}%" for y, v in st_eq["by_year"].items()))

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

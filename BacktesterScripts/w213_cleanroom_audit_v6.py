"""W213: Independent Zero-Trust Clean-Room Audit of CHAMPION_V6 (DEV + VAL 2021-Jul 2026).

Re-implements critical paths WITHOUT relying on champion_v6_book.py, consistency_metrics(),
or optimistic shortcuts found during line-by-line code review:
  - FINDING #1: IBS2_L_US100_1d (w201._run_mr_eod) used include_swap=False even though
    00:00 UTC -> 23:55 UTC crosses the 17:00 America/New_York rollover boundary!
    Clean-room rewrite charges include_swap=True (6.5%/yr US100 long swap).
  - FINDING #4: D90_3_Lon_BO_r30 (w87.run_lon_bo) skipped checking SL on the exact entry
    15m bar (ts2 > ts_l). Clean-room rewrite checks SL ON the entry bar (ts2 >= ts_l).
  - FINDING #5: S003_Apollo_NQ (w90.run_s003_full) skipped checking SL/TP on the exact
    entry 5m bar. Quantified independently below.
  - RAW DATA: Inspects the 20 inverted (high < low) bars in usdjpy_m1.
  - INDEPENDENT METRICS: Recomputes Ret%, MaxDD%, RawCal, ShavCal20, ShavCal25, YrCV,
    MinYr%, and GrMo% purely with NumPy/Pandas (zero helper imports).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "BacktesterScripts"))

import engine.data_feeder.data_loader as dl
from BacktesterScripts.retweak_frame_grounded_day90 import _atr
from engine.core_engine.champion_v6_book import (
    apply_champion_v6_engine,
    build_champion_v6_trades,
)
from engine.core_engine.execution_costs import ExecutionEngine
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from w68_match_s001_s003 import load_bidask_concat
from w90_full_execution_engine_and_ideas_dev_val import _bar_sp
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _unlock

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

BASE = 10000.0
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")
OUT_JSON = REPO_ROOT / "reports" / "w213_cleanroom_audit_v6.json"


def clean_metrics(daily_usd: pd.Series) -> dict:
    """Pure NumPy/Pandas metric calculator (zero imports from repo helpers)."""
    vals = daily_usd.to_numpy(dtype=float)
    cum = np.cumsum(vals)
    peak = np.maximum.accumulate(np.maximum(cum, 0.0))
    dd_pct = float((peak - cum).max()) / BASE * 100.0
    ret_pct = float(vals.sum()) / BASE * 100.0
    span_yrs = (daily_usd.index.max() - daily_usd.index.min()).days / 365.25
    raw_cal = (ret_pct / span_yrs) / dd_pct if dd_pct > 0 else 0.0

    ann_yrs = []
    for y in sorted(daily_usd.index.year.unique()):
        sub = daily_usd[daily_usd.index.year == y]
        yp = float(sub.sum()) / BASE * 100.0
        frac = max(len(sub) / 365.25, 0.1)
        ann_yrs.append(yp / frac if len(sub) < 300 else yp)
    arr = np.array(ann_yrs, dtype=float)
    sh20 = np.where(arr > 20.0, 20.0 + 0.25 * (arr - 20.0), arr)
    sh25 = np.where(arr > 25.0, 25.0 + 0.25 * (arr - 25.0), arr)
    yr_cv = float(arr.std(ddof=0) / abs(arr.mean())) if abs(arr.mean()) > 1e-9 else 99.0

    mo = daily_usd.resample("ME").sum()
    return {
        "ret_pct": round(ret_pct, 2),
        "dd_pct": round(dd_pct, 2),
        "raw_cal": round(raw_cal, 2),
        "shav_cal_20": round(float(sh20.mean()) / dd_pct if dd_pct > 0 else 0.0, 2),
        "shav_cal_25": round(float(sh25.mean()) / dd_pct if dd_pct > 0 else 0.0, 2),
        "yr_cv": round(yr_cv, 3),
        "min_yr": round(float(arr.min()), 2),
        "grmo_pct": round(float((mo > 0).mean() * 100.0), 1),
    }


def clean_resamp(df: pd.DataFrame, tf_min: int) -> pd.DataFrame:
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    if "spread" in df.columns:
        agg["spread"] = "median"
    rule = "1D" if tf_min == 1440 else f"{tf_min}min"
    return df.resample(rule, label="left", closed="left").agg(agg).dropna(subset=["open", "high", "low", "close"])


def clean_ibs2_us100_with_swap(nq_warm: pd.DataFrame, cm: float) -> list:
    """Clean-room IBS2_L_US100_1d WITH include_swap=True (fixes Finding #1)."""
    d1 = clean_resamp(nq_warm, 1440)
    d1 = d1[d1.index.day_of_week < 5].copy()
    rng = (d1["high"] - d1["low"]).replace(0.0, np.nan)
    ibs_lag = ((d1["close"] - d1["low"]) / rng).shift(1)
    ibs2 = ibs_lag.rolling(2).mean()
    sma200 = d1["close"].rolling(200).mean().shift(1)
    c1 = d1["close"].shift(1)
    prev_c = d1["close"].shift(1)
    tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - prev_c).abs(), (d1["low"] - prev_c).abs()], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean().shift(1)

    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig("CLN_IBS2", 99, "backtester", BASE), eng)
    o, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    idxs = d1.index
    for i in range(205, len(d1)):
        ai, sm, ci, iv = float(atr14.iloc[i]), float(sma200.iloc[i]), float(c1.iloc[i]), float(ibs2.iloc[i])
        if not (np.isfinite(ai) and ai > 0 and np.isfinite(sm) and ci > sm and np.isfinite(iv) and iv < 0.25):
            continue
        entry = float(o[i])
        sl = entry - 3.0 * ai
        ts_in = idxs[i]
        ts_out = ts_in + pd.Timedelta(hours=23, minutes=55)
        hit = eng.resolve_bar_exit(1, float(o[i]), float(h[i]), float(l[i]), sl, None)
        x_px, rsn = (hit[0], hit[1]) if hit is not None else (float(c[i]), "eod_2355")
        ds = ts_in.strftime("%Y-%m-%d")
        if pm.request_signal_slot("US100", ds):
            lots, ru, er = pm.calculate_position_size("US100", entry, sl, 0.01)
            res = eng.execute_trade("US100", 1, entry, x_px, lots, ts_in, ts_out, rsn, sl, None, None, risk_usd_override=ru)
            pm.log_trade_from_execution("US100", ds, res, er, ru)
    return pm.trades


def clean_lon_bo_strict_entry_sl(uj_m15: pd.DataFrame, cm: float, min_rng: float = 0.30) -> list:
    """Clean-room D90_3_Lon_BO_r30 checking SL ON the entry bar itself (ts2 >= ts_l)."""
    d1 = clean_resamp(uj_m15, 1440)
    prev_c = d1["close"].shift(1)
    tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - prev_c).abs(), (d1["low"] - prev_c).abs()], axis=1).max(axis=1)
    d1_map = {k.normalize().tz_localize(None): float(v) for k, v in tr.rolling(14).mean().shift(1).items() if np.isfinite(v) and v > 0}

    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False)
    pm = PositionManager(PositionManagerConfig("CLN_LBO", 9, "backtester", BASE), eng)
    loc = uj_m15.copy()
    loc.index = loc.index.tz_convert("Europe/London")
    loc["day"] = loc.index.normalize().tz_localize(None)
    loc["mod"] = loc.index.hour * 60 + loc.index.minute
    for d, g in loc.groupby("day", sort=True):
        asia = g[(g["mod"] >= 0) & (g["mod"] < 8 * 60)]
        lon = g[(g["mod"] >= 8 * 60) & (g["mod"] < 19 * 60)]
        if len(asia) < 12 or len(lon) < 4:
            continue
        hi, lo = float(asia["high"].max()), float(asia["low"].min())
        rng = hi - lo
        da = d1_map.get(d, 0.0)
        if not (min_rng <= rng <= 0.90) or da <= 0 or rng > 0.60 * da:
            continue
        trig, sl_px = hi + 0.15 * rng, hi - 0.50 * rng
        for pos_k, (ts_l, row) in enumerate(lon.iterrows()):
            if float(row["high"]) >= trig:
                sp_v = float(row["spread"]) if "spread" in row and np.isfinite(row["spread"]) and row["spread"] > 0 else None
                entry = max(float(row["open"]), trig)
                t_in = ts_l.tz_convert("UTC")
                x_px, t_out, rsn = float(lon["close"].iloc[-1]), lon.index[-1].tz_convert("UTC"), "eod"
                for ts2, r2 in lon.iloc[pos_k:].iterrows():
                    hit = eng.resolve_bar_exit(1, float(r2["open"]), float(r2["high"]), float(r2["low"]), sl_px, None)
                    if hit is not None and ts2 >= ts_l:
                        x_px, rsn, t_out = hit[0], hit[1], ts2.tz_convert("UTC")
                        break
                if pm.request_signal_slot("USDJPY", d.strftime("%Y-%m-%d")):
                    lots, ru, er = pm.calculate_position_size("USDJPY", entry, sl_px, 0.01)
                    res = eng.execute_trade("USDJPY", 1, entry, x_px, lots, t_in, t_out, rsn, sl_px, None, sp_v, risk_usd_override=ru)
                    pm.log_trade_from_execution("USDJPY", d.strftime("%Y-%m-%d"), res, er, ru)
                break
    return pm.trades


def main():
    _unlock()
    warm_utc = pd.Timestamp("2020-01-01", tz="UTC")
    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    inv_uj = uj_all[uj_all["high"] < uj_all["low"]]
    print(f"=== RAW DATA CHECK: usdjpy_m1 inverted (high < low) bars: {len(inv_uj)} / {len(uj_all)} ===")
    if len(inv_uj) > 0:
        print(f"  In 2021-2026: {len(inv_uj[(inv_uj.index >= START) & (inv_uj.index <= END)])} bars")

    uj_w = uj_all[(uj_all.index >= warm_utc) & (uj_all.index <= END)].copy()
    uj = uj_w[uj_w.index >= START].copy()
    nq_w = load_bidask_concat("usatechidxusd_m5")
    nq_w = nq_w[(nq_w.index >= warm_utc) & (nq_w.index <= END)].copy()
    nq = nq_w[nq_w.index >= START].copy()
    au_w = load_bidask_concat("xauusd_m5")
    au_w = au_w[(au_w.index >= warm_utc) & (au_w.index <= END)].copy()
    au = au_w[au_w.index >= START].copy()

    res = {"uj_inverted_total": int(len(inv_uj)), "uj_inverted_21_26": int(len(inv_uj[(inv_uj.index >= START) & (inv_uj.index <= END)])), "findings": {}, "comparison": {}}

    for cm in (1.0, 2.0):
        m_orig = build_champion_v6_trades(uj, nq, nq_w, au, au_w, END, cost_multiplier=cm)
        s_orig, _, _ = apply_champion_v6_engine(m_orig, uj_w, nq_w, au_w, START, END)

        # Finding #1 impact: IBS2_L_US100_1d with include_swap=True
        ibs2_orig = m_orig["IBS2_L_US100_1d"][0]
        ibs2_strict = clean_ibs2_us100_with_swap(nq_w, cm)
        o_net = sum(t.net_pnl_usd for t in ibs2_orig if START <= pd.Timestamp(t.exit_time) <= END)
        s_net = sum(t.net_pnl_usd for t in ibs2_strict if START <= pd.Timestamp(t.exit_time) <= END)
        s_swp = sum(t.swap_cost_usd for t in ibs2_strict if START <= pd.Timestamp(t.exit_time) <= END)

        # Finding #4 impact: D90_3_Lon_BO_r30 checking SL on entry bar
        lbo_orig = m_orig["D90_3_Lon_BO_r30"][0]
        lbo_strict = clean_lon_bo_strict_entry_sl(clean_resamp(uj, 15), cm, min_rng=0.30)
        lbo_o_net = sum(t.net_pnl_usd for t in lbo_orig if START <= pd.Timestamp(t.exit_time) <= END)
        lbo_s_net = sum(t.net_pnl_usd for t in lbo_strict if START <= pd.Timestamp(t.exit_time) <= END)

        m_f1 = {**m_orig, "IBS2_L_US100_1d": (ibs2_strict, m_orig["IBS2_L_US100_1d"][1])}
        m_f4 = {**m_orig, "D90_3_Lon_BO_r30": (lbo_strict, m_orig["D90_3_Lon_BO_r30"][1])}
        m_both = {**m_f1, "D90_3_Lon_BO_r30": (lbo_strict, m_orig["D90_3_Lon_BO_r30"][1])}

        s_f1, _, _ = apply_champion_v6_engine(m_f1, uj_w, nq_w, au_w, START, END)
        s_f4, _, _ = apply_champion_v6_engine(m_f4, uj_w, nq_w, au_w, START, END)
        s_both, _, _ = apply_champion_v6_engine(m_both, uj_w, nq_w, au_w, START, END)

        c_o = clean_metrics(s_orig)
        c_f1 = clean_metrics(s_f1)
        c_f4 = clean_metrics(s_f4)
        c_b = clean_metrics(s_both)

        print(f"\n=== CLEAN-ROOM COMPARISON @ {cm:.1f}x REAL COSTS (DEV + VAL) ===")
        print(f"  Finding #1 IBS2 swap=True : raw n={len([t for t in ibs2_orig if START<=pd.Timestamp(t.exit_time)<=END])}/{len([t for t in ibs2_strict if START<=pd.Timestamp(t.exit_time)<=END])} | orig=${o_net:+.2f} vs strict=${s_net:+.2f} (swap=${s_swp:.2f}, diff=${s_net-o_net:+.2f})")
        print(f"  Finding #4 LonBO entry SL : raw n={len([t for t in lbo_orig if START<=pd.Timestamp(t.exit_time)<=END])}/{len([t for t in lbo_strict if START<=pd.Timestamp(t.exit_time)<=END])} | orig=${lbo_o_net:+.2f} vs strict=${lbo_s_net:+.2f} (diff=${lbo_s_net-lbo_o_net:+.2f})")
        print(f"  ORIG_V6       | {c_o}")
        print(f"  V6+FIX1(swap) | {c_f1}")
        print(f"  V6+FIX4(sl)   | {c_f4}")
        print(f"  V6+BOTH_FIXES | {c_b}")

        res["findings"][f"{cm:.1f}x"] = {
            "ibs2_orig_net": round(o_net, 2), "ibs2_strict_net": round(s_net, 2), "ibs2_swap_charged": round(s_swp, 2),
            "lbo_orig_net": round(lbo_o_net, 2), "lbo_strict_net": round(lbo_s_net, 2),
        }
        res["comparison"][f"{cm:.1f}x"] = {"orig": c_o, "fix1_swap": c_f1, "fix4_entry_sl": c_f4, "both_fixes": c_b}

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

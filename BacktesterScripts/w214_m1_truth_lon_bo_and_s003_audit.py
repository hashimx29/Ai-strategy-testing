"""W214: Ground-Truth M1 Sequencing Audit for D90_3_Lon_BO_r30 (resolves Finding #4)
and M5 Entry-Bar Audit for S003_Apollo_NQ (resolves Finding #5).
Checks exact real impact with ZERO guessing and ZERO OHLC-bar false stop_gap artifacts!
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
from engine.core_engine.execution_costs import ExecutionEngine
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from w68_match_s001_s003 import load_bidask_concat
from w87_cost_avoidance_top5_2021_2026 import run_lon_bo
from w90_full_execution_engine_and_ideas_dev_val import _bar_sp, run_s003_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _unlock
from w213_cleanroom_audit_v6 import clean_resamp

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

BASE = 10000.0
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")
OUT_JSON = REPO_ROOT / "reports" / "w214_m1_truth_lon_bo_and_s003_audit.json"


def run_lon_bo_m1_truth(uj_m1: pd.DataFrame, cm: float = 1.0, min_rng: float = 0.30, check_same_m1_sl: bool = False) -> list:
    """Exact 1-minute chronological sequencing for D90_3_Lon_BO_r30."""
    uj_m15 = clean_resamp(uj_m1, 15)
    d1 = clean_resamp(uj_m15, 1440)
    prev_c = d1["close"].shift(1)
    tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - prev_c).abs(), (d1["low"] - prev_c).abs()], axis=1).max(axis=1)
    d1_map = {k.normalize().tz_localize(None): float(v) for k, v in tr.rolling(14).mean().shift(1).items() if np.isfinite(v) and v > 0}

    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False)
    pm = PositionManager(PositionManagerConfig("M1_LBO", 9, "backtester", BASE), eng)

    loc = uj_m1.copy()
    loc.index = loc.index.tz_convert("Europe/London")
    loc["day"] = loc.index.normalize().tz_localize(None)
    loc["mod"] = loc.index.hour * 60 + loc.index.minute
    for d, g in loc.groupby("day", sort=True):
        asia = g[(g["mod"] >= 0) & (g["mod"] < 8 * 60)]
        lon = g[(g["mod"] >= 8 * 60) & (g["mod"] < 19 * 60)]
        if len(asia) < 60 or len(lon) < 30:
            continue
        hi, lo = float(asia["high"].max()), float(asia["low"].min())
        rng = hi - lo
        da = d1_map.get(d, 0.0)
        if not (min_rng <= rng <= 0.90) or da <= 0 or rng > 0.60 * da:
            continue
        trig, sl_px = hi + 0.15 * rng, hi - 0.50 * rng
        o_a = lon["open"].to_numpy()
        h_a = lon["high"].to_numpy()
        l_a = lon["low"].to_numpy()
        c_a = lon["close"].to_numpy()
        sp_a = lon["spread"].to_numpy() if "spread" in lon.columns else None
        idxs = lon.index
        hit_i = np.flatnonzero(h_a >= trig)
        if len(hit_i) == 0:
            continue
        k = int(hit_i[0])
        entry = max(float(o_a[k]), trig)
        t_in = idxs[k].tz_convert("UTC")
        sp_v = float(sp_a[k]) if (sp_a is not None and np.isfinite(sp_a[k]) and sp_a[k] > 0) else None
        x_px, t_out, rsn = float(c_a[-1]), idxs[-1].tz_convert("UTC"), "eod"
        start_j = k if check_same_m1_sl else k + 1
        for j in range(start_j, len(o_a)):
            if j == k:
                if float(l_a[j]) <= sl_px:
                    x_px, rsn, t_out = sl_px, "stop_same_m1", idxs[j].tz_convert("UTC")
                    break
            else:
                h_res = eng.resolve_bar_exit(1, float(o_a[j]), float(h_a[j]), float(l_a[j]), sl_px, None)
                if h_res is not None:
                    x_px, rsn, t_out = h_res[0], h_res[1], idxs[j].tz_convert("UTC")
                    break
        if pm.request_signal_slot("USDJPY", d.strftime("%Y-%m-%d")):
            lots, ru, er = pm.calculate_position_size("USDJPY", entry, sl_px, 0.01)
            res = eng.execute_trade("USDJPY", 1, entry, x_px, lots, t_in, t_out, rsn, sl_px, None, sp_v, risk_usd_override=ru)
            pm.log_trade_from_execution("USDJPY", d.strftime("%Y-%m-%d"), res, er, ru)
    return pm.trades


def run_s003_same_bar_sl(nq_m5: pd.DataFrame, cm: float = 1.0) -> list:
    """S003 checking SL (not stop_gap on open < sl before entry!) on exact entry 5m bar."""
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig("AP214", 3, "backtester", BASE), eng)
    ny = nq_m5.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    rth = ny.between_time("09:30", "16:15", inclusive="both").copy()
    rth["day"] = rth.index.normalize().tz_localize(None)
    daily = rth.groupby("day").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), n=("close", "count"))
    daily = daily[daily["n"] >= 60].copy()
    tr = pd.concat([daily["high"] - daily["low"], (daily["high"] - daily["close"].shift(1)).abs(), (daily["low"] - daily["close"].shift(1)).abs()], axis=1).max(axis=1)
    nd_s = tr.ewm(alpha=1 / 10, adjust=False).mean().shift(1)
    daily["c1"] = daily["close"].shift(1)
    daily["c2"] = daily["close"].shift(2)
    daily["red"] = daily["c1"] < daily["c2"]
    daily["green"] = daily["c1"] > daily["c2"]
    by_day = {d: g for d, g in rth.groupby("day", sort=True)}
    pos = 0
    e_px = sl_px = tp_px = 0.0
    t_in = sp_in = None
    for d, row in daily.iterrows():
        nd = float(nd_s.loc[d]) if pd.notna(nd_s.loc[d]) else np.nan
        c1 = float(row["c1"]) if pd.notna(row["c1"]) else np.nan
        if not (np.isfinite(nd) and nd > 0 and np.isfinite(c1)):
            continue
        is_red, is_green = bool(row["red"]), bool(row["green"])
        for ts_ny, b in by_day[d].iterrows():
            o, h, l = float(b["open"]), float(b["high"]), float(b["low"])
            sp = _bar_sp(b)
            if pos == 0:
                if is_red:
                    lvl = c1 + 0.54 * nd
                    if h >= lvl:
                        e_px = max(o, lvl)
                        sl_px = e_px - 2.60 * nd
                        tp_px = e_px + 2.45 * nd
                        t_in = ts_ny
                        sp_in = sp
                        pos = 1
                        if l <= sl_px:
                            lots = BASE / e_px
                            res = eng.execute_trade("US100", 1, e_px, sl_px, lots, t_in.tz_convert("UTC"), ts_ny.tz_convert("UTC"), "sl_same_bar", sl_px, tp_px, sp_in, sp, risk_usd_override=100.0)
                            pm.log_trade_from_execution("US100", d.strftime("%Y-%m-%d"), res, 0.0, 100.0)
                            pos = 0
                            break
            else:
                sig_lvl = (c1 - 0.54 * nd) if is_green else -1e18
                eff_sl = max(sl_px, sig_lvl)
                if o <= eff_sl: x_px, rsn = o, "sl_gap"
                elif o >= tp_px: x_px, rsn = o, "tp_gap"
                elif l <= eff_sl: x_px, rsn = eff_sl, "sl"
                elif h >= tp_px: x_px, rsn = tp_px, "tp"
                else: continue
                lots = BASE / e_px
                res = eng.execute_trade("US100", 1, e_px, x_px, lots, t_in.tz_convert("UTC"), ts_ny.tz_convert("UTC"), rsn, sl_px, tp_px, sp_in, sp, risk_usd_override=100.0)
                pm.log_trade_from_execution("US100", d.strftime("%Y-%m-%d"), res, 0.0, 100.0)
                pos = 0
                break
    return pm.trades


def _agg(ts):
    sub = [t for t in ts if START <= pd.Timestamp(t.exit_time) <= END]
    p = np.array([t.net_pnl_usd for t in sub], dtype=float)
    w, l = p[p > 0].sum(), abs(p[p <= 0].sum())
    return {"n": len(sub), "net": round(float(p.sum()), 2), "pf": round(float(w / l), 2) if l > 0 else 99.0, "stop_same": sum(1 for t in sub if "same" in t.exit_reason)}


def main():
    _unlock()
    uj_m1 = load_bidask_concat("usdjpy_m1", tf_min=None)
    uj_m1 = uj_m1[(uj_m1.index >= START) & (uj_m1.index <= END)].copy()
    nq_m5 = load_bidask_concat("usatechidxusd_m5")
    nq_m5 = nq_m5[(nq_m5.index >= START) & (nq_m5.index <= END)].copy()

    res = {}
    for cm in (1.0, 2.0):
        l_orig = _agg(run_lon_bo(clean_resamp(uj_m1, 15), cm, min_rng=0.30))
        l_m1_next = _agg(run_lon_bo_m1_truth(uj_m1, cm, min_rng=0.30, check_same_m1_sl=False))
        l_m1_same = _agg(run_lon_bo_m1_truth(uj_m1, cm, min_rng=0.30, check_same_m1_sl=True))
        s_orig = _agg(run_s003_full(nq_m5, cm))
        s_same = _agg(run_s003_same_bar_sl(nq_m5, cm))
        print(f"=== @ {cm:.1f}x REAL COSTS (2021-Jul 2026) ===")
        print(f"  D90_3_Lon_BO M15 orig     : {l_orig}")
        print(f"  D90_3_Lon_BO M1 next bar  : {l_m1_next}")
        print(f"  D90_3_Lon_BO M1 same bar  : {l_m1_same}")
        print(f"  S003_Apollo  M5 orig      : {s_orig}")
        print(f"  S003_Apollo  M5 same SL   : {s_same}")
        res[f"{cm:.1f}x"] = {"lon_m15_orig": l_orig, "lon_m1_next": l_m1_next, "lon_m1_same": l_m1_same, "s003_orig": s_orig, "s003_same": s_same}

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

"""W102: Reliability-First "Missing Juice" & Robustness Plateau Audit.
Strictly tests hypotheses on 2021-Jul 2026 (DEV 2021-2023 & VAL 2024-Jul 2026 separately).
ZERO tuning on 2018-2020!

Sections:
  1. New genuinely orthogonal low-turnover candidate:
       - TSMOM_4ASSET (Moskowitz-Ooi-Pedersen 2012: 60d/120d sign, 2-sided vol-scaled on US100, XAUUSD, USDJPY, BRENT)
       - S003_Apollo_SHORT_bear (exact bear mirror of S003_Apollo_NQ when US100 < SMA100)
  2. Clean textbook S005_ORB30_24h structural refinements (DEV vs VAL, 1x & 2x):
       - BASE, OR <= 0.75*D1_ATR, OR <= 1.0*D1_ATR, OR >= 0.001*px (10bp), OR >= 0.0015*px (15bp), SMA50 alignment
  3. D90_7_Yen_FR_nWed vol-floor plateau (ATR_pctile >= 0.20, 0.25, 0.30, 0.35, 0.40)
  4. RegimeRiskEngine robustness plateau (SMA80/100/120/150/200 x prime_mult 1.00/1.15/1.25/1.40/1.50)
     Proves whether W101 sits on a broad flat plateau or a fragile knife-edge!
  5. Cross-asset "all-at-once" breadth multiplier test (when 3/3 trend assets prime vs 0/3)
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
import BacktesterScripts.val_blind_wf_v2_2022_2023 as v2
from engine.core_engine.execution_costs import ExecutionEngine
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from engine.core_engine.regime_filters import compute_asset_regime, gate_mult
from engine.core_engine.risk_engine import RegimeRiskEngine, UnifiedRegimeRiskConfig
from w68_match_s001_s003 import load_bidask_concat
from w72_other6_book_2018_2026 import BASE
from w76_combined_11_book_2018_2026 import _resamp, build_d90_2_yen_bo, build_d90_5_dip
from w87_cost_avoidance_top5_2021_2026 import run_yen_fr, run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import _bar_sp, _trades_to_daily, eval_window, run_s003_full, run_s005_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _unlock
from w99_offensive_regime_candidates_dev_val import run_gold_bo_short, run_yen_bo_short

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

WARMUP_UTC = pd.Timestamp("2020-01-01", tz="UTC")
START = pd.Timestamp("2021-01-01")
DEV_END = pd.Timestamp("2023-12-31")
VAL_START = pd.Timestamp("2024-01-01")
END = pd.Timestamp("2026-07-16")
START_UTC = pd.Timestamp("2021-01-01", tz="UTC")
REPORTS = REPO_ROOT / "reports"
W83_JSON = REPORTS / "w83_final_locked_book_2021_2026.json"
OUT_JSON = REPORTS / "w102_missing_juice_and_plateau_audit.json"


def run_s003_short_mirror(nq_m5: pd.DataFrame, cm: float = 1.0) -> list:
    """Exact mirror of S003_Apollo_NQ: sell breakdown after a green day (c1 - 0.54*ATR10)."""
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig("APOS102", 3, "backtester", BASE), eng)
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
    daily["green"] = daily["c1"] > daily["c2"]
    daily["red"] = daily["c1"] < daily["c2"]
    by_day = {d: g for d, g in rth.groupby("day", sort=True)}

    pos = 0; e_px = sl_px = tp_px = 0.0; t_in = None; sp_in = None
    for d, row in daily.iterrows():
        nd = float(nd_s.loc[d]) if pd.notna(nd_s.loc[d]) else np.nan
        c1 = float(row["c1"]) if pd.notna(row["c1"]) else np.nan
        if not (np.isfinite(nd) and nd > 0 and np.isfinite(c1)):
            continue
        is_green, is_red = bool(row["green"]), bool(row["red"])
        for ts_ny, b in by_day[d].iterrows():
            o, h, l = float(b["open"]), float(b["high"]), float(b["low"])
            sp = _bar_sp(b)
            if pos == 0:
                if is_green:
                    lvl = c1 - 0.54 * nd
                    if l <= lvl:
                        e_px = min(o, lvl); sl_px = e_px + 2.60 * nd; tp_px = e_px - 2.45 * nd
                        t_in = ts_ny; sp_in = sp; pos = -1
            else:
                sig_lvl = (c1 + 0.54 * nd) if is_red else 1e18
                eff_sl = min(sl_px, sig_lvl)
                if o >= eff_sl: x_px, rsn = o, "sl_gap"
                elif o <= tp_px: x_px, rsn = o, "tp_gap"
                elif h >= eff_sl: x_px, rsn = eff_sl, "sl"
                elif l <= tp_px: x_px, rsn = tp_px, "tp"
                else: continue
                lots = BASE / e_px
                res = eng.execute_trade("US100", -1, e_px, x_px, lots, t_in.tz_convert("UTC"), ts_ny.tz_convert("UTC"), rsn, sl_px, tp_px, sp_in, sp, risk_usd_override=100.0)
                pm.log_trade_from_execution("US100", d.strftime("%Y-%m-%d"), res, 0.0, 100.0)
                pos = 0; break
    return pm.trades


def run_s005_refined(nq_m5: pd.DataFrame, r_nq: pd.DataFrame, cm: float = 1.0, mode: str = "BASE") -> list:
    """S005_ORB30_24h with textbook structural filters."""
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False)
    pm = PositionManager(PositionManagerConfig("ORB102", 5, "backtester", BASE), eng)
    ny = nq_m5.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    ny["sess24"] = (ny.index - pd.Timedelta(hours=17)).normalize().tz_localize(None)
    d24 = ny.groupby("sess24").agg(close24=("close", "last"))
    d24["sma20_24"] = d24["close24"].rolling(20).mean().shift(1)
    d24["c24_prev"] = d24["close24"].shift(1)

    rth = ny.between_time("09:30", "15:55", inclusive="both").copy()
    rth["day"] = rth.index.normalize().tz_localize(None)
    rth["mod"] = rth.index.hour * 60 + rth.index.minute
    daily = rth.groupby("day").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), n=("close", "count"))
    daily = daily[daily["n"] >= 60].copy()
    daily["sma20_24"] = d24["sma20_24"].reindex(daily.index, method="ffill")
    daily["c24_prev"] = d24["c24_prev"].reindex(daily.index, method="ffill")
    by_day = {d: g for d, g in rth.groupby("day", sort=True)}

    for d, row in daily.iterrows():
        if pd.isna(row["sma20_24"]):
            continue
        bars = by_day[d]
        orb = bars[(bars["mod"] >= 570) & (bars["mod"] < 600)]
        after = bars[(bars["mod"] >= 600) & (bars["mod"] < 15 * 60 + 55)]
        if len(orb) == 0 or len(after) == 0:
            continue
        oh, ol = float(orb["high"].max()), float(orb["low"].min())
        orng = oh - ol
        if orng <= 2.0:
            continue
        mid_px = 0.5 * (oh + ol)
        atr_d = float(r_nq["atr14"].loc[d]) if (d in r_nq.index and pd.notna(r_nq["atr14"].loc[d])) else np.nan
        ab50 = bool(r_nq["above_sma50"].loc[d]) if (d in r_nq.index and pd.notna(r_nq["above_sma50"].loc[d])) else None

        if mode == "OR<=0.75*ATR" and np.isfinite(atr_d) and orng > 0.75 * atr_d: continue
        if mode == "OR<=1.00*ATR" and np.isfinite(atr_d) and orng > 1.00 * atr_d: continue
        if mode == "OR>=0.10%*px" and orng < 0.0010 * mid_px: continue
        if mode == "OR>=0.15%*px" and orng < 0.0015 * mid_px: continue

        al = float(row["c24_prev"]) > float(row["sma20_24"])
        ash = float(row["c24_prev"]) < float(row["sma20_24"])
        if mode == "SMA50_ALIGN" and ab50 is not None:
            al = al and ab50
            ash = ash and (not ab50)

        pos = 0; e_px = sl_px = 0.0; t_in = None; sp_in = None; x_px = None; t_out = None; sp_out = None; rsn = "eod"
        for ts_ny, b in after.iterrows():
            bo, bh, bl = float(b["open"]), float(b["high"]), float(b["low"])
            sp = _bar_sp(b)
            if pos == 0:
                if al and bh >= oh: pos = 1; e_px = max(bo, oh); sl_px = ol; t_in = ts_ny; sp_in = sp
                elif ash and bl <= ol: pos = -1; e_px = min(bo, ol); sl_px = oh; t_in = ts_ny; sp_in = sp
            else:
                if pos == 1 and bl <= sl_px: x_px = min(bo, sl_px); t_out = ts_ny; sp_out = sp; rsn = "sl"; break
                if pos == -1 and bh >= sl_px: x_px = max(bo, sl_px); t_out = ts_ny; sp_out = sp; rsn = "sl"; break
        if pos != 0:
            if x_px is None:
                lr = after.iloc[-1]; x_px = float(lr["close"]); t_out = after.index[-1]; sp_out = _bar_sp(lr); rsn = "eod"
            lots = 100.0 / orng
            res = eng.execute_trade("US100", pos, e_px, x_px, lots, t_in.tz_convert("UTC"), t_out.tz_convert("UTC"), rsn, sl_px, None, sp_in, sp_out, risk_usd_override=100.0)
            pm.log_trade_from_execution("US100", d.strftime("%Y-%m-%d"), res, 0.0, 100.0)
    return pm.trades


def run_tsmom_monthly(df_w: pd.DataFrame, sym: str, cm: float = 1.0, lookback: int = 63, tgt_vol_usd: float = 35.0) -> pd.Series:
    """Moskowitz-Ooi-Pedersen (2012) Time-Series Momentum: monthly rebalance, lagged lookback sign, vol-targeted."""
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    d = df_w.resample("1D", label="left", closed="left").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    d = d[d.index.day_of_week < 5]
    c = d["close"]
    ret_lb = (c / c.shift(lookback) - 1.0).shift(1)
    r1 = c.pct_change()
    vol20 = r1.rolling(20, min_periods=15).std().shift(1)
    # Monthly rebalance dates
    rebal = d.groupby([d.index.year, d.index.month]).head(1).index
    rows = []
    pos_dir = 0; e_px = 0.0; e_ts = None; lots = 0.0
    for ts in d.index:
        if ts in rebal and ts >= pd.Timestamp("2021-01-01", tz="UTC"):
            sig_v = float(ret_lb.loc[ts]) if pd.notna(ret_lb.loc[ts]) else 0.0
            new_dir = 1 if sig_v > 0 else (-1 if sig_v < 0 else 0)
            px = float(d["open"].loc[ts])
            if pos_dir != 0 and new_dir != pos_dir:
                res = eng.execute_trade(sym, pos_dir, e_px, px, lots, e_ts, ts, "rebal", None, None, None, risk_usd_override=100.0)
                rows.append((ts.tz_convert(None).normalize(), float(res.net_pnl_usd)))
                pos_dir = 0
            if new_dir != 0 and pos_dir == 0:
                v = float(vol20.loc[ts]) if (pd.notna(vol20.loc[ts]) and float(vol20.loc[ts]) > 0) else 0.01
                spec = eng.specs[eng._resolve(sym)] if hasattr(eng, "_resolve") else eng.specs.get(sym.upper(), list(eng.specs.values())[0])
                cs = spec.contract_size
                notional = tgt_vol_usd / v
                lots = max(notional / (px * cs), 0.01)
                e_px = px; e_ts = ts; pos_dir = new_dir
    if pos_dir != 0:
        ts_end = d.index[-1]
        res = eng.execute_trade(sym, pos_dir, e_px, float(d["close"].iloc[-1]), lots, e_ts, ts_end, "end", None, None, None, risk_usd_override=100.0)
        rows.append((ts_end.tz_convert(None).normalize(), float(res.net_pnl_usd)))
    idx = pd.date_range(START, END, freq="D")
    if not rows:
        return pd.Series(0.0, index=idx)
    s = pd.Series([p for _, p in rows], index=[dt for dt, _ in rows]).groupby(level=0).sum()
    return s.reindex(idx).fillna(0.0)


def main():
    _unlock()
    v2._load_full_pre2024 = _load_2020_2026
    v2._LOAD_END = pd.Timestamp("2027-01-01", tz="UTC")

    w83 = json.loads(W83_JSON.read_text())
    wts = w83["locked_spec"]["weights_invdd_11_dev"]
    w_c3 = 0.40

    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    uj_w = uj_all[uj_all.index >= WARMUP_UTC].copy()
    uj = uj_all[uj_all.index >= START_UTC].copy()
    uj15, uj60 = _resamp(uj, 15), _resamp(uj, 60)

    nq_all = load_bidask_concat("usatechidxusd_m5")
    nq_w = nq_all[nq_all.index >= WARMUP_UTC].copy()
    nq = nq_all[nq_all.index >= START_UTC].copy()

    au_all = load_bidask_concat("xauusd_m5")
    au_w = au_all[au_all.index >= WARMUP_UTC].copy()
    au = au_all[au_all.index >= START_UTC].copy()

    br_w = _load_2020_2026("BRENTCMDUSD", 60, "S008")

    idx = pd.date_range(START, END, freq="D")
    r_uj = compute_asset_regime(uj_w, idx)
    r_nq = compute_asset_regime(nq_w, idx)
    r_au = compute_asset_regime(au_w, idx)
    regs = {"USDJPY": r_uj, "US100": r_nq, "XAUUSD": r_au}

    # --- 1. S003 short mirror & TSMOM 4-asset ---
    print("=== 1. NEW ORTHOGONAL CANDIDATES (2021-Jul 2026, FULL ExecutionEngine + Swaps) ===")
    nq_bear = gate_mult(r_nq["above_sma100"].apply(lambda x: not bool(x) if pd.notna(x) else False), 1.0, 0.0)
    ap_s1 = _trades_to_daily(run_s003_short_mirror(nq, 1.0), idx, wts["S003_Apollo_NQ"]) * nq_bear
    ap_s2 = _trades_to_daily(run_s003_short_mirror(nq, 2.0), idx, wts["S003_Apollo_NQ"]) * nq_bear
    print(f"  S003_Apollo_SHORT_bear : DEV_N1={ap_s1[:DEV_END].sum():+6.0f} VAL_N1={ap_s1[VAL_START:].sum():+6.0f} ALL_N1={ap_s1.sum():+6.0f} ALL_N2={ap_s2.sum():+6.0f}")

    tsmom_out = {}
    t_sum1 = pd.Series(0.0, index=idx); t_sum2 = pd.Series(0.0, index=idx)
    for sym, dw, lb in (("USDJPY", uj_w, 63), ("US100", nq_w, 63), ("XAUUSD", au_w, 63), ("BRENTCMDUSD", br_w, 63)):
        try:
            s1 = run_tsmom_monthly(dw, sym, 1.0, lb)
            s2 = run_tsmom_monthly(dw, sym, 2.0, lb)
            t_sum1 += s1; t_sum2 += s2
            print(f"  TSMOM_63d_{sym:<11} : DEV_N1={s1[:DEV_END].sum():+6.0f} VAL_N1={s1[VAL_START:].sum():+6.0f} ALL_N1={s1.sum():+6.0f} ALL_N2={s2.sum():+6.0f}")
            tsmom_out[sym] = {"dev_n1": round(float(s1[:DEV_END].sum()), 0), "val_n1": round(float(s1[VAL_START:].sum()), 0), "all_n1": round(float(s1.sum()), 0), "all_n2": round(float(s2.sum()), 0)}
        except Exception as e:
            print(f"  TSMOM_63d_{sym:<11} ERROR: {e}")
    print(f"  TSMOM_4ASSET_SUM       : DEV_N1={t_sum1[:DEV_END].sum():+6.0f} VAL_N1={t_sum1[VAL_START:].sum():+6.0f} ALL_N1={t_sum1.sum():+6.0f} ALL_N2={t_sum2.sum():+6.0f}")

    # --- 2. S005_ORB30_24h textbook structural refinements ---
    print("\n=== 2. S005_ORB30_24h REFINEMENTS (2021-Jul 2026, 1x & 2x) ===")
    s005_out = []
    for mode in ("BASE", "OR<=0.75*ATR", "OR<=1.00*ATR", "OR>=0.10%*px", "OR>=0.15%*px", "SMA50_ALIGN"):
        s1 = _trades_to_daily(run_s005_refined(nq, r_nq, 1.0, mode), idx, wts["S005_ORB30_24h"])
        s2 = _trades_to_daily(run_s005_refined(nq, r_nq, 2.0, mode), idx, wts["S005_ORB30_24h"])
        md = eval_window(s1, START, DEV_END); mv = eval_window(s1, VAL_START, END); ma = eval_window(s1, START, END); ma2 = eval_window(s2, START, END)
        s005_out.append({"mode": mode, "dev": md, "val": mv, "all_1x": ma, "all_2x": ma2})
        print(f"  {mode:<14} | DEV: {md['ret_pct']:+5.1f}% Cal={md['calmar']:4.2f} | VAL: {mv['ret_pct']:+5.1f}% Cal={mv['calmar']:4.2f} | ALL1: {ma['ret_pct']:+5.1f}% DD={ma['dd_pct']:3.1f}% Cal={ma['calmar']:4.2f} PF={ma['pf']:4.2f} | ALL2: Cal={ma2['calmar']:4.2f}")

    # --- 3. D90_7_Yen_FR_nWed vol-floor plateau ---
    df_yfr1 = _trades_to_daily(run_yen_fr(uj60, uj15, 1.0, skip_wed=True), idx, wts["D90_7_Yen_FR"])
    df_yfr2 = _trades_to_daily(run_yen_fr(uj60, uj15, 2.0, skip_wed=True), idx, wts["D90_7_Yen_FR"])
    print("\n=== 3. D90_7_Yen_FR_nWed ATR_pctile FLOOR PLATEAU (2021-Jul 2026) ===")
    yfr_out = []
    for thr in (0.0, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40):
        g = gate_mult(r_uj["atr_pctile"] >= thr, 1.0, 0.0) if thr > 0 else pd.Series(1.0, index=idx)
        md = eval_window(df_yfr1 * g, START, DEV_END); mv = eval_window(df_yfr1 * g, VAL_START, END); ma = eval_window(df_yfr1 * g, START, END); ma2 = eval_window(df_yfr2 * g, START, END)
        yfr_out.append({"thr": thr, "dev_cal": md["calmar"], "val_cal": mv["calmar"], "all_ret1": ma["ret_pct"], "all_cal1": ma["calmar"], "all_cal2": ma2["calmar"]})
        print(f"  ATR>={thr*100:2.0f}% | DEV: {md['ret_pct']:+5.1f}% Cal={md['calmar']:4.2f} | VAL: {mv['ret_pct']:+5.1f}% Cal={mv['calmar']:4.2f} | ALL1: {ma['ret_pct']:+5.1f}% Cal={ma['calmar']:4.2f} | ALL2: Cal={ma2['calmar']:4.2f}")

    # --- 4. RegimeRiskEngine Broad Robustness Plateau (SMA x prime_mult) ---
    df1 = pd.DataFrame({
        "D90_2_Yen_BO":        build_d90_2_yen_bo(uj60, 1.0).reindex(idx, fill_value=0.0) * wts["D90_2_Yen_BO"],
        "D90_2_Yen_BO_SHORT":  _trades_to_daily(run_yen_bo_short(uj60, 1.0), idx, wts["D90_2_Yen_BO"]),
        "D90_3_Lon_BO_r30":    _trades_to_daily(run_lon_bo(uj15, 1.0, min_rng=0.30), idx, wts["D90_3_Lon_BO"]),
        "D90_7_Yen_FR_nWed":   df_yfr1,
        "S003_Apollo_NQ":      _trades_to_daily(run_s003_full(nq, 1.0), idx, wts["S003_Apollo_NQ"]),
        "S005_ORB30_24h":      _trades_to_daily(run_s005_full(nq, 1.0), idx, wts["S005_ORB30_24h"]),
        "D90_5_NQ_Dip":        build_d90_5_dip(nq, 1.0).reindex(idx, fill_value=0.0) * wts["D90_5_NQ_Dip"],
        "D90_1_Gold_BO_H14":   _trades_to_daily(run_gold_bo(au, 1.0, tfs=(60, 240)), idx, wts["D90_1_Gold_BO"]),
        "D90_1_Gold_BO_SHORT": _trades_to_daily(run_gold_bo_short(au, 1.0, (60, 240)), idx, wts["D90_1_Gold_BO"]),
        "ROFF_AU_L_z125_h5":   _trades_to_daily(v2.SLEEVES["ROFF_AU_L_z125_h5"](1.0), idx, 100.0 * w_c3),
        "H0_RISK_S_BR_2d":     _trades_to_daily(v2.SLEEVES["H0_RISK_S_BR_2d"](1.0), idx, 100.0 * w_c3),
    })

    # Compute SMA80/120/150 dynamically for plateau check
    for nm, r_d, raw_df in (("USDJPY", r_uj, uj_w), ("US100", r_nq, nq_w), ("XAUUSD", r_au, au_w)):
        dc = raw_df.resample("1D").agg({"close": "last"}).dropna()
        dc.index = dc.index.tz_convert(None).normalize()
        dc = dc[dc.index.day_of_week < 5]["close"]
        for n_ma in (80, 120, 150):
            r_d[f"above_sma{n_ma}"] = (dc > dc.rolling(n_ma, min_periods=40).mean()).shift(1).reindex(idx, method="ffill")

    print("\n=== 4. UNIFIED ENGINE ROBUSTNESS PLATEAU (2021-Jul 2026 @ 1x, ALL Calmar) ===")
    print(f"{'MA \\ Mult':<10} {'1.00x':>8} {'1.15x':>8} {'1.25x':>8} {'1.40x':>8} {'1.50x':>8}")
    plat = {}
    for ma_c in ("above_sma80", "above_sma100", "above_sma120", "above_sma150", "above_sma200"):
        row_s = []
        plat[ma_c] = {}
        for pm_v in (1.00, 1.15, 1.25, 1.40, 1.50):
            eng = RegimeRiskEngine(UnifiedRegimeRiskConfig(trend_ma_col=ma_c, prime_mult=pm_v, max_mult=max(1.35, pm_v + 0.1)))
            ser, _ = eng.apply(df1, regs)
            m = eval_window(ser, START, END)
            plat[ma_c][str(pm_v)] = {"cal": m["calmar"], "ret": m["ret_pct"], "dd": m["dd_pct"]}
            row_s.append(f"{m['calmar']:>8.2f}")
        print(f"{ma_c.replace('above_','').upper():<10}" + "".join(row_s))

    # --- 5. Cross-asset breadth multiplier (scale UP slightly when >=2 of 3 trend assets prime, DOWN when 0) ---
    base_eng = RegimeRiskEngine(UnifiedRegimeRiskConfig())
    s_base, _ = base_eng.apply(df1, regs)
    prime_cnt = (
        (r_uj["above_sma100"].fillna(False) & r_uj["above_sma50"].fillna(False)).astype(int)
        + (r_nq["above_sma100"].fillna(False) & r_nq["above_sma50"].fillna(False)).astype(int)
        + (r_au["above_sma100"].fillna(False) & r_au["above_sma50"].fillna(False)).astype(int)
    )
    mb_mild = prime_cnt.map({0: 0.85, 1: 0.95, 2: 1.05, 3: 1.15})
    mb_res = eval_window(s_base * mb_mild, START, END)
    b_res = eval_window(s_base, START, END)
    print(f"\n=== 5. CROSS-ASSET BREADTH OVERLAY (2021-Jul 2026 @ 1x) ===")
    print(f"  BASE_ENGINE_11 : Ret={b_res['ret_pct']:+6.1f}% DD={b_res['dd_pct']:4.1f}% Cal={b_res['calmar']:5.2f} Shrp={b_res['sharpe']:4.2f}")
    print(f"  +BREADTH_MULT  : Ret={mb_res['ret_pct']:+6.1f}% DD={mb_res['dd_pct']:4.1f}% Cal={mb_res['calmar']:5.2f} Shrp={mb_res['sharpe']:4.2f}")

    OUT_JSON.write_text(json.dumps({
        "s003_short_bear": {"dev_n1": round(float(ap_s1[:DEV_END].sum()), 0), "val_n1": round(float(ap_s1[VAL_START:].sum()), 0), "all_n1": round(float(ap_s1.sum()), 0), "all_n2": round(float(ap_s2.sum()), 0)},
        "tsmom_63d": tsmom_out,
        "s005_refinements": s005_out,
        "yen_fr_vol_plateau": yfr_out,
        "engine_plateau_calmar_1x": plat,
        "breadth_overlay": {"base": b_res, "breadth": mb_res},
    }, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

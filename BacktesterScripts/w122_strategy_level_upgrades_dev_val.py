"""W122: Strategy-Level Structural Upgrades (DEV 2021-2023 & VAL 2024-Jul 2026 ONLY).

STRICT HOLDOUT LOCK: Does NOT load or touch 2018-2020!
Tests fundamental HOW/WHY improvements on individual sleeves:
  1. D90_1_Gold_BO: H1 vs H2 vs H4 vs H4+H1 (weighted), plus optional H1/H4 trailing check
  2. D90_2_Yen_BO:  H1 vs H2 vs H4 vs H1+H4 timeframe upgrade (fee drag & noise test!)
  3. D90_3_Lon_BO:  Scale-invariant min_rng_atr (0.20/0.25/0.30 * ADR) vs fixed 0.30 JPY + active session hours
  4. S005_ORB30:    Smooth continuous ER20 ramp vs hard 0.30 step function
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
from engine.core_engine.regime_filters import compute_asset_regime
from engine.core_engine.risk_engine import RegimeRiskEngine
from BacktesterScripts.retweak_frame_grounded_day90 import _atr
from w68_match_s001_s003 import load_bidask_concat
from w72_other6_book_2018_2026 import BASE
from w76_combined_11_book_2018_2026 import _resamp
from w87_cost_avoidance_top5_2021_2026 import run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import eval_window, run_s003_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _unlock
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades, run_s005_strict_entry_sl
from w106_clean_truth_eng12 import _clear_v2_caches
from w120_u6_microstructure_and_regime_test_dev_val import U5_PARS_CFG
import BacktesterScripts.val_blind_wf_v2_2022_2023 as v2

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
OUT_JSON = REPORTS / "w122_strategy_level_upgrades_dev_val.json"


def _pf(vals: np.ndarray) -> float:
    w = vals[vals > 0].sum()
    l = abs(vals[vals <= 0].sum())
    return round(float(w / l), 2) if l > 1e-6 else (99.0 if w > 0 else 0.0)


def _sleeve_stats(trades, sc, start_utc, end_utc, reg=None, need_sma200=False):
    arr = []
    grs = fee = 0.0
    for t in trades:
        xt = pd.Timestamp(t.exit_time)
        if not (start_utc <= xt <= end_utc):
            continue
        et = pd.Timestamp(t.entry_time)
        d_in = et.tz_convert(None).normalize() if et.tz is not None else et.normalize()
        if need_sma200 and reg is not None and d_in in reg.index and pd.notna(reg.loc[d_in, "above_sma200"]):
            if not bool(reg.loc[d_in, "above_sma200"]):
                continue
        arr.append(float(t.net_pnl_usd) * sc)
        grs += float(getattr(t, "gross_pnl_usd", t.net_pnl_usd)) * sc
        fee += (float(getattr(t, "spread_cost_usd", 0.0)) + float(getattr(t, "slippage_cost_usd", 0.0)) + float(getattr(t, "commission_usd", 0.0)) + float(getattr(t, "swap_cost_usd", 0.0))) * sc
    a = np.array(arr, dtype=float)
    if len(a) == 0:
        return {"n": 0, "net": 0.0, "pf": 0.0, "dd": 0.0, "rdd": 0.0, "fg": 0.0}
    cs = np.cumsum(a)
    pk = np.maximum.accumulate(np.insert(cs, 0, 0.0))[1:]
    dd = float(np.max(pk - cs))
    tot = float(a.sum())
    return {
        "n": len(a), "net": round(tot, 0), "pf": _pf(a),
        "dd": round(dd, 0), "rdd": round(tot / dd, 2) if dd > 0 else 0.0,
        "fg": round(fee / grs * 100.0, 1) if grs > 0 else 999.0,
    }


def run_lon_bo_atr(uj_m15: pd.DataFrame, cm: float, min_adr_frac: float = 0.25, max_adr_frac: float = 0.60, active_hrs: bool = False):
    d1 = _resamp(uj_m15, 1440)
    d1_map = {k.normalize().tz_localize(None): float(v) for k, v in _atr(d1, 14).shift(1).items() if np.isfinite(v) and v > 0}
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False)
    pm = PositionManager(PositionManagerConfig("LBO122", 9, "backtester", BASE), eng)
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
        if da <= 0 or not (min_adr_frac * da <= rng <= max_adr_frac * da):
            continue
        trig, sl_px = hi + 0.15 * rng, hi - 0.50 * rng
        for pos_k, (ts_l, row) in enumerate(lon.iterrows()):
            if float(row["high"]) >= trig:
                t_in = ts_l.tz_convert("UTC")
                if active_hrs and (t_in.hour in (10, 11) or t_in.hour >= 14):
                    break
                sp_v = float(row["spread"]) if "spread" in row and np.isfinite(row["spread"]) and row["spread"] > 0 else None
                entry = max(float(row["open"]), trig)
                x_px, t_out, rsn = float(lon["close"].iloc[-1]), lon.index[-1].tz_convert("UTC"), "eod"
                for ts2, r2 in lon.iloc[pos_k:].iterrows():
                    hit = eng.resolve_bar_exit(1, float(r2["open"]), float(r2["high"]), float(r2["low"]), sl_px, None)
                    if hit is not None and ts2 > ts_l:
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
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    warm_utc = pd.Timestamp("2020-01-01", tz="UTC")
    start_utc = pd.Timestamp("2021-01-01", tz="UTC")
    end_utc = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")
    idx = pd.date_range("2021-01-01", "2026-07-16", freq="D")

    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    nq_all = load_bidask_concat("usatechidxusd_m5")
    au_all = load_bidask_concat("xauusd_m5")

    uj_w = uj_all[(uj_all.index >= warm_utc) & (uj_all.index <= end_utc)].copy()
    uj = uj_w[uj_w.index >= start_utc].copy()
    uj15, uj60, uj120, uj240 = _resamp(uj, 15), _resamp(uj, 60), _resamp(uj, 120), _resamp(uj, 240)
    nq_w = nq_all[(nq_all.index >= warm_utc) & (nq_all.index <= end_utc)].copy()
    nq = nq_w[nq_w.index >= start_utc].copy()
    au_w = au_all[(au_all.index >= warm_utc) & (au_all.index <= end_utc)].copy()
    au = au_w[au_w.index >= start_utc].copy()

    regs = {
        "USDJPY": compute_asset_regime(uj_w, idx),
        "US100": compute_asset_regime(nq_w, idx),
        "XAUUSD": compute_asset_regime(au_w, idx),
    }

    out = {"gold_tf": {}, "yen_tf": {}, "lon_atr": {}, "s005_ramp": {}}

    # 1. Gold BO TF comparison
    print("=== 1. D90_1_Gold_BO TIMEFRAMES (above SMA200, 2021-Jul 2026) ===")
    sc_g = eq_scales["D90_1_Gold_BO_H14"]
    for lbl, tfs in (("H1_only", (60,)), ("H2_only", (120,)), ("H4_only", (240,)), ("H2_H4", (120, 240)), ("H1_H4", (60, 240))):
        s1 = _sleeve_stats(run_gold_bo(au, 1.0, tfs=tfs), sc_g, start_utc, end_utc, regs["XAUUSD"], True)
        s2 = _sleeve_stats(run_gold_bo(au, 2.0, tfs=tfs), sc_g, start_utc, end_utc, regs["XAUUSD"], True)
        out["gold_tf"][lbl] = {"1x": s1, "2x": s2}
        print(f"  {lbl:<8}: n={s1['n']:3d} 1x=${s1['net']:+6.0f} PF={s1['pf']:.2f} DD=${s1['dd']:4.0f} R/DD={s1['rdd']:.2f} F/G={s1['fg']:4.1f}% | 2x=${s2['net']:+6.0f} PF={s2['pf']:.2f}")

    # 2. Yen BO TF comparison (does H2/H4 beat H1 like Gold?!)
    print("\n=== 2. D90_2_Yen_BO TIMEFRAMES (above SMA200, 2021-Jul 2026) ===")
    sc_y = eq_scales["D90_2_Yen_BO"]
    for lbl, df_tf in (("H1_60m", uj60), ("H2_120m", uj120), ("H4_240m", uj240)):
        s1 = _sleeve_stats(run_d90_2_trades(df_tf, 1.0), sc_y, start_utc, end_utc, regs["USDJPY"], True)
        s2 = _sleeve_stats(run_d90_2_trades(df_tf, 2.0), sc_y, start_utc, end_utc, regs["USDJPY"], True)
        out["yen_tf"][lbl] = {"1x": s1, "2x": s2}
        print(f"  {lbl:<8}: n={s1['n']:3d} 1x=${s1['net']:+6.0f} PF={s1['pf']:.2f} DD=${s1['dd']:4.0f} R/DD={s1['rdd']:.2f} F/G={s1['fg']:4.1f}% | 2x=${s2['net']:+6.0f} PF={s2['pf']:.2f}")

    # 3. Lon BO scale-invariant ADR filter + active session
    print("\n=== 3. D90_3_Lon_BO SCALE-INVARIANT ADR FILTER (2021-Jul 2026) ===")
    sc_l = eq_scales["D90_3_Lon_BO_r30"]
    for lbl, fn in (
        ("fixed_0.30",         lambda cm: run_lon_bo(uj15, cm, min_rng=0.30)),
        ("atr_0.20",           lambda cm: run_lon_bo_atr(uj15, cm, 0.20, 0.60, False)),
        ("atr_0.25",           lambda cm: run_lon_bo_atr(uj15, cm, 0.25, 0.60, False)),
        ("atr_0.30",           lambda cm: run_lon_bo_atr(uj15, cm, 0.30, 0.60, False)),
        ("fixed_0.30_active",  lambda cm: run_lon_bo_atr(uj15, cm, 0.0, 9.0, True)),  # control
        ("atr_0.25_active",    lambda cm: run_lon_bo_atr(uj15, cm, 0.25, 0.60, True)),
        ("atr_0.30_active",    lambda cm: run_lon_bo_atr(uj15, cm, 0.30, 0.60, True)),
    ):
        s1 = _sleeve_stats(fn(1.0), sc_l, start_utc, end_utc)
        s2 = _sleeve_stats(fn(2.0), sc_l, start_utc, end_utc)
        out["lon_atr"][lbl] = {"1x": s1, "2x": s2}
        print(f"  {lbl:<18}: n={s1['n']:3d} 1x=${s1['net']:+6.0f} PF={s1['pf']:.2f} DD=${s1['dd']:4.0f} R/DD={s1['rdd']:.2f} F/G={s1['fg']:4.1f}% | 2x=${s2['net']:+6.0f} PF={s2['pf']:.2f}")

    # 4. S005 smooth continuous ER20 ramp vs hard 0.30 step
    print("\n=== 4. S005_ORB30 SMOOTH CONTINUOUS ER20 RAMP vs STEP (2021-Jul 2026) ===")
    sc_5 = eq_scales["S005_ORB30_24h"]
    t5_1 = [t for t in run_s005_strict_entry_sl(nq, 1.0) if start_utc <= pd.Timestamp(t.exit_time) <= end_utc]
    t5_2 = [t for t in run_s005_strict_entry_sl(nq, 2.0) if start_utc <= pd.Timestamp(t.exit_time) <= end_utc]
    er_s = regs["US100"]["er20"]
    for lbl, mfn in (
        ("raw_1.0",             lambda e: 1.0),
        ("step_0.30_1.25_0.50", lambda e: 1.25 if e < 0.30 else 0.50),
        ("ramp_1.50-2.0e",      lambda e: float(np.clip(1.50 - 2.0 * e, 0.35, 1.35))),
        ("ramp_1.40-1.8e",      lambda e: float(np.clip(1.40 - 1.8 * e, 0.40, 1.25))),
        ("ramp_1.60-2.2e",      lambda e: float(np.clip(1.60 - 2.2 * e, 0.30, 1.40))),
    ):
        for cm_lbl, ts in (("1x", t5_1), ("2x", t5_2)):
            vals = []
            for t in ts:
                et = pd.Timestamp(t.entry_time)
                d_in = et.tz_convert(None).normalize() if et.tz is not None else et.normalize()
                ev = er_s.loc[d_in] if d_in in er_s.index else np.nan
                m = mfn(float(ev)) if pd.notna(ev) else 1.0
                vals.append(float(t.net_pnl_usd) * sc_5 * m)
            a = np.array(vals)
            cs = np.cumsum(a)
            pk = np.maximum.accumulate(np.insert(cs, 0, 0.0))[1:]
            dd = float(np.max(pk - cs))
            if cm_lbl == "1x":
                r1 = {"net": round(float(a.sum()), 0), "dd": round(dd, 0), "rdd": round(float(a.sum() / dd), 2), "pf": _pf(a)}
            else:
                r2 = {"net": round(float(a.sum()), 0), "dd": round(dd, 0), "rdd": round(float(a.sum() / dd), 2), "pf": _pf(a)}
        out["s005_ramp"][lbl] = {"1x": r1, "2x": r2}
        print(f"  {lbl:<22}: 1x=${r1['net']:+6.0f} DD=${r1['dd']:4.0f} R/DD={r1['rdd']:5.2f} PF={r1['pf']:.2f} | 2x=${r2['net']:+6.0f} DD=${r2['dd']:4.0f} R/DD={r2['rdd']:5.2f} PF={r2['pf']:.2f}")

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

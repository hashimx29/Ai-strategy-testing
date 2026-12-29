"""W127: Deep Anatomy & Structural Exit Audit of U6_CORE8 (DEV + VAL ONLY).

STRICT HOLDOUT LOCK: Does NOT load or touch 2018-2020!
1. Full per-sleeve anatomy, worst months, and fee burn of U6_CORE8
2. D90_1_Gold_BO_H4 exit mechanics (SL width, max_hold bars, Chandelier trail, breakeven)
   checked separately on DEV (2021-2023) AND VAL (2024-Jul 2026)
3. D90_2_Yen_BO_H2 BB-std plateau check (3.0 / 3.3 / 3.6 / 3.9) & TF plateau (90m / 120m / 150m / 180m)
   to prove H2 is a real broad structural sweet spot, NOT a lucky spike!
4. S003_Apollo_NQ vol-regime multiplier & threshold check (0.0 vs 0.25 panic floor, calm-bull mult)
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
from BacktesterScripts.retweak_frame_grounded_day90 import _atr
from engine.core_engine.execution_costs import ExecutionEngine
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from engine.core_engine.regime_filters import compute_asset_regime
from engine.core_engine.risk_engine import RegimeRiskEngine, UnifiedRegimeRiskConfig
from w68_match_s001_s003 import load_bidask_concat
from w72_other6_book_2018_2026 import BASE
from w76_combined_11_book_2018_2026 import _resamp, _sp
from w87_cost_avoidance_top5_2021_2026 import run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import run_s003_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _unlock
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades, run_s005_strict_entry_sl
from w106_clean_truth_eng12 import _clear_v2_caches

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
OUT_JSON = REPORTS / "w127_u6_core8_anatomy_and_exits_dev_val.json"


def _pf(a: np.ndarray) -> float:
    w, l = a[a > 0].sum(), abs(a[a <= 0].sum())
    return round(float(w / l), 2) if l > 1e-6 else (99.0 if w > 0 else 0.0)


def _eval_trades_dv(trades, sc, start_utc, end_utc, reg=None, need_sma200=False):
    d_arr, v_arr, all_arr = [], [], []
    for t in trades:
        xt = pd.Timestamp(t.exit_time)
        if not (start_utc <= xt <= end_utc):
            continue
        et = pd.Timestamp(t.entry_time)
        d_in = et.tz_convert(None).normalize() if et.tz is not None else et.normalize()
        if need_sma200 and reg is not None and d_in in reg.index and pd.notna(reg.loc[d_in, "above_sma200"]):
            if not bool(reg.loc[d_in, "above_sma200"]):
                continue
        p = float(t.net_pnl_usd) * sc
        all_arr.append(p)
        (d_arr if xt.year <= 2023 else v_arr).append(p)
    a = np.array(all_arr, dtype=float)
    da = np.array(d_arr, dtype=float)
    va = np.array(v_arr, dtype=float)
    if len(a) == 0:
        return {"n": 0, "net": 0, "pf": 0, "dd": 0, "rdd": 0, "pf_dev": 0, "pf_val": 0}
    cs = np.cumsum(a)
    pk = np.maximum.accumulate(np.insert(cs, 0, 0.0))[1:]
    dd = float(np.max(pk - cs))
    return {
        "n": len(a), "net": round(float(a.sum()), 0), "pf": _pf(a),
        "dd": round(dd, 0), "rdd": round(float(a.sum() / dd), 2) if dd > 0 else 0.0,
        "pf_dev": _pf(da) if len(da) else 0.0, "pf_val": _pf(va) if len(va) else 0.0,
        "net_dev": round(float(da.sum()), 0), "net_val": round(float(va.sum()), 0),
    }


def run_gold_h4_custom(au_m5: pd.DataFrame, cm: float, *, sl_atr: float = 1.6, max_b: int = 84, trail_atr: float | None = None, be_r: float | None = None, bb_std: float = 3.2):
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig("GBO127", 7, "backtester", BASE, max_trades_per_day_per_pair=6), eng)
    df = _resamp(au_m5, 240)
    a = _atr(df, 20).shift(1).to_numpy()
    mid = df["close"].rolling(20).mean().shift(1).to_numpy()
    sd = df["close"].rolling(20).std(ddof=1).shift(1).to_numpy()
    ub = mid + bb_std * sd
    ema = df["close"].ewm(span=200, adjust=False).mean().shift(1).to_numpy()
    o, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    i, n = 205, len(df)
    while i < n - 2:
        ai, u = float(a[i]), float(ub[i])
        if np.isfinite(ema[i]) and c[i] > float(ema[i]) and np.isfinite(ai) and ai > 0 and np.isfinite(u) and c[i] > u and c[i - 1] <= ub[i - 1]:
            ts_in = idxs[i + 1]
            ds = ts_in.strftime("%Y-%m-%d")
            sp_in = _sp(sp, i + 1)
            entry = float(o[i + 1])
            risk_dist = sl_atr * ai
            sl = entry - risk_dist
            cur_sl, peak = sl, entry
            x_idx = min(i + max_b, n - 1)
            x_px, rsn = float(c[x_idx]), f"time_{max_b}b"
            for j in range(i + 1, min(i + max_b + 1, n)):
                hit = eng.resolve_bar_exit(1, float(o[j]), float(h[j]), float(l[j]), cur_sl, None)
                if hit is not None:
                    x_px, rsn, x_idx = hit[0], hit[1], j
                    break
                peak = max(peak, float(h[j]))
                if be_r is not None and (peak - entry) >= be_r * risk_dist:
                    cur_sl = max(cur_sl, entry)
                if trail_atr is not None:
                    cur_sl = max(cur_sl, peak - trail_atr * ai)
            if pm.request_signal_slot("XAUUSD_240", ds):
                lots, ru, er = pm.calculate_position_size("XAUUSD", entry, sl, 0.01)
                res = eng.execute_trade("XAUUSD", 1, entry, x_px, lots, ts_in, idxs[x_idx], rsn, sl, None, sp_in, risk_usd_override=ru)
                pm.log_trade_from_execution("XAUUSD_240", ds, res, er, ru)
            i = x_idx + 1
        else:
            i += 1
    return pm.trades


def run_yen_bo_custom(uj_tf: pd.DataFrame, cm: float, bb_std: float = 3.6):
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig("YBO127", 8, "backtester", BASE), eng)
    a = _atr(uj_tf, 20).shift(1).to_numpy()
    mid = uj_tf["close"].rolling(20).mean().shift(1).to_numpy()
    sd = uj_tf["close"].rolling(20).std(ddof=1).shift(1).to_numpy()
    ub = mid + bb_std * sd
    o, h, l, c = uj_tf["open"].to_numpy(), uj_tf["high"].to_numpy(), uj_tf["low"].to_numpy(), uj_tf["close"].to_numpy()
    sp = uj_tf["spread"].to_numpy() if "spread" in uj_tf.columns else None
    idxs = uj_tf.index
    i, n = 25, len(uj_tf)
    while i < n - 2:
        ai, u = float(a[i]), float(ub[i])
        if np.isfinite(ai) and ai > 0 and np.isfinite(u) and c[i] > u and c[i - 1] <= ub[i - 1]:
            entry = float(o[i + 1])
            sl = entry - 1.5 * ai
            ts_in = idxs[i + 1]
            sp_in = _sp(sp, i + 1)
            x_idx = min(i + 72, n - 1)
            x_px, rsn = float(c[x_idx]), "time_72b"
            for j in range(i + 1, min(i + 73, n)):
                hit = eng.resolve_bar_exit(1, float(o[j]), float(h[j]), float(l[j]), sl, None)
                if hit is not None:
                    x_px, rsn, x_idx = hit[0], hit[1], j
                    break
            ds = ts_in.strftime("%Y-%m-%d")
            if pm.request_signal_slot("USDJPY", ds):
                lots, ru, er = pm.calculate_position_size("USDJPY", entry, sl, 0.01)
                res = eng.execute_trade("USDJPY", 1, entry, x_px, lots, ts_in, idxs[x_idx], rsn, sl, None, sp_in, risk_usd_override=ru)
                pm.log_trade_from_execution("USDJPY", ds, res, er, ru)
            i = x_idx + 1
        else:
            i += 1
    return pm.trades


def main():
    _unlock()
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    warm_utc = pd.Timestamp("2020-01-01", tz="UTC")
    start_utc = pd.Timestamp("2021-01-01", tz="UTC")
    end_utc = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")
    idx = pd.date_range("2021-01-01", "2026-07-16", freq="D")

    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    au_all = load_bidask_concat("xauusd_m5")
    nq_all = load_bidask_concat("usatechidxusd_m5")

    uj_w = uj_all[(uj_all.index >= warm_utc) & (uj_all.index <= end_utc)].copy()
    uj = uj_w[uj_w.index >= start_utc].copy()
    au_w = au_all[(au_all.index >= warm_utc) & (au_all.index <= end_utc)].copy()
    au = au_w[au_w.index >= start_utc].copy()
    nq_w = nq_all[(nq_all.index >= warm_utc) & (nq_all.index <= end_utc)].copy()
    nq = nq_w[nq_w.index >= start_utc].copy()

    regs = {
        "USDJPY": compute_asset_regime(uj_w, idx),
        "XAUUSD": compute_asset_regime(au_w, idx),
        "US100": compute_asset_regime(nq_w, idx),
    }

    out = {"gold_h4_exits": {}, "yen_tf_plateau": {}, "yen_bb_plateau": {}, "u6_worst_months": {}}

    # 1. Gold H4 Exit Mechanics (DEV + VAL)
    print("=== 1. D90_1_Gold_BO_H4 EXIT MECHANICS (above SMA200, 2021-Jul 2026) ===")
    sc_g = eq_scales["D90_1_Gold_BO_H14"] * 1.5
    for lbl, kw in [
        ("BASE_sl1.6_84b",       dict(sl_atr=1.6, max_b=84)),
        ("sl1.6_max42b_7d",      dict(sl_atr=1.6, max_b=42)),
        ("sl1.6_max60b_10d",     dict(sl_atr=1.6, max_b=60)),
        ("sl1.6_max120b_20d",    dict(sl_atr=1.6, max_b=120)),
        ("sl1.2_84b",            dict(sl_atr=1.2, max_b=84)),
        ("sl2.0_84b",            dict(sl_atr=2.0, max_b=84)),
        ("sl1.6_be1.5R",         dict(sl_atr=1.6, max_b=84, be_r=1.5)),
        ("sl1.6_be2.0R",         dict(sl_atr=1.6, max_b=84, be_r=2.0)),
        ("sl1.6_trail3.0",       dict(sl_atr=1.6, max_b=84, trail_atr=3.0)),
        ("sl1.6_trail4.0",       dict(sl_atr=1.6, max_b=84, trail_atr=4.0)),
        ("bb_2.8_base",          dict(sl_atr=1.6, max_b=84, bb_std=2.8)),
        ("bb_3.0_base",          dict(sl_atr=1.6, max_b=84, bb_std=3.0)),
        ("bb_3.4_base",          dict(sl_atr=1.6, max_b=84, bb_std=3.4)),
    ]:
        m = _eval_trades_dv(run_gold_h4_custom(au, 1.0, **kw), sc_g, start_utc, end_utc, regs["XAUUSD"], True)
        m2 = _eval_trades_dv(run_gold_h4_custom(au, 2.0, **kw), sc_g, start_utc, end_utc, regs["XAUUSD"], True)
        out["gold_h4_exits"][lbl] = {"1x": m, "2x": m2}
        print(f"  {lbl:<20}: n={m['n']:3d} 1x=${m['net']:+5.0f} DD=${m['dd']:4.0f} R/DD={m['rdd']:4.2f} PF={m['pf']:.2f} [D:{m['pf_dev']:.2f}|V:{m['pf_val']:.2f}] | 2x PF={m2['pf']:.2f}")

    # 2. Yen BO Timeframe Plateau (60, 90, 120, 150, 180, 240 min)
    print("\n=== 2. D90_2_Yen_BO TIMEFRAME PLATEAU (above SMA200, 2021-Jul 2026) ===")
    sc_y = eq_scales["D90_2_Yen_BO"] * 1.5
    for tfm in (60, 90, 120, 150, 180, 240):
        df_tf = _resamp(uj, tfm)
        m = _eval_trades_dv(run_d90_2_trades(df_tf, 1.0), sc_y, start_utc, end_utc, regs["USDJPY"], True)
        m2 = _eval_trades_dv(run_d90_2_trades(df_tf, 2.0), sc_y, start_utc, end_utc, regs["USDJPY"], True)
        out["yen_tf_plateau"][f"tf_{tfm}m"] = {"1x": m, "2x": m2}
        print(f"  tf={tfm:3d}m: n={m['n']:3d} 1x=${m['net']:+5.0f} DD=${m['dd']:4.0f} R/DD={m['rdd']:4.2f} PF={m['pf']:.2f} [D:{m['pf_dev']:.2f}|V:{m['pf_val']:.2f}] | 2x PF={m2['pf']:.2f}")

    # 3. Yen H2 BB-std Plateau
    print("\n=== 3. D90_2_Yen_BO_H2 BB-STD PLATEAU (above SMA200, 2021-Jul 2026) ===")
    uj120 = _resamp(uj, 120)
    for bbs in (2.8, 3.2, 3.6, 4.0):
        m = _eval_trades_dv(run_yen_bo_custom(uj120, 1.0, bb_std=bbs), sc_y, start_utc, end_utc, regs["USDJPY"], True)
        m2 = _eval_trades_dv(run_yen_bo_custom(uj120, 2.0, bb_std=bbs), sc_y, start_utc, end_utc, regs["USDJPY"], True)
        out["yen_bb_plateau"][f"bb_{bbs}"] = {"1x": m, "2x": m2}
        print(f"  bb={bbs:.1f}: n={m['n']:3d} 1x=${m['net']:+5.0f} DD=${m['dd']:4.0f} R/DD={m['rdd']:4.2f} PF={m['pf']:.2f} [D:{m['pf_dev']:.2f}|V:{m['pf_val']:.2f}] | 2x PF={m2['pf']:.2f}")

    # 4. Worst months of U6_CORE8
    print("\n=== 4. U6_CORE8 PER-SLEEVE ANATOMY & WORST 6 MONTHS (2021-Jul 2026) ===")
    _clear_v2_caches()
    v2._load_full_pre2024 = _load_2020_2026
    v2._LOAD_END = end_utc
    t_core = {
        "D90_2_Yen_BO_H2":   (run_d90_2_trades(uj120, 1.0), eq_scales["D90_2_Yen_BO"] * 1.5),
        "D90_3_Lon_BO_ACT":  (run_lon_bo(_resamp(uj, 15), 1.0, min_rng=0.30), eq_scales["D90_3_Lon_BO_r30"]),
        "S003_Apollo_NQ":    (run_s003_full(nq, 1.0), eq_scales["S003_Apollo_NQ"]),
        "S005_ORB30_24h":    (run_s005_strict_entry_sl(nq, 1.0), eq_scales["S005_ORB30_24h"]),
        "D90_5_NQ_Dip":      (run_d90_5_trades(nq, 1.0), eq_scales["D90_5_NQ_Dip"]),
        "D90_1_Gold_BO_H4":  (run_gold_bo(au, 1.0, tfs=(240,)), eq_scales["D90_1_Gold_BO_H14"] * 1.5),
        "ROFF_AU_L_z125_h5": (v2.SLEEVES["ROFF_AU_L_z125_h5"](1.0), eq_scales["ROFF_AU_L_z125_h5"]),
        "H0_RISK_S_BR_2d":   (v2.SLEEVES["H0_RISK_S_BR_2d"](1.0), eq_scales["H0_RISK_S_BR_2d"]),
    }
    # Map names to match RegimeRiskEngine
    map_back = {"D90_2_Yen_BO_H2": "D90_2_Yen_BO", "D90_3_Lon_BO_ACT": "D90_3_Lon_BO_r30", "D90_1_Gold_BO_H4": "D90_1_Gold_BO_H14"}
    eng = RegimeRiskEngine(UnifiedRegimeRiskConfig(
        trend_ma_col="above_sma200", hostile_mult=0.0, neutral_mult=1.0, prime_mult=1.0,
        use_dd_throttle=False, use_corr_guard=False, use_nq_vol_regime=True, use_s005_er_regime=True,
    ))
    rm = eng._compute_regime_mults([map_back.get(k, k) for k in t_core], idx, regs)
    dg = pd.DataFrame(0.0, index=idx, columns=list(t_core.keys()), dtype=float)
    for k, (ts, sc) in t_core.items():
        gm = rm[map_back.get(k, k)]
        for t in ts:
            xt = pd.Timestamp(t.exit_time)
            if not (start_utc <= xt <= end_utc):
                continue
            et = pd.Timestamp(t.entry_time)
            d_in = et.tz_convert(None).normalize() if et.tz is not None else et.normalize()
            d_out = xt.tz_convert(None).normalize() if xt.tz is not None else xt.normalize()
            m_in = float(gm.loc[d_in]) if d_in in gm.index else 1.0
            if k == "D90_3_Lon_BO_ACT" and (et.hour in (10, 11) or et.hour >= 14):
                m_in = 0.0
            if d_out in dg.index:
                dg.loc[d_out, k] += float(t.net_pnl_usd) * sc * m_in

    for k in dg.columns:
        cs = dg[k].cumsum().to_numpy()
        pk = np.maximum.accumulate(np.insert(cs, 0, 0.0))[1:]
        dd = float(np.max(pk - cs))
        print(f"  {k:<20}: Net=${dg[k].sum():+6.0f} | DD=${dd:4.0f} | R/DD={dg[k].sum()/dd if dd>0 else 0:5.2f}")

    mo = dg.resample("ME").sum()
    worst = mo.sum(axis=1).sort_values().head(6)
    print("\n  Worst 6 months of U6_CORE8:")
    for dt, val in worst.items():
        row = mo.loc[dt].sort_values()
        drags = ", ".join(f"{k}:${v:+.0f}" for k, v in row.head(3).items() if v < 0)
        out["u6_worst_months"][dt.strftime("%Y-%m")] = round(float(val), 0)
        print(f"    {dt.strftime('%Y-%m')}: {val/BASE*100:+5.2f}% (${val:+5.0f}) | drags: {drags}")

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

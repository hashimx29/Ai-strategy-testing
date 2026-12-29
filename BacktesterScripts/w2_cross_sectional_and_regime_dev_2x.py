"""WAVE 2: Cross-Sectional, Risk-Appetite, Adaptive Trend & Zero-Swap Hybrid DEV Lab (2018-2021 ONLY).

Grounded in 2025-2026 quant literature & the blind VAL swap-shock post-mortem:
  1. XSMOM & XSREV (7-market vol-normalized market-neutral cross-sectional basket, 2-leg 2x costs)
  2. FRBSF WP 2026-20 Common Risk-Appetite Shock (Risk-Off safe-haven + Risk-On panic-dip baskets)
  3. PMC12404547 Adaptive Trend Lookback (8w calm vs 20w high-vol, vs fixed 40d/100d controls)
  4. arXiv:2501.07135v1 Lead-Lag / Network Momentum (US100 prior-day shock -> next-session 0-swap M15!)
  5. Hybrid Swap-Killer: Proven D1 macro/MR signals executed as ZERO-SWAP intraday day-trades (09:30-16:00 ET / 07-20 UTC)!

STRICTLY 2018-01-01 .. 2021-12-31 UTC DEV ONLY! Zero peeking at 2022-2023! Vault >=2024 sealed!
All runs use ExecutionEngine(include_swap=True) at 1x and 2x REAL Dukascopy costs!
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
from engine.data_feeder.data_loader import load_bars
from engine.research.walk_forward import (
    compute_normalized_return,
    cost_decomposition,
    true_daily_drawdown_pct,
)
from BacktesterScripts.goal_holdout_2022_2023 import STARTING_EQ, _clip, _sp
from BacktesterScripts.promax_holdout_2022_2023 import NORM_SYMS, REAL_SPREAD_FLOOR, _trade_metrics

DEV_START = pd.Timestamp("2018-01-01 00:00:00", tz="UTC")
DEV_END = pd.Timestamp("2022-01-01 00:00:00", tz="UTC")
DAYS_DEV = pd.date_range("2018-01-01", "2021-12-31", freq="D", tz="UTC")
OUT_JSON = REPO_ROOT / "reports" / "w2_cross_sectional_and_regime_dev_2x.json"

MKTS = ["US100", "US30", "XAUUSD", "BRENTCMDUSD", "USDJPY", "EURUSD", "EURGBP"]
_BC: dict[tuple[str, int], pd.DataFrame] = {}
_DC: dict[str, pd.DataFrame] = {}


def _bars(sym: str, tf: int = 60) -> pd.DataFrame:
    k = (sym, tf)
    if k not in _BC:
        df, _ = load_bars(sym, tf, "pre2023")
        df = df[(df.index >= pd.Timestamp("2017-01-01", tz="UTC")) & (df.index < DEV_END)].copy()
        _BC[k] = df
    return _BC[k]


def _d1(sym: str) -> pd.DataFrame:
    if sym in _DC:
        return _DC[sym]
    df = _bars(sym, 60)
    d1 = df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    bc = df["close"].resample("1D").count().reindex(d1.index).fillna(0)
    d1["sp"] = df["spread"].resample("1D").median().reindex(d1.index) if "spread" in df.columns else np.nan
    d1 = d1[bc >= 4].copy()
    tr = pd.concat(
        [
            d1["high"] - d1["low"],
            (d1["high"] - d1["close"].shift(1)).abs(),
            (d1["low"] - d1["close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    d1["atr"] = tr.rolling(14).mean()
    d1["ret1"] = d1["close"].pct_change(1)
    d1["ret3"] = d1["close"].pct_change(3)
    d1["ret5"] = d1["close"].pct_change(5)
    d1["ret10"] = d1["close"].pct_change(10)
    d1["ret20"] = d1["close"].pct_change(20)
    d1["ret40"] = d1["close"].pct_change(40)
    d1["ret60"] = d1["close"].pct_change(60)
    d1["ret100"] = d1["close"].pct_change(100)
    d1["rv10"] = d1["ret1"].rolling(10).std(ddof=1)
    d1["rv60"] = d1["ret1"].rolling(60).std(ddof=1)
    d1["sma20"] = d1["close"].rolling(20).mean()
    d1["sma50"] = d1["close"].rolling(50).mean()
    d1["sma200"] = d1["close"].rolling(200).mean()
    rng = (d1["high"] - d1["low"]).replace(0, np.nan)
    d1["ibs"] = (d1["close"] - d1["low"]) / rng
    d1["chg_atr"] = (d1["close"] - d1["close"].shift(1)) / d1["atr"].replace(0, np.nan)
    _DC[sym] = d1
    return d1


def _daily(trades: list) -> pd.Series:
    p = np.zeros(len(DAYS_DEV), dtype=float)
    imap = {d: i for i, d in enumerate(DAYS_DEV)}
    for t in trades:
        ts = pd.Timestamp(t.exit_time)
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
        i = imap.get(ts.normalize())
        if i is not None:
            p[i] += float(t.net_pnl_usd)
    return pd.Series(p, index=DAYS_DEV)


def _eval(name: str, fam: str, sym: str, fn, min_n: int = 20) -> dict | None:
    t1 = _clip(fn(1.0), DEV_START, DEV_END, True)
    if len(t1) < min_n:
        return None
    t2 = _clip(fn(2.0), DEV_START, DEV_END, True)
    m1 = _trade_metrics(t1, 1.0, 4.0)
    m2 = _trade_metrics(t2, 1.0, 4.0)
    c1 = cost_decomposition(t1)
    c2 = cost_decomposition(t2)
    d2 = _daily(t2)
    nr2 = compute_normalized_return(d2, goal_monthly_pct=3.0, starting_eq=STARTING_EQ, shave_frac=0.70)
    dd2 = true_daily_drawdown_pct(d2, STARTING_EQ)
    ms2 = d2.resample("ME").sum().to_numpy(dtype=float)
    sd2 = float(np.std(ms2, ddof=1)) if len(ms2) > 1 else 0.0
    sh2 = (float(np.mean(ms2)) / sd2 * np.sqrt(12.0)) if sd2 > 0 else 0.0
    h1 = float(d2.loc[d2.index < pd.Timestamp("2020-01-01", tz="UTC")].sum())
    h2 = float(d2.loc[d2.index >= pd.Timestamp("2020-01-01", tz="UTC")].sum())
    cal2 = (nr2.shaved_above_median_mo_pct * 12.0) / max(dd2, 0.5)
    return {
        "name": name, "fam": fam, "sym": sym,
        "n": len(t1),
        "nl": sum(1 for t in t1 if t.direction == 1),
        "ns": sum(1 for t in t1 if t.direction == -1),
        "pf1": round(m1["pf"], 3), "pf2": round(m2["pf"], 3),
        "net1": round(m1["net"], 2), "net2": round(m2["net"], 2),
        "raw_m2": nr2.raw_monthly_pct,
        "sh_med_m2": nr2.shaved_above_median_mo_pct,
        "sh_g36_m2": nr2.shaved_above_goal_mo_pct,
        "yr2": nr2.annual_pnl,
        "yp2": nr2.years_positive,
        "h1": round(h1, 2), "h2": round(h2, 2),
        "dd2": dd2, "sh2": round(sh2, 2), "cal2": round(cal2, 2),
        "fr1": c1["fric_pct_of_gross"], "fr2": c2["fric_pct_of_gross"],
        "swp1": c1["swap_usd"], "swp2": c2["swap_usd"],
        "swp_pct": c1["swap_pct_of_fric"],
    }


def _sess_day_lookup(sym: str, start_h: int = 7, end_h: int = 20) -> dict:
    """Map UTC date -> (t_in, t_out, op0, hi_arr, lo_arr, cl_end, sp0, sp_arr, ts_arr) for zero-swap day trades."""
    df = _bars(sym, 60)
    out = {}
    hrs = df.index.hour
    sub = df[(hrs >= start_h) & (hrs < end_h)]
    if sub.empty:
        return out
    sp_col = "spread" in sub.columns
    for d, g in sub.groupby(sub.index.normalize(), sort=True):
        if len(g) < 4:
            continue
        sp_a = g["spread"].to_numpy(dtype=float) if sp_col else np.full(len(g), np.nan)
        out[d] = (
            g.index,
            g["open"].to_numpy(dtype=float),
            g["high"].to_numpy(dtype=float),
            g["low"].to_numpy(dtype=float),
            g["close"].to_numpy(dtype=float),
            sp_a,
        )
    return out


def _bar_sp(arr_sp: np.ndarray, idx: int, sym: str) -> float | None:
    if idx < len(arr_sp) and np.isfinite(arr_sp[idx]) and arr_sp[idx] > 0:
        return float(arr_sp[idx])
    return REAL_SPREAD_FLOOR.get(sym)


# ---------------------------------------------------------------------------
# 1. Cross-Sectional Momentum (XSMOM) & Reversal (XSREV), Market-Neutral
# ---------------------------------------------------------------------------
def run_cs_basket(cm: float, lb_col: str, hold_d: int, reverse: bool = False, k_leg: int = 2) -> list:
    d1s = {s: _d1(s) for s in MKTS}
    common_idx = sorted(set.intersection(*(set(d1s[s].index) for s in MKTS)))
    common_idx = [d for d in common_idx if pd.Timestamp("2017-10-01", tz="UTC") <= d < DEV_END]
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"CS_{lb_col}_{hold_d}_{int(reverse)}", 801, "backtester", STARTING_EQ), eng)
    risk_per_leg = 0.01 / (2 * k_leg)  # keep total basket risk = 1R per rebalance!
    i = 2
    n = len(common_idx)
    while i < n - hold_d - 1:
        sig_d = common_idx[i]
        ent_d = common_idx[i + 1]
        if sig_d < DEV_START:
            i += 1
            continue
        scores = []
        for s in MKTS:
            row = d1s[s].loc[sig_d]
            r = row[lb_col]
            vol = row["atr"] / row["close"] if row["close"] > 0 else np.nan
            if np.isfinite(r) and np.isfinite(vol) and vol > 0:
                scores.append((float(r / vol), s))
        if len(scores) < 2 * k_leg + 1:
            i += 1
            continue
        scores.sort(key=lambda x: x[0])
        if reverse:
            longs = [s for _, s in scores[:k_leg]]
            shorts = [s for _, s in scores[-k_leg:]]
        else:
            longs = [s for _, s in scores[-k_leg:]]
            shorts = [s for _, s in scores[:k_leg]]
        legs = [(s, 1) for s in longs] + [(s, -1) for s in shorts]
        for s, dr in legs:
            df = d1s[s]
            ei = df.index.get_loc(ent_d)
            atr_sig = float(df["atr"].loc[sig_d])
            if not np.isfinite(atr_sig) or atr_sig <= 0:
                continue
            entry = float(df["open"].iloc[ei])
            sl_px = entry - dr * 2.5 * atr_sig
            xi_max = min(len(df) - 1, ei + hold_d)
            xi, xp, rsn = xi_max, float(df["close"].iloc[xi_max]), f"t{hold_d}d"
            op_a, hi_a, lo_a = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy()
            sp_a = df["sp"].to_numpy()
            for k in range(ei, xi_max + 1):
                hit = eng.resolve_bar_exit(dr, float(op_a[k]), float(hi_a[k]), float(lo_a[k]), sl_px, None)
                if hit is not None:
                    xp, xi, rsn = hit[0], k, hit[1]
                    break
            ds = f"{ent_d.strftime('%Y-%m-%d')}_{s}"
            lots, ru, er_r = pm.calculate_position_size(s, entry, sl_px, risk_per_leg)
            pm.log_trade_from_execution(
                s, ds,
                eng.execute_trade(s, dr, entry, xp, lots, df.index[ei], df.index[xi], rsn, sl_px, None, _sp(sp_a, ei, s), _sp(sp_a, xi, s), risk_usd_override=ru),
                er_r, ru,
            )
        i += hold_d
    return pm.trades


# ---------------------------------------------------------------------------
# 2. FRBSF WP 2026-20 Common Risk-Appetite Shock
# ---------------------------------------------------------------------------
def run_risk_appetite(cm: float, target_sym: str, direction_on_shock: int, shock_th: float = -1.25, hold_d: int = 5, mode: str = "shock_only") -> list:
    us1, us3, br = _d1("US100"), _d1("US30"), _d1("BRENTCMDUSD")
    tgt = _d1(target_sym)
    idx = tgt.index
    def _z5(d1: pd.DataFrame) -> pd.Series:
        return (d1["ret5"] / (d1["rv60"] * np.sqrt(5.0)).replace(0, np.nan)).reindex(idx)
    def _z20(d1: pd.DataFrame) -> pd.Series:
        return (d1["ret20"] / (d1["rv60"] * np.sqrt(20.0)).replace(0, np.nan)).reindex(idx)
    z5 = pd.concat([_z5(us1), _z5(us3), _z5(br)], axis=1).mean(axis=1).to_numpy()
    z20 = pd.concat([_z20(us1), _z20(us3), _z20(br)], axis=1).mean(axis=1).to_numpy()
    op, hi, lo, cl = tgt["open"].to_numpy(), tgt["high"].to_numpy(), tgt["low"].to_numpy(), tgt["close"].to_numpy()
    atr, sp, days = tgt["atr"].to_numpy(), tgt["sp"].to_numpy(), tgt.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(target_sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"RISK_{target_sym}_{mode}", 802, "backtester", STARTING_EQ), eng)
    i, n = 65, len(tgt)
    while i < n - 3:
        if DEV_START <= days[i] < DEV_END and np.isfinite(atr[i]) and atr[i] > 0 and np.isfinite(z5[i]) and np.isfinite(z20[i]):
            fire = False
            if mode == "shock_only":
                fire = z5[i] <= shock_th
            elif mode == "shock_uptrend":
                fire = (z5[i] <= shock_th) and (z20[i] > 0)
            elif mode == "shock_downtrend":
                fire = (z5[i] <= shock_th) and (z20[i] < 0)
            if fire:
                ei = i + 1
                dr = direction_on_shock
                entry = float(op[ei])
                sl_px = entry - dr * 2.5 * float(atr[i])
                xi_max = min(n - 1, ei + hold_d)
                xi, xp, rsn = xi_max, float(cl[xi_max]), f"t{hold_d}d"
                for k in range(ei, xi_max + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(hi[k]), float(lo[k]), sl_px, None)
                    if hit is not None:
                        xp, xi, rsn = hit[0], k, hit[1]
                        break
                ds = days[ei].strftime("%Y-%m-%d")
                if pm.request_signal_slot(target_sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(target_sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(
                        target_sym, ds,
                        eng.execute_trade(target_sym, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, target_sym), _sp(sp, xi, target_sym), risk_usd_override=ru),
                        er_r, ru,
                    )
                    i = xi + 1
                    continue
        i += 1
    return pm.trades


# ---------------------------------------------------------------------------
# 3. PMC12404547 Adaptive Trend Lookback (40d calm vs 100d high-vol)
# ---------------------------------------------------------------------------
def run_adaptive_tsmom(sym: str, cm: float, mode: str = "adapt", hold_d: int = 15) -> list:
    d1 = _d1(sym)
    op, hi, lo, cl = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    r40, r100 = d1["ret40"].to_numpy(), d1["ret100"].to_numpy()
    rv10, rv60 = d1["rv10"].to_numpy(), d1["rv60"].to_numpy()
    atr, sp, days = d1["atr"].to_numpy(), d1["sp"].to_numpy(), d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"ATSM_{mode}_{sym}", 803, "backtester", STARTING_EQ), eng)
    i, n = 105, len(d1)
    while i < n - 3:
        if DEV_START <= days[i] < DEV_END and np.isfinite(atr[i]) and atr[i] > 0 and np.isfinite(r100[i]) and np.isfinite(rv60[i]) and rv60[i] > 0:
            if mode == "fixed40":
                sig = r40[i]
            elif mode == "fixed100":
                sig = r100[i]
            else:
                sig = r40[i] if (rv10[i] / rv60[i]) < 1.1 else r100[i]
            if np.isfinite(sig) and sig != 0:
                dr = 1 if sig > 0 else -1
                ei = i + 1
                entry = float(op[ei])
                sl_px = entry - dr * 2.5 * float(atr[i])
                xi_max = min(n - 1, ei + hold_d)
                xi, xp, rsn = xi_max, float(cl[xi_max]), f"t{hold_d}d"
                for k in range(ei, xi_max + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(hi[k]), float(lo[k]), sl_px, None)
                    if hit is not None:
                        xp, xi, rsn = hit[0], k, hit[1]
                        break
                ds = days[ei].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(
                        sym, ds,
                        eng.execute_trade(sym, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru),
                        er_r, ru,
                    )
                    i = xi + 1
                    continue
        i += 1
    return pm.trades


# ---------------------------------------------------------------------------
# 4. arXiv:2501.07135v1 Network / Lead-Lag Momentum (ZERO-SWAP next-session!)
# ---------------------------------------------------------------------------
def run_lead_lag_zeroswap(lead_sym: str, tgt_sym: str, cm: float, sess_map: dict, th_atr: float = 0.75, sign_mult: int = 1) -> list:
    ld = _d1(lead_sym)
    td = _d1(tgt_sym)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"LL_{lead_sym}_{tgt_sym}", 804, "backtester", STARTING_EQ), eng)
    common = sorted(set(ld.index) & set(td.index))
    for i in range(20, len(common) - 1):
        sig_d, trd_d = common[i], common[i + 1]
        if not (DEV_START <= trd_d < DEV_END):
            continue
        z = float(ld["chg_atr"].loc[sig_d])
        atr_t = float(td["atr"].loc[sig_d])
        if not (np.isfinite(z) and np.isfinite(atr_t) and atr_t > 0 and abs(z) >= th_atr):
            continue
        sess = sess_map.get(trd_d)
        if sess is None:
            continue
        ts_a, op_a, hi_a, lo_a, cl_a, sp_a = sess
        dr = (1 if z > 0 else -1) * sign_mult
        entry = float(op_a[0])
        sl_px = entry - dr * 1.25 * atr_t
        xp, tout, rsn, xi = float(cl_a[-1]), ts_a[-1], "eod", len(cl_a) - 1
        for k in range(len(op_a)):
            hit = eng.resolve_bar_exit(dr, float(op_a[k]), float(hi_a[k]), float(lo_a[k]), sl_px, None)
            if hit is not None:
                xp, rsn, tout, xi = hit[0], hit[1], ts_a[k], k
                break
        ds = trd_d.strftime("%Y-%m-%d")
        if pm.request_signal_slot(tgt_sym, ds):
            lots, ru, er_r = pm.calculate_position_size(tgt_sym, entry, sl_px, 0.01)
            pm.log_trade_from_execution(
                tgt_sym, ds,
                eng.execute_trade(tgt_sym, dr, entry, xp, lots, ts_a[0], tout, rsn, sl_px, None, _bar_sp(sp_a, 0, tgt_sym), _bar_sp(sp_a, xi, tgt_sym), risk_usd_override=ru),
                er_r, ru,
            )
    return pm.trades


# ---------------------------------------------------------------------------
# 5. Hybrid Swap-Killer: D1 Signal -> ZERO-SWAP Next-Session Day Trade!
# ---------------------------------------------------------------------------
def run_d1_sig_zeroswap(sig_name: str, sym: str, cm: float, sess_map: dict, hold_days_flat: int = 1) -> list:
    d1 = _d1(sym)
    us1 = _d1("US100").reindex(d1.index)
    yj = _d1("USDJPY").reindex(d1.index)
    br = _d1("BRENTCMDUSD").reindex(d1.index)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"HYB_{sig_name}_{sym}", 805, "backtester", STARTING_EQ), eng)
    days = d1.index
    for i in range(205, len(days) - hold_days_flat):
        if not (DEV_START <= days[i + 1] < DEV_END):
            continue
        atr = float(d1["atr"].iloc[i])
        if not np.isfinite(atr) or atr <= 0:
            continue
        dr = 0
        if sig_name == "IBS_LS":
            c, s100 = float(d1["close"].iloc[i]), float(d1["close"].iloc[i - 99 : i + 1].mean())
            ibs = float(d1["ibs"].iloc[i])
            if np.isfinite(ibs):
                if c > s100 and ibs < 0.20:
                    dr = 1
                elif c < s100 and ibs > 0.80:
                    dr = -1
        elif sig_name == "S11_L":
            c, s200, ibs = float(d1["close"].iloc[i]), float(d1["sma200"].iloc[i]), float(d1["ibs"].iloc[i])
            if np.isfinite(s200) and np.isfinite(ibs) and c > s200 and ibs < 0.20:
                dr = 1
        elif sig_name == "SRB_LS":
            r60 = float(d1["ret60"].iloc[i])
            mv5 = float(d1["close"].iloc[i] - d1["close"].iloc[i - 5])
            if np.isfinite(r60):
                if r60 > 0.01 and mv5 <= -0.8 * atr:
                    dr = 1
                elif r60 < -0.01 and mv5 >= 0.8 * atr:
                    dr = -1
        elif sig_name == "ATRBO_LS":
            z = float(d1["chg_atr"].iloc[i])
            if np.isfinite(z) and abs(z) >= 1.0:
                dr = 1 if z > 0 else -1
        elif sig_name == "STR_US1_YJ":
            zu, zy = float(us1["chg_atr"].iloc[i]), float(yj["chg_atr"].iloc[i])
            if np.isfinite(zu) and np.isfinite(zy) and zu <= -0.75 and zy <= -0.50:
                dr = 1
        elif sig_name == "USDSQ_S":
            rvr = float(us1["rv10"].iloc[i] / us1["rv60"].iloc[i]) if (np.isfinite(us1["rv60"].iloc[i]) and us1["rv60"].iloc[i] > 0) else 0.0
            if rvr >= 1.25 and float(us1["close"].iloc[i]) < float(us1["sma50"].iloc[i]):
                dr = -1
        elif sig_name == "USDSQ_L":
            rvr = float(us1["rv10"].iloc[i] / us1["rv60"].iloc[i]) if (np.isfinite(us1["rv60"].iloc[i]) and us1["rv60"].iloc[i] > 0) else 0.0
            if rvr >= 1.25 and float(us1["close"].iloc[i]) < float(us1["sma50"].iloc[i]):
                dr = 1
        if dr == 0:
            continue
        # Execute day-by-day FLAT at session close (ZERO OVERNIGHT SWAP!)
        for hd in range(1, hold_days_flat + 1):
            td = days[i + hd]
            if td >= DEV_END:
                break
            sess = sess_map.get(td)
            if sess is None:
                continue
            ts_a, op_a, hi_a, lo_a, cl_a, sp_a = sess
            entry = float(op_a[0])
            sl_px = entry - dr * 1.25 * atr
            xp, tout, rsn, xi = float(cl_a[-1]), ts_a[-1], "eod", len(cl_a) - 1
            for k in range(len(op_a)):
                hit = eng.resolve_bar_exit(dr, float(op_a[k]), float(hi_a[k]), float(lo_a[k]), sl_px, None)
                if hit is not None:
                    xp, rsn, tout, xi = hit[0], hit[1], ts_a[k], k
                    break
            ds = f"{td.strftime('%Y-%m-%d')}_{hd}"
            if pm.request_signal_slot(sym, ds):
                lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                pm.log_trade_from_execution(
                    sym, ds,
                    eng.execute_trade(sym, dr, entry, xp, lots, ts_a[0], tout, rsn, sl_px, None, _bar_sp(sp_a, 0, sym), _bar_sp(sp_a, xi, sym), risk_usd_override=ru),
                    er_r, ru,
                )
    return pm.trades


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    sess_maps = {s: _sess_day_lookup(s, 7, 20) for s in MKTS}
    results: list[dict] = []

    def add(name: str, fam: str, sym: str, fn, min_n: int = 20) -> None:
        r = _eval(name, fam, sym, fn, min_n=min_n)
        if r is not None:
            results.append(r)

    # 1. Cross-Sectional Momentum & Reversal (7-market neutral basket)
    for lb, hd in [("ret5", 5), ("ret10", 10), ("ret20", 10), ("ret20", 20), ("ret60", 20)]:
        add(f"XSMOM_{lb}_h{hd}", "XSMOM", "7MKT", lambda cm, lb=lb, hd=hd: run_cs_basket(cm, lb, hd, False, 2))
    for lb, hd in [("ret3", 3), ("ret5", 5), ("ret10", 5)]:
        add(f"XSREV_{lb}_h{hd}", "XSREV", "7MKT", lambda cm, lb=lb, hd=hd: run_cs_basket(cm, lb, hd, True, 2))

    # 2. FRBSF WP 2026-20 Common Risk-Appetite Shock
    for sym, dr, lbl in [
        ("USDJPY", 1, "ROFF_UJ_L"), ("EURUSD", -1, "ROFF_EU_S"), ("BRENTCMDUSD", -1, "ROFF_BR_S"),
        ("XAUUSD", 1, "ROFF_AU_L"), ("US100", 1, "RDIP_US1_L"), ("US30", 1, "RDIP_US3_L"),
    ]:
        for mode in ["shock_only", "shock_uptrend", "shock_downtrend"]:
            add(f"RISK_{lbl}_{mode}", f"RISK_{mode}", sym,
                lambda cm, sym=sym, dr=dr, mode=mode: run_risk_appetite(cm, sym, dr, -1.25, 5, mode), min_n=15)

    # 3. PMC12404547 Adaptive Trend Lookback vs fixed controls (all 7 mkts!)
    for mode in ["adapt", "fixed40", "fixed100"]:
        for sym in MKTS:
            add(f"ATSM_{mode}_{sym}", f"ATSM_{mode}", sym,
                lambda cm, sym=sym, mode=mode: run_adaptive_tsmom(sym, cm, mode, 15))

    # 4. arXiv:2501.07135v1 Network / Lead-Lag Momentum (ZERO-SWAP next-session!)
    for tgt, sm in [("US30", 1), ("USDJPY", 1), ("BRENTCMDUSD", 1), ("EURUSD", 1), ("XAUUSD", -1), ("US100", -1)]:
        add(f"LL_US1_{tgt}_s{sm:+d}", "LL_US1_0SW", tgt,
            lambda cm, tgt=tgt, sm=sm: run_lead_lag_zeroswap("US100", tgt, cm, sess_maps[tgt], 0.75, sm))
    for tgt, sm in [("US100", -1), ("US30", -1), ("BRENTCMDUSD", 1)]:
        add(f"LL_BR_{tgt}_s{sm:+d}", "LL_BR_0SW", tgt,
            lambda cm, tgt=tgt, sm=sm: run_lead_lag_zeroswap("BRENTCMDUSD", tgt, cm, sess_maps[tgt], 1.0, sm))

    # 5. Hybrid Swap-Killer: Proven D1 Signals -> ZERO-SWAP Intraday Execution!
    hyb_specs = [
        ("S11_L", "US100", 1), ("S11_L", "US100", 2), ("S11_L", "US30", 1),
        ("IBS_LS", "EURUSD", 1), ("IBS_LS", "EURGBP", 1), ("IBS_LS", "USDJPY", 1),
        ("SRB_LS", "XAUUSD", 1), ("SRB_LS", "XAUUSD", 2), ("SRB_LS", "BRENTCMDUSD", 1), ("SRB_LS", "US100", 1),
        ("ATRBO_LS", "BRENTCMDUSD", 1), ("ATRBO_LS", "BRENTCMDUSD", 3), ("ATRBO_LS", "XAUUSD", 1),
        ("STR_US1_YJ", "US100", 1), ("STR_US1_YJ", "US100", 2), ("STR_US1_YJ", "US30", 1),
        ("USDSQ_S", "EURUSD", 2), ("USDSQ_S", "BRENTCMDUSD", 2), ("USDSQ_L", "USDJPY", 2),
    ]
    for sig, sym, hd in hyb_specs:
        add(f"HYB_{sig}_{sym}_{hd}d", "HYB_0SW", sym,
            lambda cm, sig=sig, sym=sym, hd=hd: run_d1_sig_zeroswap(sig, sym, cm, sess_maps[sym], hd), min_n=15)

    wins = sorted(
        [r for r in results if r["pf2"] >= 1.15 and r["h1"] > 0 and r["h2"] > 0],
        key=lambda x: (x["yp2"], x["sh_med_m2"], x["pf2"]),
        reverse=True,
    )
    by_fam = {}
    for r in results:
        by_fam.setdefault(r["fam"], []).append(r)
    fam_sum = []
    for fam, rows in by_fam.items():
        fam_sum.append({
            "fam": fam, "n_var": len(rows),
            "pos2": sum(1 for r in rows if r["pf2"] > 1.0 and r["net2"] > 0),
            "avg_pf2": round(float(np.mean([r["pf2"] for r in rows])), 3),
            "avg_shM2": round(float(np.mean([r["sh_med_m2"] for r in rows])), 3),
            "avg_swp_pct": round(float(np.mean([r["swp_pct"] for r in rows])), 1),
        })
    fam_sum.sort(key=lambda x: (x["avg_pf2"], x["pos2"]), reverse=True)

    OUT_JSON.write_text(json.dumps({
        "period": "DEV_ONLY_2018_2021",
        "n_tests": len(results),
        "family_summary": fam_sum,
        "winners": wins,
        "all_results": results,
    }, indent=2))

    print(f"\n=== WAVE 2 CROSS-SECTIONAL / REGIME / HYBRID 0-SWAP DEV (2018-2021) | N={len(results)} ===")
    print("\n--- FAMILY SUMMARY (2x REAL COSTS) ---")
    print(f"{'Family':<18} {'Vars':>4} {'+2x':>4} {'AvgPF2':>7} {'AvgShM2':>8} {'Swp%F':>6}")
    for f in fam_sum:
        print(f"{f['fam']:<18} {f['n_var']:>4} {f['pos2']:>4} {f['avg_pf2']:>7.3f} {f['avg_shM2']:>8.3f} {f['avg_swp_pct']:>6.1f}")

    print(f"\n--- WINNERS (PF2>=1.15, H1>0 & H2>0): {len(wins)} / {len(results)} ---")
    print(f"{'Name':<28} {'N':>4} {'PF1':>5} {'PF2':>5} {'Net2':>6} {'ShM2%':>6} {'YP':>2} {'H1/H2':>13} {'DD2':>5} {'Fr1%':>5} {'Swp%':>5}")
    for r in wins:
        print(f"{r['name']:<28} {r['n']:>4} {r['pf1']:>5.2f} {r['pf2']:>5.2f} {r['net2']:>6.1f} {r['sh_med_m2']:>6.2f} {r['yp2']:>2} {r['h1']:>+6.1f}/{r['h2']:>+5.1f} {r['dd2']:>5.1f} {r['fr1']:>5.1f} {r['swp_pct']:>5.1f}")


if __name__ == "__main__":
    main()

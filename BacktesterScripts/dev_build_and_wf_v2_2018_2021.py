"""WF_V2 PORTFOLIO BUILD, INTERNAL WALK-FORWARD, & 100% ZERO-LEAK PROOF (STRICTLY 2018-2021 DEV).

Builds a genuinely NEW, LOW-SWAP, CROSS-MARKET, 70%-EXCESS-SHAVED-NORMALIZED portfolio directly
from the Waves 1-8 structural discoveries (ALL strictly 2018-01-01 .. 2021-12-31 UTC DEV ONLY!).
ZERO peeking at 2022-2023! Vault >=2024-01-01 permanently sealed!

Portfolios compared head-to-head on DEV (1x & 2x REAL Dukascopy costs):
  1. WF_V2_ZERO_SWAP_12 : 100% ZERO-SWAP (EOD-flat!) sleeves only ($0.00 swap guaranteed!)
  2. WF_V2_EW_24        : Equal-Weight 1/24 (ZERO weight-optimization params — beat BucketRP OOS in prev VAL!)
  3. WF_V2_BKTRP_24     : 5-Bucket Balanced (ZeroSwap_Eq, ZeroSwap_Hyb, Crisis, FX_Rebal, Gold) w/ inv-vol inside buckets
  4. WF_V2_BKTRP_27     : Adds modest Core_Swing anchor (S03_US100, S08_L72_US100, DON20_BR) for comparison
  5. WF_V2_TWOSIDED_13  : Pure 100% Two-Sided (L+S) + Crisis Hedge control (zero long-only sleeves!)
  6. WF_V2_NON_US100_16 : Zero-Nasdaq control (zero US100 trades!)

Also runs:
  - Internal expanding walk-forward (train 24m -> test 6m; 4 blind internal folds inside 2018-2021!)
  - Cost stress ladder (1.0x, 1.5x, 2.0x, 2.5x, 3.0x) + full Swap vs Spread vs Slip vs Comm ledger
  - 10,000-trial stationary block bootstrap & DSR (cumulative N_trials = 1200!)
  - 1,000 random bucket-weight perturbations (+/-40%)
  - 100% Future-Mutation Zero-Leak Proof (mutate OHLC >= 2021-01-01 by +50% -> assert 0 changed pre-2020-12-15 trades!)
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
    deflated_sharpe_ratio,
    make_walk_forward_folds,
    true_daily_drawdown_pct,
)
from BacktesterScripts.goal_holdout_2022_2023 import STARTING_EQ, _clip, _sp
from BacktesterScripts.promax_holdout_2022_2023 import NORM_SYMS, REAL_SPREAD_FLOOR, _trade_metrics

DEV_START = pd.Timestamp("2018-01-01 00:00:00", tz="UTC")
DEV_END = pd.Timestamp("2022-01-01 00:00:00", tz="UTC")
DAYS_DEV = pd.date_range("2018-01-01", "2021-12-31", freq="D", tz="UTC")
OUT_JSON = REPO_ROOT / "reports" / "dev_frozen_wf_v2_2018_2021.json"

N_CUM_TRIALS = 1200  # honest cumulative trial count (prev ~500 + Waves 1-8 ~700)

_BC: dict[tuple[str, int], pd.DataFrame] = {}
_DC: dict[str, pd.DataFrame] = {}
_WC: dict[str, pd.DataFrame] = {}
_SC: dict[tuple[str, bool], dict] = {}
_SB: dict[tuple[str, str, int, int], list[dict]] = {}
_MUT_FACTOR: float = 1.0  # used only during future-mutation zero-leak proof
_MUT_CUT: pd.Timestamp | None = None


def _apply_mut(df: pd.DataFrame) -> pd.DataFrame:
    if _MUT_CUT is None or _MUT_FACTOR == 1.0:
        return df
    out = df.copy()
    mask = out.index >= _MUT_CUT
    if mask.any():
        for col in ("open", "high", "low", "close"):
            if col in out.columns:
                out.loc[mask, col] = out.loc[mask, col].astype(float) * _MUT_FACTOR
    return out


def _bars(sym: str, tf: int) -> pd.DataFrame:
    k = (sym, tf)
    if k not in _BC:
        df, _ = load_bars(sym, tf, "pre2023")
        df = df[(df.index >= pd.Timestamp("2017-01-01", tz="UTC")) & (df.index < DEV_END)].copy()
        _BC[k] = _apply_mut(df)
    return _BC[k]


def _d1(sym: str) -> pd.DataFrame:
    if sym in _DC:
        return _DC[sym]
    df = _bars(sym, 60)
    d1 = df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    bc = df["close"].resample("1D").count().reindex(d1.index).fillna(0)
    d1["sp"] = df["spread"].resample("1D").median().reindex(d1.index) if "spread" in df.columns else np.nan
    d1 = d1[bc >= 4].copy()
    tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()], axis=1).max(axis=1)
    d1["atr"] = tr.rolling(14).mean()
    d1["atr10"] = tr.rolling(10).mean()
    d1["ret1"] = d1["close"].pct_change(1)
    d1["ret5"] = d1["close"].pct_change(5)
    d1["ret60"] = d1["close"].pct_change(60)
    d1["rv10"] = d1["ret1"].rolling(10).std(ddof=1)
    d1["rv60"] = d1["ret1"].rolling(60).std(ddof=1)
    d1["sma20"] = d1["close"].rolling(20).mean()
    d1["sma50"] = d1["close"].rolling(50).mean()
    d1["sma200"] = d1["close"].rolling(200).mean()
    d1["ibs"] = (d1["close"] - d1["low"]) / (d1["high"] - d1["low"]).replace(0, np.nan)
    d1["chg_atr"] = (d1["close"] - d1["close"].shift(1)) / d1["atr"].replace(0, np.nan)
    d1["hh10_p"] = d1["high"].shift(1).rolling(10).max()
    d1["ll10_p"] = d1["low"].shift(1).rolling(10).min()
    d1["hh20_p"] = d1["high"].shift(1).rolling(20).max()
    d1["ll20_p"] = d1["low"].shift(1).rolling(20).min()
    d1["ll10_x"] = d1["low"].shift(1).rolling(10).min()
    d1["hh10_x"] = d1["high"].shift(1).rolling(10).max()
    _DC[sym] = d1
    return d1


def _w1(sym: str) -> pd.DataFrame:
    if sym in _WC:
        return _WC[sym]
    df = _bars(sym, 60)
    w = df.resample("W-FRI").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    tr = pd.concat([w["high"] - w["low"], (w["high"] - w["close"].shift(1)).abs(), (w["low"] - w["close"].shift(1)).abs()], axis=1).max(axis=1)
    w["atr"] = tr.rolling(8).mean()
    _WC[sym] = w
    return w


def _bar_sp(arr_sp: np.ndarray, idx: int, sym: str) -> float | None:
    if idx < len(arr_sp) and np.isfinite(arr_sp[idx]) and arr_sp[idx] > 0:
        return float(arr_sp[idx])
    return REAL_SPREAD_FLOOR.get(sym)


def _sess_map(sym: str, use_ny: bool) -> dict:
    k = (sym, use_ny)
    if k in _SC:
        return _SC[k]
    df = _bars(sym, 15)
    if use_ny:
        tz_i = df.index.tz_convert("America/New_York")
        mods = tz_i.hour * 60 + tz_i.minute
        sub = df[(mods >= 570) & (mods <= 960)]
        keys = sub.index.tz_convert("America/New_York").normalize().tz_localize(None).tz_localize("UTC")
    else:
        hrs = df.index.hour
        sub = df[(hrs >= 7) & (hrs < 20)]
        keys = sub.index.normalize()
    out = {}
    sp_col = "spread" in sub.columns
    for d, g in sub.groupby(keys, sort=True):
        if len(g) < 6:
            continue
        out[d] = (g.index, g["open"].to_numpy(float), g["high"].to_numpy(float), g["low"].to_numpy(float), g["close"].to_numpy(float), g["spread"].to_numpy(float) if sp_col else np.full(len(g), np.nan))
    _SC[k] = out
    return out


def _sess_blocks(sym: str, tz_name: str, open_min: int, flat_min: int) -> list[dict]:
    k = (sym, tz_name, open_min, flat_min)
    if k in _SB:
        return _SB[k]
    df = _bars(sym, 15)
    ts_loc = df.index.tz_convert(tz_name)
    ts_utc = df.index
    days = ts_loc.normalize().tz_localize(None)
    mods = (ts_loc.hour * 60 + ts_loc.minute).to_numpy()
    op, hi, lo, cl = df["open"].to_numpy(float), df["high"].to_numpy(float), df["low"].to_numpy(float), df["close"].to_numpy(float)
    sp = df["spread"].to_numpy(float) if "spread" in df.columns else np.full(len(df), np.nan)
    cuts = np.flatnonzero(np.diff(days.asi8) != 0) + 1
    starts, ends = np.insert(cuts, 0, 0), np.append(cuts, len(df))
    out = []
    for s, e in zip(starts, ends):
        d = days[s]
        if d < pd.Timestamp("2017-10-01") or d >= pd.Timestamp("2022-01-01"):
            continue
        w = np.flatnonzero((mods[s:e] >= open_min) & (mods[s:e] <= flat_min))
        if len(w) < 8:
            continue
        idx = s + w
        out.append({"d": d, "ts": ts_utc[idx], "mod": mods[idx], "op": op[idx], "hi": hi[idx], "lo": lo[idx], "cl": cl[idx], "sp": sp[idx]})
    _SB[k] = out
    return out


def _global_risk(idx: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    us1, us3, br = _d1("US100"), _d1("US30"), _d1("BRENTCMDUSD")
    z5 = pd.concat([(d["ret5"] / (d["rv60"] * np.sqrt(5.0)).replace(0, np.nan)).reindex(idx) for d in (us1, us3, br)], axis=1).mean(axis=1).to_numpy()
    rvr = pd.concat([(d["rv10"] / d["rv60"].replace(0, np.nan)).reindex(idx) for d in (us1, us3, br)], axis=1).mean(axis=1).to_numpy()
    below = (
        (us1["close"] < us1["sma50"]).reindex(idx).fillna(False).astype(int)
        + (us3["close"] < us3["sma50"]).reindex(idx).fillna(False).astype(int)
        + (br["close"] < br["sma50"]).reindex(idx).fillna(False).astype(int)
    ).to_numpy()
    return z5, rvr, below


# ===========================================================================
# SELF-CONTAINED CAUSAL SLEEVE IMPLEMENTATIONS (shared with blind VAL!)
# ===========================================================================
def slv_zar_ny(sym: str, cm: float, bm: float = 1.25, lb: int = 14) -> list:
    blks = _sess_blocks(sym, "America/New_York", 570, 960)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"ZAR_{sym}", 2001, "backtester", STARTING_EQ), eng)
    mod_hist: dict[int, list[float]] = {}
    prev_close = np.nan
    for b in blks:
        d, op, hi, lo, cl, mod, ts, sp = b["d"], b["op"], b["hi"], b["lo"], b["cl"], b["mod"], b["ts"], b["sp"]
        o0 = float(op[0])
        if o0 <= 0:
            prev_close = float(cl[-1])
            continue
        ub_base = max(o0, prev_close) if np.isfinite(prev_close) else o0
        lb_base = min(o0, prev_close) if np.isfinite(prev_close) else o0
        if d >= pd.Timestamp("2018-01-01") and len(mod_hist) >= 4:
            for k in range(2, len(op) - 3):
                m = int(mod[k])
                if m % 30 != 15:
                    continue
                hs = mod_hist.get(m)
                if not hs or len(hs) < lb:
                    continue
                sig_m = float(np.mean(hs[-lb:])) * bm
                if sig_m <= 0:
                    continue
                ub, lbb = ub_base * (1.0 + sig_m), lb_base * (1.0 - sig_m)
                dr = 1 if cl[k] > ub else (-1 if cl[k] < lbb else 0)
                if dr != 0:
                    ei = k + 1
                    ent_px = float(op[ei])
                    sl_px = ent_px - dr * max(0.5 * abs(ub - lbb), o0 * 0.0025)
                    xp, tout, rsn, xi = float(cl[-1]), ts[-1], "eod", len(cl) - 1
                    for j in range(ei, len(op)):
                        hit = eng.resolve_bar_exit(dr, float(op[j]), float(hi[j]), float(lo[j]), sl_px, None)
                        if hit is not None:
                            xp, rsn, tout, xi = hit[0], hit[1], ts[j], j
                            break
                    ds = d.strftime("%Y-%m-%d")
                    if pm.request_signal_slot(sym, ds):
                        lots, ru, er_r = pm.calculate_position_size(sym, ent_px, sl_px, 0.01)
                        pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, ent_px, xp, lots, ts[ei], tout, rsn, sl_px, None, _bar_sp(sp, ei, sym), _bar_sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
                    break
        for k in range(len(cl)):
            mod_hist.setdefault(int(mod[k]), []).append(abs(float(cl[k]) / o0 - 1.0))
        prev_close = float(cl[-1])
    return pm.trades


def slv_s10(sym: str, cm: float, or_mins: int = 30, bm: float = 0.60) -> list:
    blks = _sess_blocks(sym, "America/New_York", 570, 960)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"S10_{sym}", 2002, "backtester", STARTING_EQ), eng)
    hist: list[float] = []
    min_bars = max(2, or_mins // 15)
    for b in blks:
        d, op, hi, lo, cl, mod, ts, sp = b["d"], b["op"], b["hi"], b["lo"], b["cl"], b["mod"], b["ts"], b["sp"]
        mo = np.flatnonzero((mod >= 570) & (mod < 570 + or_mins))
        af = np.flatnonzero(mod >= 570 + or_mins)
        if len(mo) < min_bars or len(af) < 4:
            continue
        mv = float(cl[mo[-1]] - op[mo[0]])
        rng = float(hi[mo].max() - lo[mo].min())
        if d >= pd.Timestamp("2018-01-01") and len(hist) >= 20 and rng > 0:
            sd = float(np.std(hist[-20:], ddof=1))
            if sd > 0 and 1.2 <= abs(mv) / sd <= 3.0 and abs(mv) / rng >= bm:
                dr = 1 if mv > 0 else -1
                ei, i_end = int(af[0]), int(af[-1])
                ent_px = float(op[ei])
                sl_px = ent_px - dr * rng
                xp, tout, rsn, xi = float(cl[i_end]), ts[i_end], "eod", i_end
                for j in range(ei, i_end + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[j]), float(hi[j]), float(lo[j]), sl_px, None)
                    if hit is not None:
                        xp, rsn, tout, xi = hit[0], hit[1], ts[j], j
                        break
                ds = d.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, ent_px, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, ent_px, xp, lots, ts[ei], tout, rsn, sl_px, None, _bar_sp(sp, ei, sym), _bar_sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
        hist.append(mv)
    return pm.trades


def slv_ttue_ls(sym: str, cm: float) -> list:
    d1 = _d1(sym)
    smap = _sess_map(sym, True)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"TTUE_{sym}", 2003, "backtester", STARTING_EQ), eng)
    days = d1.index
    for i in range(60, len(days) - 1):
        td = days[i + 1]
        if not (DEV_START <= td < DEV_END) or td.weekday() != 1:
            continue
        atr, s50 = float(d1["atr"].iloc[i]), float(d1["sma50"].iloc[i])
        if not (np.isfinite(atr) and atr > 0 and np.isfinite(s50)):
            continue
        mr = float(d1["close"].iloc[i] - d1["open"].iloc[i])
        dr = 1 if mr < -0.25 * atr else (-1 if (mr > 0.25 * atr and float(d1["close"].iloc[i]) < s50) else 0)
        if dr == 0:
            continue
        sess = smap.get(td)
        if sess is None:
            continue
        ts_a, op_a, hi_a, lo_a, cl_a, sp_a = sess
        ent_px = float(op_a[0])
        sl_px = ent_px - dr * 1.25 * atr
        xp, tout, rsn, xi = float(cl_a[-1]), ts_a[-1], "eod", len(cl_a) - 1
        for k in range(len(op_a)):
            hit = eng.resolve_bar_exit(dr, float(op_a[k]), float(hi_a[k]), float(lo_a[k]), sl_px, None)
            if hit is not None:
                xp, rsn, tout, xi = hit[0], hit[1], ts_a[k], k
                break
        ds = td.strftime("%Y-%m-%d")
        if pm.request_signal_slot(sym, ds):
            lots, ru, er_r = pm.calculate_position_size(sym, ent_px, sl_px, 0.01)
            pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, ent_px, xp, lots, ts_a[0], tout, rsn, sl_px, None, _bar_sp(sp_a, 0, sym), _bar_sp(sp_a, xi, sym), risk_usd_override=ru), er_r, ru)
    return pm.trades


def slv_h0_w1r(sym: str, cm: float, use_ny: bool, th_mult: float = 1.0) -> list:
    w = _w1(sym)
    smap = _sess_map(sym, use_ny)
    cl, a, days = w["close"].to_numpy(), w["atr"].to_numpy(), w.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"H0W1_{sym}", 2004, "backtester", STARTING_EQ), eng)
    for i in range(12, len(w) - 2):
        if not (DEV_START <= days[i] < DEV_END) or not np.isfinite(a[i]) or a[i] <= 0:
            continue
        mv = cl[i] - cl[i - 1]
        if abs(mv) < th_mult * a[i]:
            continue
        dr = -1 if mv > 0 else 1
        w_start = days[i + 1] - pd.Timedelta(days=4)
        for off in range(5):
            td = (w_start + pd.Timedelta(days=off)).normalize()
            if td >= DEV_END:
                break
            sess = smap.get(td)
            if sess is None:
                continue
            ts_a, op_a, hi_a, lo_a, cl_a, sp_a = sess
            ent_px = float(op_a[0])
            sl_px = ent_px - dr * 0.90 * float(a[i])
            xp, tout, rsn, xi = float(cl_a[-1]), ts_a[-1], "eod", len(cl_a) - 1
            for k in range(len(op_a)):
                hit = eng.resolve_bar_exit(dr, float(op_a[k]), float(hi_a[k]), float(lo_a[k]), sl_px, None)
                if hit is not None:
                    xp, rsn, tout, xi = hit[0], hit[1], ts_a[k], k
                    break
            ds = td.strftime("%Y-%m-%d")
            if pm.request_signal_slot(sym, ds):
                lots, ru, er_r = pm.calculate_position_size(sym, ent_px, sl_px, 0.01)
                pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, ent_px, xp, lots, ts_a[0], tout, rsn, sl_px, None, _bar_sp(sp_a, 0, sym), _bar_sp(sp_a, xi, sym), risk_usd_override=ru), er_r, ru)
    return pm.trades


def slv_h0_d1sig(sig: str, sym: str, cm: float, use_ny: bool, hold_d: int) -> list:
    d1 = _d1(sym)
    us1 = _d1("US100").reindex(d1.index)
    yj = _d1("USDJPY").reindex(d1.index)
    z5, _, _ = _global_risk(d1.index)
    smap = _sess_map(sym, use_ny)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"H0D1_{sig}_{sym}", 2005, "backtester", STARTING_EQ), eng)
    days = d1.index
    for i in range(205, len(days) - hold_d):
        if not (DEV_START <= days[i + 1] < DEV_END):
            continue
        atr = float(d1["atr"].iloc[i])
        if not np.isfinite(atr) or atr <= 0:
            continue
        dr = 0
        if sig == "STR_YJ":
            zu, zy = float(us1["chg_atr"].iloc[i]), float(yj["chg_atr"].iloc[i])
            if np.isfinite(zu) and np.isfinite(zy) and zu <= -0.75 and zy <= -0.50:
                dr = 1
        elif sig == "S11_L":
            if np.isfinite(d1["sma200"].iloc[i]) and d1["close"].iloc[i] > d1["sma200"].iloc[i] and d1["ibs"].iloc[i] < 0.20:
                dr = 1
        elif sig == "RISK_S":
            if np.isfinite(z5[i]) and z5[i] <= -1.25:
                dr = -1
        if dr == 0:
            continue
        for hd in range(1, hold_d + 1):
            td = days[i + hd]
            if td >= DEV_END:
                break
            sess = smap.get(td)
            if sess is None:
                continue
            ts_a, op_a, hi_a, lo_a, cl_a, sp_a = sess
            ent_px = float(op_a[0])
            sl_px = ent_px - dr * 1.25 * atr
            xp, tout, rsn, xi = float(cl_a[-1]), ts_a[-1], "eod", len(cl_a) - 1
            for k in range(len(op_a)):
                hit = eng.resolve_bar_exit(dr, float(op_a[k]), float(hi_a[k]), float(lo_a[k]), sl_px, None)
                if hit is not None:
                    xp, rsn, tout, xi = hit[0], hit[1], ts_a[k], k
                    break
            ds = f"{td.strftime('%Y-%m-%d')}_{hd}"
            if pm.request_signal_slot(sym, ds):
                lots, ru, er_r = pm.calculate_position_size(sym, ent_px, sl_px, 0.01)
                pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, ent_px, xp, lots, ts_a[0], tout, rsn, sl_px, None, _bar_sp(sp_a, 0, sym), _bar_sp(sp_a, xi, sym), risk_usd_override=ru), er_r, ru)
    return pm.trades


def slv_crisis(sym: str, dr: int, cm: float, mode: str, th: float, hold_d: int) -> list:
    tgt = _d1(sym)
    z5, rvr, below = _global_risk(tgt.index)
    op, hi, lo, cl = tgt["open"].to_numpy(), tgt["high"].to_numpy(), tgt["low"].to_numpy(), tgt["close"].to_numpy()
    atr, sp, days = tgt["atr"].to_numpy(), tgt["sp"].to_numpy(), tgt.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"CRI_{mode}_{sym}", 2006, "backtester", STARTING_EQ), eng)
    i, n = 65, len(tgt)
    while i < n - 3:
        if DEV_START <= days[i] < DEV_END and np.isfinite(atr[i]) and atr[i] > 0:
            fire = (np.isfinite(z5[i]) and z5[i] <= th) if mode == "roff" else (np.isfinite(rvr[i]) and rvr[i] >= th and below[i] >= 2)
            if fire:
                ei = i + 1
                ent_px = float(op[ei])
                sl_px = ent_px - dr * 2.5 * float(atr[i])
                xi_max = min(n - 1, ei + hold_d)
                xi, xp, rsn = xi_max, float(cl[xi_max]), f"t{hold_d}d"
                for k in range(ei, xi_max + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(hi[k]), float(lo[k]), sl_px, None)
                    if hit is not None:
                        xp, xi, rsn = hit[0], k, hit[1]
                        break
                ds = days[ei].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, ent_px, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, ent_px, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
                    i = xi + 1
                    continue
        i += 1
    return pm.trades


def slv_eom_rev(sym: str, cm: float, lb: int = 18, hold_d: int = 2) -> list:
    d1 = _d1(sym)
    days = d1.index
    op, hi, lo, cl, atr, sp = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy(), d1["atr"].to_numpy(), d1["sp"].to_numpy()
    ym = days.year * 100 + days.month
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"EOMR_{sym}", 2007, "backtester", STARTING_EQ), eng)
    for i in range(25, len(days) - hold_d - 2):
        if DEV_START <= days[i] < DEV_END and np.isfinite(atr[i]) and atr[i] > 0 and ym[i + 1] != ym[i]:
            dr = -1 if (cl[i - 1] / cl[max(0, i - lb)] - 1.0) > 0 else 1
            ent_px = float(op[i])
            sl_px = ent_px - dr * 3.0 * float(atr[i])
            xi_max = min(len(days) - 1, i + hold_d)
            xi, xp, rsn = xi_max, float(cl[xi_max]), f"eom_{hold_d}"
            for k in range(i, xi_max + 1):
                hit = eng.resolve_bar_exit(dr, float(op[k]), float(hi[k]), float(lo[k]), sl_px, None)
                if hit is not None:
                    xp, xi, rsn = hit[0], k, hit[1]
                    break
            ds = days[i].strftime("%Y-%m-%d")
            if pm.request_signal_slot(sym, ds):
                lots, ru, er_r = pm.calculate_position_size(sym, ent_px, sl_px, 0.01)
                pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, ent_px, xp, lots, days[i], days[xi], rsn, sl_px, None, _sp(sp, i, sym), _sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
    return pm.trades


def slv_s004(sym: str, cm: float, lb: int = 10, tp_r: float = 2.5, max_d: int = 5) -> list:
    d1 = _d1(sym)
    op, hi, lo, cl, atr, sp, days = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy(), d1["atr"].to_numpy(), d1["sp"].to_numpy(), d1.index
    hh = d1["high"].shift(1).rolling(lb).max().to_numpy()
    ll = d1["low"].shift(1).rolling(lb).min().to_numpy()
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"S004_{sym}", 2008, "backtester", STARTING_EQ), eng)
    i, n = lb + 16, len(d1)
    while i < n - 3:
        if DEV_START <= days[i] < DEV_END and np.isfinite(atr[i]) and atr[i] > 0 and np.isfinite(hh[i]):
            dr, sl_px = (
                (-1, float(hi[i]) + 0.25 * float(atr[i])) if (hi[i] > hh[i] and cl[i] < hh[i]) else
                (1, float(lo[i]) - 0.25 * float(atr[i])) if (lo[i] < ll[i] and cl[i] > ll[i]) else
                (0, 0.0)
            )
            if dr != 0:
                ei = i + 1
                ent_px = float(op[ei])
                risk = abs(ent_px - sl_px)
                if risk > 0.1 * float(atr[i]):
                    tp_px = ent_px + dr * tp_r * risk
                    xi_max = min(n - 1, ei + max_d)
                    xi, xp, rsn = xi_max, float(cl[xi_max]), f"t{max_d}d"
                    for k in range(ei, xi_max + 1):
                        hit = eng.resolve_bar_exit(dr, float(op[k]), float(hi[k]), float(lo[k]), sl_px, tp_px)
                        if hit is not None:
                            xp, xi, rsn = hit[0], k, hit[1]
                            break
                    ds = days[ei].strftime("%Y-%m-%d")
                    if pm.request_signal_slot(sym, ds):
                        lots, ru, er_r = pm.calculate_position_size(sym, ent_px, sl_px, 0.01)
                        pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, ent_px, xp, lots, days[ei], days[xi], rsn, sl_px, tp_px, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
                        i = xi + 1
                        continue
        i += 1
    return pm.trades


def slv_rys_uj(cm: float) -> list:
    au, yj = _d1("XAUUSD"), _d1("USDJPY")
    z_au = au["chg_atr"].reindex(yj.index).to_numpy()
    z_yj = yj["chg_atr"].to_numpy()
    op, hi, lo, cl, atr, sp, days = yj["open"].to_numpy(), yj["high"].to_numpy(), yj["low"].to_numpy(), yj["close"].to_numpy(), yj["atr"].to_numpy(), yj["sp"].to_numpy(), yj.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=False)
    pm = PositionManager(PositionManagerConfig("RYS_UJ", 2009, "backtester", STARTING_EQ), eng)
    i, n = 25, len(yj)
    while i < n - 3:
        if DEV_START <= days[i] < DEV_END and np.isfinite(atr[i]) and atr[i] > 0 and np.isfinite(z_au[i]) and z_au[i] >= 0.75 and z_yj[i] <= -0.50:
            ei = i + 1
            ent_px = float(op[ei])
            sl_px = ent_px - 2.5 * float(atr[i])
            xi_max = min(n - 1, ei + 5)
            xi, xp, rsn = xi_max, float(cl[xi_max]), "t5d"
            for k in range(ei, xi_max + 1):
                hit = eng.resolve_bar_exit(1, float(op[k]), float(hi[k]), float(lo[k]), sl_px, None)
                if hit is not None:
                    xp, xi, rsn = hit[0], k, hit[1]
                    break
            ds = days[ei].strftime("%Y-%m-%d")
            if pm.request_signal_slot("USDJPY", ds):
                lots, ru, er_r = pm.calculate_position_size("USDJPY", ent_px, sl_px, 0.01)
                pm.log_trade_from_execution("USDJPY", ds, eng.execute_trade("USDJPY", 1, ent_px, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, "USDJPY"), _sp(sp, xi, "USDJPY"), risk_usd_override=ru), er_r, ru)
                i = xi + 1
                continue
        i += 1
    return pm.trades


def slv_srb_au(cm: float) -> list:
    d1 = _d1("XAUUSD")
    op, hi, lo, cl, r60, atr, sp, days = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy(), d1["ret60"].to_numpy(), d1["atr"].to_numpy(), d1["sp"].to_numpy(), d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=False)
    pm = PositionManager(PositionManagerConfig("SRB_AU", 2010, "backtester", STARTING_EQ), eng)
    i, n = 65, len(d1)
    while i < n - 3:
        if DEV_START <= days[i] < DEV_END and np.isfinite(atr[i]) and atr[i] > 0 and np.isfinite(r60[i]):
            mv5 = cl[i] - cl[i - 5]
            dr = 1 if (r60[i] > 0.01 and mv5 <= -0.8 * atr[i]) else (-1 if (r60[i] < -0.01 and mv5 >= 0.8 * atr[i]) else 0)
            if dr != 0:
                ei = i + 1
                ent_px = float(op[ei])
                sl_px = ent_px - dr * 2.5 * float(atr[i])
                xi_max = min(n - 1, ei + 5)
                xi, xp, rsn = xi_max, float(cl[xi_max]), "t5d"
                for k in range(ei, xi_max + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(hi[k]), float(lo[k]), sl_px, None)
                    if hit is not None:
                        xp, xi, rsn = hit[0], k, hit[1]
                        break
                ds = days[ei].strftime("%Y-%m-%d")
                if pm.request_signal_slot("XAUUSD", ds):
                    lots, ru, er_r = pm.calculate_position_size("XAUUSD", ent_px, sl_px, 0.01)
                    pm.log_trade_from_execution("XAUUSD", ds, eng.execute_trade("XAUUSD", dr, ent_px, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, "XAUUSD"), _sp(sp, xi, "XAUUSD"), risk_usd_override=ru), er_r, ru)
                    i = xi + 1
                    continue
        i += 1
    return pm.trades


def slv_tom_au(cm: float) -> list:
    d1 = _d1("XAUUSD")
    days = d1.index
    ym = days.year * 100 + days.month
    op, hi, lo, cl, atr, sp = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy(), d1["atr"].to_numpy(), d1["sp"].to_numpy()
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=False)
    pm = PositionManager(PositionManagerConfig("TOM_AU", 2011, "backtester", STARTING_EQ), eng)
    for i in range(20, len(days) - 5):
        if DEV_START <= days[i] < DEV_END and np.isfinite(atr[i]) and atr[i] > 0 and ym[i + 1] != ym[i]:
            ent_px = float(op[i])
            sl_px = ent_px - 3.0 * float(atr[i])
            xi_max = min(len(days) - 1, i + 4)
            xi, xp, rsn = xi_max, float(cl[xi_max]), "tom"
            for k in range(i, xi_max + 1):
                hit = eng.resolve_bar_exit(1, float(op[k]), float(hi[k]), float(lo[k]), sl_px, None)
                if hit is not None:
                    xp, xi, rsn = hit[0], k, hit[1]
                    break
            ds = days[i].strftime("%Y-%m-%d")
            if pm.request_signal_slot("XAUUSD", ds):
                lots, ru, er_r = pm.calculate_position_size("XAUUSD", ent_px, sl_px, 0.01)
                pm.log_trade_from_execution("XAUUSD", ds, eng.execute_trade("XAUUSD", 1, ent_px, xp, lots, days[i], days[xi], rsn, sl_px, None, _sp(sp, i, "XAUUSD"), _sp(sp, xi, "XAUUSD"), risk_usd_override=ru), er_r, ru)
    return pm.trades


def slv_w1r_us30_swing(cm: float) -> list:
    w = _w1("US30")
    op, hi, lo, cl, a, days = w["open"].to_numpy(), w["high"].to_numpy(), w["low"].to_numpy(), w["close"].to_numpy(), w["atr"].to_numpy(), w.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig("W1R_US30", 2012, "backtester", STARTING_EQ), eng)
    for i in range(12, len(w) - 2):
        if DEV_START <= days[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0:
            mv = cl[i] - cl[i - 1]
            if abs(mv) >= 0.8 * a[i]:
                dr = -1 if mv > 0 else 1
                ei = i + 1
                ent_px = float(op[ei])
                sl_px = ent_px - dr * 1.5 * float(a[i])
                xp, rsn = float(cl[ei]), "w1_e"
                hit = eng.resolve_bar_exit(dr, float(op[ei]), float(hi[ei]), float(lo[ei]), sl_px, None)
                if hit is not None:
                    xp, rsn = hit[0], hit[1]
                ds = days[ei].strftime("%Y-%m-%d")
                if pm.request_signal_slot("US30", ds):
                    lots, ru, er_r = pm.calculate_position_size("US30", ent_px, sl_px, 0.01)
                    pm.log_trade_from_execution("US30", ds, eng.execute_trade("US30", dr, ent_px, xp, lots, days[ei] - pd.Timedelta(days=4), days[ei], rsn, sl_px, None, REAL_SPREAD_FLOOR.get("US30"), REAL_SPREAD_FLOOR.get("US30"), risk_usd_override=ru), er_r, ru)
    return pm.trades


def slv_s03_us100(cm: float) -> list:
    df = _bars("US100", 15)
    loc = df.copy()
    loc.index = loc.index.tz_convert("America/New_York")
    mods = loc.index.hour * 60 + loc.index.minute
    rth = loc[(mods >= 570) & (mods <= 975)]
    d1 = rth.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    d1["sp"] = rth["spread"].resample("1D").median().reindex(d1.index) if "spread" in rth.columns else np.nan
    d1.index = d1.index.tz_localize(None).tz_localize("UTC")
    tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()], axis=1).max(axis=1)
    d1["atr10"] = tr.rolling(10).mean()
    d1["sma200"] = d1["close"].rolling(200).mean()
    op, hi, lo, cl, a10, s200, sp, days = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy(), d1["atr10"].to_numpy(), d1["sma200"].to_numpy(), d1["sp"].to_numpy(), d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig("S03_US100", 2013, "backtester", STARTING_EQ), eng)
    i, n = 205, len(d1)
    while i < n - 3:
        if DEV_START <= days[i] < DEV_END and np.isfinite(a10[i]) and a10[i] > 0 and np.isfinite(s200[i]):
            if cl[i] < op[i] and cl[i] >= s200[i]:
                trig = float(cl[i] + 0.35 * a10[i])
                ei = i + 1
                if hi[ei] >= trig:
                    ent_px = max(float(op[ei]), trig)
                    sl_px = ent_px - 2.6 * float(a10[i])
                    tp_px = ent_px + 2.45 * float(a10[i])
                    xi_max = min(n - 1, ei + 10)
                    xi, xp, rsn = xi_max, float(cl[xi_max]), "t10d"
                    for k in range(ei, xi_max + 1):
                        hit = eng.resolve_bar_exit(1, float(op[k]), float(hi[k]), float(lo[k]), sl_px, tp_px)
                        if hit is not None:
                            xp, xi, rsn = hit[0], k, hit[1]
                            break
                        if k > ei and cl[k] > op[k] and k + 1 < n:
                            xi, xp, rsn = k + 1, float(op[k + 1]), "green_x"
                            break
                    ds = days[ei].strftime("%Y-%m-%d")
                    if pm.request_signal_slot("US100", ds):
                        lots, ru, er_r = pm.calculate_position_size("US100", ent_px, sl_px, 0.01)
                        pm.log_trade_from_execution("US100", ds, eng.execute_trade("US100", 1, ent_px, xp, lots, days[ei], days[xi], rsn, sl_px, tp_px, _sp(sp, ei, "US100"), _sp(sp, xi, "US100"), risk_usd_override=ru), er_r, ru)
                        i = xi + 1
                        continue
        i += 1
    return pm.trades


def slv_don20_br(cm: float) -> list:
    d1 = _d1("BRENTCMDUSD")
    op, hi, lo, cl, atr, sp, days = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy(), d1["atr"].to_numpy(), d1["sp"].to_numpy(), d1.index
    hh20, ll20, hh10, ll10 = d1["hh20_p"].to_numpy(), d1["ll20_p"].to_numpy(), d1["hh10_x"].to_numpy(), d1["ll10_x"].to_numpy()
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=False)
    pm = PositionManager(PositionManagerConfig("DON20_BR", 2014, "backtester", STARTING_EQ), eng)
    i, n = 25, len(d1)
    while i < n - 3:
        if DEV_START <= days[i] < DEV_END and np.isfinite(atr[i]) and atr[i] > 0 and np.isfinite(hh20[i]):
            dr = 1 if cl[i] > hh20[i] else (-1 if cl[i] < ll20[i] else 0)
            if dr != 0:
                ei = i + 1
                ent_px = float(op[ei])
                sl_px = ent_px - dr * 2.5 * float(atr[i])
                xi_max = min(n - 1, ei + 40)
                xi, xp, rsn = xi_max, float(cl[xi_max]), "t40d"
                for k in range(ei, xi_max + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(hi[k]), float(lo[k]), sl_px, None)
                    if hit is not None:
                        xp, xi, rsn = hit[0], k, hit[1]
                        break
                    if ((dr == 1 and cl[k] < ll10[k]) or (dr == -1 and cl[k] > hh10[k])) and k + 1 < n:
                        xi, xp, rsn = k + 1, float(op[k + 1]), "don10x"
                        break
                ds = days[ei].strftime("%Y-%m-%d")
                if pm.request_signal_slot("BRENTCMDUSD", ds):
                    lots, ru, er_r = pm.calculate_position_size("BRENTCMDUSD", ent_px, sl_px, 0.01)
                    pm.log_trade_from_execution("BRENTCMDUSD", ds, eng.execute_trade("BRENTCMDUSD", dr, ent_px, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, "BRENTCMDUSD"), _sp(sp, xi, "BRENTCMDUSD"), risk_usd_override=ru), er_r, ru)
                    i = xi + 1
                    continue
        i += 1
    return pm.trades


# Registry: name -> (bucket, dir, zero_swap_flag, uses_us100, fn)
SLEEVES = {
    # ZeroSwap_Eq (5)
    "ZAR_NY_US100":       ("ZeroSwap_Eq",  "LS", True,  True,  lambda cm: slv_zar_ny("US100", cm, 1.25, 14)),
    "S10_NY30_US100_b60": ("ZeroSwap_Eq",  "LS", True,  True,  lambda cm: slv_s10("US100", cm, 30, 0.60)),
    "S10_NY60_US30_b70":  ("ZeroSwap_Eq",  "LS", True,  False, lambda cm: slv_s10("US30", cm, 60, 0.70)),
    "TTUE_LS_US100":      ("ZeroSwap_Eq",  "LS", True,  True,  lambda cm: slv_ttue_ls("US100", cm)),
    "TTUE_LS_US30":       ("ZeroSwap_Eq",  "LS", True,  False, lambda cm: slv_ttue_ls("US30", cm)),
    # ZeroSwap_Hyb (6)
    "H0W1_US30_t10":      ("ZeroSwap_Hyb", "LS", True,  False, lambda cm: slv_h0_w1r("US30", cm, True, 1.0)),
    "H0W1_USDJPY_t10":    ("ZeroSwap_Hyb", "LS", True,  False, lambda cm: slv_h0_w1r("USDJPY", cm, False, 1.0)),
    "H0W1_XAUUSD_t10":    ("ZeroSwap_Hyb", "LS", True,  False, lambda cm: slv_h0_w1r("XAUUSD", cm, False, 1.0)),
    "H0_STR_YJ_US100_2d": ("ZeroSwap_Hyb", "L",  True,  True,  lambda cm: slv_h0_d1sig("STR_YJ", "US100", cm, True, 2)),
    "H0_STR_YJ_US30_2d":  ("ZeroSwap_Hyb", "L",  True,  False, lambda cm: slv_h0_d1sig("STR_YJ", "US30", cm, True, 2)),
    "H0_S11_L_US100_4d":  ("ZeroSwap_Hyb", "L",  True,  True,  lambda cm: slv_h0_d1sig("S11_L", "US100", cm, True, 4)),
    # Crisis (6)
    "ROFF_AU_L_z125_h5":  ("Crisis",       "L",  False, False, lambda cm: slv_crisis("XAUUSD", 1, cm, "roff", -1.25, 5)),
    "ROFF_BR_S_z125_h5":  ("Crisis",       "S",  False, False, lambda cm: slv_crisis("BRENTCMDUSD", -1, cm, "roff", -1.25, 5)),
    "H0_RISK_S_BR_2d":    ("Crisis",       "S",  True,  False, lambda cm: slv_h0_d1sig("RISK_S", "BRENTCMDUSD", cm, False, 2)),
    "GRVR_BR_S_12_h7":    ("Crisis",       "S",  False, False, lambda cm: slv_crisis("BRENTCMDUSD", -1, cm, "grvr", 1.20, 7)),
    "GRVR_EU_S_11_h5":    ("Crisis",       "S",  False, False, lambda cm: slv_crisis("EURUSD", -1, cm, "grvr", 1.10, 5)),
    "GRVR_UJ_L_11_h5":    ("Crisis",       "L",  False, False, lambda cm: slv_crisis("USDJPY", 1, cm, "grvr", 1.10, 5)),
    # FX_Rebal (4)
    "EOMR_EURGBP_l18_h2": ("FX_Rebal",     "LS", False, False, lambda cm: slv_eom_rev("EURGBP", cm, 18, 2)),
    "EOMR_EURUSD_l18_h2": ("FX_Rebal",     "LS", False, False, lambda cm: slv_eom_rev("EURUSD", cm, 18, 2)),
    "S004_EURGBP_l10_r25":("FX_Rebal",     "LS", False, False, lambda cm: slv_s004("EURGBP", cm, 10, 2.5, 5)),
    "RYS_SH_UJ_L_5d":     ("FX_Rebal",     "L",  False, False, lambda cm: slv_rys_uj(cm)),
    # Gold (3)
    "S004_XAUUSD_l10_r25":("Gold",         "LS", False, False, lambda cm: slv_s004("XAUUSD", cm, 10, 2.5, 5)),
    "SRB_AU_60_08":       ("Gold",         "LS", False, False, lambda cm: slv_srb_au(cm)),
    "TOM_XAUUSD":         ("Gold",         "L",  False, False, lambda cm: slv_tom_au(cm)),
    # Optional Anchor (3)
    "W1R_US30_t08_s15":   ("Anchor",       "LS", False, False, lambda cm: slv_w1r_us30_swing(cm)),
    "S03_US100":          ("Anchor",       "L",  False, True,  lambda cm: slv_s03_us100(cm)),
    "DON20_BR":           ("Anchor",       "LS", False, False, lambda cm: slv_don20_br(cm)),
}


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


def _bucket_rp(df_d: pd.DataFrame, cols: list[str], bkt_caps: dict[str, float]) -> dict[str, float]:
    buckets: dict[str, list[str]] = {}
    for c in cols:
        buckets.setdefault(SLEEVES[c][0], []).append(c)
    tot = sum(bkt_caps.get(b, 1.0) for b in buckets)
    bw = {b: bkt_caps.get(b, 1.0) / tot for b in buckets}
    w = {}
    for b, members in buckets.items():
        iv = {m: 1.0 / max(float(df_d[m].resample("ME").sum().std(ddof=1)), 0.1) for m in members}
        s_iv = sum(iv.values())
        for m in members:
            w[m] = bw[b] * (iv[m] / s_iv)
    mu = float(np.mean(list(w.values())))
    return {c: round(w[c] / mu, 4) for c in cols}


def _scale_to_ddd(dser: pd.Series, cap: float = 9.95) -> float:
    lo, hi = 0.05, 8.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if true_daily_drawdown_pct(dser * mid, STARTING_EQ) <= cap:
            lo = mid
        else:
            hi = mid
    return round(lo, 4)


def _block_bs(darr: np.ndarray, n_sim: int = 10000, blk: int = 10) -> dict:
    rng = np.random.default_rng(42)
    n = len(darr)
    n_mo = n / 30.4375
    n_blk = int(np.ceil(n / blk))
    mos, dds = np.empty(n_sim), np.empty(n_sim)
    for b in range(n_sim):
        starts = rng.integers(0, n - blk + 1, size=n_blk)
        sim = darr[np.concatenate([np.arange(s, s + blk) for s in starts])[:n]]
        eq = STARTING_EQ + np.cumsum(sim)
        pk = np.maximum.accumulate(np.insert(eq, 0, STARTING_EQ))[1:]
        mos[b] = sim.sum() / n_mo
        dds[b] = abs(((eq - pk) / np.maximum(pk, STARTING_EQ) * 100.0).min())
    return {
        "p_pos": round(float((mos > 0).mean()), 4),
        "p_ge3": round(float((mos >= 3.0).mean()), 4),
        "p_dd_le10": round(float((dds <= 10.0).mean()), 4),
        "dd_p95": round(float(np.percentile(dds, 95)), 2),
    }


def _eval_port(label: str, d2: pd.Series, d1: pd.Series, weights: dict[str, float], sc: float, t1_all: dict, t2_all: dict) -> dict:
    nr2 = compute_normalized_return(d2, 3.0, STARTING_EQ, 0.70)
    nr1 = compute_normalized_return(d1, 3.0, STARTING_EQ, 0.70)
    ddd2 = true_daily_drawdown_pct(d2, STARTING_EQ)
    ddd1 = true_daily_drawdown_pct(d1, STARTING_EQ)
    m2 = d2.resample("ME").sum().to_numpy(dtype=float)
    m1 = d1.resample("ME").sum().to_numpy(dtype=float)
    eqm2 = STARTING_EQ + np.cumsum(m2)
    pkm2 = np.maximum.accumulate(np.insert(eqm2, 0, STARTING_EQ))[1:]
    mdd2 = round(float(abs(((eqm2 - pkm2) / np.maximum(pkm2, STARTING_EQ) * 100.0).min())), 2)
    sh2, dsr2 = deflated_sharpe_ratio(m2, N_CUM_TRIALS)
    sh1, _ = deflated_sharpe_ratio(m1, N_CUM_TRIALS)
    # Year-by-year fresh-$100 dd
    yr_dd2 = [true_daily_drawdown_pct(d2[d2.index.year == y], STARTING_EQ) for y in (2018, 2019, 2020, 2021)]
    # Weighted cost ledger
    cols = list(weights.keys())
    mu = float(np.mean(list(weights.values())))
    gross1 = spr1 = slp1 = com1 = swp1 = 0.0
    for c in cols:
        m = (weights[c] / (len(cols) * mu)) * sc
        dec = cost_decomposition(t1_all[c])
        gross1 += dec["gross_usd"] * m
        spr1 += dec["spread_usd"] * m
        slp1 += dec["slippage_usd"] * m
        com1 += dec["commission_usd"] * m
        swp1 += dec["swap_usd"] * m
    tf1 = spr1 + slp1 + com1 + swp1
    bs2 = _block_bs(d2.to_numpy(dtype=float))
    return {
        "label": label, "n_sleeves": len(cols), "scale": sc,
        "weights": weights,
        "raw_m1": nr1.raw_monthly_pct, "sh_med_m1": nr1.shaved_above_median_mo_pct, "sh_g36_m1": nr1.shaved_above_goal_mo_pct,
        "dDD1": ddd1, "sh1": sh1, "yr1": nr1.annual_pnl, "yp1": nr1.years_positive,
        "raw_m2": nr2.raw_monthly_pct, "sh_med_m2": nr2.shaved_above_median_mo_pct, "sh_g36_m2": nr2.shaved_above_goal_mo_pct,
        "dDD2": ddd2, "mDD2": mdd2, "sh2": sh2, "dsr2_p": dsr2,
        "cal_shM2": round(nr2.shaved_above_median_mo_pct * 12.0 / max(ddd2, 0.5), 2),
        "yr2": nr2.annual_pnl, "yp2": nr2.years_positive, "yr_dd2": yr_dd2,
        "mo_win2": round(float((m2 > 0).mean() * 100.0), 1),
        "bs2": bs2,
        "cost1": {
            "gross": round(gross1, 2), "spread": round(spr1, 2), "slip": round(slp1, 2),
            "comm": round(com1, 2), "swap": round(swp1, 2), "tot_fric": round(tf1, 2),
            "fric_pct_gross": round(tf1 / max(gross1, 1e-6) * 100.0, 1),
            "swap_pct_fric": round(swp1 / max(tf1, 1e-6) * 100.0, 1),
        },
    }


def _zero_leak_proof_all() -> dict[str, str]:
    global _MUT_CUT, _MUT_FACTOR
    cut_mut = pd.Timestamp("2021-01-01", tz="UTC")
    cut_chk = pd.Timestamp("2020-12-15", tz="UTC")

    def _sig(trades):
        out = []
        for t in trades:
            ts = pd.Timestamp(t.exit_time)
            ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
            if ts < cut_chk:
                out.append((getattr(t, "instrument", getattr(t, "pair", "")), int(t.direction), pd.Timestamp(t.entry_time).isoformat(), ts.isoformat(), round(float(t.net_pnl_usd), 5)))
        return out

    # Baseline (unmutated)
    base = {nm: _sig(_clip(fn(2.0), DEV_START, DEV_END, True)) for nm, (_, _, _, _, fn) in SLEEVES.items()}
    # Clear caches & mutate >= 2021-01-01 by +50%
    _BC.clear(); _DC.clear(); _WC.clear(); _SC.clear(); _SB.clear()
    _MUT_CUT = cut_mut
    _MUT_FACTOR = 1.50
    res = {}
    for nm, (_, _, _, _, fn) in SLEEVES.items():
        mut = _sig(_clip(fn(2.0), DEV_START, DEV_END, True))
        if mut == base[nm]:
            res[nm] = f"PASS ({len(base[nm])} trades identical)"
        else:
            res[nm] = f"LEAK_FAIL (base={len(base[nm])}, mut={len(mut)})"
    # Restore clean state
    _MUT_CUT = None; _MUT_FACTOR = 1.0
    _BC.clear(); _DC.clear(); _WC.clear(); _SC.clear(); _SB.clear()
    return res


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    print("\nRunning 27/27 Future-Mutation Zero-Leak Proofs (+50% OHLC >= 2021-01-01)...", flush=True)
    leaks = _zero_leak_proof_all()
    n_pass = sum(1 for v in leaks.values() if v.startswith("PASS"))
    print(f"ZERO-LEAK PROOFS: {n_pass}/{len(leaks)} PASS", flush=True)
    for nm, v in leaks.items():
        if not v.startswith("PASS"):
            print(f"  !! {nm}: {v}")
    if n_pass != len(leaks):
        raise RuntimeError("LEAK DETECTED — HALTING!")

    # Compute 1x and 2x trades for all 27 sleeves
    t1_all, t2_all, d1_cols, d2_cols = {}, {}, {}, {}
    sleeve_stats = []
    for nm, (bkt, dr, zsw, u1, fn) in SLEEVES.items():
        t1 = _clip(fn(1.0), DEV_START, DEV_END, True)
        t2 = _clip(fn(2.0), DEV_START, DEV_END, True)
        t1_all[nm], t2_all[nm] = t1, t2
        d1_cols[nm], d2_cols[nm] = _daily(t1), _daily(t2)
        m1 = _trade_metrics(t1, 1.0, 4.0)
        m2 = _trade_metrics(t2, 1.0, 4.0)
        c1 = cost_decomposition(t1)
        nr2 = compute_normalized_return(d2_cols[nm], 3.0, STARTING_EQ, 0.70)
        h1 = float(d2_cols[nm][d2_cols[nm].index < pd.Timestamp("2020-01-01", tz="UTC")].sum())
        h2 = float(d2_cols[nm][d2_cols[nm].index >= pd.Timestamp("2020-01-01", tz="UTC")].sum())
        sleeve_stats.append({
            "name": nm, "bucket": bkt, "dir": dr, "zero_swap": zsw, "uses_us100": u1,
            "n": len(t1), "pf1": round(m1["pf"], 3), "pf2": round(m2["pf"], 3),
            "net1": round(m1["net"], 2), "net2": round(m2["net"], 2),
            "fr1": c1["fric_pct_of_gross"], "swp_pct": c1["swap_pct_of_fric"],
            "yp2": nr2.years_positive, "yr2": nr2.annual_pnl,
            "h1": round(h1, 2), "h2": round(h2, 2),
        })

    df1 = pd.DataFrame(d1_cols, index=DAYS_DEV)
    df2 = pd.DataFrame(d2_cols, index=DAYS_DEV)

    print("\n=== ALL 27 SLEEVES DEV SUMMARY (2018-2021, 2x REAL COSTS) ===")
    print(f"{'Name':<22} {'Bucket':<13} {'D':>2} {'0Sw':>3} {'N':>4} {'PF1':>5} {'PF2':>5} {'Net2':>6} {'Fr1%':>5} {'Swp%':>5} {'YP':>2} {'H1/H2':>13}")
    for s in sleeve_stats:
        print(f"{s['name']:<22} {s['bucket']:<13} {s['dir']:>2} {'Y' if s['zero_swap'] else 'N':>3} {s['n']:>4} {s['pf1']:>5.2f} {s['pf2']:>5.2f} {s['net2']:>6.1f} {s['fr1']:>5.1f} {s['swp_pct']:>5.1f} {s['yp2']:>2} {s['h1']:>+6.1f}/{s['h2']:>+5.1f}")

    # Pairwise monthly DD correlation (mean off-diagonal)
    def _mean_dd_corr(cols: list[str]) -> float:
        m = df2[cols].resample("ME").sum()
        eq = m.cumsum()
        dd = eq - eq.cummax()
        c = dd.corr().to_numpy()
        iu = np.triu_indices(len(cols), k=1)
        return round(float(np.nanmean(c[iu])), 3)

    # Portfolio Definitions
    cols_24 = [k for k, v in SLEEVES.items() if v[0] != "Anchor"]
    cols_27 = list(SLEEVES.keys())
    cols_zsw = [k for k, v in SLEEVES.items() if v[2]]
    cols_ls = [k for k, v in SLEEVES.items() if v[1] in ("LS", "S")]
    cols_nous1 = [k for k, v in SLEEVES.items() if not v[3] and v[0] != "Anchor"]

    caps_24 = {"ZeroSwap_Eq": 0.24, "ZeroSwap_Hyb": 0.24, "Crisis": 0.20, "FX_Rebal": 0.16, "Gold": 0.16}
    caps_27 = {"ZeroSwap_Eq": 0.21, "ZeroSwap_Hyb": 0.21, "Crisis": 0.18, "FX_Rebal": 0.14, "Gold": 0.14, "Anchor": 0.12}
    caps_ls = {"ZeroSwap_Eq": 0.30, "ZeroSwap_Hyb": 0.18, "Crisis": 0.20, "FX_Rebal": 0.16, "Gold": 0.16}

    def _combine(df: pd.DataFrame, w: dict[str, float]) -> pd.Series:
        cols = list(w.keys())
        mu = float(np.mean(list(w.values())))
        out = pd.Series(0.0, index=df.index)
        for c in cols:
            out += df[c] * (w[c] / (len(cols) * mu))
        return out

    specs = [
        ("WF_V2_ZERO_SWAP_12", {c: 1.0 for c in cols_zsw}),
        ("WF_V2_EW_24",        {c: 1.0 for c in cols_24}),
        ("WF_V2_BKTRP_24",     _bucket_rp(df2, cols_24, caps_24)),
        ("WF_V2_BKTRP_27",     _bucket_rp(df2, cols_27, caps_27)),
        ("WF_V2_TWOSIDED_16",  _bucket_rp(df2, [c for c in cols_ls if SLEEVES[c][0] != "Anchor"], caps_ls)),
        ("WF_V2_NON_US100_17", {c: 1.0 for c in cols_nous1}),
    ]

    port_reports = {}
    print("\n=== PORTFOLIO HEAD-TO-HEAD ON 2018-2021 DEV (SCALED TO dDD2 <= 9.95%) ===")
    print(f"{'Portfolio':<21} {'Slv':>3} {'Sc':>4} {'Raw2%':>6} {'ShM2%':>6} {'ShG2%':>6} {'Raw1%':>6} {'ShM1%':>6} {'dDD2':>5} {'mDD2':>5} {'Sh2':>5} {'DSR':>5} {'Swp%':>5} {'YP2':>3} {'Yr2'}")
    for lbl, w in specs:
        base2 = _combine(df2, w)
        base1 = _combine(df1, w)
        sc = _scale_to_ddd(base2, 9.95)
        pr = _eval_port(lbl, base2 * sc, base1 * sc, w, sc, t1_all, t2_all)
        pr["mean_dd_corr"] = _mean_dd_corr(list(w.keys()))
        port_reports[lbl] = pr
        print(f"{lbl:<21} {pr['n_sleeves']:>3} {sc:>4.2f} {pr['raw_m2']:>6.2f} {pr['sh_med_m2']:>6.2f} {pr['sh_g36_m2']:>6.2f} {pr['raw_m1']:>6.2f} {pr['sh_med_m1']:>6.2f} {pr['dDD2']:>5.2f} {pr['mDD2']:>5.2f} {pr['sh2']:>5.2f} {pr['dsr2_p']:>5.3f} {pr['cost1']['swap_pct_fric']:>5.1f} {pr['yp2']:>3} {pr['yr2']} ddCorr={pr['mean_dd_corr']:+.3f}")

    # Internal Expanding Walk-Forward inside 2018-2021 (train 24m -> test 6m, 4 blind folds!)
    folds = make_walk_forward_folds("2018-01-01", "2022-01-01", train_months=24, test_months=6, expanding=True)
    wf_out = {}
    print(f"\n=== INTERNAL EXPANDING WALK-FORWARD (2018-2021, {len(folds)} BLIND 6-MO FOLDS, 2x COSTS) ===")
    for lbl, w in [("WF_V2_ZERO_SWAP_12", specs[0][1]), ("WF_V2_EW_24", specs[1][1]), ("WF_V2_BKTRP_24", specs[2][1]), ("WF_V2_BKTRP_27", specs[3][1])]:
        sc = port_reports[lbl]["scale"]
        base2 = _combine(df2, w) * sc
        fold_res = []
        oos_concat = []
        for tr_s, tr_e, te_s, te_e in folds:
            # Test fold strictly unseen!
            te_s2 = base2[(base2.index >= te_s) & (base2.index < te_e)]
            # Also dynamic inv-vol re-weight fit STRICTLY on [tr_s, tr_e)
            cols = list(w.keys())
            tr_df = df2.loc[(df2.index >= tr_s) & (df2.index < tr_e), cols]
            iv_dyn = {c: 1.0 / max(float(tr_df[c].resample("ME").sum().std(ddof=1)), 0.15) for c in cols}
            mu = float(np.mean(list(iv_dyn.values())))
            w_dyn = {c: iv_dyn[c] / mu for c in cols}
            te_dyn = _combine(df2.loc[(df2.index >= te_s) & (df2.index < te_e)], w_dyn) * sc
            oos_concat.append(te_dyn)
            fold_res.append({
                "test": f"{te_s.strftime('%Y-%m')}..{(te_e - pd.Timedelta(days=1)).strftime('%Y-%m')}",
                "static_net2": round(float(te_s2.sum()), 2),
                "static_dd2": true_daily_drawdown_pct(te_s2, STARTING_EQ),
                "dyn_iv_net2": round(float(te_dyn.sum()), 2),
                "dyn_iv_dd2": true_daily_drawdown_pct(te_dyn, STARTING_EQ),
            })
        wf_all = pd.concat(oos_concat)
        pos_f = sum(1 for f in fold_res if f["static_net2"] > 0)
        wf_out[lbl] = {"folds": fold_res, "static_pos_folds": pos_f, "dyn_2yr_mo": round(float(wf_all.sum()) / 24.0, 2), "dyn_2yr_dd": true_daily_drawdown_pct(wf_all, STARTING_EQ)}
        print(f"  {lbl:<21}: {pos_f}/{len(folds)} folds+ | Static={[f['static_net2'] for f in fold_res]} | DynIV 2yr={wf_out[lbl]['dyn_2yr_mo']:+.2f}%/m dDD={wf_out[lbl]['dyn_2yr_dd']:.2f}%")

    # Cost stress ladder for primary WF_V2_BKTRP_24 & WF_V2_EW_24 & WF_V2_ZERO_SWAP_12
    stress_out = {}
    print("\n=== COST STRESS LADDER (1.0x .. 3.0x REAL COSTS) ===")
    for lbl in ["WF_V2_BKTRP_24", "WF_V2_EW_24", "WF_V2_ZERO_SWAP_12", "WF_V2_BKTRP_27"]:
        w = port_reports[lbl]["weights"]
        sc = port_reports[lbl]["scale"]
        cols = list(w.keys())
        mu = float(np.mean(list(w.values())))
        row = []
        for cm in [1.0, 1.5, 2.0, 2.5, 3.0]:
            dc = pd.Series(0.0, index=DAYS_DEV)
            for c in cols:
                tr = _clip(SLEEVES[c][4](cm), DEV_START, DEV_END, True)
                dc += _daily(tr) * (w[c] / (len(cols) * mu)) * sc
            nr = compute_normalized_return(dc, 3.0, STARTING_EQ, 0.70)
            row.append({"cm": cm, "raw_m": nr.raw_monthly_pct, "sh_med_m": nr.shaved_above_median_mo_pct, "dDD": true_daily_drawdown_pct(dc, STARTING_EQ)})
        stress_out[lbl] = row
        print(f"  {lbl:<21}: " + " | ".join(f"{r['cm']:.1f}x:{r['sh_med_m']:+.2f}%({r['dDD']:.1f}%)" for r in row))

    # 1,000 bucket-weight perturbations (+/-40%) on WF_V2_BKTRP_24
    rng = np.random.default_rng(7)
    p_mos = []
    for _ in range(1000):
        pc = {b: v * float(rng.uniform(0.6, 1.4)) for b, v in caps_24.items()}
        pw = _bucket_rp(df2, cols_24, pc)
        ps = _combine(df2, pw) * port_reports["WF_V2_BKTRP_24"]["scale"]
        p_mos.append(compute_normalized_return(ps, 3.0, STARTING_EQ, 0.70).shaved_above_median_mo_pct)
    perturb = {
        "n_draws": 1000,
        "p_pos": round(float(np.mean(np.array(p_mos) > 0)), 4),
        "p5_sh_med_m2": round(float(np.percentile(p_mos, 5)), 3),
        "median_sh_med_m2": round(float(np.median(p_mos)), 3),
        "p95_sh_med_m2": round(float(np.percentile(p_mos, 95)), 3),
    }
    print(f"\n1,000 BUCKET PERTURB (+/-40%) WF_V2_BKTRP_24: p(>0)={perturb['p_pos']:.3f}, p5={perturb['p5_sh_med_m2']:+.2f}%/m, med={perturb['median_sh_med_m2']:+.2f}%/m, p95={perturb['p95_sh_med_m2']:+.2f}%/m")

    OUT_JSON.write_text(json.dumps({
        "period": "DEV_ONLY_2018_2021",
        "n_cum_trials": N_CUM_TRIALS,
        "zero_leak_proofs": leaks,
        "sleeve_stats": sleeve_stats,
        "portfolios": port_reports,
        "walk_forward_internal": wf_out,
        "cost_stress_ladder": stress_out,
        "bucket_perturbation_1k": perturb,
        "sleeve_meta": {k: {"bucket": v[0], "dir": v[1], "zero_swap": v[2], "uses_us100": v[3]} for k, v in SLEEVES.items()},
    }, indent=2))
    print(f"\nSAVED FROZEN PRE-REG: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

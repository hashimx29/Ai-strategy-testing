"""ONE-SHOT BLIND 2022-2023 VALIDATION: WF_V2 (100% FROZEN FROM 2018-2021 DEV!).

STRICT PROTOCOL:
  - Vault >= 2024-01-01 PERMANENTLY SEALED (enforced by _load_full_pre2024!).
  - ZERO re-tuning, ZERO weight changes, ZERO sleeve swaps after unlocking 2022-2023!
  - HARD UTC GUARD blocks any 2022-2023 run before UNLOCK_UTC = 2026-12-29 07:02:03Z!
  - --parity-dev-only clamps loading strictly to < 2022-01-01 and verifies 27/27 EXACT
    parity in trade counts and net2 PnL against reports/dev_frozen_wf_v2_pre_val.json!
  - Evaluates fresh-$100.00 reset standalone 2022-2023 VAL (BOTH 2022 AND 2023!) +
    full 6-yr 2018-2023 at 1.0x, 1.5x, 2.0x, 2.5x, and 3.0x REAL Dukascopy costs!
  - Reports BOTH Raw AND 70%-excess-shaved Normalized Returns (Shave>Med & Shave>$36/yr),
    TRUE Daily DD, Monthly-Close DD, Fresh-$100 yrDD, exact Swap vs Spread/Slip/Comm ledger,
    Swap-Free counterfactual diagnostic, DEV->VAL Spearman(PF2), 10k block bootstrap,
    DSR(N=1200), and 6-panel chart PNG!
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))

from engine.auditor.audit import audit_script
from engine.core_engine.execution_costs import ExecutionEngine
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from engine.data_feeder.data_loader import load_bars  # noqa: F401
from engine.research.walk_forward import (
    compute_normalized_return,
    cost_decomposition,
    deflated_sharpe_ratio,
    true_daily_drawdown_pct,
)
from BacktesterScripts.goal_holdout_2022_2023 import STARTING_EQ, _clip, _sp
from BacktesterScripts.promax_holdout_2022_2023 import NORM_SYMS, REAL_SPREAD_FLOOR, _load_full_pre2024, _trade_metrics

DEV_START = pd.Timestamp("2018-01-01 00:00:00", tz="UTC")
DEV_END = pd.Timestamp("2022-01-01 00:00:00", tz="UTC")
HO_START = pd.Timestamp("2022-01-01 00:00:00", tz="UTC")
HO_END = HO_START + pd.DateOffset(years=2)  # strictly ends before sealed vault!
DAYS_DEV = pd.date_range("2018-01-01", "2021-12-31", freq="D", tz="UTC")
DAYS_HO = pd.date_range(HO_START.strftime("%Y-%m-%d"), (HO_END - pd.Timedelta(days=1)).strftime("%Y-%m-%d"), freq="D", tz="UTC")
DAYS_FULL = DAYS_DEV.append(DAYS_HO)

FROZEN_JSON = REPO_ROOT / "reports" / "dev_frozen_wf_v2_pre_val.json"
OUT_JSON = REPO_ROOT / "reports" / "val_blind_wf_v2_2022_2023.json"
OUT_PNG = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/c0d51aff-d960-46e4-ba82-b82fb1290479/val_blind_wf_v2_2022_2023.png")
UNLOCK_UTC = datetime(2026, 12, 29, 7, 2, 3, tzinfo=timezone.utc)

_LOAD_END = DEV_END
_BC: dict[tuple[str, int], pd.DataFrame] = {}
_DC: dict[str, pd.DataFrame] = {}
_WC: dict[str, pd.DataFrame] = {}
_SC: dict[tuple[str, bool], dict] = {}
_SB: dict[tuple[str, str, int, int], list[dict]] = {}


def _bars(sym: str, tf: int) -> pd.DataFrame:
    k = (sym, tf)
    if k not in _BC:
        df = _load_full_pre2024(sym, tf, "S008")
        df = df[(df.index >= pd.Timestamp("2017-01-01", tz="UTC")) & (df.index < _LOAD_END)].copy()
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
    out = []
    lim_d = _LOAD_END.tz_localize(None)
    for s, e in zip(np.insert(cuts, 0, 0), np.append(cuts, len(df))):
        d = days[s]
        if d < pd.Timestamp("2017-10-01") or d >= lim_d:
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


# Exact verbatim copies of frozen 27 DEV sleeve engines (run_end = _LOAD_END)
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
    d1 = _d1(sym); smap = _sess_map(sym, True)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"TTUE_{sym}", 2003, "backtester", STARTING_EQ), eng)
    days = d1.index
    for i in range(60, len(days) - 1):
        td = days[i + 1]
        if not (DEV_START <= td < _LOAD_END) or td.weekday() != 1:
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
        ent_px = float(op_a[0]); sl_px = ent_px - dr * 1.25 * atr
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
    w = _w1(sym); smap = _sess_map(sym, use_ny)
    cl, a, days = w["close"].to_numpy(), w["atr"].to_numpy(), w.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"H0W1_{sym}", 2004, "backtester", STARTING_EQ), eng)
    for i in range(12, len(w) - 1):
        if not (DEV_START <= days[i] < _LOAD_END) or not np.isfinite(a[i]) or a[i] <= 0:
            continue
        mv = cl[i] - cl[i - 1]
        if abs(mv) < th_mult * a[i]:
            continue
        dr = -1 if mv > 0 else 1
        w_start = days[i + 1] - pd.Timedelta(days=4)
        for off in range(5):
            td = (w_start + pd.Timedelta(days=off)).normalize()
            if td >= _LOAD_END:
                break
            sess = smap.get(td)
            if sess is None:
                continue
            ts_a, op_a, hi_a, lo_a, cl_a, sp_a = sess
            ent_px = float(op_a[0]); sl_px = ent_px - dr * 0.90 * float(a[i])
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
    d1 = _d1(sym); us1 = _d1("US100").reindex(d1.index); yj = _d1("USDJPY").reindex(d1.index)
    z5, _, _ = _global_risk(d1.index); smap = _sess_map(sym, use_ny)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"H0D1_{sig}_{sym}", 2005, "backtester", STARTING_EQ), eng)
    days = d1.index
    for i in range(205, len(days) - hold_d):
        if not (DEV_START <= days[i + 1] < _LOAD_END):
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
            if td >= _LOAD_END:
                break
            sess = smap.get(td)
            if sess is None:
                continue
            ts_a, op_a, hi_a, lo_a, cl_a, sp_a = sess
            ent_px = float(op_a[0]); sl_px = ent_px - dr * 1.25 * atr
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
    tgt = _d1(sym); z5, rvr, below = _global_risk(tgt.index)
    op, hi, lo, cl = tgt["open"].to_numpy(), tgt["high"].to_numpy(), tgt["low"].to_numpy(), tgt["close"].to_numpy()
    atr, sp, days = tgt["atr"].to_numpy(), tgt["sp"].to_numpy(), tgt.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"CRI_{mode}_{sym}", 2006, "backtester", STARTING_EQ), eng)
    i, n = 65, len(tgt)
    while i < n - 3:
        if DEV_START <= days[i] < _LOAD_END and np.isfinite(atr[i]) and atr[i] > 0:
            fire = (np.isfinite(z5[i]) and z5[i] <= th) if mode == "roff" else (np.isfinite(rvr[i]) and rvr[i] >= th and below[i] >= 2)
            if fire:
                ei = i + 1; ent_px = float(op[ei]); sl_px = ent_px - dr * 2.5 * float(atr[i])
                xi_max = min(n - 1, ei + hold_d); xi, xp, rsn = xi_max, float(cl[xi_max]), f"t{hold_d}d"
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
    d1 = _d1(sym); days = d1.index
    op, hi, lo, cl, atr, sp = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy(), d1["atr"].to_numpy(), d1["sp"].to_numpy()
    ym = days.year * 100 + days.month
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"EOMR_{sym}", 2007, "backtester", STARTING_EQ), eng)
    for i in range(25, len(days) - hold_d - 2):
        if DEV_START <= days[i] < _LOAD_END and np.isfinite(atr[i]) and atr[i] > 0 and ym[i + 1] != ym[i]:
            dr = -1 if (cl[i - 1] / cl[max(0, i - lb)] - 1.0) > 0 else 1
            ent_px = float(op[i]); sl_px = ent_px - dr * 3.0 * float(atr[i])
            xi_max = min(len(days) - 1, i + hold_d); xi, xp, rsn = xi_max, float(cl[xi_max]), f"eom_{hold_d}"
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
        if DEV_START <= days[i] < _LOAD_END and np.isfinite(atr[i]) and atr[i] > 0 and np.isfinite(hh[i]):
            dr, sl_px = (
                (-1, float(hi[i]) + 0.25 * float(atr[i])) if (hi[i] > hh[i] and cl[i] < hh[i]) else
                (1, float(lo[i]) - 0.25 * float(atr[i])) if (lo[i] < ll[i] and cl[i] > ll[i]) else
                (0, 0.0)
            )
            if dr != 0:
                ei = i + 1; ent_px = float(op[ei]); risk = abs(ent_px - sl_px)
                if risk > 0.1 * float(atr[i]):
                    tp_px = ent_px + dr * tp_r * risk
                    xi_max = min(n - 1, ei + max_d); xi, xp, rsn = xi_max, float(cl[xi_max]), f"t{max_d}d"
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
    z_au = au["chg_atr"].reindex(yj.index).to_numpy(); z_yj = yj["chg_atr"].to_numpy()
    op, hi, lo, cl, atr, sp, days = yj["open"].to_numpy(), yj["high"].to_numpy(), yj["low"].to_numpy(), yj["close"].to_numpy(), yj["atr"].to_numpy(), yj["sp"].to_numpy(), yj.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=False)
    pm = PositionManager(PositionManagerConfig("RYS_UJ", 2009, "backtester", STARTING_EQ), eng)
    i, n = 25, len(yj)
    while i < n - 3:
        if DEV_START <= days[i] < _LOAD_END and np.isfinite(atr[i]) and atr[i] > 0 and np.isfinite(z_au[i]) and z_au[i] >= 0.75 and z_yj[i] <= -0.50:
            ei = i + 1; ent_px = float(op[ei]); sl_px = ent_px - 2.5 * float(atr[i])
            xi_max = min(n - 1, ei + 5); xi, xp, rsn = xi_max, float(cl[xi_max]), "t5d"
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
        if DEV_START <= days[i] < _LOAD_END and np.isfinite(atr[i]) and atr[i] > 0 and np.isfinite(r60[i]):
            mv5 = cl[i] - cl[i - 5]
            dr = 1 if (r60[i] > 0.01 and mv5 <= -0.8 * atr[i]) else (-1 if (r60[i] < -0.01 and mv5 >= 0.8 * atr[i]) else 0)
            if dr != 0:
                ei = i + 1; ent_px = float(op[ei]); sl_px = ent_px - dr * 2.5 * float(atr[i])
                xi_max = min(n - 1, ei + 5); xi, xp, rsn = xi_max, float(cl[xi_max]), "t5d"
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
    d1 = _d1("XAUUSD"); days = d1.index; ym = days.year * 100 + days.month
    op, hi, lo, cl, atr, sp = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy(), d1["atr"].to_numpy(), d1["sp"].to_numpy()
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=False)
    pm = PositionManager(PositionManagerConfig("TOM_AU", 2011, "backtester", STARTING_EQ), eng)
    for i in range(20, len(days) - 5):
        if DEV_START <= days[i] < _LOAD_END and np.isfinite(atr[i]) and atr[i] > 0 and ym[i + 1] != ym[i]:
            ent_px = float(op[i]); sl_px = ent_px - 3.0 * float(atr[i])
            xi_max = min(len(days) - 1, i + 4); xi, xp, rsn = xi_max, float(cl[xi_max]), "tom"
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
        if DEV_START <= days[i] < _LOAD_END and np.isfinite(a[i]) and a[i] > 0:
            mv = cl[i] - cl[i - 1]
            if abs(mv) >= 0.8 * a[i]:
                dr = -1 if mv > 0 else 1; ei = i + 1; ent_px = float(op[ei]); sl_px = ent_px - dr * 1.5 * float(a[i])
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
    df = _bars("US100", 15); loc = df.copy(); loc.index = loc.index.tz_convert("America/New_York")
    mods = loc.index.hour * 60 + loc.index.minute
    rth = loc[(mods >= 570) & (mods <= 975)]
    d1 = rth.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    d1["sp"] = rth["spread"].resample("1D").median().reindex(d1.index) if "spread" in rth.columns else np.nan
    d1.index = d1.index.tz_localize(None).tz_localize("UTC")
    tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()], axis=1).max(axis=1)
    d1["atr10"] = tr.rolling(10).mean(); d1["sma200"] = d1["close"].rolling(200).mean()
    op, hi, lo, cl, a10, s200, sp, days = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy(), d1["atr10"].to_numpy(), d1["sma200"].to_numpy(), d1["sp"].to_numpy(), d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig("S03_US100", 2013, "backtester", STARTING_EQ), eng)
    i, n = 205, len(d1)
    while i < n - 3:
        if DEV_START <= days[i] < _LOAD_END and np.isfinite(a10[i]) and a10[i] > 0 and np.isfinite(s200[i]):
            if cl[i] < op[i] and cl[i] >= s200[i]:
                trig = float(cl[i] + 0.35 * a10[i]); ei = i + 1
                if hi[ei] >= trig:
                    ent_px = max(float(op[ei]), trig)
                    sl_px = ent_px - 2.6 * float(a10[i]); tp_px = ent_px + 2.45 * float(a10[i])
                    xi_max = min(n - 1, ei + 10); xi, xp, rsn = xi_max, float(cl[xi_max]), "t10d"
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
        if DEV_START <= days[i] < _LOAD_END and np.isfinite(atr[i]) and atr[i] > 0 and np.isfinite(hh20[i]):
            dr = 1 if cl[i] > hh20[i] else (-1 if cl[i] < ll20[i] else 0)
            if dr != 0:
                ei = i + 1; ent_px = float(op[ei]); sl_px = ent_px - dr * 2.5 * float(atr[i])
                xi_max = min(n - 1, ei + 40); xi, xp, rsn = xi_max, float(cl[xi_max]), "t40d"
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


SLEEVES = {
    "ZAR_NY_US100":       lambda cm: slv_zar_ny("US100", cm, 1.25, 14),
    "S10_NY30_US100_b60": lambda cm: slv_s10("US100", cm, 30, 0.60),
    "S10_NY60_US30_b70":  lambda cm: slv_s10("US30", cm, 60, 0.70),
    "TTUE_LS_US100":      lambda cm: slv_ttue_ls("US100", cm),
    "TTUE_LS_US30":       lambda cm: slv_ttue_ls("US30", cm),
    "H0W1_US30_t10":      lambda cm: slv_h0_w1r("US30", cm, True, 1.0),
    "H0W1_USDJPY_t10":    lambda cm: slv_h0_w1r("USDJPY", cm, False, 1.0),
    "H0W1_XAUUSD_t10":    lambda cm: slv_h0_w1r("XAUUSD", cm, False, 1.0),
    "H0_STR_YJ_US100_2d": lambda cm: slv_h0_d1sig("STR_YJ", "US100", cm, True, 2),
    "H0_STR_YJ_US30_2d":  lambda cm: slv_h0_d1sig("STR_YJ", "US30", cm, True, 2),
    "H0_S11_L_US100_4d":  lambda cm: slv_h0_d1sig("S11_L", "US100", cm, True, 4),
    "ROFF_AU_L_z125_h5":  lambda cm: slv_crisis("XAUUSD", 1, cm, "roff", -1.25, 5),
    "ROFF_BR_S_z125_h5":  lambda cm: slv_crisis("BRENTCMDUSD", -1, cm, "roff", -1.25, 5),
    "H0_RISK_S_BR_2d":    lambda cm: slv_h0_d1sig("RISK_S", "BRENTCMDUSD", cm, False, 2),
    "GRVR_BR_S_12_h7":    lambda cm: slv_crisis("BRENTCMDUSD", -1, cm, "grvr", 1.20, 7),
    "GRVR_EU_S_11_h5":    lambda cm: slv_crisis("EURUSD", -1, cm, "grvr", 1.10, 5),
    "GRVR_UJ_L_11_h5":    lambda cm: slv_crisis("USDJPY", 1, cm, "grvr", 1.10, 5),
    "EOMR_EURGBP_l18_h2": lambda cm: slv_eom_rev("EURGBP", cm, 18, 2),
    "EOMR_EURUSD_l18_h2": lambda cm: slv_eom_rev("EURUSD", cm, 18, 2),
    "S004_EURGBP_l10_r25":lambda cm: slv_s004("EURGBP", cm, 10, 2.5, 5),
    "RYS_SH_UJ_L_5d":     lambda cm: slv_rys_uj(cm),
    "S004_XAUUSD_l10_r25":lambda cm: slv_s004("XAUUSD", cm, 10, 2.5, 5),
    "SRB_AU_60_08":       lambda cm: slv_srb_au(cm),
    "TOM_XAUUSD":         lambda cm: slv_tom_au(cm),
    "W1R_US30_t08_s15":   lambda cm: slv_w1r_us30_swing(cm),
    "S03_US100":          lambda cm: slv_s03_us100(cm),
    "DON20_BR":           lambda cm: slv_don20_br(cm),
}


def _daily(trades: list, idx: pd.DatetimeIndex, add_back_swap: bool = False) -> pd.Series:
    p = np.zeros(len(idx), dtype=float)
    imap = {d: i for i, d in enumerate(idx)}
    for t in trades:
        ts = pd.Timestamp(t.exit_time)
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
        i = imap.get(ts.normalize())
        if i is not None:
            p[i] += float(t.net_pnl_usd) + (float(t.swap_cost_usd) if add_back_swap else 0.0)
    return pd.Series(p, index=idx)


def _block_bs(darr: np.ndarray, n_sim: int = 10000, blk: int = 10) -> dict:
    rng = np.random.default_rng(42)
    n = len(darr); n_mo = n / 30.4375; n_blk = int(np.ceil(n / blk))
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


def _summ(dser: pd.Series, n_trials: int) -> dict:
    nr = compute_normalized_return(dser, 3.0, STARTING_EQ, 0.70)
    ddd = true_daily_drawdown_pct(dser, STARTING_EQ)
    ms = dser.resample("ME").sum().to_numpy(dtype=float)
    eqm = STARTING_EQ + np.cumsum(ms); pkm = np.maximum.accumulate(np.insert(eqm, 0, STARTING_EQ))[1:]
    mdd = round(float(abs(((eqm - pkm) / np.maximum(pkm, STARTING_EQ) * 100.0).min())), 2)
    sh, dsr = deflated_sharpe_ratio(ms, n_trials)
    yr_dds = [true_daily_drawdown_pct(dser[dser.index.year == y], STARTING_EQ) for y in nr.years]
    return {
        "years": nr.years, "yr_pnl": nr.annual_pnl, "yr_dd": yr_dds, "yp": nr.years_positive,
        "raw_m": nr.raw_monthly_pct, "sh_med_m": nr.shaved_above_median_mo_pct, "sh_g36_m": nr.shaved_above_goal_mo_pct,
        "dDD": ddd, "mDD": mdd, "max_yrDD": max(yr_dds) if yr_dds else 0.0,
        "sh": sh, "dsr_p": dsr, "mo_win": round(float((ms > 0).mean() * 100.0), 1),
        "worst_day": round(float(dser.min()), 2),
    }


def main() -> None:
    global _LOAD_END
    ap = argparse.ArgumentParser()
    ap.add_argument("--parity-dev-only", action="store_true")
    args = ap.parse_args()

    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    frz = json.loads(FROZEN_JSON.read_text())
    n_trials = int(frz["n_cum_trials"])
    meta = frz["sleeve_meta"]

    if args.parity_dev_only:
        _LOAD_END = DEV_END
        parity_ref = frz["ports_max_yrdd_995"]["WF_V2_IV_27"]["sleeve_dev_parity_2x"]
        mism = 0
        for c, ref in parity_ref.items():
            tr = _clip(SLEEVES[c](2.0), DEV_START, DEV_END, True)
            n = len(tr); net2 = round(sum(float(t.net_pnl_usd) for t in tr), 4)
            ok = (n == ref["n"]) and (abs(net2 - ref["net2"]) < 0.05)
            if not ok:
                mism += 1
                print(f"  !! MISMATCH {c}: got n={n} net2={net2} vs ref n={ref['n']} net2={ref['net2']}")
        print(f"PARITY DRY-CHECK (STRICTLY < 2022-01-01): {len(parity_ref) - mism}/{len(parity_ref)} EXACT MATCH")
        if mism > 0:
            raise RuntimeError("PARITY FAILED!")
        return

    now_utc = datetime.now(timezone.utc)
    if now_utc < UNLOCK_UTC:
        raise RuntimeError(f"HARD GUARD: Blind 2022-2023 VAL locked until {UNLOCK_UTC.isoformat()} (now={now_utc.isoformat()})")

    _LOAD_END = HO_END
    print(f"\n=== UNLOCKED ONE-SHOT BLIND 2022-2023 VAL @ {now_utc.isoformat()} ===", flush=True)

    # Load trades at 1.0x..3.0x (strictly < 2024-01-01 via _load_full_pre2024!)
    t_by_cm: dict[float, dict[str, list]] = {}
    for cm in [1.0, 1.5, 2.0, 2.5, 3.0]:
        t_by_cm[cm] = {c: _clip(fn(cm), DEV_START, HO_END, True) for c, fn in SLEEVES.items()}

    # Per-sleeve DEV vs BLIND VAL transfer audit (@ 2x & 1x)
    slv_rows = []
    dev_pf2s, val_pf2s = [], []
    print("\n=== PER-SLEEVE DEV (2018-2021) vs BLIND VAL (2022-2023) ===")
    print(f"{'Sleeve':<22} {'Bkt':<12} {'0Sw':>3} {'nD':>3} {'PF2D':>5} {'Net2D':>6} | {'nV':>3} {'PF1V':>5} {'PF2V':>5} {'Net1V':>6} {'Net2V':>6} {'Swp%V':>5}")
    for c in SLEEVES:
        td1 = _clip(t_by_cm[1.0][c], DEV_START, DEV_END, True)
        td2 = _clip(t_by_cm[2.0][c], DEV_START, DEV_END, True)
        tv1 = _clip(t_by_cm[1.0][c], HO_START, HO_END, True)
        tv2 = _clip(t_by_cm[2.0][c], HO_START, HO_END, True)
        md2 = _trade_metrics(td2, 1.0, 4.0)
        mv1 = _trade_metrics(tv1, 1.0, 4.0)
        mv2 = _trade_metrics(tv2, 1.0, 4.0)
        cv1 = cost_decomposition(tv1)
        dev_pf2s.append(md2["pf"]); val_pf2s.append(mv2["pf"])
        row = {
            "sleeve": c, "bucket": meta[c]["bucket"], "zero_swap": meta[c]["zero_swap"],
            "n_dev": len(td2), "pf2_dev": round(md2["pf"], 3), "net2_dev": round(md2["net"], 2),
            "n_val": len(tv2), "pf1_val": round(mv1["pf"], 3), "pf2_val": round(mv2["pf"], 3),
            "net1_val": round(mv1["net"], 2), "net2_val": round(mv2["net"], 2),
            "swp_pct_val": cv1["swap_pct_of_fric"], "fric_pct_val": cv1["fric_pct_of_gross"],
        }
        slv_rows.append(row)
        print(f"{c:<22} {meta[c]['bucket']:<12} {'Y' if meta[c]['zero_swap'] else 'N':>3} {len(td2):>3} {md2['pf']:>5.2f} {md2['net']:>+6.1f} | {len(tv2):>3} {mv1['pf']:>5.2f} {mv2['pf']:>5.2f} {mv1['net']:>+6.1f} {mv2['net']:>+6.1f} {cv1['swap_pct_of_fric']:>5.1f}")

    rho, rho_p = spearmanr(dev_pf2s, val_pf2s)
    val_pos2 = sum(1 for r in slv_rows if r["net2_val"] > 0)
    val_pos1 = sum(1 for r in slv_rows if r["net1_val"] > 0)
    print(f"\nTRANSFER CHECK: Spearman(PF2_DEV, PF2_VAL) = {rho:+.3f} (p={rho_p:.3f}) | VAL+ @2x={val_pos2}/27 | @1x={val_pos1}/27")

    # Portfolio evaluation across BOTH tiers (MAX yrDD<=9.95% AND conservative <=6.50%)
    def _port_series(em: dict[str, float], cm: float, idx: pd.DatetimeIndex, no_swap: bool = False) -> pd.Series:
        out = pd.Series(0.0, index=idx)
        for c, mul in em.items():
            out += _daily(t_by_cm[cm][c], idx, add_back_swap=no_swap) * mul
        return out

    port_out = {}
    for tier_key, tier_lbl in [("ports_max_yrdd_995", "FULL_yrDD995"), ("ports_max_yrdd_650", "CONS_yrDD650")]:
        print(f"\n=== {tier_lbl}: BLIND 2022-2023 VAL (FRESH $100) & FULL 6-YR 2018-2023 ===")
        print(f"{'Portfolio':<20} {'HO1%':>6} {'HO2%':>6} {'HO_dDD2':>7} {'22/23@2x':>13} | {'6Y_R1%':>6} {'6Y_ShM1':>7} {'6Y_dDD1':>7} | {'6Y_R2%':>6} {'6Y_ShM2':>7} {'6Y_dDD2':>7} {'YP2':>3}")
        tier_res = {}
        for lbl, pinfo in frz[tier_key].items():
            em = pinfo["eff_mults"]
            h1 = _summ(_port_series(em, 1.0, DAYS_HO), n_trials)
            h2 = _summ(_port_series(em, 2.0, DAYS_HO), n_trials)
            f1 = _summ(_port_series(em, 1.0, DAYS_FULL), n_trials)
            f2 = _summ(_port_series(em, 2.0, DAYS_FULL), n_trials)
            # Swap-free diagnostic counterfactual
            h2_ns = _summ(_port_series(em, 2.0, DAYS_HO, True), n_trials)
            f2_ns = _summ(_port_series(em, 2.0, DAYS_FULL, True), n_trials)
            # Cost ledger in blind VAL (1x)
            g = spr = slp = com = swp = 0.0
            for c, mul in em.items():
                dec = cost_decomposition(_clip(t_by_cm[1.0][c], HO_START, HO_END, True))
                g += dec["gross_usd"] * mul; spr += dec["spread_usd"] * mul
                slp += dec["slippage_usd"] * mul; com += dec["commission_usd"] * mul; swp += dec["swap_usd"] * mul
            tf = spr + slp + com + swp
            # Stress ladder in blind VAL
            ladder = {}
            for cm in [1.0, 1.5, 2.0, 2.5, 3.0]:
                sm_ho = _summ(_port_series(em, cm, DAYS_HO), n_trials)
                ladder[f"{cm:.1f}x"] = {"ho_raw_m": sm_ho["raw_m"], "ho_dDD": sm_ho["dDD"]}
            bs_full2 = _block_bs(_port_series(em, 2.0, DAYS_FULL).to_numpy(dtype=float))
            tier_res[lbl] = {
                "scale": pinfo["scale"], "ho_1x": h1, "ho_2x": h2, "full_1x": f1, "full_2x": f2,
                "ho_2x_noswap_diag": h2_ns, "full_2x_noswap_diag": f2_ns,
                "val_cost_1x": {"gross": round(g, 2), "spread": round(spr, 2), "slip": round(slp, 2), "comm": round(com, 2), "swap": round(swp, 2), "tot_fric": round(tf, 2), "fric_pct_gross": round(tf / max(g, 1e-6) * 100.0, 1) if g > 0 else 999.0, "swap_pct_fric": round(swp / max(tf, 1e-6) * 100.0, 1) if tf > 0 else 0.0},
                "ho_stress_ladder": ladder, "full_2x_bs": bs_full2,
            }
            print(f"{lbl:<20} {h1['raw_m']:>+6.2f} {h2['raw_m']:>+6.2f} {h2['dDD']:>7.2f} {h2['yr_pnl'][0]:>+6.1f}/{h2['yr_pnl'][1]:>+5.1f} | {f1['raw_m']:>+6.2f} {f1['sh_med_m']:>+7.2f} {f1['dDD']:>7.2f} | {f2['raw_m']:>+6.2f} {f2['sh_med_m']:>+7.2f} {f2['dDD']:>7.2f} {f2['yp']:>3}/6")
        port_out[tier_key] = tier_res

    # Bucket P&L in blind VAL
    bkt_val = {}
    for bkt in sorted(set(v["bucket"] for v in meta.values())):
        bc = [c for c in SLEEVES if meta[c]["bucket"] == bkt]
        bkt_val[bkt] = {
            "n_sleeves": len(bc),
            "val_1x_avg": round(float(np.mean([r["net1_val"] for r in slv_rows if r["bucket"] == bkt])), 2),
            "val_2x_avg": round(float(np.mean([r["net2_val"] for r in slv_rows if r["bucket"] == bkt])), 2),
            "val_2x_sum": round(float(sum(r["net2_val"] for r in slv_rows if r["bucket"] == bkt)), 2),
        }

    OUT_JSON.write_text(json.dumps({
        "unlocked_utc": now_utc.isoformat(),
        "spearman_pf2_dev_val": round(float(rho), 3),
        "spearman_p": round(float(rho_p), 4),
        "val_pos_2x": val_pos2, "val_pos_1x": val_pos1,
        "buckets_val": bkt_val,
        "sleeves": slv_rows,
        "portfolios": port_out,
    }, indent=2))

    # 6-Panel Blind VAL Visual Scorecard PNG
    p_info = frz["ports_max_yrdd_995"]
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 10.2))
    fig.suptitle("WF_V2 One-Shot Blind 2022-2023 VAL & Full 6-Yr Scorecard (MAX Fresh-$100 yrDD2 <= 9.95% Frozen Pre-VAL)", fontsize=13, fontweight="bold")

    ax = axes[0, 0]
    for lbl, col, ls in [("WF_V2_IV_27", "#1f77b4", "-"), ("WF_V2_BKTRP_27", "#2ca02c", "-"), ("WF_V2_EW_24", "#ff7f0e", "--"), ("WF_V2_ZERO_SWAP_12", "#9467bd", ":")]:
        s = _port_series(p_info[lbl]["eff_mults"], 1.0, DAYS_FULL)
        ax.plot(s.index, STARTING_EQ + s.cumsum(), color=col, lw=1.6, ls=ls, label=f"{lbl.replace('WF_V2_','')} (ShM={port_out['ports_max_yrdd_995'][lbl]['full_1x']['sh_med_m']:.2f}%)")
    ax.axvline(HO_START, color="black", ls="--", lw=1.1, label="Blind VAL Start")
    ax.set_title("Full 2018-2023 Equity @ 1x Real Costs"); ax.legend(fontsize=7.3); ax.grid(alpha=0.3)

    ax = axes[0, 1]
    for lbl, col, ls in [("WF_V2_IV_27", "#1f77b4", "-"), ("WF_V2_BKTRP_27", "#2ca02c", "-"), ("WF_V2_EW_24", "#ff7f0e", "--"), ("WF_V2_ZERO_SWAP_12", "#9467bd", ":")]:
        s = _port_series(p_info[lbl]["eff_mults"], 2.0, DAYS_FULL)
        ax.plot(s.index, STARTING_EQ + s.cumsum(), color=col, lw=1.6, ls=ls, label=f"{lbl.replace('WF_V2_','')} (ShM={port_out['ports_max_yrdd_995'][lbl]['full_2x']['sh_med_m']:.2f}%)")
    ax.axvline(HO_START, color="black", ls="--", lw=1.1, label="Blind VAL Start")
    ax.set_title("Full 2018-2023 Equity @ 2x Real Costs"); ax.legend(fontsize=7.3); ax.grid(alpha=0.3)

    ax = axes[0, 2]
    bks = list(bkt_val.keys()); x = np.arange(len(bks))
    ax.bar(x - 0.18, [bkt_val[b]["val_1x_avg"] for b in bks], width=0.35, color="#1f77b4", label="Blind VAL 1x avg/slv")
    ax.bar(x + 0.18, [bkt_val[b]["val_2x_avg"] for b in bks], width=0.35, color="#d62728", label="Blind VAL 2x avg/slv")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(bks, rotation=18, fontsize=8.0)
    ax.set_title("Blind 2022-2023 Avg Sleeve Net USD by Bucket"); ax.legend(fontsize=7.8); ax.grid(alpha=0.3, axis="y")

    ax = axes[1, 0]
    iv_2 = port_out["ports_max_yrdd_995"]["WF_V2_IV_27"]["full_2x"]
    iv_1 = port_out["ports_max_yrdd_995"]["WF_V2_IV_27"]["full_1x"]
    yrs = [str(y) for y in iv_2["years"]]; x2 = np.arange(len(yrs))
    ax.bar(x2 - 0.18, iv_1["yr_pnl"], width=0.35, color="#1f77b4", label="1x Annual USD")
    ax.bar(x2 + 0.18, iv_2["yr_pnl"], width=0.35, color="#2ca02c", label="2x Annual USD")
    ax.axhline(36.0, color="green", ls=":", lw=1.0, label="3%/mo ($36/yr)")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x2); ax.set_xticklabels(yrs)
    ax.set_title(f"WF_V2_IV_27 Annual PnL (1x {iv_1['yp']}/6+ | 2x {iv_2['yp']}/6+)"); ax.legend(fontsize=7.8); ax.grid(alpha=0.3, axis="y")

    ax = axes[1, 1]
    ax.scatter(dev_pf2s, val_pf2s, c=["#2ca02c" if v > 1.0 else "#d62728" for v in val_pf2s], s=55, alpha=0.85, edgecolors="k")
    ax.axhline(1.0, color="black", ls="--", lw=0.9); ax.axvline(1.0, color="black", ls="--", lw=0.9)
    ax.set_xlabel("DEV 2018-2021 PF2"); ax.set_ylabel("Blind VAL 2022-2023 PF2")
    ax.set_title(f"DEV -> Blind VAL Transfer (Spearman rho = {rho:+.3f}, {val_pos2}/27 + @2x)"); ax.grid(alpha=0.3)

    ax = axes[1, 2]
    cv = port_out["ports_max_yrdd_995"]["WF_V2_IV_27"]["val_cost_1x"]
    ax.bar(["Spread", "Slip", "Comm", "Swap"], [cv["spread"], cv["slip"], cv["comm"], cv["swap"]], color=["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"])
    ax.set_title(f"Blind VAL 1x Friction (Swap={cv['swap_pct_fric']:.1f}% vs AW22 47.2%)"); ax.grid(alpha=0.3, axis="y")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_PNG, dpi=150)
    plt.close(fig)
    print(f"\nSAVED JSON: {OUT_JSON}\nSAVED PNG:  {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()

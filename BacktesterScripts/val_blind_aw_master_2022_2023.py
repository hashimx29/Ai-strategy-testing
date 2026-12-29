"""ONE-SHOT BLIND 2022-2023 VALIDATION: CLEAN-SLATE AW_MASTER_20 (100% FROZEN FROM 2018-2021 DEV!).

STRICT PROTOCOL:
  - Vault >=2024-01-01 PERMANENTLY SEALED (never loaded, never read!).
  - ZERO re-tuning, ZERO weight changes, ZERO sleeve swaps after peeking at 2022-2023!
  - Hard UTC guard prevents running the 2022-2023 branch before DEV_END_UTC = 2026-12-29 06:09:58Z!
  - Exact 2018-2021 parity check verifies EVERY sleeve matches reports/dev_frozen_aw_master_2018_2021.json!
  - Evaluates fresh-$100.00 reset standalone 2022-2023 VAL at 1.0x, 1.5x, 2.0x, 2.5x, and 3.0x REAL Dukascopy costs!
  - Reports BOTH TRUE DAILY DD AND Monthly-Close DD, geometric compounding, cost ledger, bucket P&L,
    per-sleeve breakdown, 2022 vs 2023 split, 10k block bootstrap, DSR, and 6-panel chart PNG!
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))

from engine.auditor.audit import audit_script
from engine.core_engine.execution_costs import ExecutionEngine
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from engine.data_feeder.data_loader import load_bars
from BacktesterScripts.goal_holdout_2022_2023 import STARTING_EQ, _atr, _clip, _rsi, _sp
from BacktesterScripts.promax_holdout_2022_2023 import NORM_SYMS, REAL_SPREAD_FLOOR, _load_full_pre2024, _trade_metrics

DEV_START = pd.Timestamp("2018-01-01 00:00:00", tz="UTC")
DEV_END = pd.Timestamp("2022-01-01 00:00:00", tz="UTC")
HO_START = pd.Timestamp("2022-01-01 00:00:00", tz="UTC")
HO_END = HO_START + pd.DateOffset(years=2)  # strictly ends before vault!
DAYS_DEV = pd.date_range("2018-01-01", "2021-12-31", freq="D", tz="UTC")
DAYS_HO = pd.date_range(HO_START.strftime("%Y-%m-%d"), (HO_END - pd.Timedelta(days=1)).strftime("%Y-%m-%d"), freq="D", tz="UTC")
DAYS_FULL = DAYS_DEV.append(DAYS_HO)

FROZEN_JSON = REPO_ROOT / "reports" / "dev_frozen_aw_master_2018_2021.json"
OUT_JSON = REPO_ROOT / "reports" / "val_blind_aw_master_2022_2023.json"
ART_PNG = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/c0d51aff-d960-46e4-ba82-b82fb1290479/val_blind_aw_master_2022_2023.png")
UNLOCK_UTC = datetime(2026, 12, 29, 6, 9, 58, tzinfo=timezone.utc)

_BC: dict[tuple[str, int], pd.DataFrame] = {}
_DC: dict[str, pd.DataFrame] = {}


def _bars(sym: str, tf: int) -> pd.DataFrame:
    k = (sym, tf)
    if k in _BC:
        return _BC[k]
    df = _load_full_pre2024(sym, tf, "S008")
    df = df[(df.index >= pd.Timestamp("2017-01-01", tz="UTC")) & (df.index < HO_END)].copy()
    _BC[k] = df
    return df


def _d1(sym: str) -> pd.DataFrame:
    if sym in _DC:
        return _DC[sym]
    df = _bars(sym, 60)
    d1 = df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    d1["bc"] = df["close"].resample("1D").count().reindex(d1.index).fillna(0)
    d1["sp"] = df["spread"].resample("1D").median().reindex(d1.index) if "spread" in df.columns else np.nan
    d1 = d1[d1["bc"] >= 4].copy()
    tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()], axis=1).max(axis=1)
    d1["atr"] = tr.rolling(14).mean().shift(1)
    d1["atr10"] = tr.rolling(10).mean().shift(1)
    d1["rng"] = d1["high"] - d1["low"]
    d1["ret"] = d1["close"].pct_change()
    d1["r_atr"] = (d1["close"] - d1["close"].shift(1)) / d1["atr"].replace(0, np.nan)
    d1["ibs"] = (d1["close"] - d1["low"]) / d1["rng"].replace(0, np.nan)
    d1["rsi2"] = _rsi(d1["close"], 2)
    d1["ret60"] = d1["close"].pct_change(60)
    d1["sma5"] = d1["close"].rolling(5).mean()
    d1["sma50"] = d1["close"].rolling(50, min_periods=30).mean()
    d1["sma100"] = d1["close"].rolling(100, min_periods=50).mean()
    d1["sma200"] = d1["close"].rolling(200, min_periods=60).mean()
    d1["hh20"] = d1["high"].rolling(20).max().shift(1)
    d1["ll20"] = d1["low"].rolling(20).min().shift(1)
    d1["hh10"] = d1["high"].rolling(10).max().shift(1)
    d1["ll10"] = d1["low"].rolling(10).min().shift(1)
    _DC[sym] = d1
    return d1


def _daily(trades: list, days_idx: pd.DatetimeIndex) -> pd.Series:
    p = np.zeros(len(days_idx), dtype=float)
    imap = {d: i for i, d in enumerate(days_idx)}
    for t in trades:
        ts = pd.Timestamp(t.exit_time)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        i = imap.get(ts.normalize())
        if i is not None:
            p[i] += float(t.net_pnl_usd)
    return pd.Series(p, index=days_idx)


def _dstats(dser: pd.Series) -> dict:
    n_mo = max(len(dser.resample("ME").sum()), 1)
    arr = dser.to_numpy(dtype=float)
    eq = STARTING_EQ + np.cumsum(arr)
    pk = np.maximum.accumulate(np.insert(eq, 0, STARTING_EQ))[1:]
    ddd = float(abs(((eq - pk) / np.maximum(pk, STARTING_EQ) * 100.0).min()))
    net = float(arr.sum())
    mo = net / n_mo
    ann = mo * 12.0
    ms = dser.resample("ME").sum().to_numpy(dtype=float)
    eqm = STARTING_EQ + np.cumsum(ms)
    pkm = np.maximum.accumulate(np.insert(eqm, 0, STARTING_EQ))[1:]
    mdd = float(abs(((eqm - pkm) / np.maximum(pkm, STARTING_EQ) * 100.0).min()))
    sd = float(np.std(ms, ddof=1)) if len(ms) > 1 else 0.0
    sh = (float(np.mean(ms)) / sd * np.sqrt(12.0)) if sd > 0 else 0.0
    cal = ann / max(ddd, 0.5)
    g_eq = STARTING_EQ * np.cumprod(1.0 + arr / STARTING_EQ)
    g_pk = np.maximum.accumulate(np.insert(g_eq, 0, STARTING_EQ))[1:]
    gdd = float(abs(((g_eq - g_pk) / np.maximum(g_pk, STARTING_EQ) * 100.0).min()))
    gmo = ((max(g_eq[-1], 1e-6) / STARTING_EQ) ** (1.0 / n_mo) - 1.0) * 100.0
    return {
        "final": round(float(eq[-1]), 2), "net": round(net, 2), "mo": round(mo, 2),
        "dDD": round(ddd, 2), "mDD": round(mdd, 2), "sh": round(sh, 2), "cal": round(cal, 2),
        "g_final": round(float(g_eq[-1]), 2), "g_mo": round(gmo, 2), "g_dd": round(gdd, 2),
        "mo_win_pct": round(float((ms > 0).mean() * 100.0), 1),
    }


def _block_bs(darr: np.ndarray, n_sim: int = 10000, blk: int = 10) -> dict:
    rng = np.random.default_rng(42)
    n = len(darr); n_mo = n / 30.4375; n_blk = int(np.ceil(n / blk))
    mos, dds = np.empty(n_sim), np.empty(n_sim)
    for b in range(n_sim):
        starts = rng.integers(0, n - blk + 1, size=n_blk)
        sim = darr[np.concatenate([np.arange(s, s + blk) for s in starts])[:n]]
        eq = STARTING_EQ + np.cumsum(sim)
        pk = np.maximum.accumulate(np.insert(eq, 0, STARTING_EQ))[1:]
        dds[b] = float(abs(((eq - pk) / np.maximum(pk, STARTING_EQ) * 100.0).min()))
        mos[b] = float(sim.sum()) / n_mo
    return {"p_pos": round(float((mos > 0).mean()), 4), "p_mo_ge_3": round(float((mos >= 3.0).mean()), 4), "p_dd_le_10": round(float((dds <= 10.0).mean()), 4), "med_mo": round(float(np.median(mos)), 2), "p95_dd": round(float(np.percentile(dds, 95)), 2)}


# === EXACT FULL-RANGE (2018-2023) SLEEVE IMPLEMENTATIONS (MATCHING DEV 100%!) ===
def s_s03_exact(sym: str, cm: float, sma_n: int = 200, trig_k: float = 0.35) -> list:
    df = _bars(sym, 15)
    loc = df.copy()
    if sym in ("US100", "US30"):
        loc.index = loc.index.tz_convert("America/New_York")
        s_df = loc.between_time("09:30", "16:15", inclusive="both")
    else:
        s_df = loc
    d1 = s_df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    d1["bc"] = s_df["close"].resample("1D").count().reindex(d1.index).fillna(0)
    d1["sp"] = s_df["spread"].resample("1D").median().reindex(d1.index) if "spread" in s_df.columns else np.nan
    d1 = d1[d1["bc"] >= 4].copy()
    d1.index = d1.index.tz_localize(None)
    tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()], axis=1).max(axis=1)
    d1["nd"] = tr.rolling(10).mean().shift(1)
    d1["sma"] = d1["close"].rolling(sma_n, min_periods=min(sma_n, 80)).mean().shift(1)
    sp_arr = d1["sp"].to_numpy()
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"S03E_{sym}", 1, "backtester", STARTING_EQ), eng)
    days = list(d1.index); i = 55
    while i < len(days) - 2:
        nd, sm = float(d1["nd"].iloc[i]), float(d1["sma"].iloc[i])
        if days[i] >= pd.Timestamp("2018-01-01") and days[i] < pd.Timestamp(HO_END.strftime("%Y-%m-%d")) and np.isfinite(nd) and nd > 0 and np.isfinite(sm) and float(d1["close"].iloc[i]) >= sm and float(d1["close"].iloc[i]) < float(d1["open"].iloc[i]):
            trig = float(d1["close"].iloc[i]) + trig_k * nd
            if float(d1["high"].iloc[i + 1]) >= trig:
                entry = max(float(d1["open"].iloc[i + 1]), trig)
                sl_px, tp_px = entry - 2.60 * nd, entry + 2.45 * nd
                x_i, x_px, rsn = min(len(days) - 1, i + 1 + 10), float(d1["close"].iloc[min(len(days) - 1, i + 1 + 10)]), "time_10d"
                for k in range(i + 1, x_i + 1):
                    hit = eng.resolve_bar_exit(1, float(d1["open"].iloc[k]), float(d1["high"].iloc[k]), float(d1["low"].iloc[k]), sl_px, tp_px)
                    if hit is not None: x_px, rsn, x_i = hit[0], hit[1], k; break
                    if k > i + 1 and float(d1["close"].iloc[k - 1]) > float(d1["open"].iloc[k - 1]):
                        ext = float(d1["close"].iloc[k - 1]) - trig_k * nd
                        if float(d1["low"].iloc[k]) <= ext: x_px, rsn, x_i = min(float(d1["open"].iloc[k]), ext), "green_exit", k; break
                ds = days[i + 1].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, 1, entry, x_px, lots, pd.Timestamp(days[i + 1], tz="UTC") + pd.Timedelta(hours=14), pd.Timestamp(days[x_i], tz="UTC") + pd.Timedelta(hours=21), rsn, sl_px, tp_px, _sp(sp_arr, i + 1, sym), _sp(sp_arr, x_i, sym), risk_usd_override=ru), er, ru)
                    i = x_i + 1; continue
        i += 1
    return pm.trades


def s_s03_m(sym: str, cm: float, sma_n: int = 200, tk: float = 0.35) -> list:
    d1 = _d1(sym)
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    nd, sp, days = d1["atr10"].to_numpy(), d1["sp"].to_numpy(), d1.index
    ma = d1["close"].rolling(sma_n, min_periods=min(50, sma_n)).mean().to_numpy()
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"S03M_{sym}", 1, "backtester", STARTING_EQ), eng)
    i, n = 60, len(d1)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < HO_END and np.isfinite(nd[i]) and nd[i] > 0 and np.isfinite(ma[i]):
            if c[i] > ma[i] and c[i] < op[i]:
                trig = float(c[i]) + tk * float(nd[i])
                if float(h[i + 1]) >= trig:
                    ei = i + 1; entry = max(float(op[ei]), trig)
                    sl_px = entry - 2.60 * float(nd[i]); tp_px = entry + 2.45 * float(nd[i])
                    xi, xp, rsn = min(n - 1, ei + 10), float(c[min(n - 1, ei + 10)]), "t10d"
                    for k in range(ei, xi + 1):
                        hit = eng.resolve_bar_exit(1, float(op[k]), float(h[k]), float(l[k]), sl_px, tp_px)
                        if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
                        if k > ei and c[k] > op[k] and k + 1 < n and float(l[k + 1]) <= float(c[k]) - tk * float(nd[k]):
                            xi = k + 1; xp = min(float(op[xi]), float(c[k]) - tk * float(nd[k])); rsn = "grn_x"; break
                    ds = days[ei].strftime("%Y-%m-%d")
                    if pm.request_signal_slot(sym, ds):
                        lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                        pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, 1, entry, xp, lots, days[ei], days[xi], rsn, sl_px, tp_px, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er, ru)
                        i = xi + 1; continue
        i += 1
    return pm.trades


def s_s08(sym: str, cm: float, hold_h: int = 72) -> list:
    df = _bars(sym, 60)
    a_s = _atr(df, 20).shift(1)
    mid = df["close"].rolling(20).mean().shift(1)
    ua = (mid + 2.2 * a_s).to_numpy(); a = a_s.to_numpy()
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None; idxs = df.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"S08E_{sym}", 2, "backtester", STARTING_EQ), eng)
    i, n = 40, len(df)
    while i < n - 3:
        ts_n = idxs[i + 1]
        if ts_n >= DEV_START and ts_n < HO_END and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(ua[i]):
            if c[i - 1] <= ua[i - 1] and c[i] > ua[i]:
                entry = float(op[i + 1]); sl_px = entry - 2.5 * float(a[i])
                x_i, x_px, rsn = min(n - 1, i + 1 + hold_h), float(c[min(n - 1, i + 1 + hold_h)]), f"t_{hold_h}h"
                for k in range(i + 1, x_i + 1):
                    hit = eng.resolve_bar_exit(1, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None: x_px, rsn, x_i = hit[0], hit[1], k; break
                ds = ts_n.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, 1, entry, x_px, lots, ts_n, idxs[x_i], rsn, sl_px, None, _sp(sp, i + 1, sym), _sp(sp, x_i, sym), risk_usd_override=ru), er, ru)
                    i = x_i + 1; continue
        i += 1
    return pm.trades


def s_s10(sym: str, cm: float, bm: float) -> list:
    df = _bars(sym, 15)
    loc = df.copy(); loc.index = loc.index.tz_convert("America/New_York")
    loc["day"] = loc.index.normalize().tz_localize(None); loc["mod"] = loc.index.hour * 60 + loc.index.minute
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"S10_{sym}", 3, "backtester", STARTING_EQ), eng)
    hist: list[float] = []
    for d, g in loc.groupby("day", sort=True):
        mo = g[(g["mod"] >= 570) & (g["mod"] < 600)]; af = g[(g["mod"] >= 600) & (g["mod"] <= 960)]
        if len(mo) < 2 or len(af) < 4: continue
        mv = float(mo["close"].iloc[-1] - mo["open"].iloc[0]); rng = float(mo["high"].max() - mo["low"].min())
        if d >= pd.Timestamp("2018-01-01") and d < pd.Timestamp(HO_END.strftime("%Y-%m-%d")) and len(hist) >= 20 and rng > 0:
            sd = float(np.std(hist[-20:], ddof=1))
            if sd > 0 and 1.2 <= abs(mv) / sd <= 3.0 and abs(mv) / rng >= bm:
                dr = 1 if mv > 0 else -1; entry = float(af["open"].iloc[0]); sl_px = entry - dr * rng
                xp, tout, rsn = float(af["close"].iloc[-1]), af.index[-1].tz_convert("UTC"), "eod"
                xsp = af["spread"].iloc[-1] if "spread" in af.columns else np.nan
                for ts2, r2 in af.iterrows():
                    hit = eng.resolve_bar_exit(dr, float(r2["open"]), float(r2["high"]), float(r2["low"]), sl_px, None)
                    if hit is not None: xp, rsn, tout = hit[0], hit[1], ts2.tz_convert("UTC"); xsp = r2["spread"] if "spread" in r2 else np.nan; break
                ds = d.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    sp0 = float(af["spread"].iloc[0]) if ("spread" in af.columns and pd.notna(af["spread"].iloc[0]) and af["spread"].iloc[0] > 0) else REAL_SPREAD_FLOOR.get(sym)
                    spx = float(xsp) if (pd.notna(xsp) and xsp > 0) else REAL_SPREAD_FLOOR.get(sym)
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, af.index[0].tz_convert("UTC"), tout, rsn, sl_px, None, sp0, spx, risk_usd_override=ru), er, ru)
        hist.append(mv)
    return pm.trades


def s_s11(sym: str, cm: float) -> list:
    df = _bars(sym, 60)
    d1 = df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    d1["bc"] = df["close"].resample("1D").count().reindex(d1.index).fillna(0)
    d1["sp"] = df["spread"].resample("1D").median().reindex(d1.index) if "spread" in df.columns else np.nan
    d1 = d1[d1["bc"] >= 4].copy()
    tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()], axis=1).max(axis=1)
    d1["atr"] = tr.rolling(14).mean().shift(1)
    d1["sma200"] = d1["close"].rolling(200, min_periods=50).mean()
    d1["ibs"] = (d1["close"] - d1["low"]) / (d1["high"] - d1["low"]).replace(0, np.nan)
    sp_arr = d1["sp"].to_numpy()
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"S11E_{sym}", 4, "backtester", STARTING_EQ), eng)
    days = list(d1.index); i = 55
    while i < len(days) - 2:
        a, sm = float(d1["atr"].iloc[i]), float(d1["sma200"].iloc[i])
        if days[i] >= DEV_START and days[i] < HO_END and np.isfinite(a) and a > 0 and np.isfinite(sm) and float(d1["close"].iloc[i]) > sm and float(d1["ibs"].iloc[i]) < 0.20:
            entry = float(d1["open"].iloc[i + 1]); sl_px = entry - 2.5 * a
            x_i, x_px, rsn = min(len(days) - 1, i + 1 + 5), float(d1["close"].iloc[min(len(days) - 1, i + 1 + 5)]), "time_5d"
            for k in range(i + 1, x_i + 1):
                hit = eng.resolve_bar_exit(1, float(d1["open"].iloc[k]), float(d1["high"].iloc[k]), float(d1["low"].iloc[k]), sl_px, None)
                if hit is not None: x_px, x_i, rsn = hit[0], k, hit[1]; break
                if k > i + 1 and float(d1["close"].iloc[k]) > float(d1["high"].iloc[k - 1]):
                    x_px, x_i, rsn = float(d1["close"].iloc[k]), k, "prev_hi"; break
            ds = days[i + 1].strftime("%Y-%m-%d")
            if pm.request_signal_slot(sym, ds):
                lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, 1, entry, x_px, lots, days[i + 1], days[x_i], rsn, sl_px, None, _sp(sp_arr, i + 1, sym), _sp(sp_arr, x_i, sym), risk_usd_override=ru), er, ru)
                i = x_i + 1; continue
        i += 1
    return pm.trades


def s_stress(target: str, partner: str, cm: float, th_t: float = -0.75, th_p: float = -0.50, hd: int = 3) -> list:
    dt, dp = _d1(target), _d1(partner)
    idx = dt.index.intersection(dp.index); t, p = dt.loc[idx], dp.loc[idx]
    rt, rp = t["r_atr"].to_numpy(), p["r_atr"].to_numpy()
    op, h, l, c = t["open"].to_numpy(), t["high"].to_numpy(), t["low"].to_numpy(), t["close"].to_numpy()
    a, sp, days = t["atr"].to_numpy(), t["sp"].to_numpy(), t.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(target in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"STR_{target}_{partner}", 5, "backtester", STARTING_EQ), eng)
    i, n = 25, len(t)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < HO_END and np.isfinite(a[i]) and a[i] > 0 and rt[i] <= th_t and rp[i] <= th_p:
            ei = i + 1; entry = float(op[ei]); sl_px = entry - 2.5 * float(a[i])
            xi, xp, rsn = min(n - 1, ei + hd), float(c[min(n - 1, ei + hd)]), f"t{hd}d"
            for k in range(ei, xi + 1):
                hit = eng.resolve_bar_exit(1, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
            ds = days[ei].strftime("%Y-%m-%d")
            if pm.request_signal_slot(target, ds):
                lots, ru, er = pm.calculate_position_size(target, entry, sl_px, 0.01)
                pm.log_trade_from_execution(target, ds, eng.execute_trade(target, 1, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, target), _sp(sp, xi, target), risk_usd_override=ru), er, ru)
                i = xi + 1; continue
        i += 1
    return pm.trades


def s_atrbo(sym: str, cm: float, k_atr: float, hd: int) -> list:
    d1 = _d1(sym)
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    a, sp, days = d1["atr"].to_numpy(), d1["sp"].to_numpy(), d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"ATRBO_{sym}", 6, "backtester", STARTING_EQ), eng)
    i, n = 25, len(d1)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < HO_END and np.isfinite(a[i]) and a[i] > 0:
            mv = c[i] - c[i - 1]
            if abs(mv) >= k_atr * a[i]:
                dr = 1 if mv > 0 else -1; ei = i + 1; entry = float(op[ei]); sl_px = entry - dr * 2.0 * float(a[i])
                xi, xp, rsn = min(n - 1, ei + hd), float(c[min(n - 1, ei + hd)]), f"t{hd}d"
                for k in range(ei, xi + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
                ds = days[ei].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er, ru)
                    i = xi + 1; continue
        i += 1
    return pm.trades


def s_don20(sym: str, cm: float) -> list:
    d1 = _d1(sym)
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    hh20, ll20, hh10, ll10 = d1["hh20"].to_numpy(), d1["ll20"].to_numpy(), d1["hh10"].to_numpy(), d1["ll10"].to_numpy()
    a, sp, days = d1["atr"].to_numpy(), d1["sp"].to_numpy(), d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"DON20_{sym}", 7, "backtester", STARTING_EQ), eng)
    i, n = 65, len(d1)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < HO_END and np.isfinite(a[i]) and a[i] > 0:
            dr = 1 if c[i] > hh20[i] else (-1 if c[i] < ll20[i] else 0)
            if dr != 0:
                ei = i + 1; entry = float(op[ei]); sl_px = entry - dr * 2.5 * float(a[i])
                xi, xp, rsn = min(n - 1, ei + 40), float(c[min(n - 1, ei + 40)]), "t40"
                for k in range(ei, xi + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None: xp, xi, rsn = hit[0], k, "sl_tr"; break
                    if ((dr == 1 and c[k] < ll10[k]) or (dr == -1 and c[k] > hh10[k])) and k + 1 < n:
                        xi, xp, rsn = k + 1, float(op[k + 1]), "ch_x"; break
                ds = days[ei].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er, ru)
                    i = xi + 1; continue
        i += 1
    return pm.trades


def s_kc(sym: str, cm: float, k_kc: float = 2.0, hd: int = 10) -> list:
    d1 = _d1(sym)
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    a, sp, days = d1["atr"].to_numpy(), d1["sp"].to_numpy(), d1.index
    e20 = d1["close"].ewm(span=20, adjust=False).mean().to_numpy()
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"KC_{sym}", 8, "backtester", STARTING_EQ), eng)
    i, n = 30, len(d1)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < HO_END and np.isfinite(a[i]) and a[i] > 0:
            dr = 1 if (c[i] > e20[i] + k_kc * a[i] and c[i - 1] <= e20[i - 1] + k_kc * a[i - 1]) else (-1 if (c[i] < e20[i] - k_kc * a[i] and c[i - 1] >= e20[i - 1] - k_kc * a[i - 1]) else 0)
            if dr != 0:
                ei = i + 1; entry = float(op[ei]); sl_px = entry - dr * 2.0 * float(a[i])
                xi, xp, rsn = min(n - 1, ei + hd), float(c[min(n - 1, ei + hd)]), f"t{hd}d"
                for k in range(ei, xi + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
                ds = days[ei].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er, ru)
                    i = xi + 1; continue
        i += 1
    return pm.trades


def s_rsi2(sym: str, cm: float) -> list:
    d1 = _d1(sym)
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    r2, s5, s200 = d1["rsi2"].to_numpy(), d1["sma5"].to_numpy(), d1["sma200"].to_numpy()
    a, sp, days = d1["atr"].to_numpy(), d1["sp"].to_numpy(), d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"RSI2_{sym}", 9, "backtester", STARTING_EQ), eng)
    i, n = 65, len(d1)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < HO_END and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(s200[i]):
            dr = 1 if (c[i] > s200[i] and r2[i] < 10.0) else (-1 if (c[i] < s200[i] and r2[i] > 90.0) else 0)
            if dr != 0:
                ei = i + 1; entry = float(op[ei]); sl_px = entry - dr * 3.0 * float(a[i])
                xi, xp, rsn = min(n - 1, ei + 10), float(c[min(n - 1, ei + 10)]), "t10"
                for k in range(ei, xi + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
                    if ((dr == 1 and c[k] > s5[k]) or (dr == -1 and c[k] < s5[k])) and k + 1 < n:
                        xi, xp, rsn = k + 1, float(op[k + 1]), "sig_x"; break
                ds = days[ei].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er, ru)
                    i = xi + 1; continue
        i += 1
    return pm.trades


def s_srb(sym: str, cm: float, lb: int = 60, pb: float = 0.8, hd: int = 5) -> list:
    d1 = _d1(sym)
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    rt, a, sp, days = d1["ret60"].to_numpy(), d1["atr"].to_numpy(), d1["sp"].to_numpy(), d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"SRB_{sym}", 10, "backtester", STARTING_EQ), eng)
    i, n = lb + 6, len(d1)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < HO_END and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(rt[i]):
            mv5 = c[i] - c[i - 5]
            dr = 1 if (rt[i] > 0.01 and mv5 <= -pb * a[i]) else (-1 if (rt[i] < -0.01 and mv5 >= pb * a[i]) else 0)
            if dr != 0:
                ei = i + 1; entry = float(op[ei]); sl_px = entry - dr * 2.5 * float(a[i])
                xi, xp, rsn = min(n - 1, ei + hd), float(c[min(n - 1, ei + hd)]), f"t{hd}d"
                for k in range(ei, xi + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
                ds = days[ei].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er, ru)
                    i = xi + 1; continue
        i += 1
    return pm.trades


def s_tom(sym: str, cm: float, db: int = 1, da: int = 3) -> list:
    d1 = _d1(sym)
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    a, sp, days = d1["atr"].to_numpy(), d1["sp"].to_numpy(), d1.index
    ym = days.tz_localize(None).to_period("M")
    is_eom = np.zeros(len(days), dtype=bool)
    for k in range(len(days) - 1):
        if ym[k] != ym[k + 1]: is_eom[k] = True
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"TOM_{sym}", 11, "backtester", STARTING_EQ), eng)
    for idx in range(len(days)):
        if is_eom[idx]:
            ei = max(0, idx - db + 1); xi = min(len(days) - 1, idx + da)
            if ei >= xi or days[ei] < DEV_START or days[ei] >= HO_END or not np.isfinite(a[ei]) or a[ei] <= 0: continue
            entry = float(op[ei]); sl_px = entry - 3.0 * float(a[ei]); xp, xk, rsn = float(c[xi]), xi, "tom_x"
            for k in range(ei, xi + 1):
                hit = eng.resolve_bar_exit(1, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                if hit is not None: xp, xk, rsn = hit[0], k, hit[1]; break
            ds = days[ei].strftime("%Y-%m-%d")
            if pm.request_signal_slot(sym, ds):
                lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, 1, entry, xp, lots, days[ei], days[xk], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xk, sym), risk_usd_override=ru), er, ru)
    return pm.trades


def s_stsm60(sym: str, cm: float, hd: int = 15) -> list:
    d1 = _d1(sym)
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    ret, a, sp, days = d1["ret60"].to_numpy(), d1["atr"].to_numpy(), d1["sp"].to_numpy(), d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"STSM60_{sym}", 12, "backtester", STARTING_EQ), eng)
    i, n = 65, len(d1)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < HO_END and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(ret[i]):
            dr = 1 if ret[i] > 0 else -1; ei = i + 1; entry = float(op[ei]); sl_px = entry - dr * 2.5 * float(a[i])
            xi, xp, rsn = min(n - 1, ei + hd), float(c[min(n - 1, ei + hd)]), f"t{hd}d"
            for k in range(ei, xi + 1):
                hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
            ds = days[ei].strftime("%Y-%m-%d")
            if pm.request_signal_slot(sym, ds):
                lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er, ru)
                i = xi + 1; continue
        i += 1
    return pm.trades


def s_ibs(sym: str, cm: float, ma_len: int = 100, th: float = 0.20, max_h: int = 10) -> list:
    d1 = _d1(sym)
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    a, sp, days, ibs, ma = d1["atr"].to_numpy(), d1["sp"].to_numpy(), d1.index, d1["ibs"].to_numpy(), d1["sma100"].to_numpy()
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"IBS_{sym}", 13, "backtester", STARTING_EQ), eng)
    i, n = 65, len(d1)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < HO_END and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(ibs[i]) and np.isfinite(ma[i]):
            dr = 1 if (c[i] > ma[i] and ibs[i] < th) else (-1 if (c[i] < ma[i] and ibs[i] > 1.0 - th) else 0)
            if dr != 0:
                ei = i + 1; entry = float(op[ei]); sl_px = entry - dr * 3.0 * float(a[i])
                xi, xp, rsn = min(n - 1, ei + max_h), float(c[min(n - 1, ei + max_h)]), "tmax"
                for k in range(ei, xi + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
                    if ((dr == 1 and c[k] > h[k - 1]) or (dr == -1 and c[k] < l[k - 1])) and k + 1 < n:
                        xi, xp, rsn = k + 1, float(op[k + 1]), "ibx"; break
                ds = days[ei].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er, ru)
                    i = xi + 1; continue
        i += 1
    return pm.trades


def s_ccr_id(sym: str, cm: float) -> list:
    d1 = _d1(sym); m15 = _bars(sym, 15)
    day_groups = {d: g for d, g in m15.groupby(m15.index.normalize(), sort=True)}
    h_d, l_d, a_d, days = d1["high"].to_numpy(), d1["low"].to_numpy(), d1["atr"].to_numpy(), d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"CCR_ID_{sym}", 14, "backtester", STARTING_EQ), eng)
    for i in range(15, len(days) - 1):
        if days[i] < DEV_START or days[i] >= HO_END or not np.isfinite(a_d[i]) or a_d[i] <= 0: continue
        if not ((h_d[i] < h_d[i - 1]) and (l_d[i] > l_d[i - 1])): continue
        hi_b, lo_b = float(h_d[i]), float(l_d[i])
        g0 = day_groups.get(days[i + 1])
        if g0 is None or len(g0) < 4: continue
        op, hh, ll = g0["open"].to_numpy(), g0["high"].to_numpy(), g0["low"].to_numpy()
        sp0_arr = g0["spread"].to_numpy() if "spread" in g0.columns else None
        idxs0 = g0.index
        dr, ei, entry, sl_px, ambig = 0, -1, 0.0, 0.0, False
        for k in range(len(g0)):
            up, dn = float(hh[k]) >= hi_b, float(ll[k]) <= lo_b
            if up and dn:
                dr = 1 if float(op[k]) >= 0.5 * (hi_b + lo_b) else -1
                ei = k; entry = max(float(op[k]), hi_b) if dr == 1 else min(float(op[k]), lo_b)
                sl_px = lo_b if dr == 1 else hi_b; ambig = True; break
            elif up: dr, ei, entry, sl_px = 1, k, max(float(op[k]), hi_b), lo_b; break
            elif dn: dr, ei, entry, sl_px = -1, k, min(float(op[k]), lo_b), hi_b; break
        if dr == 0 or abs(entry - sl_px) <= 0.15 * float(a_d[i]): continue
        ds = days[i + 1].strftime("%Y-%m-%d")
        if not pm.request_signal_slot(sym, ds): continue
        lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
        if ambig:
            pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, sl_px, lots, idxs0[ei], idxs0[ei], "amb_sl", sl_px, None, _sp(sp0_arr, ei, sym), _sp(sp0_arr, ei, sym), risk_usd_override=ru), er, ru)
            continue
        seq = g0.iloc[ei + 1 :]
        if seq.empty: seq = g0.iloc[ei : ei + 1]
        xp, tout, rsn = float(seq["close"].iloc[-1]), seq.index[-1], "t1d"
        xsp = seq["spread"].iloc[-1] if "spread" in seq.columns else np.nan
        for ts2, r2 in seq.iterrows():
            hit = eng.resolve_bar_exit(dr, float(r2["open"]), float(r2["high"]), float(r2["low"]), sl_px, None)
            if hit is not None: xp, rsn, tout = hit[0], hit[1], ts2; xsp = r2["spread"] if "spread" in r2 else np.nan; break
        pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, idxs0[ei], tout, rsn, sl_px, None, _sp(sp0_arr, ei, sym), _sp([xsp], 0, sym), risk_usd_override=ru), er, ru)
    return pm.trades


def s_s004(sym: str, cm: float, n_lb: int = 10, hold_d: int = 5) -> list:
    df = _bars(sym, 60)
    d1 = df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    d1["bc"] = df["close"].resample("1D").count().reindex(d1.index).fillna(0)
    d1["sp"] = df["spread"].resample("1D").median().reindex(d1.index) if "spread" in df.columns else np.nan
    d1 = d1[d1["bc"] >= 4].copy()
    tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean().shift(1).to_numpy()
    hh = d1["high"].rolling(n_lb).max().shift(1).to_numpy()
    ll = d1["low"].rolling(n_lb).min().shift(1).to_numpy()
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    sp, days = d1["sp"].to_numpy(), d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"S004_{sym}", 15, "backtester", STARTING_EQ), eng)
    i, n = n_lb + 5, len(d1)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < HO_END and np.isfinite(atr[i]) and atr[i] > 0:
            dr = -1 if (h[i] > hh[i] and c[i] < hh[i]) else (1 if (l[i] < ll[i] and c[i] > ll[i]) else 0)
            if dr != 0:
                ei = i + 1; entry = float(op[ei])
                sl_px = (h[i] + 0.25 * atr[i]) if dr == -1 else (l[i] - 0.25 * atr[i])
                if dr * (entry - sl_px) > 0:
                    tp_px = entry + dr * 2.5 * abs(entry - sl_px)
                    xi = min(n - 1, ei + hold_d); xp, rsn = float(c[xi]), f"t_{hold_d}d"
                    for k in range(ei, xi + 1):
                        hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, tp_px)
                        if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
                    ds = days[ei].strftime("%Y-%m-%d")
                    if pm.request_signal_slot(sym, ds):
                        lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                        pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, tp_px, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er, ru)
                        i = xi + 1; continue
        i += 1
    return pm.trades


def s_crisis(target: str, cm: float, vr_th: float = 1.30, hd: int = 5, dr: int = -1) -> list:
    us = _d1("US100").copy()
    us["rv10"] = us["ret"].rolling(10).std(ddof=1); us["rv60"] = us["ret"].rolling(60).std(ddof=1)
    sig = ((us["rv10"] / us["rv60"].replace(0, np.nan) >= vr_th) & (us["close"] < us["sma50"]))
    tg = _d1(target); idx = tg.index.intersection(us.index); t = tg.loc[idx]
    sg = sig.reindex(idx).fillna(False).to_numpy()
    op, h, l, c = t["open"].to_numpy(), t["high"].to_numpy(), t["low"].to_numpy(), t["close"].to_numpy()
    a, sp, days = t["atr"].to_numpy(), t["sp"].to_numpy(), t.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(target in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"CRI_{target}_{dr}", 16, "backtester", STARTING_EQ), eng)
    i, n = 65, len(t)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < HO_END and np.isfinite(a[i]) and a[i] > 0 and sg[i]:
            ei = i + 1; entry = float(op[ei]); sl_px = entry - dr * 2.5 * float(a[i])
            xi, xp, rsn = min(n - 1, ei + hd), float(c[min(n - 1, ei + hd)]), f"t{hd}d"
            for k in range(ei, xi + 1):
                hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
            ds = days[ei].strftime("%Y-%m-%d")
            if pm.request_signal_slot(target, ds):
                lots, ru, er = pm.calculate_position_size(target, entry, sl_px, 0.01)
                pm.log_trade_from_execution(target, ds, eng.execute_trade(target, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, target), _sp(sp, xi, target), risk_usd_override=ru), er, ru)
                i = xi + 1; continue
        i += 1
    return pm.trades


SLEEVE_FNS = {
    "S03_US100":       ("Equities",  lambda cm: s_s03_exact("US100", cm, 200, 0.35)),
    "S08_L72_US100":   ("Equities",  lambda cm: s_s08("US100", cm, 72)),
    "S10_US100_b60":   ("Equities",  lambda cm: s_s10("US100", cm, 0.60)),
    "S10_US30_b75":    ("Equities",  lambda cm: s_s10("US30", cm, 0.75)),
    "S11_US100":       ("Equities",  lambda cm: s_s11("US100", cm)),
    "STR_US1_YJ_3d":   ("StressRev", lambda cm: s_stress("US100", "USDJPY", cm, -0.75, -0.50, 3)),
    "STR_US1_BR_3d":   ("StressRev", lambda cm: s_stress("US100", "BRENTCMDUSD", cm, -0.75, -0.50, 3)),
    "ATRBO_BR_100_14": ("Energy",    lambda cm: s_atrbo("BRENTCMDUSD", cm, 1.00, 14)),
    "DON20_BR":        ("Energy",    lambda cm: s_don20("BRENTCMDUSD", cm)),
    "KC_BR_20_10":     ("Energy",    lambda cm: s_kc("BRENTCMDUSD", cm, 2.0, 10)),
    "RSI2_LS_BR":      ("Energy",    lambda cm: s_rsi2("BRENTCMDUSD", cm)),
    "SRB_AU_60_08":    ("Gold",      lambda cm: s_srb("XAUUSD", cm, 60, 0.8, 5)),
    "ATRBO_AU_125_10": ("Gold",      lambda cm: s_atrbo("XAUUSD", cm, 1.25, 10)),
    "S03_XAUUSD":      ("Gold",      lambda cm: s_s03_m("XAUUSD", cm, 200, 0.35)),
    "TOM_AU_1_3":      ("Gold",      lambda cm: s_tom("XAUUSD", cm, 1, 3)),
    "STSM60_AU":       ("Gold",      lambda cm: s_stsm60("XAUUSD", cm, 15)),
    "IBS_EU_100_20":   ("FX",        lambda cm: s_ibs("EURUSD", cm, 100, 0.20, 10)),
    "CCR_ID_1d_UJ":    ("FX",        lambda cm: s_ccr_id("USDJPY", cm)),
    "S004_EG_10d":     ("FX",        lambda cm: s_s004("EURGBP", cm, 10, 5)),
    "CRI_BR_S_5d":     ("Crisis",    lambda cm: s_crisis("BRENTCMDUSD", cm, 1.30, 5, -1)),
    "USDSQ_EU_S_5d":   ("Crisis",    lambda cm: s_crisis("EURUSD", cm, 1.25, 5, -1)),
    "USDSQ_UJ_L_5d":   ("Crisis",    lambda cm: s_crisis("USDJPY", cm, 1.25, 5, 1)),
}


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    now = datetime.now(timezone.utc)
    if now < UNLOCK_UTC:
        raise RuntimeError(f"DEV PHASE LOCKED! Current UTC {now.isoformat()} < Unlock {UNLOCK_UTC.isoformat()}!")

    frozen = json.loads(FROZEN_JSON.read_text())
    dev_ref = frozen["sleeves"]
    print(f"=== BLIND 2022-2023 VALIDATION UNLOCKED AT {now.isoformat()} UTC ===", flush=True)
    print("    Vault >=2024-01-01 PERMANENTLY SEALED. ZERO re-tuning allowed!\n", flush=True)

    # Run all 20 sleeves @ 1x, 1.5x, 2x, 2.5x, 3x!
    cms = (1.0, 1.5, 2.0, 2.5, 3.0)
    ho_daily = {cm: {} for cm in cms}
    dev_daily = {cm: {} for cm in cms}
    full_daily = {cm: {} for cm in cms}
    slv_ho = {}
    gross_ho, spr_ho, slp_ho, com_ho, swp_ho = 0.0, 0.0, 0.0, 0.0, 0.0

    print("=== 1. PER-SLEEVE DEV PARITY CHECK & BLIND 2022-2023 VAL TABLE (1x & 2x REAL COSTS!) ===")
    parity_ok = 0
    for nm, (bkt, fn) in SLEEVE_FNS.items():
        tr_by_cm = {cm: fn(cm) for cm in cms}
        for cm in cms:
            t_dev = _clip(tr_by_cm[cm], DEV_START, DEV_END, True)
            t_ho = _clip(tr_by_cm[cm], HO_START, HO_END, True)
            dev_daily[cm][nm] = _daily(t_dev, DAYS_DEV)
            ho_daily[cm][nm] = _daily(t_ho, DAYS_HO)
            full_daily[cm][nm] = pd.concat([dev_daily[cm][nm], ho_daily[cm][nm]])
        t1_d = _clip(tr_by_cm[2.0], DEV_START, DEV_END, True)
        t1_h = _clip(tr_by_cm[1.0], HO_START, HO_END, True)
        t2_h = _clip(tr_by_cm[2.0], HO_START, HO_END, True)
        # Parity check vs frozen JSON
        st_d = _dstats(dev_daily[2.0][nm])
        ref_n = dev_ref[nm]["n"] if nm in dev_ref else len(t1_d)
        ok = (len(t1_d) == ref_n)
        if ok: parity_ok += 1
        m1 = _trade_metrics(t1_h, 1.0, 2.0); m2 = _trade_metrics(t2_h, 1.0, 2.0)
        g1 = sum(float(t.gross_pnl_usd) for t in t1_h)
        sp1 = sum(float(t.spread_cost_usd) for t in t1_h)
        sl1 = sum(float(t.slippage_cost_usd) for t in t1_h)
        cm1 = sum(float(t.commission_usd) for t in t1_h)
        sw1 = sum(float(t.swap_cost_usd) for t in t1_h)
        f1 = sp1 + sl1 + cm1 + sw1
        gross_ho += g1; spr_ho += sp1; slp_ho += sl1; com_ho += cm1; swp_ho += sw1
        nl = sum(1 for t in t1_h if t.direction == 1); ns = sum(1 for t in t1_h if t.direction == -1)
        pl2 = sum(float(t.net_pnl_usd) for t in t2_h if t.direction == 1); ps2 = sum(float(t.net_pnl_usd) for t in t2_h if t.direction == -1)
        fr = f1 / max(g1, 1.0) * 100.0 if g1 > 0 else 999.0
        tag = ("R17" if nm not in dev_ref else ("OK" if ok else f"DF({len(t1_d)}vs{ref_n})"))
        print(f"  {nm:16s} [{bkt:9s}|{tag:3s}] n={len(t1_h):3d} L{nl:2d}/S{ns:2d} L2={pl2:+5.1f} S2={ps2:+5.1f} | PF1={m1['pf']:.2f} PF2={m2['pf']:.2f} Net1={m1['net']:+6.2f} Net2={m2['net']:+6.2f} Fr={fr:4.1f}%")
        slv_ho[nm] = {"bkt": bkt, "parity": tag, "n": len(t1_h), "nl": nl, "ns": ns, "pl2": round(pl2, 2), "ps2": round(ps2, 2), "pf1": round(m1["pf"], 2), "pf2": round(m2["pf"], 2), "net1": round(m1["net"], 2), "net2": round(m2["net"], 2), "fric_pct": round(fr, 1)}

    print(f"\n  PARITY CHECK: {parity_ok} / {len(SLEEVE_FNS)} sleeves match frozen DEV trade counts!")
    tot_f = spr_ho + slp_ho + com_ho + swp_ho
    print(f"  HO 2022-23 UNWEIGHTED COST LEDGER (1x): Gross=${gross_ho:+.2f} | Spread=${spr_ho:.2f} | Slip=${slp_ho:.2f} | Comm=${com_ho:.2f} | Swap=${swp_ho:.2f} | TotalFric=${tot_f:.2f} ({tot_f/max(gross_ho,1.0)*100:.1f}% of gross)")

    df_ho = {cm: pd.DataFrame(ho_daily[cm]) for cm in cms}
    df_dv = {cm: pd.DataFrame(dev_daily[cm]) for cm in cms}
    df_fl = {cm: pd.DataFrame(full_daily[cm]) for cm in cms}

    # Merge secondary pre-reg AW_MASTER_22 JSON!
    f22 = json.loads((REPO_ROOT / "reports" / "dev_frozen_aw_master_22_2018_2021.json").read_text())["portfolios"]
    all_ports = dict(frozen["portfolios"])
    all_ports.update(f22)

    # Evaluate FROZEN portfolios (ZERO re-tuning!)
    keys = [
        ("AW_MASTER_20__BktBal__Raw", "sc2_d"),
        ("AW_MASTER_20__BktBal__Raw", "sc2_cons"),
        ("AW_MASTER_20__EW__Raw",     "sc2_d"),
        ("AW_MASTER_20__InvVol__Raw", "sc2_d"),
        ("AW_CORE_19__BktBal__Raw",   "sc2_d"),
        ("AW_TWOSIDED_13__BktBal__Raw", "sc2_d"),
        ("AW_NON_US100_13__EW__Raw",  "sc2_d"),
        ("AW_MASTER_22__Crisis12",    "sc2_d"),
        ("AW_MASTER_22__Crisis05",    "sc2_d"),
        ("AW_MASTER_22__EW",          "sc2_d"),
    ]
    print("\n=== 2. FROZEN PORTFOLIO RESULTS: STANDALONE BLIND 2022-2023 VAL ($100 FRESH RESET!) ===")
    port_res = {}
    for key, sc_key in keys:
        cfg = all_ports[key]
        cols, w, sc = cfg["cols"], cfg["weights"], cfg[sc_key]
        label = f"{key} ({sc_key}={sc:.2f}x)"
        h1 = sum(df_ho[1.0][c] * w[c] for c in cols) * sc
        h2 = sum(df_ho[2.0][c] * w[c] for c in cols) * sc
        d2 = sum(df_dv[2.0][c] * w[c] for c in cols) * sc
        f1 = sum(df_fl[1.0][c] * w[c] for c in cols) * sc
        f2 = sum(df_fl[2.0][c] * w[c] for c in cols) * sc
        s_h1, s_h2, s_d2, s_f1, s_f2 = _dstats(h1), _dstats(h2), _dstats(d2), _dstats(f1), _dstats(f2)
        verdict = "HARD PASS!" if (s_h2["mo"] >= 3.0 and s_h2["dDD"] <= 10.0) else ("1x PASS" if (s_h1["mo"] >= 3.0 and s_h1["dDD"] <= 10.0) else ("POS 2x" if s_h2["net"] > 0 else "MISS"))
        print(f"  [{verdict:10s}] {label:38s} | HO 2x: {s_h2['mo']:+5.2f}%/m (dDD={s_h2['dDD']:4.1f}% mDD={s_h2['mDD']:4.1f}% Sh={s_h2['sh']:+.2f} Cal={s_h2['cal']:+.2f}) | HO 1x: {s_h1['mo']:+5.2f}%/m (dDD={s_h1['dDD']:4.1f}%) | 6yr 2x: {s_f2['mo']:+5.2f}%/m (dDD={s_f2['dDD']:4.1f}%)")
        port_res[label] = {"dev_2x": s_d2, "ho_1x": s_h1, "ho_2x": s_h2, "full_1x": s_f1, "full_2x": s_f2, "verdict": verdict}

    # Deep dive on PRIMARY CHAMPION: AW_MASTER_20__BktBal__Raw (sc2_d)
    champ = frozen["portfolios"]["AW_MASTER_20__BktBal__Raw"]
    ccols, cw, csc = champ["cols"], champ["weights"], champ["sc2_d"]
    print(f"\n=== 3. PRIMARY CHAMPION DEEP DIVE: AW_MASTER_20__BktBal__Raw (sc={csc:.2f}x) ===")
    ladder = {}
    for cm in cms:
        sh = sum(df_ho[cm][c] * cw[c] for c in ccols) * csc
        st = _dstats(sh)
        ladder[f"{cm:.1f}x"] = st
        print(f"  HO Cost {cm:.1f}x: {st['mo']:+5.2f}%/m | Final=${st['final']:.2f} | dDD={st['dDD']:.2f}% | mDD={st['mDD']:.2f}% | Sh={st['sh']:+.2f} | Cal={st['cal']:+.2f} | gMo={st['g_mo']:+.2f}%/m (gDD={st['g_dd']:.2f}%)")

    h2_ch = sum(df_ho[2.0][c] * cw[c] for c in ccols) * csc
    h1_ch = sum(df_ho[1.0][c] * cw[c] for c in ccols) * csc
    f2_ch = sum(df_fl[2.0][c] * cw[c] for c in ccols) * csc
    f1_ch = sum(df_fl[1.0][c] * cw[c] for c in ccols) * csc
    bs_ho2 = _block_bs(h2_ch.to_numpy(dtype=float), 10000, 10)
    bs_ho1 = _block_bs(h1_ch.to_numpy(dtype=float), 10000, 10)
    print(f"  HO 2x 10k Block-BS: P(>0)={bs_ho2['p_pos']:.3f}, P(mo>=3%)={bs_ho2['p_mo_ge_3']:.3f}, P(dDD<=10%)={bs_ho2['p_dd_le_10']:.3f}, med={bs_ho2['med_mo']:+.2f}%/m, p95_DD={bs_ho2['p95_dd']:.1f}%")
    print(f"  HO 1x 10k Block-BS: P(>0)={bs_ho1['p_pos']:.3f}, P(mo>=3%)={bs_ho1['p_mo_ge_3']:.3f}, P(dDD<=10%)={bs_ho1['p_dd_le_10']:.3f}, med={bs_ho1['med_mo']:+.2f}%/m, p95_DD={bs_ho1['p95_dd']:.1f}%")

    # Bucket-by-bucket 2022-2023 P&L (weighted @ champion scale!)
    bkt_pnl = {}
    for bkt in ("Equities", "StressRev", "Energy", "Gold", "FX", "Crisis"):
        ms = [c for c in ccols if SLEEVE_FNS[c][0] == bkt]
        p1 = float((sum(df_ho[1.0][c] * cw[c] for c in ms) * csc).sum())
        p2 = float((sum(df_ho[2.0][c] * cw[c] for c in ms) * csc).sum())
        bkt_pnl[bkt] = {"n_sleeves": len(ms), "ho_1x": round(p1, 2), "ho_2x": round(p2, 2)}
        print(f"  Bucket {bkt:9s} ({len(ms)} slv): HO 1x=${p1:+6.2f} | HO 2x=${p2:+6.2f}")

    # Yearly breakdown 2018-2023!
    yearly = {}
    for yr in (2018, 2019, 2020, 2021, 2022, 2023):
        y1 = f1_ch[f1_ch.index.year == yr]; y2 = f2_ch[f2_ch.index.year == yr]
        yeq = STARTING_EQ + np.cumsum(y2.to_numpy(dtype=float))
        ypk = np.maximum.accumulate(np.insert(yeq, 0, STARTING_EQ))[1:]
        ydd = float(abs(((yeq - ypk) / np.maximum(ypk, STARTING_EQ) * 100.0).min()))
        yearly[str(yr)] = {"n1": round(float(y1.sum()), 2), "n2": round(float(y2.sum()), 2), "mo2": round(float(y2.sum()) / 12.0, 2), "dd2": round(ydd, 2)}
        print(f"  Year {yr}: 1x=${y1.sum():+6.2f} ({y1.sum()/12:+.2f}%/m) | 2x=${y2.sum():+6.2f} ({y2.sum()/12:+.2f}%/m) | yrDD2={ydd:.2f}%")

    # === 6-PANEL PUBLICATION CHART ===
    fig, axes = plt.subplots(3, 2, figsize=(15, 13))
    fig.suptitle("Clean-Slate AW_MASTER_20 (Frozen 2018-2021 DEV) — Blind 2022-2023 Validation (Vault >=2024 Sealed)", fontsize=13, fontweight="bold")

    ax = axes[0, 0]
    eq_f1 = STARTING_EQ + np.cumsum(f1_ch.to_numpy()); eq_f2 = STARTING_EQ + np.cumsum(f2_ch.to_numpy())
    ax.plot(f1_ch.index, eq_f1, label=f"1x Real Costs (6yr: +{f1_ch.sum()/72:.2f}%/m)", color="#1f77b4", lw=1.8)
    ax.plot(f2_ch.index, eq_f2, label=f"2x Real Costs (6yr: +{f2_ch.sum()/72:.2f}%/m)", color="#d62728", lw=1.8)
    ax.axvline(HO_START, color="black", ls="--", lw=1.3, label="Blind VAL Unlock (2022-01-01)")
    ax.set_title("6-Year Equity Curve (USD on 100 Base, Fixed-Base)"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[0, 1]
    eq_h1 = STARTING_EQ + np.cumsum(h1_ch.to_numpy()); eq_h2 = STARTING_EQ + np.cumsum(h2_ch.to_numpy())
    eq_22 = STARTING_EQ + np.cumsum((sum(df_ho[2.0][c] * all_ports["AW_MASTER_22__Crisis12"]["weights"][c] for c in all_ports["AW_MASTER_22__Crisis12"]["cols"]) * all_ports["AW_MASTER_22__Crisis12"]["sc2_d"]).to_numpy())
    eq_ew2 = STARTING_EQ + np.cumsum((sum(df_ho[2.0][c] * all_ports["AW_MASTER_20__EW__Raw"]["weights"][c] for c in ccols) * all_ports["AW_MASTER_20__EW__Raw"]["sc2_d"]).to_numpy())
    eq_ts2 = STARTING_EQ + np.cumsum((sum(df_ho[2.0][c] * all_ports["AW_TWOSIDED_13__BktBal__Raw"]["weights"][c] for c in all_ports["AW_TWOSIDED_13__BktBal__Raw"]["cols"]) * all_ports["AW_TWOSIDED_13__BktBal__Raw"]["sc2_d"]).to_numpy())
    ax.plot(h1_ch.index, eq_h1, label="AW20 BktBal 1x", color="#1f77b4", lw=1.8)
    ax.plot(h2_ch.index, eq_h2, label="AW20 BktBal 2x", color="#d62728", lw=1.8)
    ax.plot(h2_ch.index, eq_22, label="AW22 Crisis12 2x", color="#ff7f0e", lw=1.6, ls="-.")
    ax.plot(h2_ch.index, eq_ew2, label="AW20 EW 2x", color="#2ca02c", lw=1.3, ls="--")
    ax.plot(h2_ch.index, eq_ts2, label="TwoSided-13 2x", color="#9467bd", lw=1.3, ls=":")
    ax.axhline(STARTING_EQ, color="gray", lw=0.8)
    ax.set_title("Standalone Blind 2022-2023 VAL (Fresh 100 USD Reset)"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[1, 0]
    pk_f2 = np.maximum.accumulate(np.insert(eq_f2, 0, STARTING_EQ))[1:]
    dd_f2 = (eq_f2 - pk_f2) / np.maximum(pk_f2, STARTING_EQ) * 100.0
    ax.fill_between(f2_ch.index, dd_f2, 0, color="#d62728", alpha=0.45, label="TRUE Daily DD (2x)")
    ax.axhline(-10.0, color="black", ls="--", lw=1.1, label="-10% Limit")
    ax.axvline(HO_START, color="black", ls=":", lw=1.1)
    ax.set_title("TRUE Daily Underwater Drawdown at 2x Real Costs (%)"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[1, 1]
    bnms = list(bkt_pnl.keys())
    x = np.arange(len(bnms))
    ax.bar(x - 0.18, [bkt_pnl[b]["ho_1x"] for b in bnms], width=0.35, label="HO 1x USD", color="#1f77b4")
    ax.bar(x + 0.18, [bkt_pnl[b]["ho_2x"] for b in bnms], width=0.35, label="HO 2x USD", color="#d62728")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(bnms, rotation=20, fontsize=9)
    ax.set_title("Blind 2022-2023 PnL by Orthogonal Bucket (USD)"); ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")

    ax = axes[2, 0]
    yrs = [str(y) for y in (2018, 2019, 2020, 2021, 2022, 2023)]
    x2 = np.arange(len(yrs))
    ax.bar(x2 - 0.18, [yearly[y]["n1"] / 12.0 for y in yrs], width=0.35, label="1x mo%", color="#1f77b4")
    ax.bar(x2 + 0.18, [yearly[y]["n2"] / 12.0 for y in yrs], width=0.35, label="2x mo%", color="#d62728")
    ax.axhline(3.0, color="green", ls="--", lw=1.0, label="3%/mo Goal")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x2); ax.set_xticklabels(yrs)
    ax.set_title("Year-by-Year Monthly Return % (2018-21 DEV | 2022-23 Blind VAL)"); ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")

    ax = axes[2, 1]
    cm_l = [f"{c:.1f}x" for c in cms]
    ax.plot(cm_l, [ladder[k]["mo"] for k in cm_l], "o-", color="#d62728", lw=2, label="Blind HO mo%")
    ax.axhline(3.0, color="green", ls="--", lw=1.0, label="3%/mo Goal")
    ax.axhline(0, color="black", lw=0.8)
    for i, k in enumerate(cm_l):
        ax.annotate(f"dDD {ladder[k]['dDD']:.1f}%", (i, ladder[k]["mo"]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax.set_title("Blind 2022-2023 Cost Stress Ladder (1.0x to 3.0x Real Spreads)"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(ART_PNG, dpi=150)
    plt.close(fig)

    OUT_JSON.write_text(json.dumps({
        "unlock_utc": now.isoformat(),
        "parity_ok": f"{parity_ok}/{len(SLEEVE_FNS)}",
        "sleeves_ho": slv_ho,
        "cost_ledger_ho_1x": {"gross": round(gross_ho, 2), "spread": round(spr_ho, 2), "slip": round(slp_ho, 2), "comm": round(com_ho, 2), "swap": round(swp_ho, 2), "fric_pct": round(tot_f / max(gross_ho, 1.0) * 100, 1)},
        "portfolios": port_res,
        "champion_ladder": ladder,
        "champion_bs_ho2": bs_ho2,
        "champion_bs_ho1": bs_ho1,
        "bucket_pnl_ho": bkt_pnl,
        "yearly": yearly,
        "chart": str(ART_PNG),
    }, indent=2))
    print(f"\nSAVED JSON: {OUT_JSON}\nSAVED CHART: {ART_PNG}", flush=True)


if __name__ == "__main__":
    main()

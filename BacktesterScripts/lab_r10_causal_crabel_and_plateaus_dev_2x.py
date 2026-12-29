"""ROUND 10: STRICTLY CAUSAL M15/H1 Crabel (ID/NR7/Stretch) + Wide Plateau Audits (2018-2021 DEV ONLY!).

Fixes the D1 intrabar lookahead discovered in Round 9's r_crabel_d1 immediately:
  - In Round 9, 'if up_hit and not dn_hit' peeked at the ENTIRE day's high+low to skip whipsaws!
  - Here, CRB_ID / CRB_NR7 / CRB_NR4 execute STRICTLY BAR-BY-BAR on real M15 bars:
    whichever breakout level is touched FIRST enters immediately; if BOTH are touched on the
    same M15 bar, we conservatively assume an immediate stop-out (-1R, zero cherry-picking!).
    Subsequent bars check SL/exit via eng.resolve_bar_exit (SL-first!).
  - Also tests Toby Crabel's ACTUAL 1990 Stretch Breakout formula on M15/D1 (causal 10d mean).
  - Also runs WIDE FLAT-PLATEAU checks across EVERY promising Round 5-9 DEV family at 2x REAL costs!
  - ZERO peeking at 2022-2023! Vault >=2024 permanently sealed!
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
from BacktesterScripts.goal_holdout_2022_2023 import STARTING_EQ, _clip, _rsi, _sp
from BacktesterScripts.promax_holdout_2022_2023 import NORM_SYMS, _trade_metrics

DEV_START = pd.Timestamp("2018-01-01 00:00:00", tz="UTC")
DEV_END = pd.Timestamp("2022-01-01 00:00:00", tz="UTC")
DAYS_DEV = pd.date_range("2018-01-01", "2021-12-31", freq="D", tz="UTC")
OUT_JSON = REPO_ROOT / "reports" / "lab_r10_causal_crabel_and_plateaus_dev_2x.json"

MKTS = ["US100", "US30", "XAUUSD", "USDJPY", "EURUSD", "EURGBP", "BRENTCMDUSD"]
_BC: dict[tuple[str, int], pd.DataFrame] = {}
_DC: dict[str, pd.DataFrame] = {}


def _bars(sym: str, tf: int) -> pd.DataFrame:
    k = (sym, tf)
    if k in _BC:
        return _BC[k]
    df, _ = load_bars(sym, tf, "pre2023")
    df = df[(df.index >= pd.Timestamp("2017-01-01", tz="UTC")) & (df.index < DEV_END)].copy()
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
    d1["rng"] = d1["high"] - d1["low"]
    d1["stretch"] = np.minimum(d1["high"] - d1["open"], d1["open"] - d1["low"]).rolling(10).mean().shift(1)
    d1["ret"] = d1["close"].pct_change()
    d1["r_atr"] = (d1["close"] - d1["close"].shift(1)) / d1["atr"].replace(0, np.nan)
    d1["ibs"] = (d1["close"] - d1["low"]) / d1["rng"].replace(0, np.nan)
    d1["rsi2"] = _rsi(d1["close"], 2)
    d1["crsi2"] = d1["rsi2"] + d1["rsi2"].shift(1)
    d1["sma50"] = d1["close"].rolling(50, min_periods=30).mean()
    d1["sma100"] = d1["close"].rolling(100, min_periods=50).mean()
    d1["sma200"] = d1["close"].rolling(200, min_periods=60).mean()
    _DC[sym] = d1
    return d1


def _daily(trades: list) -> pd.Series:
    p = np.zeros(len(DAYS_DEV), dtype=float)
    imap = {d: i for i, d in enumerate(DAYS_DEV)}
    for t in trades:
        ts = pd.Timestamp(t.exit_time)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        i = imap.get(ts.normalize())
        if i is not None:
            p[i] += float(t.net_pnl_usd)
    return pd.Series(p, index=DAYS_DEV)


def _stats(t1: list, t2: list) -> dict:
    if len(t1) < 12:
        return {"n": len(t1), "pf1": 0.0, "pf2": 0.0, "net2": 0.0, "fr": 999.0, "h1": 0.0, "h2": 0.0, "cal2": 0.0, "sh2": 0.0, "nl": 0, "ns": 0, "pl2": 0.0, "ps2": 0.0}
    m1 = _trade_metrics(t1, 1.0, 4.0)
    m2 = _trade_metrics(t2, 1.0, 4.0)
    g1 = sum(float(t.gross_pnl_usd) for t in t1)
    f1 = sum(float(t.spread_cost_usd + t.slippage_cost_usd + t.commission_usd + t.swap_cost_usd) for t in t1)
    d2 = _daily(t2)
    h1 = float(d2.loc[d2.index < pd.Timestamp("2020-01-01", tz="UTC")].sum())
    h2 = float(d2.loc[d2.index >= pd.Timestamp("2020-01-01", tz="UTC")].sum())
    eq = STARTING_EQ + np.cumsum(d2.to_numpy(dtype=float))
    pk = np.maximum.accumulate(np.insert(eq, 0, STARTING_EQ))[1:]
    dd2 = float(abs(((eq - pk) / np.maximum(pk, STARTING_EQ) * 100.0).min()))
    cal2 = ((eq[-1] - STARTING_EQ) / 4.0) / max(dd2, 0.5)
    ms2 = d2.resample("ME").sum().to_numpy(dtype=float)
    sd2 = float(np.std(ms2, ddof=1)) if len(ms2) > 1 else 0.0
    sh2 = (float(np.mean(ms2)) / sd2 * np.sqrt(12.0)) if sd2 > 0 else 0.0
    return {
        "n": len(t1),
        "nl": sum(1 for t in t1 if t.direction == 1),
        "ns": sum(1 for t in t1 if t.direction == -1),
        "pl2": round(sum(float(t.net_pnl_usd) for t in t2 if t.direction == 1), 2),
        "ps2": round(sum(float(t.net_pnl_usd) for t in t2 if t.direction == -1), 2),
        "pf1": round(m1["pf"], 3), "pf2": round(m2["pf"], 3),
        "net2": round(m2["net"], 2),
        "fr": round(f1 / max(g1, 1.0) * 100.0, 1) if g1 > 0 else 999.0,
        "h1": round(h1, 2), "h2": round(h2, 2),
        "dd2": round(dd2, 2), "cal2": round(cal2, 2), "sh2": round(sh2, 2),
    }


def _prt(label: str, s: dict) -> None:
    fl = "★" if (s["pf2"] >= 1.15 and s["h1"] > 0 and s["h2"] > 0) else ("◆" if s["pf2"] >= 1.05 else " ")
    print(f" {fl}{label:26s} | n={s['n']:3d} (L{s['nl']:3d}/S{s['ns']:3d} L2={s['pl2']:+5.1f} S2={s['ps2']:+5.1f}) | PF1={s['pf1']:.2f} PF2={s['pf2']:.2f} | Net2=${s['net2']:+6.2f} | Fr={s['fr']:5.1f}% | H1/2={s['h1']:+5.1f}/{s['h2']:+5.1f} | Cal2={s['cal2']:+.2f} Sh2={s['sh2']:+.2f}")


# 1. STRICTLY CAUSAL M15 CRABEL (ID / NR7 / NR4 / STRETCH) — ZERO D1 LOOKAHEAD!
def r_causal_crabel_m15(sym: str, cm: float, kind: str = "nr7", hold_d: int = 1, stretch_k: float = 0.8) -> list:
    d1 = _d1(sym)
    m15 = _bars(sym, 15)
    days_m = m15.index.normalize()
    day_groups = {d: g for d, g in m15.groupby(days_m, sort=True)}
    op_d, h_d, l_d, rng_d, a_d, st_d = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["rng"].to_numpy(), d1["atr"].to_numpy(), d1["stretch"].to_numpy()
    days = d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=(hold_d > 1), price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"CCR_{kind}_{sym}", 501, "backtester", STARTING_EQ), eng)

    for i in range(15, len(days) - hold_d):
        if days[i] < DEV_START or days[i] >= DEV_END:
            continue
        if not np.isfinite(a_d[i]) or a_d[i] <= 0:
            continue
        ok = False
        if kind == "nr7":
            ok = rng_d[i] <= float(np.min(rng_d[i - 6 : i + 1])) + 1e-12
            hi_b, lo_b = float(h_d[i]), float(l_d[i])
        elif kind == "nr4":
            ok = rng_d[i] <= float(np.min(rng_d[i - 3 : i + 1])) + 1e-12
            hi_b, lo_b = float(h_d[i]), float(l_d[i])
        elif kind == "id":
            ok = (h_d[i] < h_d[i - 1]) and (l_d[i] > l_d[i - 1])
            hi_b, lo_b = float(h_d[i]), float(l_d[i])
        elif kind == "stretch":
            if np.isfinite(st_d[i]) and st_d[i] > 0:
                ok = True
                o_next = float(op_d[i + 1])
                hi_b = o_next + stretch_k * float(st_d[i])
                lo_b = o_next - stretch_k * float(st_d[i])
        if not ok:
            continue
        # Gather causal M15 bars from day i+1 through day i+hold_d!
        g0 = day_groups.get(days[i + 1])
        if g0 is None or len(g0) < 4:
            continue
        op = g0["open"].to_numpy()
        hh = g0["high"].to_numpy()
        ll = g0["low"].to_numpy()
        sp0_arr = g0["spread"].to_numpy() if "spread" in g0.columns else None
        idxs0 = g0.index
        dr, ei, entry, sl_px, ambig = 0, -1, 0.0, 0.0, False
        for k in range(len(g0)):
            up = float(hh[k]) >= hi_b
            dn = float(ll[k]) <= lo_b
            if up and dn:
                # Conservative: if both touched in same 15m bar, assume entry & immediate SL hit (-1R)!
                dr = 1 if float(op[k]) >= 0.5 * (hi_b + lo_b) else -1
                ei = k
                entry = max(float(op[k]), hi_b) if dr == 1 else min(float(op[k]), lo_b)
                sl_px = lo_b if dr == 1 else hi_b
                ambig = True
                break
            elif up:
                dr, ei, entry, sl_px = 1, k, max(float(op[k]), hi_b), lo_b
                break
            elif dn:
                dr, ei, entry, sl_px = -1, k, min(float(op[k]), lo_b), hi_b
                break
        if dr == 0 or abs(entry - sl_px) <= 0.15 * float(a_d[i]):
            continue
        ds = days[i + 1].strftime("%Y-%m-%d")
        if not pm.request_signal_slot(sym, ds):
            continue
        lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
        if ambig:
            pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, sl_px, lots, idxs0[ei], idxs0[ei], "amb_sl", sl_px, None, _sp(sp0_arr, ei, sym), _sp(sp0_arr, ei, sym), risk_usd_override=ru), er_r, ru)
            continue
        # Concatenate remaining bars through day i+hold_d
        frames = [g0.iloc[ei + 1 :]]
        for j in range(2, hold_d + 1):
            gj = day_groups.get(days[i + j])
            if gj is not None:
                frames.append(gj)
        seq = pd.concat(frames) if frames else g0.iloc[ei : ei + 1]
        if seq.empty:
            seq = g0.iloc[ei : ei + 1]
        xp, tout, rsn = float(seq["close"].iloc[-1]), seq.index[-1], f"t{hold_d}d"
        xsp = seq["spread"].iloc[-1] if "spread" in seq.columns else np.nan
        for ts2, r2 in seq.iterrows():
            hit = eng.resolve_bar_exit(dr, float(r2["open"]), float(r2["high"]), float(r2["low"]), sl_px, None)
            if hit is not None:
                xp, rsn, tout = hit[0], hit[1], ts2
                xsp = r2["spread"] if "spread" in r2 else np.nan
                break
        pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, idxs0[ei], tout, rsn, sl_px, None, _sp(sp0_arr, ei, sym), _sp([xsp], 0, sym), risk_usd_override=ru), er_r, ru)
    return pm.trades


# 2. PLATEAU FUNCTIONS (100% CAUSAL D1!)
def r_ibs(sym: str, cm: float, ma_len: int | None = 200, th: float = 0.20, max_h: int = 10) -> list:
    d1 = _d1(sym)
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    a, sp, days, ibs = d1["atr"].to_numpy(), d1["sp"].to_numpy(), d1.index, d1["ibs"].to_numpy()
    ma = d1["close"].rolling(ma_len, min_periods=max(20, ma_len // 3)).mean().to_numpy() if ma_len else None
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"IBS_{sym}", 502, "backtester", STARTING_EQ), eng)
    i, n = 65, len(d1)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(ibs[i]):
            ok_l = (ma is None) or (np.isfinite(ma[i]) and c[i] > ma[i])
            ok_s = (ma is None) or (np.isfinite(ma[i]) and c[i] < ma[i])
            dr = 1 if (ok_l and ibs[i] < th) else (-1 if (ok_s and ibs[i] > 1.0 - th) else 0)
            if dr != 0:
                ei = i + 1
                entry = float(op[ei])
                sl_px = entry - dr * 3.0 * float(a[i])
                xi, xp, rsn = min(n - 1, ei + max_h), float(c[min(n - 1, ei + max_h)]), "tmax"
                for k in range(ei, xi + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None:
                        xp, xi, rsn = hit[0], k, hit[1]
                        break
                    if ((dr == 1 and c[k] > h[k - 1]) or (dr == -1 and c[k] < l[k - 1])) and k + 1 < n:
                        xi, xp, rsn = k + 1, float(op[k + 1]), "ibx"
                        break
                ds = days[ei].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
                    i = xi + 1
                    continue
        i += 1
    return pm.trades


def r_atrbo(sym: str, cm: float, k_atr: float = 1.25, hold_d: int = 10) -> list:
    d1 = _d1(sym)
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    a, sp, days = d1["atr"].to_numpy(), d1["sp"].to_numpy(), d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"ATRBO_{sym}", 503, "backtester", STARTING_EQ), eng)
    i, n = 25, len(d1)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0:
            mv = c[i] - c[i - 1]
            if abs(mv) >= k_atr * a[i]:
                dr = 1 if mv > 0 else -1
                ei = i + 1
                entry = float(op[ei])
                sl_px = entry - dr * 2.0 * float(a[i])
                xi, xp, rsn = min(n - 1, ei + hold_d), float(c[min(n - 1, ei + hold_d)]), f"t{hold_d}d"
                for k in range(ei, xi + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None:
                        xp, xi, rsn = hit[0], k, hit[1]
                        break
                ds = days[ei].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
                    i = xi + 1
                    continue
        i += 1
    return pm.trades


def r_stress2(target: str, partner: str, cm: float, th_t: float = -0.75, th_p: float = -0.50, hold_d: int = 5) -> list:
    dt, dp = _d1(target), _d1(partner)
    idx = dt.index.intersection(dp.index)
    t, p = dt.loc[idx], dp.loc[idx]
    rt, rp = t["r_atr"].to_numpy(), p["r_atr"].to_numpy()
    op, h, l, c = t["open"].to_numpy(), t["high"].to_numpy(), t["low"].to_numpy(), t["close"].to_numpy()
    a, sp, days = t["atr"].to_numpy(), t["sp"].to_numpy(), t.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(target in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"STR_{target}_{partner}", 504, "backtester", STARTING_EQ), eng)
    i, n = 25, len(t)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0:
            if rt[i] <= th_t and rp[i] <= th_p:
                ei = i + 1
                entry = float(op[ei])
                sl_px = entry - 2.5 * float(a[i])
                xi, xp, rsn = min(n - 1, ei + hold_d), float(c[min(n - 1, ei + hold_d)]), f"t{hold_d}d"
                for k in range(ei, xi + 1):
                    hit = eng.resolve_bar_exit(1, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None:
                        xp, xi, rsn = hit[0], k, hit[1]
                        break
                ds = days[ei].strftime("%Y-%m-%d")
                if pm.request_signal_slot(target, ds):
                    lots, ru, er_r = pm.calculate_position_size(target, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(target, ds, eng.execute_trade(target, 1, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, target), _sp(sp, xi, target), risk_usd_override=ru), er_r, ru)
                    i = xi + 1
                    continue
        i += 1
    return pm.trades


def r_tom_p(sym: str, cm: float, db: int = 1, da: int = 3) -> list:
    d1 = _d1(sym)
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    a, sp, days = d1["atr"].to_numpy(), d1["sp"].to_numpy(), d1.index
    ym = days.tz_localize(None).to_period("M")
    is_eom = np.zeros(len(days), dtype=bool)
    for k in range(len(days) - 1):
        if ym[k] != ym[k + 1]:
            is_eom[k] = True
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"TOM_{sym}", 505, "backtester", STARTING_EQ), eng)
    for idx in range(len(days)):
        if is_eom[idx]:
            ei = max(0, idx - db + 1)
            xi = min(len(days) - 1, idx + da)
            if ei >= xi or days[ei] < DEV_START or days[ei] >= DEV_END or not np.isfinite(a[ei]) or a[ei] <= 0:
                continue
            entry = float(op[ei])
            sl_px = entry - 3.0 * float(a[ei])
            xp, xk, rsn = float(c[xi]), xi, "tom_x"
            for k in range(ei, xi + 1):
                hit = eng.resolve_bar_exit(1, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                if hit is not None:
                    xp, xk, rsn = hit[0], k, hit[1]
                    break
            ds = days[ei].strftime("%Y-%m-%d")
            if pm.request_signal_slot(sym, ds):
                lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, 1, entry, xp, lots, days[ei], days[xk], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xk, sym), risk_usd_override=ru), er_r, ru)
    return pm.trades


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    print("\n=== 1. STRICTLY CAUSAL M15 CRABEL (ZERO D1 LOOKAHEAD, 2018-2021 DEV, 2x COSTS!) ===", flush=True)
    ccr_res = []
    for kind in ("id", "nr7", "nr4", "stretch"):
        for sym in MKTS:
            for hd in ((1, 3) if kind in ("id", "nr7") else (1,)):
                t1 = _clip(r_causal_crabel_m15(sym, 1.0, kind, hd, 0.8), DEV_START, DEV_END, True)
                t2 = _clip(r_causal_crabel_m15(sym, 2.0, kind, hd, 0.8), DEV_START, DEV_END, True)
                s = _stats(t1, t2)
                s["name"] = f"CCR_{kind}_{hd}d_{sym}"
                ccr_res.append(s)
                if s["pf2"] >= 1.05:
                    _prt(s["name"], s)
    print(f"  (Causal Crabel winners PF2>=1.15, H1/H2>0: {sum(1 for x in ccr_res if x['pf2']>=1.15 and x['h1']>0 and x['h2']>0)} / {len(ccr_res)})")

    print("\n=== 2. PLATEAU: IBS_LS ON EURUSD (ma & th sweep) + ALL MKTS @ sym SMA200 ===", flush=True)
    ibs_p = []
    for ma_len in (None, 50, 100, 200):
        for th in (0.15, 0.20, 0.25):
            t1 = _clip(r_ibs("EURUSD", 1.0, ma_len, th), DEV_START, DEV_END, True)
            t2 = _clip(r_ibs("EURUSD", 2.0, ma_len, th), DEV_START, DEV_END, True)
            s = _stats(t1, t2); s["name"] = f"IBS_EU_ma{ma_len}_th{th}"
            ibs_p.append(s); _prt(s["name"], s)
    for sym in MKTS:
        if sym == "EURUSD":
            continue
        t1 = _clip(r_ibs(sym, 1.0, 200, 0.20), DEV_START, DEV_END, True)
        t2 = _clip(r_ibs(sym, 2.0, 200, 0.20), DEV_START, DEV_END, True)
        s = _stats(t1, t2); s["name"] = f"IBS_s200_{sym}"
        if s["pf2"] >= 1.00:
            _prt(s["name"], s)

    print("\n=== 3. PLATEAU: D1 ATRBO (BRENTCMDUSD & XAUUSD & US100) ===", flush=True)
    atrbo_p = []
    for sym in ("BRENTCMDUSD", "XAUUSD", "US100"):
        for k_a in (1.0, 1.25, 1.50):
            for hd in (7, 10, 14):
                t1 = _clip(r_atrbo(sym, 1.0, k_a, hd), DEV_START, DEV_END, True)
                t2 = _clip(r_atrbo(sym, 2.0, k_a, hd), DEV_START, DEV_END, True)
                s = _stats(t1, t2); s["name"] = f"ATRBO_{sym[:5]}_k{k_a}_h{hd}"
                atrbo_p.append(s)
                if s["pf2"] >= 1.10 or k_a == 1.25:
                    _prt(s["name"], s)

    print("\n=== 4. PLATEAU: CROSS-ASSET STRESS REVERSAL (US100 + USDJPY/BRENT) ===", flush=True)
    str_p = []
    for ptn in ("USDJPY", "BRENTCMDUSD"):
        for th_t, th_p in ((-0.60, -0.40), (-0.75, -0.50), (-0.90, -0.60)):
            for hd in (3, 5, 7):
                t1 = _clip(r_stress2("US100", ptn, 1.0, th_t, th_p, hd), DEV_START, DEV_END, True)
                t2 = _clip(r_stress2("US100", ptn, 2.0, th_t, th_p, hd), DEV_START, DEV_END, True)
                s = _stats(t1, t2); s["name"] = f"STR_US1_{ptn[:2]}_{th_t}_{hd}d"
                str_p.append(s); _prt(s["name"], s)

    print("\n=== 5. PLATEAU: TURN-OF-MONTH (XAUUSD, US100, US30) ===", flush=True)
    tom_p = []
    for sym in ("XAUUSD", "US100", "US30"):
        for db, da in ((1, 2), (1, 3), (2, 3), (2, 4)):
            t1 = _clip(r_tom_p(sym, 1.0, db, da), DEV_START, DEV_END, True)
            t2 = _clip(r_tom_p(sym, 2.0, db, da), DEV_START, DEV_END, True)
            s = _stats(t1, t2); s["name"] = f"TOM_{sym}_{db}_{da}"
            tom_p.append(s)
            if s["pf2"] >= 1.05 or sym == "XAUUSD":
                _prt(s["name"], s)

    OUT_JSON.write_text(json.dumps({"causal_crabel": ccr_res, "ibs_plateau": ibs_p, "atrbo_plateau": atrbo_p, "stress_plateau": str_p, "tom_plateau": tom_p}, indent=2))
    print(f"\nSAVED: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

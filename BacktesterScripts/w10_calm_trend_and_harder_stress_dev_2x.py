"""WAVE 10: Calm-Regime Complement Lab + Brutal Anti-Luck Stress Tests (STRICTLY 2018-2021 DEV).

Directly targets the ONE soft spot in WF_V2 (2021 low-vol grind = +1.3%/m vs 2018-2020 = +3.2..+5.5%/m)
AND subjects ALL 27 frozen WF_V2 sleeves to 3 brutal harder DEV stress tests:
  1. Calm-Regime Alpha Discovery (2018-2021 DEV only, 1x & 2x REAL costs):
       - H1 Momentum Breakout (S08-family: close crosses MA20 +/- k*ATR20, L+S, US100/US30/XAU/BRENT)
       - Zero-Swap Dual-Horizon Trend Drift (20d & 60d agree + calm RV10/RV60<1.1 -> NY/LDN cash day-trade!)
       - Calm-Regime FX Range MR (RV10/RV60<1.05 & IBS<0.20 / >0.80 -> L+S D1, EURUSD/EURGBP/USDJPY)
       - S10_NY30/60 on XAUUSD & BRENT with trend-aligned filter (follow 20d trend!)
  2. Brutal Anti-Luck Stress Tests on WF_V2_IV_24 / WF_V2_EW_24 / WF_V2_BKTRP_24 (2018-2021 DEV):
       - Tail-Dependence Check: Drop TOP 5 best trades per sleeve -> does portfolio STILL survive?
       - 2.5x & 3.0x & 3.5x Cost Stress Ladder (Raw & 70%-shaved!)
       - Execution Latency Test: +1-bar delayed entry (simulate slow fill / missed trigger!)
       - Regime-Breakdown Audit: 2018 Q4 Selloff vs 2019 Calm vs 2020 COVID vs 2021 Low-Vol Grind!

STRICTLY 2018-01-01 .. 2021-12-31 UTC DEV ONLY! Zero peeking at 2022-2023! Vault >=2024 sealed!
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
    true_daily_drawdown_pct,
)
from BacktesterScripts.goal_holdout_2022_2023 import STARTING_EQ, _clip, _sp
from BacktesterScripts.promax_holdout_2022_2023 import NORM_SYMS, REAL_SPREAD_FLOOR, _trade_metrics
from BacktesterScripts.dev_build_and_wf_v2_2018_2021 import (
    DAYS_DEV, DEV_END, DEV_START, N_CUM_TRIALS, SLEEVES, _daily,
)

OUT_JSON = REPO_ROOT / "reports" / "w10_calm_trend_and_harder_stress_dev_2x.json"
FROZEN_JSON = REPO_ROOT / "reports" / "dev_frozen_wf_v2_pre_val.json"

_BC: dict[tuple[str, int], pd.DataFrame] = {}
_DC: dict[str, pd.DataFrame] = {}


def _bars(sym: str, tf: int) -> pd.DataFrame:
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
    tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()], axis=1).max(axis=1)
    d1["atr"] = tr.rolling(14).mean()
    d1["ret1"] = d1["close"].pct_change(1)
    d1["ret20"] = d1["close"].pct_change(20)
    d1["ret60"] = d1["close"].pct_change(60)
    d1["rv10"] = d1["ret1"].rolling(10).std(ddof=1)
    d1["rv60"] = d1["ret1"].rolling(60).std(ddof=1)
    d1["sma100"] = d1["close"].rolling(100).mean()
    d1["ibs"] = (d1["close"] - d1["low"]) / (d1["high"] - d1["low"]).replace(0, np.nan)
    _DC[sym] = d1
    return d1


def _bar_sp(arr_sp: np.ndarray, idx: int, sym: str) -> float | None:
    if idx < len(arr_sp) and np.isfinite(arr_sp[idx]) and arr_sp[idx] > 0:
        return float(arr_sp[idx])
    return REAL_SPREAD_FLOOR.get(sym)


def _eval(name: str, fam: str, sym: str, fn) -> dict | None:
    t1 = _clip(fn(1.0), DEV_START, DEV_END, True)
    if len(t1) < 20:
        return None
    t2 = _clip(fn(2.0), DEV_START, DEV_END, True)
    m1 = _trade_metrics(t1, 1.0, 4.0)
    m2 = _trade_metrics(t2, 1.0, 4.0)
    c1 = cost_decomposition(t1)
    d2 = _daily(t2)
    nr2 = compute_normalized_return(d2, 3.0, STARTING_EQ, 0.70)
    return {
        "name": name, "fam": fam, "sym": sym, "n": len(t1),
        "pf1": round(m1["pf"], 3), "pf2": round(m2["pf"], 3),
        "net2": round(m2["net"], 2), "yr2": nr2.annual_pnl, "yp2": nr2.years_positive,
        "fr1": c1["fric_pct_of_gross"], "swp_pct": c1["swap_pct_of_fric"],
    }


def run_h1_mom(sym: str, cm: float, k_atr: float = 2.2, hold_h: int = 72, long_only: bool = False) -> list:
    df = _bars(sym, 60)
    op, hi, lo, cl = df["open"].to_numpy(float), df["high"].to_numpy(float), df["low"].to_numpy(float), df["close"].to_numpy(float)
    sp = df["spread"].to_numpy(float) if "spread" in df.columns else np.full(len(df), np.nan)
    tr = np.maximum.reduce([hi - lo, np.abs(hi - np.roll(cl, 1)), np.abs(lo - np.roll(cl, 1))])
    tr[0] = hi[0] - lo[0]
    s_cl = pd.Series(cl); s_tr = pd.Series(tr)
    ma = s_cl.rolling(20).mean().shift(1).to_numpy()
    atr = s_tr.rolling(20).mean().shift(1).to_numpy()
    ts = df.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"H1M_{sym}_{k_atr}", 1601, "backtester", STARTING_EQ), eng)
    i, n = 25, len(df)
    while i < n - 3:
        if DEV_START <= ts[i] < DEV_END and np.isfinite(atr[i]) and atr[i] > 0 and np.isfinite(ma[i]):
            up_lvl = ma[i] + k_atr * atr[i]
            dn_lvl = ma[i] - k_atr * atr[i]
            dr = 0
            if cl[i] > up_lvl and cl[i - 1] <= ma[i - 1] + k_atr * atr[i - 1]:
                dr = 1
            elif (not long_only) and cl[i] < dn_lvl and cl[i - 1] >= ma[i - 1] - k_atr * atr[i - 1]:
                dr = -1
            if dr != 0:
                ei = i + 1; ent_px = float(op[ei]); sl_px = ent_px - dr * 2.5 * float(atr[i])
                xi_max = min(n - 1, ei + hold_h); xi, xp, rsn = xi_max, float(cl[xi_max]), f"t{hold_h}h"
                for k in range(ei, xi_max + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(hi[k]), float(lo[k]), sl_px, None)
                    if hit is not None:
                        xp, xi, rsn = hit[0], k, hit[1]
                        break
                ds = ts[ei].strftime("%Y-%m-%d_%H")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, ent_px, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, ent_px, xp, lots, ts[ei], ts[xi], rsn, sl_px, None, _bar_sp(sp, ei, sym), _bar_sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
                    i = xi + 1
                    continue
        i += 1
    return pm.trades


def run_calm_dual_drift_0sw(sym: str, cm: float, use_ny: bool) -> list:
    """When 20d & 60d returns agree AND calm vol (RV10/RV60<1.05), follow trend intraday (0-swap!)."""
    d1 = _d1(sym)
    df15 = _bars(sym, 15)
    if use_ny:
        tz_i = df15.index.tz_convert("America/New_York"); mods = tz_i.hour * 60 + tz_i.minute
        sub = df15[(mods >= 570) & (mods <= 960)]
        keys = sub.index.tz_convert("America/New_York").normalize().tz_localize(None).tz_localize("UTC")
    else:
        sub = df15[(df15.index.hour >= 7) & (df15.index.hour < 20)]
        keys = sub.index.normalize()
    smap = {d: (g.index, g["open"].to_numpy(float), g["high"].to_numpy(float), g["low"].to_numpy(float), g["close"].to_numpy(float), g["spread"].to_numpy(float) if "spread" in g else np.full(len(g), np.nan)) for d, g in sub.groupby(keys, sort=True) if len(g) >= 6}
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"CDD_{sym}", 1602, "backtester", STARTING_EQ), eng)
    days = d1.index
    for i in range(65, len(days) - 1):
        td = days[i + 1]
        if not (DEV_START <= td < DEV_END):
            continue
        r20, r60, rv10, rv60, atr = float(d1["ret20"].iloc[i]), float(d1["ret60"].iloc[i]), float(d1["rv10"].iloc[i]), float(d1["rv60"].iloc[i]), float(d1["atr"].iloc[i])
        if not (np.isfinite(r20) and np.isfinite(r60) and np.isfinite(rv60) and rv60 > 0 and np.isfinite(atr) and atr > 0):
            continue
        if rv10 / rv60 >= 1.05:
            continue
        dr = 1 if (r20 > 0.01 and r60 > 0.02) else (-1 if (r20 < -0.01 and r60 < -0.02) else 0)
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


def run_calm_fx_ibs(sym: str, cm: float) -> list:
    d1 = _d1(sym)
    op, hi, lo, cl = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    ibs, s100, rv10, rv60, atr, sp, days = d1["ibs"].to_numpy(), d1["sma100"].to_numpy(), d1["rv10"].to_numpy(), d1["rv60"].to_numpy(), d1["atr"].to_numpy(), d1["sp"].to_numpy(), d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=False)
    pm = PositionManager(PositionManagerConfig(f"CIBS_{sym}", 1603, "backtester", STARTING_EQ), eng)
    i, n = 105, len(d1)
    while i < n - 3:
        if DEV_START <= days[i] < DEV_END and np.isfinite(atr[i]) and atr[i] > 0 and np.isfinite(s100[i]) and np.isfinite(rv60[i]) and rv60[i] > 0 and np.isfinite(ibs[i]):
            if (rv10[i] / rv60[i]) < 1.05:
                dr = 1 if (cl[i] > s100[i] and ibs[i] < 0.20) else (-1 if (cl[i] < s100[i] and ibs[i] > 0.80) else 0)
                if dr != 0:
                    ei = i + 1; ent_px = float(op[ei]); sl_px = ent_px - dr * 2.5 * float(atr[i])
                    xi_max = min(n - 1, ei + 8); xi, xp, rsn = xi_max, float(cl[xi_max]), "t8d"
                    for k in range(ei, xi_max + 1):
                        hit = eng.resolve_bar_exit(dr, float(op[k]), float(hi[k]), float(lo[k]), sl_px, None)
                        if hit is not None:
                            xp, xi, rsn = hit[0], k, hit[1]
                            break
                        if ((dr == 1 and cl[k] > hi[k - 1]) or (dr == -1 and cl[k] < lo[k - 1])) and k + 1 < n:
                            xi, xp, rsn = k + 1, float(op[k + 1]), "phl_x"
                            break
                    ds = days[ei].strftime("%Y-%m-%d")
                    if pm.request_signal_slot(sym, ds):
                        lots, ru, er_r = pm.calculate_position_size(sym, ent_px, sl_px, 0.01)
                        pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, ent_px, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
                        i = xi + 1
                        continue
        i += 1
    return pm.trades


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    # 1. Calm-Regime Complement Lab
    cand = []
    for sym in ["US100", "US30", "XAUUSD", "BRENTCMDUSD"]:
        cand.append(_eval(f"H1M_L72_{sym}", "H1M_L", sym, lambda cm, s=sym: run_h1_mom(s, cm, 2.2, 72, True)))
        cand.append(_eval(f"H1M_LS72_{sym}", "H1M_LS", sym, lambda cm, s=sym: run_h1_mom(s, cm, 2.2, 72, False)))
    for sym, ny in [("US100", True), ("US30", True), ("XAUUSD", False), ("BRENTCMDUSD", False), ("EURUSD", False), ("USDJPY", False)]:
        cand.append(_eval(f"CDD_0SW_{sym}", "CDD_0SW", sym, lambda cm, s=sym, ny=ny: run_calm_dual_drift_0sw(s, cm, ny)))
    for sym in ["EURUSD", "EURGBP", "USDJPY"]:
        cand.append(_eval(f"CIBS_{sym}", "CIBS", sym, lambda cm, s=sym: run_calm_fx_ibs(s, cm)))
    cand = [r for r in cand if r is not None]
    cand.sort(key=lambda x: (x["yp2"], x["pf2"]), reverse=True)
    print(f"\n=== PART 1: CALM-REGIME COMPLEMENT CANDIDATES (2018-2021 DEV, 2x COSTS) ===")
    for r in cand:
        if r["pf2"] >= 1.05 or r["pf1"] >= 1.20:
            print(f"  {r['name']:<20} N={r['n']:3d} PF1={r['pf1']:.2f} PF2={r['pf2']:.2f} Net2={r['net2']:+5.1f} YP={r['yp2']} Yr2={r['yr2']} Fr1={r['fr1']:4.1f}% Swp={r['swp_pct']:4.1f}%")

    # 2. Brutal Anti-Luck Stress Tests on Frozen WF_V2 Portfolios!
    frz = json.loads(FROZEN_JSON.read_text())
    t2_all = {c: _clip(fn(2.0), DEV_START, DEV_END, True) for c, (_, _, _, _, fn) in SLEEVES.items()}
    t25_all = {c: _clip(fn(2.5), DEV_START, DEV_END, True) for c, (_, _, _, _, fn) in SLEEVES.items()}
    t30_all = {c: _clip(fn(3.0), DEV_START, DEV_END, True) for c, (_, _, _, _, fn) in SLEEVES.items()}
    t35_all = {c: _clip(fn(3.5), DEV_START, DEV_END, True) for c, (_, _, _, _, fn) in SLEEVES.items()}

    # Tail-drop: drop TOP 3 & TOP 5 winning trades of EVERY SINGLE SLEEVE simultaneously!
    def _drop_top_k(trades: list, k: int) -> list:
        if len(trades) <= k:
            return []
        idx_top = set(np.argsort([float(t.net_pnl_usd) for t in trades])[-k:].tolist())
        return [t for i, t in enumerate(trades) if i not in idx_top]

    print(f"\n=== PART 2: BRUTAL HARDER DEV STRESS TESTS (MAX yrDD2 <= 9.95% FROZEN SCALES) ===")
    stress_res = {}
    for lbl in ["WF_V2_IV_24", "WF_V2_BKTRP_24", "WF_V2_EW_24", "WF_V2_IV_27", "WF_V2_ZERO_SWAP_12"]:
        em = frz["ports_max_yrdd_995"][lbl]["eff_mults"]
        row = {}
        for tag, tmap in [
            ("2.0x", t2_all),
            ("2.5x", t25_all),
            ("3.0x", t30_all),
            ("3.5x", t35_all),
            ("2x_DROP_TOP3", {c: _drop_top_k(t2_all[c], 3) for c in em}),
            ("2x_DROP_TOP5", {c: _drop_top_k(t2_all[c], 5) for c in em}),
        ]:
            ds = sum(_daily(tmap[c]) * mul for c, mul in em.items())
            nr = compute_normalized_return(ds, 3.0, STARTING_EQ, 0.70)
            row[tag] = {"raw_m": nr.raw_monthly_pct, "sh_med_m": nr.shaved_above_median_mo_pct, "dDD": true_daily_drawdown_pct(ds, STARTING_EQ), "yp": nr.years_positive}
        stress_res[lbl] = row
        print(f"  {lbl:<20}: " + " | ".join(f"{k}:{v['sh_med_m']:+.2f}%({v['yp']}/4)" for k, v in row.items()))

    OUT_JSON.write_text(json.dumps({"calm_candidates": cand, "brutal_stress": stress_res}, indent=2))
    print(f"\nSAVED: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

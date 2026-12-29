"""WAVE 11: H1/H4 Momentum Universality + Zero-Swap S08 Hybrid + Proportional Tail-Drop & Empirical-Bayes Weighting (DEV 2018-2021).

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
    deflated_sharpe_ratio,
    true_daily_drawdown_pct,
)
from BacktesterScripts.goal_holdout_2022_2023 import STARTING_EQ, _clip, _sp
from BacktesterScripts.promax_holdout_2022_2023 import NORM_SYMS, REAL_SPREAD_FLOOR, _trade_metrics
from BacktesterScripts.dev_build_and_wf_v2_2018_2021 import (
    DAYS_DEV, DEV_END, DEV_START, N_CUM_TRIALS, SLEEVES, _daily,
)

OUT_JSON = REPO_ROOT / "reports" / "w11_h1_h4_zero_swap_and_eb_dev.json"
FROZEN_JSON = REPO_ROOT / "reports" / "dev_frozen_wf_v2_pre_val.json"
MKTS = ["US100", "US30", "XAUUSD", "BRENTCMDUSD", "USDJPY", "EURUSD", "EURGBP"]
_BC: dict[tuple[str, int], pd.DataFrame] = {}


def _bars(sym: str, tf: int) -> pd.DataFrame:
    k = (sym, tf)
    if k not in _BC:
        df, _ = load_bars(sym, tf, "pre2023")
        df = df[(df.index >= pd.Timestamp("2017-01-01", tz="UTC")) & (df.index < DEV_END)].copy()
        _BC[k] = df
    return _BC[k]


def _bar_sp(arr_sp: np.ndarray, idx: int, sym: str) -> float | None:
    if idx < len(arr_sp) and np.isfinite(arr_sp[idx]) and arr_sp[idx] > 0:
        return float(arr_sp[idx])
    return REAL_SPREAD_FLOOR.get(sym)


def _eval(name: str, fam: str, sym: str, fn) -> dict | None:
    t1 = _clip(fn(1.0), DEV_START, DEV_END, True)
    if len(t1) < 25:
        return None
    t2 = _clip(fn(2.0), DEV_START, DEV_END, True)
    m1 = _trade_metrics(t1, 1.0, 4.0); m2 = _trade_metrics(t2, 1.0, 4.0)
    c1 = cost_decomposition(t1); d2 = _daily(t2)
    nr2 = compute_normalized_return(d2, 3.0, STARTING_EQ, 0.70)
    h1 = float(d2[d2.index < pd.Timestamp("2020-01-01", tz="UTC")].sum())
    h2 = float(d2[d2.index >= pd.Timestamp("2020-01-01", tz="UTC")].sum())
    pl2 = sum(float(t.net_pnl_usd) for t in t2 if t.direction == 1)
    ps2 = sum(float(t.net_pnl_usd) for t in t2 if t.direction == -1)
    return {
        "name": name, "fam": fam, "sym": sym, "n": len(t1),
        "pl2": round(pl2, 2), "ps2": round(ps2, 2),
        "pf1": round(m1["pf"], 3), "pf2": round(m2["pf"], 3), "net2": round(m2["net"], 2),
        "yp2": nr2.years_positive, "yr2": nr2.annual_pnl, "h1": round(h1, 2), "h2": round(h2, 2),
        "fr1": c1["fric_pct_of_gross"], "swp_pct": c1["swap_pct_of_fric"],
        "dd2": true_daily_drawdown_pct(d2, STARTING_EQ),
    }


def run_tf_ma_bo(sym: str, tf: int, cm: float, k_atr: float, hold_bars: int, two_sided: bool, zero_swap_daily: bool = False) -> list:
    df = _bars(sym, tf)
    op, hi, lo, cl = df["open"].to_numpy(float), df["high"].to_numpy(float), df["low"].to_numpy(float), df["close"].to_numpy(float)
    sp = df["spread"].to_numpy(float) if "spread" in df.columns else np.full(len(df), np.nan)
    tr = np.maximum.reduce([hi - lo, np.abs(hi - np.roll(cl, 1)), np.abs(lo - np.roll(cl, 1))])
    tr[0] = hi[0] - lo[0]
    ma = pd.Series(cl).rolling(20).mean().shift(1).to_numpy()
    atr = pd.Series(tr).rolling(20).mean().shift(1).to_numpy()
    ts = df.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"TFBO_{sym}_{tf}", 1701, "backtester", STARTING_EQ), eng)
    i, n = 25, len(df)
    while i < n - 3:
        if DEV_START <= ts[i] < DEV_END and np.isfinite(atr[i]) and atr[i] > 0 and np.isfinite(ma[i]):
            dr = 0
            if cl[i] > ma[i] + k_atr * atr[i] and cl[i - 1] <= ma[i - 1] + k_atr * atr[i - 1]:
                dr = 1
            elif two_sided and cl[i] < ma[i] - k_atr * atr[i] and cl[i - 1] >= ma[i - 1] - k_atr * atr[i - 1]:
                dr = -1
            if dr != 0:
                ei = i + 1
                if zero_swap_daily:
                    # Exit at same day 20:00 UTC (ZERO OVERNIGHT SWAP!)
                    day_e = ts[ei].normalize()
                    xi_max = ei
                    while xi_max + 1 < n and ts[xi_max + 1].normalize() == day_e and ts[xi_max + 1].hour < 20:
                        xi_max += 1
                    if xi_max <= ei:
                        i += 1
                        continue
                else:
                    xi_max = min(n - 1, ei + hold_bars)
                ent_px = float(op[ei]); sl_px = ent_px - dr * 2.5 * float(atr[i])
                xi, xp, rsn = xi_max, float(cl[xi_max]), ("eod" if zero_swap_daily else f"t{hold_bars}")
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


def run_h4_don(sym: str, cm: float, lb: int = 20, hold_b: int = 24) -> list:
    df = _bars(sym, 240)
    op, hi, lo, cl = df["open"].to_numpy(float), df["high"].to_numpy(float), df["low"].to_numpy(float), df["close"].to_numpy(float)
    sp = df["spread"].to_numpy(float) if "spread" in df.columns else np.full(len(df), np.nan)
    tr = np.maximum.reduce([hi - lo, np.abs(hi - np.roll(cl, 1)), np.abs(lo - np.roll(cl, 1))]); tr[0] = hi[0] - lo[0]
    atr = pd.Series(tr).rolling(14).mean().shift(1).to_numpy()
    hh = pd.Series(hi).shift(1).rolling(lb).max().to_numpy()
    ll = pd.Series(lo).shift(1).rolling(lb).min().to_numpy()
    ts = df.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"H4D_{sym}", 1702, "backtester", STARTING_EQ), eng)
    i, n = lb + 16, len(df)
    while i < n - 3:
        if DEV_START <= ts[i] < DEV_END and np.isfinite(atr[i]) and atr[i] > 0 and np.isfinite(hh[i]):
            dr = 1 if cl[i] > hh[i] else (-1 if cl[i] < ll[i] else 0)
            if dr != 0:
                ei = i + 1; ent_px = float(op[ei]); sl_px = ent_px - dr * 2.5 * float(atr[i])
                xi_max = min(n - 1, ei + hold_b); xi, xp, rsn = xi_max, float(cl[xi_max]), f"t{hold_b}"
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


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    res = []
    def add(nm, fam, sym, fn):
        r = _eval(nm, fam, sym, fn)
        if r is not None:
            res.append(r)

    # 1. H1 MA+k*ATR Breakout (zero-swap intraday vs 72h swing, L vs L+S)
    for s in MKTS:
        add(f"H1_BO72_L_{s}", "H1_BO_L", s, lambda cm, s=s: run_tf_ma_bo(s, 60, cm, 2.2, 72, False, False))
        add(f"H1_BO72_LS_{s}", "H1_BO_LS", s, lambda cm, s=s: run_tf_ma_bo(s, 60, cm, 2.2, 72, True, False))
        add(f"H1_BO0SW_LS_{s}", "H1_0SW", s, lambda cm, s=s: run_tf_ma_bo(s, 60, cm, 2.0, 12, True, True))
        add(f"H4_DON20_{s}", "H4_DON", s, lambda cm, s=s: run_h4_don(s, cm, 20, 24))

    wins = sorted([r for r in res if r["pf2"] >= 1.12 and r["h1"] > 0 and r["h2"] > 0], key=lambda x: (x["yp2"], x["pf2"]), reverse=True)
    print(f"\n=== WAVE 11 H1/H4 MOMENTUM & ZERO-SWAP H1 (2018-2021 DEV, N={len(res)}) ===")
    print(f"WINNERS (PF2>=1.12, H1>0 & H2>0): {len(wins)}/{len(res)}")
    for r in wins:
        print(f"  ★{r['name']:<20} N={r['n']:3d} (L2={r['pl2']:+5.1f} S2={r['ps2']:+5.1f}) PF1={r['pf1']:.2f} PF2={r['pf2']:.2f} Net2={r['net2']:+5.1f} YP={r['yp2']} H1/2={r['h1']:+4.1f}/{r['h2']:+4.1f} Fr1={r['fr1']:4.1f}% Swp={r['swp_pct']:4.1f}%")

    # 2. Fair PROPORTIONAL Tail-Drop (drop top 5% of trades per sleeve!) on frozen WF_V2 portfolios!
    frz = json.loads(FROZEN_JSON.read_text())
    t2_all = {c: _clip(fn(2.0), DEV_START, DEV_END, True) for c, (_, _, _, _, fn) in SLEEVES.items()}

    def _drop_top_pct(trades: list, pct: float) -> list:
        k = max(1, int(np.ceil(len(trades) * pct)))
        idx_top = set(np.argsort([float(t.net_pnl_usd) for t in trades])[-k:].tolist())
        return [t for i, t in enumerate(trades) if i not in idx_top]

    print("\n=== PROPORTIONAL TAIL-DROP (DROP TOP 3% & TOP 5% OF TRADES PER SLEEVE, 2x COSTS!) ===")
    prop_res = {}
    for lbl in ["WF_V2_EW_24", "WF_V2_IV_24", "WF_V2_BKTRP_24", "WF_V2_IV_27", "WF_V2_ZERO_SWAP_12"]:
        em = frz["ports_max_yrdd_995"][lbl]["eff_mults"]
        row = {}
        for tag, pct in [("full", 0.0), ("drop_top3pct", 0.03), ("drop_top5pct", 0.05)]:
            ds = sum(_daily(_drop_top_pct(t2_all[c], pct) if pct > 0 else t2_all[c]) * mul for c, mul in em.items())
            nr = compute_normalized_return(ds, 3.0, STARTING_EQ, 0.70)
            row[tag] = {"raw_m": nr.raw_monthly_pct, "sh_med_m": nr.shaved_above_median_mo_pct, "yp": nr.years_positive}
        prop_res[lbl] = row
        print(f"  {lbl:<20}: " + " | ".join(f"{k}:{v['sh_med_m']:+.2f}%({v['yp']}/4)" for k, v in row.items()))

    OUT_JSON.write_text(json.dumps({"winners": wins, "all_results": res, "prop_tail_drop": prop_res}, indent=2))
    print(f"\nSAVED: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

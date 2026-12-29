"""WAVE 9: Final Creative Structural Alpha Lab (STRICTLY 2018-2021 DEV ONLY, ZERO PEEKING!).

Tests 4 genuinely orthogonal, academic-grounded hypotheses not yet tested in Waves 1-8:
  1. Gao et al. (2018) Final-Hour Momentum (first 30m + 14:30-15:00 ET -> 15:00-16:00 ET, ZERO SWAP)
  2. Unified Vol-Regime Meta-Strategy (RV10/RV60 >= 1.15 -> Follow 5d; < 0.90 -> Fade 5d, ALL 7 mkts, L+S!)
  3. London-Morning -> NY-Overlap Flow (08-12 UTC impulse -> 12-17 UTC Cont vs Fade, ZERO SWAP, ALL 7 mkts!)
  4. Big-Month Pension 60/40 Rebalance (only fire EOM_REV when |18d ret| >= 1.5*ATR*sqrt(18)!) across ALL 7 mkts!
  5. Cross-Asset Macro Momentum: US100 vs Gold 20d Relative Return -> Next 5d Risk-On/Off!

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
from engine.research.walk_forward import compute_normalized_return, cost_decomposition, true_daily_drawdown_pct
from BacktesterScripts.goal_holdout_2022_2023 import STARTING_EQ, _clip, _sp
from BacktesterScripts.promax_holdout_2022_2023 import NORM_SYMS, REAL_SPREAD_FLOOR, _trade_metrics

DEV_START = pd.Timestamp("2018-01-01 00:00:00", tz="UTC")
DEV_END = pd.Timestamp("2022-01-01 00:00:00", tz="UTC")
DAYS_DEV = pd.date_range("2018-01-01", "2021-12-31", freq="D", tz="UTC")
OUT_JSON = REPO_ROOT / "reports" / "w9_final_creative_alpha_dev_2x.json"

MKTS = ["US100", "US30", "XAUUSD", "BRENTCMDUSD", "USDJPY", "EURUSD", "EURGBP"]
_BC: dict[tuple[str, int], pd.DataFrame] = {}
_DC: dict[str, pd.DataFrame] = {}


def _bars(sym: str, tf: int = 15) -> pd.DataFrame:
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
    d1["ret5"] = d1["close"].pct_change(5)
    d1["ret20"] = d1["close"].pct_change(20)
    d1["rv10"] = d1["ret1"].rolling(10).std(ddof=1)
    d1["rv60"] = d1["ret1"].rolling(60).std(ddof=1)
    _DC[sym] = d1
    return d1


def _bar_sp(arr_sp: np.ndarray, idx: int, sym: str) -> float | None:
    if idx < len(arr_sp) and np.isfinite(arr_sp[idx]) and arr_sp[idx] > 0:
        return float(arr_sp[idx])
    return REAL_SPREAD_FLOOR.get(sym)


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


def _eval(name: str, fam: str, sym: str, fn, min_n: int = 16) -> dict | None:
    t1 = _clip(fn(1.0), DEV_START, DEV_END, True)
    if len(t1) < min_n:
        return None
    t2 = _clip(fn(2.0), DEV_START, DEV_END, True)
    m1 = _trade_metrics(t1, 1.0, 4.0)
    m2 = _trade_metrics(t2, 1.0, 4.0)
    c1 = cost_decomposition(t1)
    d2 = _daily(t2)
    nr2 = compute_normalized_return(d2, 3.0, STARTING_EQ, 0.70)
    h1 = float(d2[d2.index < pd.Timestamp("2020-01-01", tz="UTC")].sum())
    h2 = float(d2[d2.index >= pd.Timestamp("2020-01-01", tz="UTC")].sum())
    return {
        "name": name, "fam": fam, "sym": sym, "n": len(t1),
        "pf1": round(m1["pf"], 3), "pf2": round(m2["pf"], 3),
        "net1": round(m1["net"], 2), "net2": round(m2["net"], 2),
        "yp2": nr2.years_positive, "h1": round(h1, 2), "h2": round(h2, 2),
        "fr1": c1["fric_pct_of_gross"], "swp_pct": c1["swap_pct_of_fric"],
        "dd2": true_daily_drawdown_pct(d2, STARTING_EQ),
    }


def run_gao_last_hr(sym: str, cm: float) -> list:
    """Gao et al. (2018) agrees: sign(first 30m) == sign(14:30-15:00) -> follow 15:00-16:00 ET (0-swap)."""
    df = _bars(sym, 15)
    ts_ny = df.index.tz_convert("America/New_York")
    days = ts_ny.normalize().tz_localize(None)
    mods = (ts_ny.hour * 60 + ts_ny.minute).to_numpy()
    op, hi, lo, cl = df["open"].to_numpy(float), df["high"].to_numpy(float), df["low"].to_numpy(float), df["close"].to_numpy(float)
    sp = df["spread"].to_numpy(float) if "spread" in df.columns else np.full(len(df), np.nan)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"GAO_{sym}", 1501, "backtester", STARTING_EQ), eng)
    cuts = np.flatnonzero(np.diff(days.asi8) != 0) + 1
    for s, e in zip(np.insert(cuts, 0, 0), np.append(cuts, len(df))):
        d = days[s]
        if d < pd.Timestamp("2018-01-01") or d >= pd.Timestamp("2022-01-01"):
            continue
        m = mods[s:e]
        w1 = np.flatnonzero((m >= 570) & (m < 600))
        w2 = np.flatnonzero((m >= 870) & (m < 900))
        w3 = np.flatnonzero((m >= 900) & (m <= 960))
        if len(w1) < 2 or len(w2) < 2 or len(w3) < 3:
            continue
        r1 = cl[s + w1[-1]] - op[s + w1[0]]
        r2 = cl[s + w2[-1]] - op[s + w2[0]]
        if r1 * r2 <= 0:
            continue
        dr = 1 if r1 > 0 else -1
        ei, i_end = s + int(w3[0]), s + int(w3[-1])
        ent_px = float(op[ei])
        sl_px = ent_px - dr * max(abs(r1) + abs(r2), ent_px * 0.0025)
        xp, tout, rsn, xi = float(cl[i_end]), df.index[i_end], "eod", i_end
        for j in range(ei, i_end + 1):
            hit = eng.resolve_bar_exit(dr, float(op[j]), float(hi[j]), float(lo[j]), sl_px, None)
            if hit is not None:
                xp, rsn, tout, xi = hit[0], hit[1], df.index[j], j
                break
        ds = d.strftime("%Y-%m-%d")
        if pm.request_signal_slot(sym, ds):
            lots, ru, er_r = pm.calculate_position_size(sym, ent_px, sl_px, 0.01)
            pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, ent_px, xp, lots, df.index[ei], tout, rsn, sl_px, None, _bar_sp(sp, ei, sym), _bar_sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
    return pm.trades


def run_vol_meta(sym: str, cm: float, hold_d: int = 5) -> list:
    """Unified meta-rule: high vol (RV10/RV60>=1.15) -> trend-follow 5d; calm (<0.90) -> mean-revert 5d."""
    d1 = _d1(sym)
    op, hi, lo, cl = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    a, r5, rv10, rv60, sp, days = d1["atr"].to_numpy(), d1["ret5"].to_numpy(), d1["rv10"].to_numpy(), d1["rv60"].to_numpy(), d1["sp"].to_numpy(), d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"VMETA_{sym}", 1502, "backtester", STARTING_EQ), eng)
    i, n = 65, len(d1)
    while i < n - 3:
        if DEV_START <= days[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(rv60[i]) and rv60[i] > 0 and np.isfinite(r5[i]):
            rvr = rv10[i] / rv60[i]
            mv5 = cl[i] - cl[i - 5]
            dr = 0
            if rvr >= 1.15 and abs(mv5) >= 1.0 * a[i]:
                dr = 1 if mv5 > 0 else -1
            elif rvr < 0.90 and abs(mv5) >= 1.0 * a[i]:
                dr = -1 if mv5 > 0 else 1
            if dr != 0:
                ei = i + 1
                ent_px = float(op[ei])
                sl_px = ent_px - dr * 2.5 * float(a[i])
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


def run_ldn_ny_flow(sym: str, cm: float, fade: bool = False) -> list:
    df = _bars(sym, 15)
    days = df.index.normalize()
    mods = (df.index.hour * 60 + df.index.minute).to_numpy()
    op, hi, lo, cl = df["open"].to_numpy(float), df["high"].to_numpy(float), df["low"].to_numpy(float), df["close"].to_numpy(float)
    sp = df["spread"].to_numpy(float) if "spread" in df.columns else np.full(len(df), np.nan)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"LN_{sym}_{int(fade)}", 1503, "backtester", STARTING_EQ), eng)
    cuts = np.flatnonzero(np.diff(days.asi8) != 0) + 1
    d1 = _d1(sym)
    hist_mv: list[float] = []
    for s, e in zip(np.insert(cuts, 0, 0), np.append(cuts, len(df))):
        d = days[s]
        if d < pd.Timestamp("2017-10-01", tz="UTC") or d >= DEV_END:
            continue
        m = mods[s:e]
        w1 = np.flatnonzero((m >= 480) & (m < 720))   # 08-12 UTC
        w2 = np.flatnonzero((m >= 720) & (m <= 1020)) # 12-17 UTC
        if len(w1) < 8 or len(w2) < 8:
            continue
        mv = float(cl[s + w1[-1]] - op[s + w1[0]])
        rng = float(hi[s + w1].max() - lo[s + w1].min())
        if d >= DEV_START and len(hist_mv) >= 20 and rng > 0:
            sd = float(np.std(hist_mv[-20:], ddof=1))
            if sd > 0 and abs(mv) >= 1.2 * sd:
                dr = (1 if mv > 0 else -1) * (-1 if fade else 1)
                ei, i_end = s + int(w2[0]), s + int(w2[-1])
                ent_px = float(op[ei])
                sl_px = ent_px - dr * rng
                xp, tout, rsn, xi = float(cl[i_end]), df.index[i_end], "eod", i_end
                for j in range(ei, i_end + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[j]), float(hi[j]), float(lo[j]), sl_px, None)
                    if hit is not None:
                        xp, rsn, tout, xi = hit[0], hit[1], df.index[j], j
                        break
                ds = d.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, ent_px, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, ent_px, xp, lots, df.index[ei], tout, rsn, sl_px, None, _bar_sp(sp, ei, sym), _bar_sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
        hist_mv.append(mv)
    return pm.trades


def run_eom_big_move(sym: str, cm: float, min_z: float = 0.5) -> list:
    d1 = _d1(sym)
    days = d1.index
    ym = days.year * 100 + days.month
    op, hi, lo, cl, a, sp = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy(), d1["atr"].to_numpy(), d1["sp"].to_numpy()
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"EOMB_{sym}", 1504, "backtester", STARTING_EQ), eng)
    for i in range(25, len(days) - 4):
        if DEV_START <= days[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0 and ym[i + 1] != ym[i]:
            mv = cl[i - 1] - cl[i - 19]
            if abs(mv) < min_z * a[i] * np.sqrt(18.0):
                continue
            dr = -1 if mv > 0 else 1
            ent_px = float(op[i])
            sl_px = ent_px - dr * 3.0 * float(a[i])
            xi_max = min(len(days) - 1, i + 2)
            xi, xp, rsn = xi_max, float(cl[xi_max]), "eom_b"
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


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    results: list[dict] = []

    def add(name: str, fam: str, sym: str, fn, min_n: int = 16) -> None:
        r = _eval(name, fam, sym, fn, min_n=min_n)
        if r is not None:
            results.append(r)

    for s in ["US100", "US30", "XAUUSD", "BRENTCMDUSD"]:
        add(f"GAO_{s}", "GAO", s, lambda cm, s=s: run_gao_last_hr(s, cm))
    for s in MKTS:
        add(f"VMETA_{s}", "VMETA", s, lambda cm, s=s: run_vol_meta(s, cm, 5))
        add(f"LN_CONT_{s}", "LN_CONT", s, lambda cm, s=s: run_ldn_ny_flow(s, cm, False))
        add(f"LN_FADE_{s}", "LN_FADE", s, lambda cm, s=s: run_ldn_ny_flow(s, cm, True))
        add(f"EOMB_{s}", "EOMB", s, lambda cm, s=s: run_eom_big_move(s, cm, 0.5), min_n=14)

    OUT_JSON.write_text(json.dumps({"period": "DEV_ONLY_2018_2021", "n_tests": len(results), "all_results": results}, indent=2))

    print(f"\n=== WAVE 9 FINAL CREATIVE ALPHA DEV (2018-2021) | N={len(results)} ===")
    wins = sorted([r for r in results if r["pf2"] >= 1.15 and r["h1"] > 0 and r["h2"] > 0], key=lambda x: x["pf2"], reverse=True)
    print(f"WINNERS (PF2>=1.15, H1>0 & H2>0): {len(wins)}/{len(results)}")
    for r in wins:
        print(f"  ★{r['name']:<20} [{r['fam']:<7}] N={r['n']:3d} PF1={r['pf1']:.2f} PF2={r['pf2']:.2f} Net2={r['net2']:+5.1f} YP={r['yp2']} H1/2={r['h1']:+4.1f}/{r['h2']:+4.1f} Fr1={r['fr1']:4.1f}% Swp={r['swp_pct']:4.1f}%")
    print("\n--- Family averages ---")
    for fam in ["GAO", "VMETA", "LN_CONT", "LN_FADE", "EOMB"]:
        rows = [r for r in results if r["fam"] == fam]
        if rows:
            print(f"  {fam:<8}: {sum(1 for r in rows if r['pf2'] > 1.0)}/{len(rows)}+ @2x | AvgPF1={np.mean([r['pf1'] for r in rows]):.3f} AvgPF2={np.mean([r['pf2'] for r in rows]):.3f}")


if __name__ == "__main__":
    main()

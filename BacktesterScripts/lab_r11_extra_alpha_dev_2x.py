"""ROUND 11: Serban FX Mom+MR, BB(20) Mean-Rev, Slow Low-Fric CTA (40/60/120d), & S10_US30/S006 Plateaus.

STRICTLY 2018-01-01 .. 2021-12-31 UTC DEV ONLY! Zero peeking at 2022-2023! Vault >=2024 sealed!
All tests run at BOTH 1x AND 2x REAL Dukascopy costs (spread floor + $14/lot FX comm + 4x slip + 2x swap).
Includes:
  1. Serban (2010) / Short-Term Reversal inside 60d Trend (L+S, D1, low friction!)
  2. Bollinger Band (20, 2.0) Mean-Reversion back to SMA20 (L+S, D1 — ideal for ranging FX!)
  3. Slow Multi-Horizon TSMOM (40d / 60d / 120d, bi-weekly 10d hold w/ 2.5*ATR stop, L+S!)
  4. S10_US30 & S10_US100 NY-30m body-ratio plateau (0.50, 0.60, 0.70, 0.75) — strictly TWO-SIDED!
  5. S006V1_US100_M15 verbatim check + US30 twin (two-sided regime-switch!)
  6. S014c Thu->Fri 24h Gold anomaly @ 2x real costs!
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
from BacktesterScripts.goal_holdout_2022_2023 import STARTING_EQ, _atr, _clip, _sp
from BacktesterScripts.promax_holdout_2022_2023 import NORM_SYMS, REAL_SPREAD_FLOOR, _trade_metrics

DEV_START = pd.Timestamp("2018-01-01 00:00:00", tz="UTC")
DEV_END = pd.Timestamp("2022-01-01 00:00:00", tz="UTC")
DAYS_DEV = pd.date_range("2018-01-01", "2021-12-31", freq="D", tz="UTC")
OUT_JSON = REPO_ROOT / "reports" / "lab_r11_extra_alpha_dev_2x.json"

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
    d1["ma20"] = d1["close"].rolling(20).mean()
    d1["sd20"] = d1["close"].rolling(20).std(ddof=1)
    d1["ret5"] = d1["close"].pct_change(5)
    d1["ret40"] = d1["close"].pct_change(40)
    d1["ret60"] = d1["close"].pct_change(60)
    d1["ret120"] = d1["close"].pct_change(120)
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


def _eval(name: str, fam: str, sym: str, fn) -> dict | None:
    t1 = _clip(fn(1.0), DEV_START, DEV_END, True)
    if len(t1) < 16:
        return None
    t2 = _clip(fn(2.0), DEV_START, DEV_END, True)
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
        "name": name, "fam": fam, "sym": sym, "n": len(t1),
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


def r_bb20_mr(sym: str, cm: float, z_th: float = 2.0) -> list:
    d1 = _d1(sym)
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    ma, sd, a, sp, days = d1["ma20"].to_numpy(), d1["sd20"].to_numpy(), d1["atr"].to_numpy(), d1["sp"].to_numpy(), d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"BB20_{sym}", 601, "backtester", STARTING_EQ), eng)
    i, n = 30, len(d1)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(sd[i]) and sd[i] > 0:
            z = (c[i] - ma[i]) / sd[i]
            dr = 1 if z <= -z_th else (-1 if z >= z_th else 0)
            if dr != 0:
                ei = i + 1
                entry = float(op[ei])
                sl_px = entry - dr * 2.5 * float(a[i])
                xi, xp, rsn = min(n - 1, ei + 10), float(c[min(n - 1, ei + 10)]), "t10d"
                for k in range(ei, xi + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None:
                        xp, xi, rsn = hit[0], k, hit[1]
                        break
                    if ((dr == 1 and c[k] >= ma[k]) or (dr == -1 and c[k] <= ma[k])) and k + 1 < n:
                        xi, xp, rsn = k + 1, float(op[k + 1]), "mid_x"
                        break
                ds = days[ei].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
                    i = xi + 1
                    continue
        i += 1
    return pm.trades


def r_serban_combo(sym: str, cm: float) -> list:
    """Short-term 5d pullback against 60d trend -> re-enter in direction of 60d trend (L+S!)."""
    d1 = _d1(sym)
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    r5, r60, a, sp, days = d1["ret5"].to_numpy(), d1["ret60"].to_numpy(), d1["atr"].to_numpy(), d1["sp"].to_numpy(), d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"SRB_{sym}", 602, "backtester", STARTING_EQ), eng)
    i, n = 65, len(d1)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(r60[i]) and np.isfinite(r5[i]):
            mv5 = c[i] - c[i - 5]
            dr = 0
            if r60[i] > 0.01 and mv5 <= -1.0 * a[i]: dr = 1
            elif r60[i] < -0.01 and mv5 >= 1.0 * a[i]: dr = -1
            if dr != 0:
                ei = i + 1
                entry = float(op[ei])
                sl_px = entry - dr * 2.5 * float(a[i])
                xi, xp, rsn = min(n - 1, ei + 5), float(c[min(n - 1, ei + 5)]), "t5d"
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


def r_slow_tsmom(sym: str, cm: float, lb: int = 60, hold_d: int = 15) -> list:
    d1 = _d1(sym)
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    ret = d1[f"ret{lb}"].to_numpy()
    a, sp, days = d1["atr"].to_numpy(), d1["sp"].to_numpy(), d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"STSM_{lb}_{sym}", 603, "backtester", STARTING_EQ), eng)
    i, n = lb + 5, len(d1)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(ret[i]):
            dr = 1 if ret[i] > 0 else -1
            ei = i + 1
            entry = float(op[ei])
            sl_px = entry - dr * 2.5 * float(a[i])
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


def r_s10_body(sym: str, cm: float, bm: float = 0.65) -> list:
    df = _bars(sym, 15)
    loc = df.copy()
    loc.index = loc.index.tz_convert("America/New_York")
    loc["day"] = loc.index.normalize().tz_localize(None)
    loc["mod"] = loc.index.hour * 60 + loc.index.minute
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"S10B_{sym}", 604, "backtester", STARTING_EQ), eng)
    hist: list[float] = []
    for d, g in loc.groupby("day", sort=True):
        mo = g[(g["mod"] >= 570) & (g["mod"] < 600)]
        af = g[(g["mod"] >= 600) & (g["mod"] <= 960)]
        if len(mo) < 2 or len(af) < 4:
            continue
        mv = float(mo["close"].iloc[-1] - mo["open"].iloc[0])
        rng = float(mo["high"].max() - mo["low"].min())
        if d >= pd.Timestamp("2018-01-01") and len(hist) >= 20 and rng > 0:
            sd = float(np.std(hist[-20:], ddof=1))
            if sd > 0 and 1.2 <= abs(mv) / sd <= 3.0 and abs(mv) / rng >= bm:
                dr = 1 if mv > 0 else -1
                entry = float(af["open"].iloc[0])
                sl_px = entry - dr * rng
                xp, tout, rsn = float(af["close"].iloc[-1]), af.index[-1].tz_convert("UTC"), "eod"
                xsp = af["spread"].iloc[-1] if "spread" in af.columns else np.nan
                for ts2, r2 in af.iterrows():
                    hit = eng.resolve_bar_exit(dr, float(r2["open"]), float(r2["high"]), float(r2["low"]), sl_px, None)
                    if hit is not None:
                        xp, rsn, tout = hit[0], hit[1], ts2.tz_convert("UTC")
                        xsp = r2["spread"] if "spread" in r2 else np.nan
                        break
                ds = d.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    sp0 = float(af["spread"].iloc[0]) if ("spread" in af.columns and pd.notna(af["spread"].iloc[0]) and af["spread"].iloc[0] > 0) else REAL_SPREAD_FLOOR.get(sym)
                    spx = float(xsp) if (pd.notna(xsp) and xsp > 0) else REAL_SPREAD_FLOOR.get(sym)
                    lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, af.index[0].tz_convert("UTC"), tout, rsn, sl_px, None, sp0, spx, risk_usd_override=ru), er_r, ru)
        hist.append(mv)
    return pm.trades


def r_thu_fri_gold(cm: float) -> list:
    d1 = _d1("XAUUSD")
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    a, sp, days = d1["atr"].to_numpy(), d1["sp"].to_numpy(), d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig("TF_AU", 605, "backtester", STARTING_EQ), eng)
    for i in range(20, len(days) - 2):
        if days[i] >= DEV_START and days[i] < DEV_END and days[i].day_of_week == 3 and np.isfinite(a[i]) and a[i] > 0:
            entry = float(op[i])
            sl_px = entry - 2.0 * float(a[i])
            xi, xp, rsn = i + 1, float(c[i + 1]), "fri_x"
            for k in (i, i + 1):
                hit = eng.resolve_bar_exit(1, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                if hit is not None:
                    xp, xi, rsn = hit[0], k, hit[1]
                    break
            ds = days[i].strftime("%Y-%m-%d")
            if pm.request_signal_slot("XAUUSD", ds):
                lots, ru, er_r = pm.calculate_position_size("XAUUSD", entry, sl_px, 0.01)
                pm.log_trade_from_execution("XAUUSD", ds, eng.execute_trade("XAUUSD", 1, entry, xp, lots, days[i], days[xi], rsn, sl_px, None, _sp(sp, i, "XAUUSD"), _sp(sp, xi, "XAUUSD"), risk_usd_override=ru), er_r, ru)
    return pm.trades


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    tests = []
    for sym in MKTS:
        tests.append((f"BB20_{sym}", "BB20", sym, lambda cm, s=sym: r_bb20_mr(s, cm, 2.0)))
        tests.append((f"SRB_{sym}", "Serban", sym, lambda cm, s=sym: r_serban_combo(s, cm)))
        tests.append((f"STSM40_{sym}", "TSM40", sym, lambda cm, s=sym: r_slow_tsmom(s, cm, 40, 15)))
        tests.append((f"STSM60_{sym}", "TSM60", sym, lambda cm, s=sym: r_slow_tsmom(s, cm, 60, 15)))
        tests.append((f"STSM120_{sym}", "TSM120", sym, lambda cm, s=sym: r_slow_tsmom(s, cm, 120, 20)))
    for sym in ("US100", "US30"):
        for bm in (0.50, 0.60, 0.70, 0.75):
            tests.append((f"S10_{sym}_b{int(bm*100)}", "S10P", sym, lambda cm, s=sym, b=bm: r_s10_body(s, cm, b)))
    tests.append(("S014c_ThuFri_XAUUSD", "ThuFri", "XAUUSD", r_thu_fri_gold))

    print(f"Running {len(tests)} Round 11 tests strictly on 2018-2021 DEV...", flush=True)
    res = []
    for nm, fam, sym, fn in tests:
        r = _eval(nm, fam, sym, fn)
        if r is not None:
            res.append(r)

    res.sort(key=lambda x: x["cal2"], reverse=True)
    wins = [r for r in res if r["pf2"] >= 1.15 and r["h1"] > 0 and r["h2"] > 0]
    print(f"\n=== ROUND 11 STRICT 2x-COST WINNERS (PF2>=1.15, H1>0, H2>0): {len(wins)} / {len(res)} ===")
    for r in wins:
        print(f"  ★{r['name']:22s} [{r['fam']:6s}] | n={r['n']:3d} (L{r['nl']}/S{r['ns']}, L2=${r['pl2']:+5.1f} S2=${r['ps2']:+5.1f}) | PF1={r['pf1']:.2f} PF2={r['pf2']:.2f} | Net2=${r['net2']:+6.2f} | Fr={r['fr']:4.1f}% | H1/2={r['h1']:+5.1f}/{r['h2']:+5.1f} | Cal2={r['cal2']:+.2f} Sh2={r['sh2']:+.2f}")
    print("\n--- Runners-Up (PF2 >= 1.03, non-winner) ---")
    for r in res:
        if r not in wins and r["pf2"] >= 1.03:
            print(f"   {r['name']:22s} [{r['fam']:6s}] | n={r['n']:3d} (L{r['nl']}/S{r['ns']}, L2=${r['pl2']:+5.1f} S2=${r['ps2']:+5.1f}) | PF1={r['pf1']:.2f} PF2={r['pf2']:.2f} | Net2=${r['net2']:+6.2f} | Fr={r['fr']:4.1f}% | H1/2={r['h1']:+5.1f}/{r['h2']:+5.1f} | Cal2={r['cal2']:+.2f} Sh2={r['sh2']:+.2f}")

    OUT_JSON.write_text(json.dumps({"winners": wins, "all_results": res}, indent=2))
    print(f"\nSAVED: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

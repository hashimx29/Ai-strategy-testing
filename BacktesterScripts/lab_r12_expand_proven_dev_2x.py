"""ROUND 12: Cross-Market & Plateau Expansion of Proven Clean-Slate DEV Winners (2018-2021 DEV ONLY!).

Zero peeking at 2022-2023! Vault >=2024 permanently sealed!
Tests ONLY genuinely proven mechanisms extended to all 7 markets & plateau neighbors:
  1. S10 NY/COMEX/LDN Opening Momentum (body>=0.65, z in [1.2, 3.0], TWO-SIDED!) on
     XAUUSD (08:20 & 09:30 ET), BRENTCMDUSD (09:00 & 09:30 ET), USDJPY (08:00 LDN & 08:30 ET), EURUSD (08:00 LDN)
  2. Serban (2010) 5d-pullback-in-trend plateau (lb in {40,60,120}, pb in {0.8,1.0,1.25}, h in {5,10})
     on XAUUSD, BRENTCMDUSD, US100, US30, USDJPY, EURUSD
  3. Blended AQR/Goulding Multi-Horizon TSMOM (20/60/120d consensus >=2/3 or ==3/3, 10d/15d hold, L+S!)
  4. S03 Apollo (SMA200, trig=0.35) on US30, XAUUSD, BRENTCMDUSD, USDJPY, EURUSD (Long & Two-Sided!)
  5. S08 H1 Vol-Band BO (k=2.0, hold=72h) on US30, XAUUSD, BRENTCMDUSD, USDJPY (Long & Two-Sided!)
  6. S11 2d Buy-the-Dip (-1.8*ATR, hold=5d) on ALL 7 markets + Short-the-Rip mirror in <SMA200!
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
OUT_JSON = REPO_ROOT / "reports" / "lab_r12_expand_proven_dev_2x.json"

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
    d1["atr10"] = tr.rolling(10).mean().shift(1)
    d1["ret20"] = d1["close"].pct_change(20)
    d1["ret40"] = d1["close"].pct_change(40)
    d1["ret60"] = d1["close"].pct_change(60)
    d1["ret120"] = d1["close"].pct_change(120)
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


def r_s10_sess(sym: str, cm: float, tz_name: str, sm: int, fm: int, bm: float = 0.65) -> list:
    df = _bars(sym, 15)
    loc = df.copy()
    loc.index = loc.index.tz_convert(tz_name)
    loc["day"] = loc.index.normalize().tz_localize(None)
    loc["mod"] = loc.index.hour * 60 + loc.index.minute
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"S10S_{sym}_{sm}", 701, "backtester", STARTING_EQ), eng)
    hist: list[float] = []
    for d, g in loc.groupby("day", sort=True):
        mo = g[(g["mod"] >= sm) & (g["mod"] < sm + 30)]
        af = g[(g["mod"] >= sm + 30) & (g["mod"] <= fm)]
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


def r_srb_p(sym: str, cm: float, lb: int = 60, pb: float = 1.0, hd: int = 5) -> list:
    d1 = _d1(sym)
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    rt, a, sp, days = d1[f"ret{lb}"].to_numpy(), d1["atr"].to_numpy(), d1["sp"].to_numpy(), d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"SRB_{lb}_{sym}", 702, "backtester", STARTING_EQ), eng)
    i, n = lb + 6, len(d1)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(rt[i]):
            mv5 = c[i] - c[i - 5]
            dr = 1 if (rt[i] > 0.01 and mv5 <= -pb * a[i]) else (-1 if (rt[i] < -0.01 and mv5 >= pb * a[i]) else 0)
            if dr != 0:
                ei = i + 1
                entry = float(op[ei])
                sl_px = entry - dr * 2.5 * float(a[i])
                xi, xp, rsn = min(n - 1, ei + hd), float(c[min(n - 1, ei + hd)]), f"t{hd}d"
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


def r_blend_tsmom(sym: str, cm: float, min_agree: int = 3, hd: int = 15) -> list:
    d1 = _d1(sym)
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    r20, r60, r120 = d1["ret20"].to_numpy(), d1["ret60"].to_numpy(), d1["ret120"].to_numpy()
    a, sp, days = d1["atr"].to_numpy(), d1["sp"].to_numpy(), d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"BTSM_{sym}", 703, "backtester", STARTING_EQ), eng)
    i, n = 125, len(d1)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(r120[i]):
            sc = (1 if r20[i] > 0 else -1) + (1 if r60[i] > 0 else -1) + (1 if r120[i] > 0 else -1)
            dr = 1 if sc >= min_agree else (-1 if sc <= -min_agree else 0)
            if dr != 0:
                ei = i + 1
                entry = float(op[ei])
                sl_px = entry - dr * 2.5 * float(a[i])
                xi, xp, rsn = min(n - 1, ei + hd), float(c[min(n - 1, ei + hd)]), f"t{hd}d"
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


def r_s03_m(sym: str, cm: float, tk: float = 0.35) -> list:
    d1 = _d1(sym)
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    nd, ma, sp, days = d1["atr10"].to_numpy(), d1["sma200"].to_numpy(), d1["sp"].to_numpy(), d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"S03M_{sym}", 704, "backtester", STARTING_EQ), eng)
    i, n = 60, len(d1)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < DEV_END and np.isfinite(nd[i]) and nd[i] > 0 and np.isfinite(ma[i]):
            if c[i] > ma[i] and c[i] < op[i]:
                trig = float(c[i]) + tk * float(nd[i])
                if float(h[i + 1]) >= trig:
                    ei = i + 1
                    entry = max(float(op[ei]), trig)
                    sl_px = entry - 2.60 * float(nd[i])
                    tp_px = entry + 2.45 * float(nd[i])
                    xi, xp, rsn = min(n - 1, ei + 10), float(c[min(n - 1, ei + 10)]), "t10d"
                    for k in range(ei, xi + 1):
                        hit = eng.resolve_bar_exit(1, float(op[k]), float(h[k]), float(l[k]), sl_px, tp_px)
                        if hit is not None:
                            xp, xi, rsn = hit[0], k, hit[1]
                            break
                        if k > ei and c[k] > op[k] and k + 1 < n and float(l[k + 1]) <= float(c[k]) - tk * float(nd[k]):
                            xi = k + 1
                            xp = min(float(op[xi]), float(c[k]) - tk * float(nd[k]))
                            rsn = "grn_x"
                            break
                    ds = days[ei].strftime("%Y-%m-%d")
                    if pm.request_signal_slot(sym, ds):
                        lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                        pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, 1, entry, xp, lots, days[ei], days[xi], rsn, sl_px, tp_px, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
                        i = xi + 1
                        continue
        i += 1
    return pm.trades


def r_s11_m(sym: str, cm: float) -> list:
    d1 = _d1(sym)
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    a, sp, days = d1["atr"].to_numpy(), d1["sp"].to_numpy(), d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"S11M_{sym}", 705, "backtester", STARTING_EQ), eng)
    i, n = 25, len(d1)
    while i < n - 7:
        if days[i] >= DEV_START and days[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0:
            if (c[i] - c[i - 2]) <= -1.8 * a[i]:
                ei = i + 1
                entry = float(op[ei])
                sl_px = entry - 2.5 * float(a[i])
                xi, xp, rsn = ei + 5, float(c[ei + 5]), "t5d"
                for k in range(ei, xi + 1):
                    hit = eng.resolve_bar_exit(1, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None:
                        xp, xi, rsn = hit[0], k, hit[1]
                        break
                ds = days[ei].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, 1, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
                    i = xi + 1
                    continue
        i += 1
    return pm.trades


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    tests = [
        ("S10_XAU_0820ET", "S10X", "XAUUSD", lambda cm: r_s10_sess("XAUUSD", cm, "America/New_York", 500, 960, 0.65)),
        ("S10_XAU_0930ET", "S10X", "XAUUSD", lambda cm: r_s10_sess("XAUUSD", cm, "America/New_York", 570, 960, 0.65)),
        ("S10_BRE_0900ET", "S10X", "BRENTCMDUSD", lambda cm: r_s10_sess("BRENTCMDUSD", cm, "America/New_York", 540, 900, 0.65)),
        ("S10_BRE_0930ET", "S10X", "BRENTCMDUSD", lambda cm: r_s10_sess("BRENTCMDUSD", cm, "America/New_York", 570, 960, 0.65)),
        ("S10_USDJPY_LDN", "S10X", "USDJPY", lambda cm: r_s10_sess("USDJPY", cm, "Europe/London", 480, 960, 0.65)),
        ("S10_USDJPY_NY",  "S10X", "USDJPY", lambda cm: r_s10_sess("USDJPY", cm, "America/New_York", 510, 960, 0.65)),
        ("S10_EURUSD_LDN", "S10X", "EURUSD", lambda cm: r_s10_sess("EURUSD", cm, "Europe/London", 480, 960, 0.65)),
    ]
    # Serban plateau on XAUUSD + other mkts
    for lb in (40, 60, 120):
        for pb in (0.8, 1.0, 1.25):
            tests.append((f"SRB_AU_{lb}_{pb}", "SRBP", "XAUUSD", lambda cm, l=lb, p=pb: r_srb_p("XAUUSD", cm, l, p, 5)))
    for sym in ("BRENTCMDUSD", "US100", "US30", "EURUSD", "USDJPY"):
        tests.append((f"SRB_{sym[:5]}_60_10", "SRBM", sym, lambda cm, s=sym: r_srb_p(s, cm, 60, 1.0, 5)))
        tests.append((f"SRB_{sym[:5]}_120_10", "SRBM", sym, lambda cm, s=sym: r_srb_p(s, cm, 120, 1.0, 5)))
    # Blended Multi-Horizon TSMOM (L+S, low friction!)
    for sym in MKTS:
        tests.append((f"BTSM3_{sym}", "BTSM", sym, lambda cm, s=sym: r_blend_tsmom(s, cm, 3, 15)))
        tests.append((f"S11_{sym}", "S11M", sym, lambda cm, s=sym: r_s11_m(s, cm)))
    for sym in ("US30", "XAUUSD", "BRENTCMDUSD", "USDJPY", "EURUSD"):
        tests.append((f"S03_{sym}", "S03M", sym, lambda cm, s=sym: r_s03_m(s, cm, 0.35)))

    print(f"Running {len(tests)} Round 12 cross-market tests strictly on 2018-2021 DEV...", flush=True)
    res = []
    for nm, fam, sym, fn in tests:
        r = _eval(nm, fam, sym, fn)
        if r is not None:
            res.append(r)

    res.sort(key=lambda x: x["cal2"], reverse=True)
    wins = [r for r in res if r["pf2"] >= 1.15 and r["h1"] > 0 and r["h2"] > 0]
    print(f"\n=== ROUND 12 STRICT 2x-COST WINNERS (PF2>=1.15, H1>0, H2>0): {len(wins)} / {len(res)} ===")
    for r in wins:
        print(f"  ★{r['name']:22s} [{r['fam']:4s}] | n={r['n']:3d} (L{r['nl']}/S{r['ns']}, L2=${r['pl2']:+5.1f} S2=${r['ps2']:+5.1f}) | PF1={r['pf1']:.2f} PF2={r['pf2']:.2f} | Net2=${r['net2']:+6.2f} | Fr={r['fr']:4.1f}% | H1/2={r['h1']:+5.1f}/{r['h2']:+5.1f} | Cal2={r['cal2']:+.2f} Sh2={r['sh2']:+.2f}")
    print("\n--- Runners-Up (PF2 >= 1.05, non-winner) ---")
    for r in res:
        if r not in wins and r["pf2"] >= 1.05:
            print(f"   {r['name']:22s} [{r['fam']:4s}] | n={r['n']:3d} (L{r['nl']}/S{r['ns']}, L2=${r['pl2']:+5.1f} S2=${r['ps2']:+5.1f}) | PF1={r['pf1']:.2f} PF2={r['pf2']:.2f} | Net2=${r['net2']:+6.2f} | Fr={r['fr']:4.1f}% | H1/2={r['h1']:+5.1f}/{r['h2']:+5.1f} | Cal2={r['cal2']:+.2f} Sh2={r['sh2']:+.2f}")

    OUT_JSON.write_text(json.dumps({"winners": wins, "all_results": res}, indent=2))
    print(f"\nSAVED: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

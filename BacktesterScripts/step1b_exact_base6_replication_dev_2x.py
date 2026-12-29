"""STEP 1B (STRICTLY 2018-2021 DEV ONLY — ZERO 2022-2023 PEEKING!):
EXACT Cross-Market Replication of BASE_Top6's OWN Engines at **2x REAL DUKASCOPY COSTS**!

Starts strictly from BASE_Top6 (NO FAM10/ALL25 used!). Tests:
  1. S10 exact M15 opening impulse (z in [1.2, 3.0], body>=0.70, EOD) on all 7 liquid markets
     (NY cash open 09:30-10:00 ET for US100/US30/XAUUSD/BRENT; London 08:00-08:30 LDN for FX)
  2. S08 exact H1 Keltner MA20 + 2.2*ATR20 breakout (hold=43h, 2.5*ATR SL) across all 7 markets
     (both long-only = exact S08, and long+short symmetric)
  3. S03 exact Apollo Red-Day Reversal (SMA50/SMA200, trig 0.54/0.35, green_exit) across all 7 markets
  4. S11 exact IBS < 0.20 (> SMA200, prev_hi exit) individually across all 7 markets
  5. S01 exact TokyoCoil with minimum coil-width filter (checks if wide-coil saves 2x cost!)

Selection rule (STRICTLY 2018-2021 DEV, ZERO 2022-2023 peeking!):
  - Keep sleeves that achieve PF(2x) >= 1.20 AND H1(2x) > 0 AND H2(2x) > 0 AND n >= 20!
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
from BacktesterScripts.goal_holdout_2022_2023 import STARTING_EQ, _atr, _clip, _sp, r_s01
from BacktesterScripts.promax_holdout_2022_2023 import NORM_SYMS, REAL_SPREAD_FLOOR, _trade_metrics

DEV_START = pd.Timestamp("2018-01-01 00:00:00", tz="UTC")
DEV_END = pd.Timestamp("2022-01-01 00:00:00", tz="UTC")
DAYS_DEV = pd.date_range("2018-01-01", "2021-12-31", freq="D", tz="UTC")
OUT_JSON = REPO_ROOT / "reports" / "step1b_exact_base6_replication_dev_2x.json"

MKTS = ["US100", "US30", "XAUUSD", "USDJPY", "EURUSD", "EURGBP", "BRENTCMDUSD"]
_CACHE: dict[tuple[str, int], pd.DataFrame] = {}


def _bars_dev(sym: str, tf: int) -> pd.DataFrame:
    k = (sym, tf)
    if k in _CACHE:
        return _CACHE[k]
    df, _ = load_bars(sym, tf, "pre2023")
    df = df[(df.index >= pd.Timestamp("2017-01-01", tz="UTC")) & (df.index < DEV_END)].copy()
    _CACHE[k] = df
    return df


def _daily(trades: list) -> pd.Series:
    p = np.zeros(len(DAYS_DEV), dtype=float)
    imap = {d: i for i, d in enumerate(DAYS_DEV)}
    for t in trades:
        ts = pd.Timestamp(t.exit_time)
        if ts.tzinfo is None: ts = ts.tz_localize("UTC")
        i = imap.get(ts.normalize())
        if i is not None: p[i] += float(t.net_pnl_usd)
    return pd.Series(p, index=DAYS_DEV)


def _dstats(dser: pd.Series) -> dict:
    v = dser.to_numpy(dtype=float)
    eq = STARTING_EQ + np.cumsum(v)
    pk = np.maximum.accumulate(np.insert(eq, 0, STARTING_EQ))[1:]
    pk = np.maximum(pk, STARTING_EQ)
    mdd = float(abs(((eq - pk) / pk * 100.0).min()))
    net = float(eq[-1] - STARTING_EQ)
    mo = net / 48.0
    cal = (net / 4.0) / max(mdd, 0.5)
    ms = dser.resample("ME").sum().to_numpy(dtype=float)
    sd = float(np.std(ms, ddof=1)) if len(ms) > 1 else 0.0
    sh = (float(np.mean(ms)) / sd * np.sqrt(12.0)) if sd > 0 else 0.0
    h1 = float(dser.loc[dser.index < pd.Timestamp("2020-01-01", tz="UTC")].sum())
    h2 = float(dser.loc[dser.index >= pd.Timestamp("2020-01-01", tz="UTC")].sum())
    return {"end": round(float(eq[-1]), 2), "mo": round(mo, 2), "dDD": round(mdd, 2), "cal": round(cal, 2), "sh": round(sh, 2), "h1": round(h1, 2), "h2": round(h2, 2)}


def _scale_dd(dser: pd.Series, cap: float = 9.95) -> float:
    lo, hi = 0.05, 15.0
    for _ in range(34):
        mid = 0.5 * (lo + hi)
        if _dstats(dser * mid)["dDD"] <= cap: lo = mid
        else: hi = mid
    return lo


def run_s10_exact(sym: str, cm: float, sess: str = "auto") -> list:
    """EXACT r_s10 M15 rule: 30m open impulse z in [1.2, 3.0], body >= 0.70, EOD exit."""
    df = _bars_dev(sym, 15)
    tz_name = "America/New_York" if (sess == "ny" or (sess == "auto" and sym in ("US100", "US30", "XAUUSD", "BRENTCMDUSD"))) else "Europe/London"
    sm, em, fm = (9 * 60 + 30, 10 * 60, 16 * 60) if tz_name == "America/New_York" else (8 * 60, 8 * 60 + 30, 16 * 60)
    loc = df.copy()
    loc.index = loc.index.tz_convert(tz_name)
    loc["day"] = loc.index.normalize().tz_localize(None)
    loc["mod"] = loc.index.hour * 60 + loc.index.minute
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"S10E_{sym}", 91, "backtester", STARTING_EQ), eng)
    hist: list[float] = []
    for d, g in loc.groupby("day", sort=True):
        mo = g[(g["mod"] >= sm) & (g["mod"] < em)]
        af = g[(g["mod"] >= em) & (g["mod"] <= fm)]
        if len(mo) < 2 or len(af) < 4: continue
        mv = float(mo["close"].iloc[-1] - mo["open"].iloc[0])
        rng = float(mo["high"].max() - mo["low"].min())
        if d >= pd.Timestamp("2018-01-01") and len(hist) >= 20 and rng > 0:
            sd = float(np.std(hist[-20:], ddof=1))
            if sd > 0 and 1.2 <= (abs(mv) / sd) <= 3.0 and (abs(mv) / rng >= 0.70):
                dr = 1 if mv > 0 else -1
                entry = float(af["open"].iloc[0]); sl_px = entry - dr * rng
                x_px, t_out, rsn = float(af["close"].iloc[-1]), af.index[-1].tz_convert("UTC"), "eod"
                xsp_r = af["spread"].iloc[-1] if "spread" in af.columns else np.nan
                for ts2, r2 in af.iterrows():
                    hit = eng.resolve_bar_exit(dr, float(r2["open"]), float(r2["high"]), float(r2["low"]), sl_px, None)
                    if hit is not None:
                        x_px, rsn, t_out = hit[0], hit[1], ts2.tz_convert("UTC")
                        xsp_r = r2["spread"] if "spread" in r2 else np.nan
                        break
                ds = d.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    sp0 = float(af["spread"].iloc[0]) if ("spread" in af.columns and pd.notna(af["spread"].iloc[0]) and af["spread"].iloc[0] > 0) else REAL_SPREAD_FLOOR.get(sym)
                    spx = float(xsp_r) if (pd.notna(xsp_r) and xsp_r > 0) else REAL_SPREAD_FLOOR.get(sym)
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, x_px, lots, af.index[0].tz_convert("UTC"), t_out, rsn, sl_px, None, sp0, spx, risk_usd_override=ru), er, ru)
        hist.append(mv)
    return _clip(pm.trades, DEV_START, DEV_END, True)


def run_s08_exact(sym: str, cm: float, both: bool = False, hold_h: int = 43) -> list:
    """EXACT r_s08 H1 rule: Keltner MA20 +/- 2.2*ATR20 crossover, 2.5*ATR SL, hold_h exit."""
    df = _bars_dev(sym, 60)
    a_s = _atr(df, 20).shift(1)
    mid = df["close"].rolling(20).mean().shift(1)
    ua = (mid + 2.2 * a_s).to_numpy(); la = (mid - 2.2 * a_s).to_numpy(); a = a_s.to_numpy()
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None; idxs = df.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"S08E_{sym}", 92, "backtester", STARTING_EQ), eng)
    i, n = 40, len(df)
    while i < n - 3:
        ts_n = idxs[i + 1]
        if ts_n >= DEV_START and ts_n < DEV_END and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(ua[i]):
            dr = 1 if (c[i - 1] <= ua[i - 1] and c[i] > ua[i]) else (-1 if (both and c[i - 1] >= la[i - 1] and c[i] < la[i]) else 0)
            if dr != 0:
                entry = float(op[i + 1]); sl_px = entry - dr * 2.5 * float(a[i])
                x_i, x_px, rsn = min(n - 1, i + 1 + hold_h), float(c[min(n - 1, i + 1 + hold_h)]), f"t_{hold_h}h"
                for k in range(i + 1, x_i + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None: x_px, rsn, x_i = hit[0], hit[1], k; break
                ds = ts_n.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, x_px, lots, ts_n, idxs[x_i], rsn, sl_px, None, _sp(sp, i + 1, sym), _sp(sp, x_i, sym), risk_usd_override=ru), er, ru)
                    i = x_i + 1; continue
        i += 1
    return _clip(pm.trades, DEV_START, DEV_END, True)


def run_s03_exact(sym: str, cm: float, sma_n: int = 200, trig_k: float = 0.35) -> list:
    """EXACT r_s03 Apollo Red-Day Reversal (SMA + trig_k stop-in, green_exit, 2.6/2.45*ND)."""
    df = _bars_dev(sym, 15)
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
    pm = PositionManager(PositionManagerConfig(f"S03E_{sym}", 93, "backtester", STARTING_EQ), eng)
    days = list(d1.index); i = 55
    while i < len(days) - 2:
        nd, sm = float(d1["nd"].iloc[i]), float(d1["sma"].iloc[i])
        if days[i] >= pd.Timestamp("2018-01-01") and np.isfinite(nd) and nd > 0 and np.isfinite(sm) and float(d1["close"].iloc[i]) >= sm and float(d1["close"].iloc[i]) < float(d1["open"].iloc[i]):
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
    return _clip(pm.trades, DEV_START, DEV_END, True)


def run_s11_solo(sym: str, cm: float) -> list:
    df = _bars_dev(sym, 60)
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
    pm = PositionManager(PositionManagerConfig(f"S11E_{sym}", 94, "backtester", STARTING_EQ), eng)
    days = list(d1.index); i = 55
    while i < len(days) - 8:
        a, sm = float(d1["atr"].iloc[i]), float(d1["sma200"].iloc[i])
        if days[i] >= DEV_START and np.isfinite(a) and a > 0 and np.isfinite(sm) and float(d1["close"].iloc[i]) > sm and float(d1["ibs"].iloc[i]) < 0.20:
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
    return _clip(pm.trades, DEV_START, DEV_END, True)


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    tests = []
    for sym in MKTS:
        tests += [
            (f"S10E_{sym}",      lambda cm, s=sym: run_s10_exact(s, cm)),
            (f"S08E_L_{sym}",    lambda cm, s=sym: run_s08_exact(s, cm, False, 43)),
            (f"S08E_LS_{sym}",   lambda cm, s=sym: run_s08_exact(s, cm, True, 43)),
            (f"S08E_L72_{sym}",  lambda cm, s=sym: run_s08_exact(s, cm, False, 72)),
            (f"S03E_50_{sym}",   lambda cm, s=sym: run_s03_exact(s, cm, 50, 0.54)),
            (f"S03E_200_{sym}",  lambda cm, s=sym: run_s03_exact(s, cm, 200, 0.35)),
            (f"S11E_{sym}",      lambda cm, s=sym: run_s11_solo(s, cm)),
        ]

    # Also check S01 minimum coil width at 2x cost (pip = 0.01 for USDJPY)
    s01_2 = _clip(r_s01(2.0, False), DEV_START, DEV_END, True)
    print("\n=== 1. S01_TokyoCoil MIN COIL-WIDTH CHECK (2018-2021 DEV, 2x REAL COSTS!) ===")
    for mp in (0.0, 0.15, 0.25, 0.35, 0.50):
        ft = [t for t in s01_2 if abs(float(t.raw_entry) - float(t.stop_price)) >= mp]
        m = _trade_metrics(ft, 1.0, 4.0)
        print(f"  coil>={mp*100:2.0f}p | n={len(ft):3d} | PF2={m['pf']:.2f} | Net2=${m['net']:+6.2f}")

    print(f"\n=== 2. EXACT BASE_Top6 ENGINE REPLICATION ACROSS 7 MARKETS (2018-2021 DEV, 2x REAL COSTS!) ===")
    rows = []; d2_store = {}; d1_store = {}
    for nm, fn in tests:
        t1 = fn(1.0)
        if len(t1) < 20: continue
        t2 = fn(2.0)
        m1 = _trade_metrics(t1, 1.0, 4.0); m2 = _trade_metrics(t2, 1.0, 4.0)
        st2 = _dstats(_daily(t2))
        ok = (m2["pf"] >= 1.20 and st2["h1"] > 0 and st2["h2"] > 0)
        if m2["pf"] >= 1.05:
            rows.append({"name": nm, "n": len(t1), "pf1": m1["pf"], "pf2": m2["pf"], "net1": m1["net"], "net2": m2["net"], "h1_2x": st2["h1"], "h2_2x": st2["h2"], "cal2": st2["cal"], "sh2": st2["sh"], "pass_2x": ok})
            if ok:
                d1_store[nm] = _daily(t1); d2_store[nm] = _daily(t2)

    rows.sort(key=lambda r: (r["pass_2x"], r["cal2"]), reverse=True)
    winners = [r for r in rows if r["pass_2x"]]
    print(f"\n  STRICT 2x-COST WINNERS (PF2 >= 1.20, H1>0, H2>0, n>=20): {len(winners)} found!")
    for r in rows:
        tag = "★" if r["pass_2x"] else " "
        print(f" {tag}{r['name']:18s} | n={r['n']:3d} | PF1={r['pf1']:4.2f} PF2={r['pf2']:4.2f} | Net1=${r['net1']:+6.2f} Net2=${r['net2']:+6.2f} | H1/H2(2x)={r['h1_2x']:+5.1f}/{r['h2_2x']:+5.1f} | Cal2={r['cal2']:+.2f} Sh2={r['sh2']:+.2f}")

    # Test portfolio of ALL distinct winning market-engine pairs at 2x cost (no duplicate same-engine-same-mkt!)
    if winners:
        uniq = {}
        for r in winners:
            fam_mkt = r["name"].split("_")[0] + "_" + r["name"].split("_")[-1]
            if fam_mkt not in uniq:
                uniq[fam_mkt] = r["name"]
        ucols = list(uniq.values())
        df2 = pd.DataFrame({c: d2_store[c] for c in ucols})
        df1 = pd.DataFrame({c: d1_store[c] for c in ucols})
        stds = {c: max(float(df2[c].resample("ME").sum().std(ddof=1)), 0.1) for c in ucols}
        inv = {c: 1.0 / stds[c] for c in ucols}; mu = float(np.mean(list(inv.values())))
        w = {c: inv[c] / mu for c in ucols}
        p2 = sum(df2[c] * w[c] for c in ucols); p1 = sum(df1[c] * w[c] for c in ucols)
        sc2 = _scale_dd(p2, 9.95)
        st2 = _dstats(p2 * sc2); st1 = _dstats(p1 * sc2)
        print(f"\n=== 3. UNIQUE BASE_Top6-REPLICATED 2x-COST PORTFOLIO ({len(ucols)} sleeves, 2018-2021 DEV ONLY!) ===")
        print(f"  Sleeves: {ucols}")
        print(f"  @2x dDD<=9.95% ({sc2:.2f}x): {st2['mo']:+.2f}%/mo (Sh={st2['sh']:+.2f}, Cal={st2['cal']:+.2f}, H1/H2={st2['h1']:+.1f}/{st2['h2']:+.1f}) | At 1x: {st1['mo']:+.2f}%/mo (dDD={st1['dDD']:.2f}%)")
        p_out = {"sleeves": ucols, "sc2": round(sc2, 3), "dev_2x": st2, "dev_1x": st1}
    else:
        p_out = {}

    OUT_JSON.write_text(json.dumps({"all_pf2_ge_105": rows, "dev_2x_portfolio": p_out}, indent=2))
    print(f"\nSAVED: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

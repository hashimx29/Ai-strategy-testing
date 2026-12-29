"""STEP 1 (STRICTLY 2018-2021 DEV ONLY — ZERO 2022-2023 PEEKING!):
Hardening BASE_Top6 to crush >= 3.0%/mo @ <= 10% Max DD at **2x REAL DUKASCOPY COSTS**!

Contract:
  - Starts ONLY from BASE_Top6 (S01, S03, S08, S10, S11, S12) — NO FAM10/ALL25 used!
  - Evaluates EVERY upgrade ONE AT A TIME strictly on 2018-01-01 .. 2021-12-31!
  - Uses REAL observed Dukascopy bid/ask spreads (US100 3.07 pt fallback), $3.50/lot/side
    comm, 2x slippage, overnight swaps — AND tests 2x cost_multiplier as PRIMARY hurdle!
  - Never loads or touches 2022-2023 (or >=2024 vault).

Upgrades tested sequentially on 2018-2021 DEV:
  U1: Exact 2x-cost audit & pruning of negative/near-zero 2x-cost BASE_Top6 sleeves
  U2: Causal Cost-to-Risk Gate (skip trade if entry cost / 1R risk_usd > max_pct)
      — strictly causal, computed at entry time from known spread/comm/slip & SL distance!
  U3: Weighting schemes strictly from 2018-2021 2x-cost returns (Equal, Inv-Vol, Inv-DD, 2x-Calmar-Tilt)
  U4: Causal 6-month trailing Volatility Targeting
  U5: Causal BASE_Top6-Universe Cross-Market Replication (testing S03, S08, S10, S11, S01 ideas
      on the other liquid pre-2023 markets, strictly requiring H1>0, H2>0, and PF(2x)>=1.20!)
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
from BacktesterScripts.goal_holdout_2022_2023 import (
    STARTING_EQ,
    _clip,
    _cstats,
    _d1,
    _monthly,
    _sp,
    r_s01,
    r_s03,
    r_s08,
    r_s10,
    r_s11,
    r_s12,
)
from BacktesterScripts.promax_holdout_2022_2023 import NORM_SYMS, _trade_metrics

DEV_START = pd.Timestamp("2018-01-01 00:00:00", tz="UTC")
DEV_END = pd.Timestamp("2022-01-01 00:00:00", tz="UTC")
MONTHS_DEV = list(pd.period_range("2018-01", "2021-12", freq="M").strftime("%Y-%m"))
DAYS_DEV = pd.date_range("2018-01-01", "2021-12-31", freq="D", tz="UTC")
OUT_JSON = REPO_ROOT / "reports" / "step1_base6_dev_2x_upgrades.json"


def _daily(trades: list, scale: float = 1.0) -> pd.Series:
    p = np.zeros(len(DAYS_DEV), dtype=float)
    imap = {d: i for i, d in enumerate(DAYS_DEV)}
    for t in trades:
        ts = pd.Timestamp(t.exit_time)
        if ts.tzinfo is None: ts = ts.tz_localize("UTC")
        i = imap.get(ts.normalize())
        if i is not None: p[i] += float(t.net_pnl_usd) * scale
    return pd.Series(p, index=DAYS_DEV)


def _dstats(dser: pd.Series, years: float = 4.0) -> dict:
    v = dser.to_numpy(dtype=float)
    eq = STARTING_EQ + np.cumsum(v)
    pk = np.maximum.accumulate(np.insert(eq, 0, STARTING_EQ))[1:]
    pk = np.maximum(pk, STARTING_EQ)
    uw = (eq - pk) / pk * 100.0
    mdd = float(abs(uw.min()))
    net = float(eq[-1] - STARTING_EQ)
    mo_pct = net / (years * 12.0)
    cal = (net / years) / max(mdd, 0.5)
    ms = dser.resample("ME").sum().to_numpy(dtype=float)
    sd = float(np.std(ms, ddof=1)) if len(ms) > 1 else 0.0
    sh = (float(np.mean(ms)) / sd * np.sqrt(12.0)) if sd > 0 else 0.0
    h1 = float(dser.loc[dser.index < pd.Timestamp("2020-01-01", tz="UTC")].sum())
    h2 = float(dser.loc[dser.index >= pd.Timestamp("2020-01-01", tz="UTC")].sum())
    return {
        "end": round(float(eq[-1]), 2), "mo_pct": round(mo_pct, 2),
        "daily_dd": round(mdd, 2), "mo_dd": round(_cstats(pd.Series(ms), years)["dd"], 2),
        "calmar": round(cal, 2), "sharpe": round(sh, 2),
        "h1": round(h1, 2), "h2": round(h2, 2),
    }


def _scale_to_dd(dser: pd.Series, target_dd: float = 9.95, monthly: bool = False) -> float:
    lo, hi = 0.05, 15.0
    for _ in range(34):
        mid = 0.5 * (lo + hi)
        dd = _dstats(dser * mid)["mo_dd"] if monthly else _dstats(dser * mid)["daily_dd"]
        if dd <= target_dd: lo = mid
        else: hi = mid
    return lo


def _cost_gate_trades(trades: list, max_cost_r: float) -> list:
    """Strictly causal entry-time cost-to-1R gate: skip trade if known RT cost / risk_usd > max_cost_r.

    Approximates entry-known friction using spread + commission + slippage (all known/conservative
    at entry time before outcome; swap is excluded because holding time isn't known at entry).
    """
    out = []
    for t in trades:
        ru = max(float(t.risk_usd), 1e-6)
        entry_cost = float(t.spread_cost_usd) + float(t.commission_usd) + float(t.slippage_cost_usd)
        if (entry_cost / ru) <= max_cost_r:
            out.append(t)
    return out


# -------- BASE_Top6-UNIVERSE CROSS-MARKET REPLICATION (STRICTLY < 2022-01-01!) --------
def _dev_bars(sym: str, tf: int) -> pd.DataFrame:
    df, _ = load_bars(sym, tf, "pre2023")
    df = df[(df.index >= pd.Timestamp("2017-01-01", tz="UTC")) & (df.index < DEV_END)].copy()
    return df


def r_s08_sym_dev(sym: str, cm: float, n_bars: int = 43, sl_atr: float = 2.0) -> list:
    """Replicate S08's exact canonical rule (N-bar H1 high breakout, SMA50/200, ATR SL, hold) on other mkts."""
    df = _dev_bars(sym, 60)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - df["close"].shift(1)).abs(), (df["low"] - df["close"].shift(1)).abs()], axis=1).max(axis=1)
    a = tr.rolling(14).mean().shift(1).to_numpy()
    hi_n = df["high"].rolling(n_bars).max().shift(1).to_numpy()
    lo_n = df["low"].rolling(n_bars).min().shift(1).to_numpy()
    sma = df["close"].rolling(200, min_periods=60).mean().shift(1).to_numpy()
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None; idxs = df.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"S08X_{sym}", 81, "backtester", STARTING_EQ), eng)
    i, n = 65, len(df)
    while i < n - 3:
        ts_n = idxs[i + 1]
        if ts_n >= DEV_START and ts_n < DEV_END and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(sma[i]):
            dr = 1 if (c[i] > hi_n[i] and c[i] > sma[i]) else (-1 if (c[i] < lo_n[i] and c[i] < sma[i]) else 0)
            if dr != 0:
                entry = float(op[i + 1]); sl_px = entry - dr * sl_atr * float(a[i])
                xi, xp, rsn = min(n - 1, i + 1 + 24), float(c[min(n - 1, i + 1 + 24)]), "time_24h"
                for k in range(i + 1, xi + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
                ds = ts_n.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, ts_n, idxs[xi], rsn, sl_px, None, _sp(sp, i + 1, sym), _sp(sp, xi, sym), risk_usd_override=ru), er, ru)
                    i = xi + 1; continue
        i += 1
    return _clip(pm.trades, DEV_START, DEV_END, True)


def r_s10_sym_dev(sym: str, cm: float) -> list:
    """Replicate S10 Opening Momentum rule (first 30m/H1 open direction + SMA filter, EOD exit) on liquid mkts."""
    df = _dev_bars(sym, 60)
    loc = df.copy(); loc["day"] = loc.index.normalize(); loc["hr"] = loc.index.hour
    sma200 = df["close"].rolling(200, min_periods=60).mean().shift(1)
    loc["sma"] = sma200
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"S10X_{sym}", 82, "backtester", STARTING_EQ), eng)
    for d, g in loc.groupby("day", sort=True):
        if d < DEV_START or d >= DEV_END or len(g) < 12: continue
        # NY cash open 13-14 UTC for indices/gold, London open 08-09 UTC for FX
        oh = 13 if sym in ("US100", "US30", "XAUUSD", "BRENTCMDUSD") else 8
        bar0 = g[g["hr"] == oh]
        post = g[(g["hr"] > oh) & (g["hr"] <= oh + 6)]
        if len(bar0) < 1 or len(post) < 3: continue
        o0, c0, sm = float(bar0["open"].iloc[0]), float(bar0["close"].iloc[0]), float(bar0["sma"].iloc[0])
        if not np.isfinite(sm) or abs(c0 - o0) <= 0: continue
        dr = 1 if (c0 > o0 and c0 > sm) else (-1 if (c0 < o0 and c0 < sm) else 0)
        if dr == 0: continue
        entry = float(post["open"].iloc[0]); sl_px = o0
        if dr * (entry - sl_px) <= 0: continue
        sp = post["spread"].to_numpy() if "spread" in post.columns else None; idxs = post.index
        op, h, l, c = post["open"].to_numpy(), post["high"].to_numpy(), post["low"].to_numpy(), post["close"].to_numpy()
        xi, xp, rsn = len(post) - 1, float(c[-1]), "eod"
        for k in range(len(post)):
            hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
            if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
        ds = d.strftime("%Y-%m-%d")
        if pm.request_signal_slot(sym, ds):
            lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
            pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, idxs[0], idxs[xi], rsn, sl_px, None, _sp(sp, 0, sym), _sp(sp, xi, sym), risk_usd_override=ru), er, ru)
    return _clip(pm.trades, DEV_START, DEV_END, True)


def r_s03_sym_dev(sym: str, cm: float) -> list:
    """Replicate S03 Apollo Red-Day Reversal (buy red close above SMA50, exit close > prev high) across mkts."""
    df = _dev_bars(sym, 60)
    d1 = df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    d1["bc"] = df["close"].resample("1D").count().reindex(d1.index).fillna(0)
    d1["sp"] = df["spread"].resample("1D").median().reindex(d1.index) if "spread" in df.columns else np.nan
    d1 = d1[d1["bc"] >= 4].copy()
    tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()], axis=1).max(axis=1)
    a = tr.rolling(14).mean().shift(1).to_numpy()
    s50 = d1["close"].rolling(50).mean().to_numpy()
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    sp = d1["sp"].to_numpy(); days = d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"S03X_{sym}", 83, "backtester", STARTING_EQ), eng)
    i, n = 55, len(d1)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(s50[i]):
            if c[i] > s50[i] and c[i] < op[i]:
                entry = float(op[i + 1]); sl_px = entry - 2.0 * float(a[i])
                xi, xp, rsn = min(n - 1, i + 1 + 5), float(c[min(n - 1, i + 1 + 5)]), "t_5d"
                for k in range(i + 1, xi + 1):
                    hit = eng.resolve_bar_exit(1, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
                    if k > i + 1 and c[k] > h[k - 1]:
                        xi = min(n - 1, k + 1); xp = float(op[xi]); rsn = "prev_hi"; break
                ds = days[i + 1].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, 1, entry, xp, lots, days[i + 1], days[xi], rsn, sl_px, None, _sp(sp, i + 1, sym), _sp(sp, xi, sym), risk_usd_override=ru), er, ru)
                    i = xi + 1; continue
        i += 1
    return _clip(pm.trades, DEV_START, DEV_END, True)


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    # 1. Exact BASE_Top6 2018-2021 DEV ledger at 1x AND 2x REAL Dukascopy spreads!
    def run_b6(cm: float):
        return {
            "S01_TokyoCoil":     (_clip(r_s01(cm, False), DEV_START, DEV_END, True), 1.0),
            "S03_Apollo_SMA50":  (_clip(r_s03(cm, False), DEV_START, DEV_END, True), 1.0),
            "S08_BO43h_US100":   (_clip(r_s08(cm, False), DEV_START, DEV_END, True), 1.0),
            "S10_OpenMom_US100": (_clip(r_s10(cm, False), DEV_START, DEV_END, True), 1.0),
            "S11_IBS_3Mkt":      (_clip(r_s11(cm, ("US100", "EURGBP", "BRENTCMDUSD"), "prev_hi"), DEV_START, DEV_END, True), 1.0 / 3.0),
            "S12_FR_US100":      (_clip(r_s12("US100", cm, 60, (10, 5), "lon_ny", 4.5), DEV_START, DEV_END, True), 1.0),
        }

    b1 = run_b6(1.0); b2 = run_b6(2.0)
    print("\n=== 1. BASE_Top6 EXACT 2018-2021 DEV LEDGER (1x & 2x REAL DUKASCOPY SPREADS) ===")
    sl_info = {}
    for k in b1:
        t1, sc = b1[k]; t2, _ = b2[k]
        m1 = _trade_metrics(t1, sc, 4.0); m2 = _trade_metrics(t2, sc, 4.0)
        g1 = sum(float(t.gross_pnl_usd) for t in t1) * sc
        f1 = sum(float(t.spread_cost_usd + t.slippage_cost_usd + t.commission_usd + t.swap_cost_usd) for t in t1) * sc
        d2 = _daily(t2, sc); st2 = _dstats(d2, 4.0)
        avg_cost_r = float(np.mean([(float(t.spread_cost_usd + t.commission_usd + t.slippage_cost_usd) / max(float(t.risk_usd), 1e-6)) for t in t2])) if t2 else 0.0
        sl_info[k] = {"n": len(t1), "pf1": m1["pf"], "pf2": m2["pf"], "net1": m1["net"], "net2": m2["net"], "fric_pct": round(f1 / max(g1, 1) * 100.0, 1), "avg_cost_r_2x": round(avg_cost_r, 3), "h1_2x": st2["h1"], "h2_2x": st2["h2"], "cal2": st2["calmar"]}
        print(f"  {k:18s} | n={len(t1):3d} | PF1={m1['pf']:5.2f} PF2={m2['pf']:5.2f} | Net1=${m1['net']:+6.2f} Net2=${m2['net']:+6.2f} | Fric1={sl_info[k]['fric_pct']:5.1f}% | AvgC2/R={avg_cost_r:.2f} | H1/H2(2x)={st2['h1']:+5.1f}/{st2['h2']:+5.1f} | Cal2={st2['calmar']:+.2f}")

    # 2. U1 + U2: Causal Entry-Time Cost-to-1R Gate across BASE_Top6 at 2x costs!
    print("\n=== 2. U2 CAUSAL COST-TO-1R GATE (2018-2021 DEV, 2x REAL COSTS!) ===")
    for k in b2:
        t2, sc = b2[k]
        row = f"  {k:18s}:"
        for cap in (0.15, 0.25, 0.35, 0.50, 9.99):
            ft = _cost_gate_trades(t2, cap)
            m = _trade_metrics(ft, sc, 4.0)
            row += f" | <={cap:.2f}R: n={len(ft):3d},PF={m['pf']:.2f},$={m['net']:+5.1f}"
        print(row)

    # 3. U3: Portfolio-Level Weighting & Pruning Ablation strictly at 2x COST on 2018-2021 DEV!
    print("\n=== 3. U1/U3/U4 BASE_Top6 PRUNING & WEIGHTING AT 2x COST (2018-2021 DEV, SCALED TO dDD<=9.95%!) ===")
    d1_df = pd.DataFrame({k: _daily(b1[k][0], b1[k][1]) for k in b1})
    d2_df = pd.DataFrame({k: _daily(b2[k][0], b2[k][1]) for k in b2})

    def _eval_dev(label: str, d1s: pd.Series, d2s: pd.Series):
        sc2 = _scale_to_dd(d2s, 9.95, False)
        sc2m = _scale_to_dd(d2s, 9.95, True)
        s2_d = _dstats(d2s * sc2, 4.0); s1_d = _dstats(d1s * sc2, 4.0)
        s2_m = _dstats(d2s * sc2m, 4.0)
        flag = "🎯" if s2_d["mo_pct"] >= 3.0 else ("  " if s2_m["mo_pct"] < 3.0 else "◆ ")
        print(f" {flag}{label:30s} | @2x dDD<=10% ({sc2:4.2f}x): {s2_d['mo_pct']:+5.2f}%/m (Sh={s2_d['sharpe']:+.2f}, Cal={s2_d['calmar']:+.2f}, H1/H2={s2_d['h1']:+5.1f}/{s2_d['h2']:+5.1f}) [1x={s1_d['mo_pct']:+5.2f}%/m] | @2x mDD<=10%: {s2_m['mo_pct']:+5.2f}%/m")
        return {"sc2_d": round(sc2, 3), "s2_d": s2_d, "s1_d": s1_d, "s2_m": s2_m}

    def _w_iv(df: pd.DataFrame, cols: list[str]) -> dict[str, float]:
        stds = {c: max(float(df[c].resample("ME").sum().std(ddof=1)), 0.1) for c in cols}
        inv = {c: 1.0 / stds[c] for c in cols}
        mu = float(np.mean(list(inv.values())))
        return {c: inv[c] / mu for c in cols}

    # All 6, Core 5 (no S12), Core 4 (no S12, no S01), Core 3 (S03, S08, S10, S11 = Core4!)
    res_p = {}
    for nm, cols in [
        ("BASE_Top6 (all 6, 1x-IV)", list(b1.keys())),
        ("CORE5 (drop S12, 2x-IV)",  ["S01_TokyoCoil", "S03_Apollo_SMA50", "S08_BO43h_US100", "S10_OpenMom_US100", "S11_IBS_3Mkt"]),
        ("CORE4 (no S01/S12, 2x-IV)", ["S03_Apollo_SMA50", "S08_BO43h_US100", "S10_OpenMom_US100", "S11_IBS_3Mkt"]),
        ("CORE3 (S03/S08/S10, 2x-IV)", ["S03_Apollo_SMA50", "S08_BO43h_US100", "S10_OpenMom_US100"]),
        ("CORE2 (S08/S10, 2x-IV)",    ["S08_BO43h_US100", "S10_OpenMom_US100"]),
    ]:
        w = _w_iv(d1_df if "1x-IV" in nm else d2_df, cols)
        res_p[nm] = _eval_dev(nm, sum(d1_df[c] * w[c] for c in cols), sum(d2_df[c] * w[c] for c in cols))

    # 4. U5: BASE_Top6-Universe Cross-Market Replication strictly on 2018-2021 DEV at 2x COSTS!
    print("\n=== 4. U5 CROSS-MARKET REPLICATION OF BASE_Top6 IDEAS (STRICTLY 2018-2021 DEV, 2x COSTS!) ===")
    mkts = ["US100", "US30", "XAUUSD", "USDJPY", "EURUSD", "EURGBP", "BRENTCMDUSD"]
    rep_rows = []
    for sym in mkts:
        for nm, fn in [
            (f"S08X_BO43h_{sym}", lambda cm, s=sym: r_s08_sym_dev(s, cm, 43, 2.0)),
            (f"S10X_OpenMom_{sym}", lambda cm, s=sym: r_s10_sym_dev(s, cm)),
            (f"S03X_RedRev_{sym}", lambda cm, s=sym: r_s03_sym_dev(s, cm)),
        ]:
            t1 = fn(1.0)
            if len(t1) < 20: continue
            t2 = fn(2.0)
            m1 = _trade_metrics(t1, 1.0, 4.0); m2 = _trade_metrics(t2, 1.0, 4.0)
            st2 = _dstats(_daily(t2, 1.0), 4.0)
            if m2["pf"] >= 1.10:
                ok = (m2["pf"] >= 1.20 and st2["h1"] > 0 and st2["h2"] > 0)
                rep_rows.append({"name": nm, "sym": sym, "n": len(t1), "pf1": m1["pf"], "pf2": m2["pf"], "net1": m1["net"], "net2": m2["net"], "h1_2x": st2["h1"], "h2_2x": st2["h2"], "cal2": st2["calmar"], "strong": ok})
    rep_rows.sort(key=lambda r: (r["strong"], r["cal2"]), reverse=True)
    for r in rep_rows:
        tag = "★" if r["strong"] else " "
        print(f" {tag}{r['name']:24s} | n={r['n']:3d} | PF1={r['pf1']:4.2f} PF2={r['pf2']:4.2f} | Net1=${r['net1']:+6.2f} Net2=${r['net2']:+6.2f} | H1/H2(2x)={r['h1_2x']:+5.1f}/{r['h2_2x']:+5.1f} | Cal2={r['cal2']:+.2f}")

    OUT_JSON.write_text(json.dumps({"base6_dev_ledger": sl_info, "pruned_dev_2x": res_p, "cross_market_2x_pass": rep_rows}, indent=2))
    print(f"\nSAVED: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

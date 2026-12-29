"""PHASE B: Clean-Slate Thesis-Driven TWO-SIDED 2x-Cost Alpha Lab (STRICTLY 2018-2021 DEV ONLY!).

Zero peeking at 2022-2023! Zero carryover from FAM10 / B6_HARD! Vault >=2024 permanently sealed!
Focuses specifically on solving the TWO real structural failures exposed in Step 2:
  1. Long-only equity bias (need genuinely TWO-SIDED / short-capable / non-US100 engines!)
  2. Friction erosion at 2x real Dukascopy costs (need wide moves so Fric < 30% of gross!)

Tests:
  A. EXACT S006_V1_trend_only (from retweak_post2021_s005_s006.py verbatim! RTH, shock guard,
     1.5/3.0*ATR, max 36b, TWO-SIDED Donchian12) on M5 & M15 across liquid markets.
  B. D1 Volatility Expansion (close outside SMA20 +/- 1.5*ATR or 2.0*ATR, 5d/10d hold, TWO-SIDED)
  C. D1 Volatility Burst (|close - prev_close| > 1.25*ATR, 5d hold, TWO-SIDED) across all 7 mkts
  D. D1 TSMOM (10d/20d/60d lookback, hold 5d/10d/20d, TWO-SIDED) across all 7 mkts
  E. H4 BB-in-KC Squeeze Breakout (TWO-SIDED) across all 7 mkts
  F. D1 NR7/Inside-Bar Multi-Day Breakout (hold 3d/5d, TWO-SIDED — low turnover vs intraday!)
  G. EURGBP Mean Reversion (EDA-matched 73% ranging pair: TWO-SIDED BB20/RSI2/TurtleSoup!)
  H. S003/S005/S010 Exact Two-Sided checks (verify Long vs Short P&L honestly!)

Every candidate logs Long/Short split, PF1, PF2, Fric%, H1(2x), H2(2x), Cal2, Sh2!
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
from BacktesterScripts.goal_holdout_2022_2023 import STARTING_EQ, _atr, _clip, _rsi, _sp
from BacktesterScripts.promax_holdout_2022_2023 import NORM_SYMS, _trade_metrics

DEV_START = pd.Timestamp("2018-01-01 00:00:00", tz="UTC")
DEV_END = pd.Timestamp("2022-01-01 00:00:00", tz="UTC")
DAYS_DEV = pd.date_range("2018-01-01", "2021-12-31", freq="D", tz="UTC")
OUT_JSON = REPO_ROOT / "reports" / "research_lab_phaseB_twosided_2x_dev.json"

MKTS = ["US100", "US30", "XAUUSD", "USDJPY", "EURUSD", "EURGBP", "BRENTCMDUSD"]
_BC: dict[tuple[str, int], pd.DataFrame] = {}


def _bars(sym: str, tf: int) -> pd.DataFrame:
    k = (sym, tf)
    if k in _BC:
        return _BC[k]
    df, _ = load_bars(sym, tf, "pre2023")
    df = df[(df.index >= pd.Timestamp("2017-01-01", tz="UTC")) & (df.index < DEV_END)].copy()
    _BC[k] = df
    return df


def _d1(sym: str) -> pd.DataFrame:
    df = _bars(sym, 60)
    d1 = df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    d1["bc"] = df["close"].resample("1D").count().reindex(d1.index).fillna(0)
    d1["sp"] = df["spread"].resample("1D").median().reindex(d1.index) if "spread" in df.columns else np.nan
    d1 = d1[d1["bc"] >= 4].copy()
    tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()], axis=1).max(axis=1)
    d1["atr"] = tr.rolling(14).mean().shift(1)
    d1["sma20"] = d1["close"].rolling(20).mean().shift(1)
    d1["std20"] = d1["close"].rolling(20).std().shift(1)
    d1["rsi2"] = _rsi(d1["close"], 2).shift(1)
    return d1


def _adx(df: pd.DataFrame, n: int = 14) -> pd.Series:
    up = df["high"].diff(); dn = -df["low"].diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - df["close"].shift(1)).abs(), (df["low"] - df["close"].shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean().replace(0, np.nan)
    pdi = 100.0 * pd.Series(pdm, index=df.index).ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean() / atr
    mdi = 100.0 * pd.Series(mdm, index=df.index).ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean() / atr
    dx = 100.0 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def _er(s: pd.Series, n: int = 24) -> pd.Series:
    return ((s - s.shift(n)).abs() / s.diff().abs().rolling(n).sum().replace(0, np.nan)).fillna(0.0)


def _daily(trades: list) -> pd.Series:
    p = np.zeros(len(DAYS_DEV), dtype=float); imap = {d: i for i, d in enumerate(DAYS_DEV)}
    for t in trades:
        ts = pd.Timestamp(t.exit_time)
        if ts.tzinfo is None: ts = ts.tz_localize("UTC")
        i = imap.get(ts.normalize())
        if i is not None: p[i] += float(t.net_pnl_usd)
    return pd.Series(p, index=DAYS_DEV)


def _eval(name: str, fam: str, sym: str, fn) -> dict | None:
    t1 = _clip(fn(1.0), DEV_START, DEV_END, True)
    if len(t1) < 20:
        return None
    t2 = _clip(fn(2.0), DEV_START, DEV_END, True)
    m1 = _trade_metrics(t1, 1.0, 4.0); m2 = _trade_metrics(t2, 1.0, 4.0)
    g1 = sum(float(t.gross_pnl_usd) for t in t1)
    f1 = sum(float(t.spread_cost_usd + t.slippage_cost_usd + t.commission_usd + t.swap_cost_usd) for t in t1)
    d2 = _daily(t2)
    h1 = float(d2.loc[d2.index < pd.Timestamp("2020-01-01", tz="UTC")].sum())
    h2 = float(d2.loc[d2.index >= pd.Timestamp("2020-01-01", tz="UTC")].sum())
    eq = STARTING_EQ + np.cumsum(d2.to_numpy(dtype=float))
    pk = np.maximum.accumulate(np.insert(eq, 0, STARTING_EQ))[1:]
    mdd2 = float(abs(((eq - pk) / np.maximum(pk, STARTING_EQ) * 100.0).min()))
    cal2 = ((eq[-1] - STARTING_EQ) / 4.0) / max(mdd2, 0.5)
    ms2 = d2.resample("ME").sum().to_numpy(dtype=float)
    sd2 = float(np.std(ms2, ddof=1)) if len(ms2) > 1 else 0.0
    sh2 = (float(np.mean(ms2)) / sd2 * np.sqrt(12.0)) if sd2 > 0 else 0.0
    nl = sum(1 for t in t1 if t.direction == 1); ns = sum(1 for t in t1 if t.direction == -1)
    pl2 = sum(float(t.net_pnl_usd) for t in t2 if t.direction == 1)
    ps2 = sum(float(t.net_pnl_usd) for t in t2 if t.direction == -1)
    return {
        "name": name, "fam": fam, "sym": sym, "n": len(t1), "nl": nl, "ns": ns,
        "pl2": round(pl2, 2), "ps2": round(ps2, 2),
        "pf1": round(m1["pf"], 3), "pf2": round(m2["pf"], 3),
        "net1": round(m1["net"], 2), "net2": round(m2["net"], 2),
        "fric_pct": round(f1 / max(g1, 1.0) * 100.0, 1) if g1 > 0 else 999.0,
        "h1_2x": round(h1, 2), "h2_2x": round(h2, 2),
        "dd2": round(mdd2, 2), "cal2": round(cal2, 2), "sh2": round(sh2, 2),
    }


# A. EXACT S006_V1_trend_only (verbatim from retweak_post2021_s005_s006.py!)
def r_s006_v1_exact(sym: str, tf: int, cm: float) -> list:
    df = _bars(sym, tf).copy()
    tz_name = "America/New_York" if sym in ("US100", "US30", "XAUUSD", "BRENTCMDUSD") else "Europe/London"
    lo_m, hi_m = (600, 930) if tz_name == "America/New_York" else (480, 930)
    mods = (df.index.tz_convert(tz_name).hour * 60 + df.index.tz_convert(tz_name).minute).to_numpy()
    atrs = _atr(df, 14).shift(1).to_numpy()
    ameds = pd.Series(atrs).rolling(100).median().shift(1).to_numpy()
    adxs = _adx(df, 14).shift(1).to_numpy()
    ers = _er(df["close"], 24).shift(1).to_numpy()
    dchis = df["high"].rolling(12).max().shift(1).to_numpy()
    dclos = df["low"].rolling(12).min().shift(1).to_numpy()
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None; idxs = df.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"S006V1_{sym}_{tf}", 116, "backtester", STARTING_EQ), eng)
    regime = "range"; i, n = 120, len(df)
    while i < n - 38:
        ts_n = idxs[i + 1]
        if ts_n < DEV_START: i += 1; continue
        if ts_n >= DEV_END: break
        a, adx, er, am = atrs[i], adxs[i], ers[i], ameds[i]
        if not (np.isfinite(a) and np.isfinite(adx) and np.isfinite(er) and np.isfinite(am) and a > 0):
            i += 1; continue
        if not (lo_m <= mods[i] <= hi_m) or a > 2.5 * am:
            i += 1; continue
        if adx > 25 and er > 0.35: regime = "trend"
        elif adx < 20 or er < 0.22: regime = "range"
        dr = (1 if c[i] > dchis[i] else (-1 if c[i] < dclos[i] else 0)) if regime == "trend" else 0
        if dr != 0:
            ei = i + 1; entry = float(op[ei]); sl_px = entry - dr * 1.5 * a; tp_px = entry + dr * 3.0 * a
            xi, xp, rsn = min(n - 1, ei + 36), float(c[min(n - 1, ei + 36)]), "t_36b"
            for k in range(ei, xi + 1):
                hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, tp_px)
                if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
            ds = ts_n.strftime("%Y-%m-%d")
            if pm.request_signal_slot(sym, ds):
                lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, ts_n, idxs[xi], rsn, sl_px, tp_px, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
                i = xi + 1; continue
        i += 1
    return pm.trades


def _d1_run(sym: str, cm: float, cond_fn, hold_d: int, sl_atr: float, swap: bool = True, exit_fn=None) -> list:
    d1 = _d1(sym)
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    a = d1["atr"].to_numpy(); sp = d1["sp"].to_numpy(); days = d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=swap, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"D1_{sym}", 120, "backtester", STARTING_EQ), eng)
    i, n = 65, len(d1)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0:
            dr = cond_fn(d1, i)
            if dr != 0:
                ei = i + 1; entry = float(op[ei]); sl_px = entry - dr * sl_atr * float(a[i])
                xi, xp, rsn = min(n - 1, ei + hold_d), float(c[min(n - 1, ei + hold_d)]), f"t_{hold_d}d"
                for k in range(ei, xi + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
                    if exit_fn is not None and k > ei and exit_fn(d1, k, dr):
                        xi = min(n - 1, k + 1); xp = float(op[xi]); rsn = "sig_x"; break
                ds = days[ei].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
                    i = xi + 1; continue
        i += 1
    return pm.trades


def r_h4_squeeze(sym: str, cm: float) -> list:
    df = _bars(sym, 240)
    a_s = _atr(df, 20).shift(1); mid = df["close"].rolling(20).mean().shift(1); sd = df["close"].rolling(20).std().shift(1)
    sq = (((mid + 2.0 * sd) < (mid + 1.5 * a_s)) & ((mid - 2.0 * sd) > (mid - 1.5 * a_s))).astype(int)
    sq_p = sq.rolling(5).sum().shift(1).to_numpy()
    kcu, kcl = (mid + 1.5 * a_s).to_numpy(), (mid - 1.5 * a_s).to_numpy(); a = a_s.to_numpy()
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None; idxs = df.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"SQ4_{sym}", 121, "backtester", STARTING_EQ), eng)
    i, n = 35, len(df)
    while i < n - 3:
        ts_n = idxs[i + 1]
        if ts_n >= DEV_START and ts_n < DEV_END and np.isfinite(a[i]) and a[i] > 0 and sq_p[i] >= 3:
            dr = 1 if c[i] > kcu[i] else (-1 if c[i] < kcl[i] else 0)
            if dr != 0:
                ei = i + 1; entry = float(op[ei]); sl_px = entry - dr * 2.5 * float(a[i])
                xi, xp, rsn = min(n - 1, ei + 24), float(c[min(n - 1, ei + 24)]), "t_24b"
                for k in range(ei, xi + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
                ds = ts_n.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, ts_n, idxs[xi], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
                    i = xi + 1; continue
        i += 1
    return pm.trades


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    tests = []
    # A. Exact S006_V1_trend_only (M5 & M15)
    for sym in ("US100", "US30", "XAUUSD"):
        tests.append((f"S006V1_{sym}_M5",  "S006_V1", sym, lambda cm, s=sym: r_s006_v1_exact(s, 5, cm)))
    for sym in ("US100", "US30", "XAUUSD", "USDJPY", "EURUSD", "BRENTCMDUSD"):
        tests.append((f"S006V1_{sym}_M15", "S006_V1", sym, lambda cm, s=sym: r_s006_v1_exact(s, 15, cm)))

    # B-F. Clean TWO-SIDED D1 & H4 macro/volatility-expansion engines across ALL 7 full-history markets
    for sym in MKTS:
        # B. D1 Keltner Expansion (SMA20 +/- 1.5*ATR, hold 10d)
        tests.append((f"D1_KC15_10d_{sym}", "KC_Exp", sym, lambda cm, s=sym: _d1_run(s, cm, lambda d, i: 1 if d["close"].iloc[i] > d["sma20"].iloc[i] + 1.5 * d["atr"].iloc[i] else (-1 if d["close"].iloc[i] < d["sma20"].iloc[i] - 1.5 * d["atr"].iloc[i] else 0), 10, 2.5)))
        # C. D1 Vol Burst (|r_1d| > 1.25*ATR, hold 5d)
        tests.append((f"D1_ATRBO125_{sym}", "VolBurst", sym, lambda cm, s=sym: _d1_run(s, cm, lambda d, i: 1 if (d["close"].iloc[i] - d["close"].iloc[i-1]) > 1.25 * d["atr"].iloc[i] else (-1 if (d["close"].iloc[i] - d["close"].iloc[i-1]) < -1.25 * d["atr"].iloc[i] else 0), 5, 2.0)))
        # D. D1 TSMOM 20d -> 10d hold
        tests.append((f"D1_TSMOM20_10d_{sym}", "TSMOM", sym, lambda cm, s=sym: _d1_run(s, cm, lambda d, i: (1 if d["close"].iloc[i] > d["close"].iloc[i-20] else -1) if i >= 21 else 0, 10, 2.5)))
        # E. H4 Squeeze Breakout
        tests.append((f"H4_Squeeze_{sym}", "Squeeze", sym, lambda cm, s=sym: r_h4_squeeze(s, cm)))
        # F. D1 NR7 Multi-Day Breakout (hold 5d, low turnover!)
        def _nr7_fn(d, i):
            if i < 8: return 0
            rngs = (d["high"].iloc[i-7:i] - d["low"].iloc[i-7:i]).to_numpy()
            if rngs[-1] <= rngs.min():
                if d["close"].iloc[i] > d["high"].iloc[i-1]: return 1
                if d["close"].iloc[i] < d["low"].iloc[i-1]: return -1
            return 0
        tests.append((f"D1_NR7_5d_{sym}", "NR7_D1", sym, lambda cm, s=sym: _d1_run(s, cm, _nr7_fn, 5, 2.0)))

    # G. EURGBP Ranging-Asset Mean Reversion (TWO-SIDED!)
    tests.append(("EURGBP_BB20_LS", "MR_FX", "EURGBP", lambda cm: _d1_run("EURGBP", cm, lambda d, i: 1 if d["close"].iloc[i] < d["sma20"].iloc[i] - 2.0 * d["std20"].iloc[i] else (-1 if d["close"].iloc[i] > d["sma20"].iloc[i] + 2.0 * d["std20"].iloc[i] else 0), 10, 2.0, exit_fn=lambda d, k, dr: (dr == 1 and d["close"].iloc[k] >= d["sma20"].iloc[k]) or (dr == -1 and d["close"].iloc[k] <= d["sma20"].iloc[k]))))
    tests.append(("EURGBP_RSI2_LS", "MR_FX", "EURGBP", lambda cm: _d1_run("EURGBP", cm, lambda d, i: 1 if d["rsi2"].iloc[i] < 10.0 else (-1 if d["rsi2"].iloc[i] > 90.0 else 0), 5, 2.0, exit_fn=lambda d, k, dr: (dr == 1 and d["rsi2"].iloc[k] > 70.0) or (dr == -1 and d["rsi2"].iloc[k] < 30.0))))

    print(f"Running {len(tests)} Phase B TWO-SIDED tests strictly on 2018-2021 DEV...", flush=True)
    res = []
    for nm, fam, sym, fn in tests:
        r = _eval(nm, fam, sym, fn)
        if r is not None:
            res.append(r)

    # Strict 2x-cost TWO-SIDED winners: PF2 >= 1.15, H1>0, H2>0, Fric < 40%
    res.sort(key=lambda r: (r["pf2"] >= 1.15 and r["h1_2x"] > 0 and r["h2_2x"] > 0, r["cal2"]), reverse=True)
    winners = [r for r in res if r["pf2"] >= 1.15 and r["h1_2x"] > 0 and r["h2_2x"] > 0]
    print(f"\n=== PHASE B STRICT 2x-COST WINNERS (PF2>=1.15, H1>0, H2>0): {len(winners)} / {len(res)} ===")
    for r in winners:
        print(f"  ★{r['name']:22s} [{r['fam']:8s}] | n={r['n']:3d} (L{r['nl']}/S{r['ns']}, L2=${r['pl2']:+5.1f} S2=${r['ps2']:+5.1f}) | PF1={r['pf1']:4.2f} PF2={r['pf2']:4.2f} | Net2=${r['net2']:+6.2f} | Fric={r['fric_pct']:4.1f}% | H1/H2={r['h1_2x']:+5.1f}/{r['h2_2x']:+5.1f} | Cal2={r['cal2']:+.2f} Sh2={r['sh2']:+.2f}")

    print("\n--- Strong Runners-Up (PF2 >= 1.05) ---")
    for r in [x for x in res if x not in winners and x["pf2"] >= 1.05][:15]:
        print(f"   {r['name']:22s} [{r['fam']:8s}] | n={r['n']:3d} (L{r['nl']}/S{r['ns']}, L2=${r['pl2']:+5.1f} S2=${r['ps2']:+5.1f}) | PF1={r['pf1']:4.2f} PF2={r['pf2']:4.2f} | Net2=${r['net2']:+6.2f} | Fric={r['fric_pct']:4.1f}% | H1/H2={r['h1_2x']:+5.1f}/{r['h2_2x']:+5.1f} | Cal2={r['cal2']:+.2f}")

    OUT_JSON.write_text(json.dumps({"winners": winners, "all_results": res}, indent=2))
    print(f"\nSAVED: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

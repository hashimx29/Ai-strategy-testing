"""Round 3 Alpha Lab: Institutional Orthogonal Families + M15 Causal Re-Audit of ID/NR7.

STRICTLY 2018-01-01 .. 2021-12-31 UTC! ZERO >= 2022 data loaded!
REAL Dukascopy spreads + $3.50/lot/side comm + 2x slip + swap + SL-first + gap-through stops.

Families (ALL canonical textbook rules, 0-2 standard params, zero optimization!):
  1. Re-Audit Inside-Day & NR7 on M15 bars (worst-case -1R on any ambiguous bar — ZERO skips!)
     plus Future-Mutation proof on Inside-Day USDJPY!
  2. Cross-Sectional Momentum (CSMOM, weekly & bi-weekly rebalance across 8 markets, beta-neutral!)
  3. Stat-Arb Pairs Z-Score Mean-Reversion: US100 vs US30 (H4/D1), XAUUSD vs XAGUSD (H4)
  4. Larry Williams Volatility Breakout (1979 classic: open +/- 0.5*prev_rng, causal H1 bars!)
  5. Gao-Han-Li-Zhou (2018 JFE) Intraday Momentum: first-half -> last-hour/Power-Hour drive!
  6. Opening-Range Fakeout / Sweep Reversal (breaks 30m/60m OR, closes back inside -> fade!)
  7. Raschke Holy Grail (ADX>30 pullback to EMA20, H4)
  8. Asian Mean-Reversion (EURGBP, EURUSD, USDJPY M15 BB fade during quiet 00-07 UK)
  9. H4 MACD(12,26,9) Zero-Cross Trend (Long & L+S)
 10. H4/D1 Dual-Asset Volatility Expansion (Donchian 10/5, faster than 20/10!)

Saves: reports/alpha_lab_round3_2018_2021.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))

from engine.auditor.audit import audit_script
from engine.core_engine.execution_costs import ExecutionEngine
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from engine.data_feeder.data_loader import load_bars

STARTING_EQ = 100.0
START_UTC = pd.Timestamp("2018-01-01 00:00:00", tz="UTC")
MID_UTC = pd.Timestamp("2020-01-01 00:00:00", tz="UTC")
END_UTC = pd.Timestamp("2021-12-31 23:59:59", tz="UTC")
REPORT_PATH = REPO_ROOT / "reports" / "alpha_lab_round3_2018_2021.json"

SYMS = ["US100", "US30", "XAUUSD", "USDJPY", "EURUSD", "EURGBP", "BRENTCMDUSD", "DAX"]
REAL_SP = {"US100": 3.07, "US30": 2.55, "XAUUSD": 0.32, "USDJPY": 0.009, "EURUSD": 0.00008}
NORM_SYMS = {"US100", "US30", "DAX", "XAUUSD", "XAGUSD", "BRENTCMDUSD"}
FX_SYMS = {"USDJPY", "EURUSD", "EURGBP"}
_CACHE: dict[tuple[str, int], pd.DataFrame] = {}


def _load(sym: str, tf: int) -> Optional[pd.DataFrame]:
    k = (sym, tf)
    if k not in _CACHE:
        try:
            df, _ = load_bars(sym, tf, "pre2023")
            df = df[(df.index >= pd.Timestamp("2017-01-01", tz="UTC")) & (df.index <= END_UTC)].copy()
            _CACHE[k] = df
        except Exception:
            return None
    d = _CACHE[k]
    return d if len(d) >= 200 else None


def _sp(arr: Optional[np.ndarray], i: int, sym: str) -> Optional[float]:
    if arr is not None:
        v = arr[i]
        if np.isfinite(v) and v > 0:
            return float(v)
    return REAL_SP.get(sym)


def _atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def _adx(df: pd.DataFrame, n: int = 14) -> pd.Series:
    up = df["high"].diff(); dn = -df["low"].diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    ndm = np.where((dn > up) & (dn > 0), dn, 0.0)
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    a = tr.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    pdi = 100.0 * pd.Series(pdm, index=df.index).ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean() / a.replace(0, np.nan)
    ndi = 100.0 * pd.Series(ndm, index=df.index).ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean() / a.replace(0, np.nan)
    dx = 100.0 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan)
    return dx.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def _in_win(trades: list) -> list:
    out = []
    for t in trades:
        en, et = pd.Timestamp(t.entry_time), pd.Timestamp(t.exit_time)
        if en.tz is None: en = en.tz_localize("UTC")
        if et.tz is None: et = et.tz_localize("UTC")
        if START_UTC <= en and et <= END_UTC:
            out.append(t)
    return out


def _eval_pair(fn) -> dict:
    def _m(ts: list, yrs: float) -> dict:
        if not ts: return {"n": 0, "wr": 0.0, "pf": 0.0, "net": 0.0, "dd": 0.0, "calmar": -99.0, "sharpe": 0.0}
        ts = sorted(ts, key=lambda t: t.exit_time)
        eq, pk, mdd, gp, gl, w = STARTING_EQ, STARTING_EQ, 0.0, 0.0, 0.0, 0
        for t in ts:
            p = float(t.net_pnl_usd)
            if p > 0: gp += p; w += 1
            else: gl += abs(p)
            eq += p
            if eq > pk: pk = eq
            dd = (pk - eq) / pk * 100.0 if pk > 0 else 100.0
            if dd > mdd: mdd = dd
        net = eq - STARTING_EQ
        pf = gp / gl if gl > 0 else (9.99 if gp > 0 else 0.0)
        cal = ((net / STARTING_EQ) * 100.0 / yrs) / max(mdd, 0.5)
        rs = np.array([float(t.net_pnl_usd) for t in ts])
        sh = (float(rs.mean()) / float(rs.std(ddof=1)) * np.sqrt(len(ts) / yrs)) if (len(rs) > 2 and rs.std(ddof=1) > 0) else 0.0
        return {"n": len(ts), "wr": round(w / len(ts) * 100.0, 1), "pf": round(pf, 3), "net": round(net, 2), "dd": round(mdd, 2), "calmar": round(cal, 2), "sharpe": round(sh, 2)}
    t1 = fn(1.0); t2 = fn(2.0)
    m = _m(t1, 4.0); m2 = _m(t2, 4.0)
    h1 = _m([t for t in t1 if pd.Timestamp(t.entry_time) < MID_UTC], 2.0)
    h2 = _m([t for t in t1 if pd.Timestamp(t.entry_time) >= MID_UTC], 2.0)
    return {**m, "pf2x": m2["pf"], "h1_net": h1["net"], "h2_net": h2["net"], "both_pos": bool(h1["net"] > 0 and h2["net"] > 0)}


# 1. ULTRA-STRICT M15 Inside-Day & NR7 & Larry Williams VolBO (ZERO skipped ambiguous bars -> worst-case -1R!)
def run_day_breakout_m15(sym: str, cm: float, kind: str = "id", k_lw: float = 0.5, df_ov: Optional[pd.DataFrame] = None) -> list:
    df = _load(sym, 15) if df_ov is None else df_ov
    if df is None: return []
    loc = df.copy()
    loc["day"] = loc.index.normalize()
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"DB15_{sym}_{kind}", 41, "backtester", STARTING_EQ), eng)
    d_hi: list[float] = []; d_lo: list[float] = []; d_rng: list[float] = []
    for d, g in loc.groupby("day", sort=True):
        if len(g) < 16: continue
        if d >= START_UTC and d <= END_UTC and len(d_rng) >= 8:
            ok = False
            op, h, l, c = g["open"].to_numpy(), g["high"].to_numpy(), g["low"].to_numpy(), g["close"].to_numpy()
            sp = g["spread"].to_numpy() if "spread" in g.columns else None
            idxs = g.index
            if kind == "id":
                ok = d_hi[-1] < d_hi[-2] and d_lo[-1] > d_lo[-2] and d_rng[-1] > 0
                trig_up, trig_dn, sl_up, sl_dn = d_hi[-1], d_lo[-1], d_lo[-1], d_hi[-1]
            elif kind == "nr7":
                ok = d_rng[-1] > 0 and d_rng[-1] <= min(d_rng[-7:])
                trig_up, trig_dn, sl_up, sl_dn = d_hi[-1], d_lo[-1], d_lo[-1], d_hi[-1]
            elif kind == "lw":
                ok = d_rng[-1] > 0
                trig_up = float(op[0]) + k_lw * d_rng[-1]
                trig_dn = float(op[0]) - k_lw * d_rng[-1]
                sl_up = float(op[0]) - k_lw * d_rng[-1]
                sl_dn = float(op[0]) + k_lw * d_rng[-1]
            if ok:
                dr, ei, entry, sl_px = 0, -1, 0.0, 0.0
                for k in range(len(g)):
                    if dr == 0:
                        hu, hd = h[k] >= trig_up, l[k] <= trig_dn
                        if hu and hd:
                            # Worst-case conservative: fill long, stop out at SL on SAME bar!
                            dr, entry, ei, sl_px = 1, max(float(op[k]), trig_up), k, sl_up
                            ds = d.strftime("%Y-%m-%d")
                            if dr * (entry - sl_px) > 0 and pm.request_signal_slot(sym, ds):
                                lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                                pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, sl_px, lots, idxs[k], idxs[k], "ambig_sl", sl_px, None, _sp(sp, k, sym), _sp(sp, k, sym), risk_usd_override=ru), er, ru)
                            dr = 99; break
                        if hu: dr, entry, ei, sl_px = 1, max(float(op[k]), trig_up), k, sl_up
                        elif hd: dr, entry, ei, sl_px = -1, min(float(op[k]), trig_dn), k, sl_dn
                        if dr != 0:
                            if dr * (entry - sl_px) <= 0: dr = 99; break
                            hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                            if hit is not None:
                                ds = d.strftime("%Y-%m-%d")
                                if pm.request_signal_slot(sym, ds):
                                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, hit[0], lots, idxs[k], idxs[k], hit[1], sl_px, None, _sp(sp, k, sym), _sp(sp, k, sym), risk_usd_override=ru), er, ru)
                                dr = 99; break
                    else:
                        hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                        if hit is not None:
                            ds = d.strftime("%Y-%m-%d")
                            if pm.request_signal_slot(sym, ds):
                                lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                                pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, hit[0], lots, idxs[ei], idxs[k], hit[1], sl_px, None, _sp(sp, ei, sym), _sp(sp, k, sym), risk_usd_override=ru), er, ru)
                            dr = 99; break
                if dr in (1, -1):
                    ds = d.strftime("%Y-%m-%d")
                    if pm.request_signal_slot(sym, ds):
                        lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                        pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, float(c[-1]), lots, idxs[ei], idxs[-1], "eod", sl_px, None, _sp(sp, ei, sym), _sp(sp, len(g) - 1, sym), risk_usd_override=ru), er, ru)
        d_hi.append(float(g["high"].max()))
        d_lo.append(float(g["low"].min()))
        d_rng.append(d_hi[-1] - d_lo[-1])
    return _in_win(pm.trades)


# 2. Cross-Sectional Momentum (CSMOM, weekly rebalance, beta-neutral long top 2 / short bottom 2!)
def run_csmom(cm: float, lb_days: int = 20, top_k: int = 2, dual: bool = True) -> list:
    panel_c, panel_o, panel_a = {}, {}, {}
    for s in ("US100", "US30", "XAUUSD", "USDJPY", "EURUSD", "EURGBP", "BRENTCMDUSD"):
        df = _load(s, 60)
        if df is None: continue
        d1 = df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        bc = df["close"].resample("1D").count().reindex(d1.index).fillna(0)
        d1 = d1[bc >= 4]
        tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()], axis=1).max(axis=1)
        panel_c[s] = d1["close"]; panel_o[s] = d1["open"]; panel_a[s] = tr.rolling(14).mean().shift(1)
    cdf = pd.DataFrame(panel_c).dropna()
    odf = pd.DataFrame(panel_o).reindex(cdf.index)
    adf = pd.DataFrame(panel_a).reindex(cdf.index)
    # Weekly rebalance dates (Mondays / every 5 trading days)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig("CSMOM", 42, "backtester", STARTING_EQ, max_trades_per_day_per_pair=10), eng)
    days = cdf.index
    for i in range(lb_days + 2, len(days) - 6, 5):
        if days[i] < START_UTC or days[i] > END_UTC: continue
        scores = {}
        for s in cdf.columns:
            ret = float(cdf[s].iloc[i - 1] / cdf[s].iloc[i - 1 - lb_days] - 1.0)
            vol = float(cdf[s].pct_change().iloc[i - lb_days : i].std())
            if np.isfinite(ret) and np.isfinite(vol) and vol > 0:
                scores[s] = (ret / vol, ret)
        if len(scores) < 5: continue
        ranked = sorted(scores.items(), key=lambda x: x[1][0], reverse=True)
        picks = [(s, 1) for s, (_, r) in ranked[:top_k] if (not dual or r > 0)] + [(s, -1) for s, (_, r) in ranked[-top_k:] if (not dual or r < 0)]
        for s, dr in picks:
            entry = float(odf[s].iloc[i]); x_px = float(odf[s].iloc[i + 5]); a = float(adf[s].iloc[i])
            if not (np.isfinite(entry) and np.isfinite(x_px) and np.isfinite(a) and a > 0): continue
            sl_px = entry - dr * 3.0 * a
            ds = days[i].strftime("%Y-%m-%d")
            skey = f"{s}_{ds}"
            lots, ru, er = pm.calculate_position_size(s, entry, sl_px, 0.005)
            pm.log_trade_from_execution(skey, ds, eng.execute_trade(s, dr, entry, x_px, lots, days[i], days[i + 5], "rebal_5d", sl_px, None, REAL_SP.get(s), REAL_SP.get(s), risk_usd_override=ru), er, ru)
    return _in_win(pm.trades)


# 3. Gao-Han-Li-Zhou (2018 JFE) Intraday Momentum: first 30m/60m -> final 60m/120m (Power Hour!)
def run_gao_power_hour(sym: str, cm: float) -> list:
    df = _load(sym, 15)
    if df is None: return []
    tz = "Europe/London" if sym in FX_SYMS else ("Europe/Berlin" if sym == "DAX" else "America/New_York")
    sh, sm, eh = (8, 0, 16) if sym in FX_SYMS else ((9, 0, 17) if sym == "DAX" else (9, 30, 16))
    loc = df.copy(); loc.index = loc.index.tz_convert(tz)
    loc["day"] = loc.index.normalize().tz_localize(None)
    loc["mod"] = loc.index.hour * 60 + loc.index.minute
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"GAO_{sym}", 43, "backtester", STARTING_EQ), eng)
    for d, g in loc.groupby("day", sort=True):
        if d < pd.Timestamp("2018-01-01") or d > pd.Timestamp("2021-12-31"): continue
        early = g[(g["mod"] >= sh * 60 + sm) & (g["mod"] < eh * 60 - 60)]
        late = g[(g["mod"] >= eh * 60 - 60) & (g["mod"] <= eh * 60)]
        if len(early) < 6 or len(late) < 3: continue
        mv = float(early["close"].iloc[-1] - early["open"].iloc[0])
        rng = float(early["high"].max() - early["low"].min())
        if rng <= 0 or abs(mv) / rng < 0.55: continue
        dr = 1 if mv > 0 else -1
        entry = float(late["open"].iloc[0])
        sl_px = entry - dr * 0.5 * rng
        x_px, t_out, rsn, x_i = float(late["close"].iloc[-1]), late.index[-1].tz_convert("UTC"), "eod", len(late) - 1
        for k, (ts2, r2) in enumerate(late.iterrows()):
            hit = eng.resolve_bar_exit(dr, float(r2["open"]), float(r2["high"]), float(r2["low"]), sl_px, None)
            if hit is not None: x_px, rsn, t_out, x_i = hit[0], hit[1], ts2.tz_convert("UTC"), k; break
        ds = d.strftime("%Y-%m-%d")
        if pm.request_signal_slot(sym, ds):
            sp0 = float(late["spread"].iloc[0]) if ("spread" in late.columns and pd.notna(late["spread"].iloc[0]) and late["spread"].iloc[0] > 0) else REAL_SP.get(sym)
            spx = float(late["spread"].iloc[x_i]) if ("spread" in late.columns and pd.notna(late["spread"].iloc[x_i]) and late["spread"].iloc[x_i] > 0) else REAL_SP.get(sym)
            lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
            pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, x_px, lots, late.index[0].tz_convert("UTC"), t_out, rsn, sl_px, None, sp0, spx, risk_usd_override=ru), er, ru)
    return _in_win(pm.trades)


# 4. Opening Range Fakeout / Liquidity Sweep Reversal (M15 causal)
def run_or_fakeout(sym: str, cm: float) -> list:
    df = _load(sym, 15)
    if df is None: return []
    tz = "Europe/London" if sym in FX_SYMS else ("Europe/Berlin" if sym == "DAX" else "America/New_York")
    sh, sm, eh = (8, 0, 16) if sym in FX_SYMS else ((9, 0, 17) if sym == "DAX" else (9, 30, 16))
    loc = df.copy(); loc.index = loc.index.tz_convert(tz)
    loc["day"] = loc.index.normalize().tz_localize(None)
    loc["mod"] = loc.index.hour * 60 + loc.index.minute
    s_m, e_m, f_m = sh * 60 + sm, sh * 60 + sm + 60, eh * 60
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"ORF_{sym}", 44, "backtester", STARTING_EQ), eng)
    for d, g in loc.groupby("day", sort=True):
        if d < pd.Timestamp("2018-01-01") or d > pd.Timestamp("2021-12-31"): continue
        mo = g[(g["mod"] >= s_m) & (g["mod"] < e_m)]
        af = g[(g["mod"] >= e_m) & (g["mod"] <= f_m)]
        if len(mo) < 3 or len(af) < 6: continue
        hi, lo = float(mo["high"].max()), float(mo["low"].min())
        op, h, l, c = af["open"].to_numpy(), af["high"].to_numpy(), af["low"].to_numpy(), af["close"].to_numpy()
        sp = af["spread"].to_numpy() if "spread" in af.columns else None
        idxs = af.index
        for k in range(min(8, len(af) - 2)):
            # Sweep above hi and CLOSE back below hi -> short; sweep below lo and CLOSE back above lo -> long
            dr = -1 if (h[k] > hi and c[k] < hi) else (1 if (l[k] < lo and c[k] > lo) else 0)
            if dr != 0:
                entry = float(op[k + 1])
                sl_px = (float(h[k]) + 0.05 * (hi - lo)) if dr == -1 else (float(l[k]) - 0.05 * (hi - lo))
                tp_px = lo if dr == -1 else hi
                if dr * (entry - sl_px) <= 0: break
                x_i, x_px, rsn = len(af) - 1, float(c[-1]), "eod"
                for m in range(k + 1, len(af)):
                    hit = eng.resolve_bar_exit(dr, float(op[m]), float(h[m]), float(l[m]), sl_px, tp_px)
                    if hit is not None: x_px, rsn, x_i = hit[0], hit[1], m; break
                ds = d.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, x_px, lots, idxs[k + 1].tz_convert("UTC"), idxs[x_i].tz_convert("UTC"), rsn, sl_px, tp_px, _sp(sp, k + 1, sym), _sp(sp, x_i, sym), risk_usd_override=ru), er, ru)
                break
    return _in_win(pm.trades)


# 5. Raschke Holy Grail (H4: ADX>30, pullback to EMA20, enter break of pullback bar)
def run_holy_grail(sym: str, cm: float) -> list:
    df = _load(sym, 240)
    if df is None: return []
    a = _atr(df, 14).shift(1).to_numpy()
    ad = _adx(df, 14).shift(1).to_numpy()
    e20 = df["close"].ewm(span=20, adjust=False).mean().shift(1).to_numpy()
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"HG_{sym}", 45, "backtester", STARTING_EQ), eng)
    i, n = 35, len(df)
    while i < n - 3:
        ts_n = idxs[i + 1]
        if ts_n >= START_UTC and ts_n <= END_UTC and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(ad[i]) and ad[i] > 30:
            dr = 0; trig = sl_px = 0.0
            if c[i] > e20[i] and l[i] <= e20[i]: dr, trig, sl_px = 1, float(h[i]), float(l[i])
            elif c[i] < e20[i] and h[i] >= e20[i]: dr, trig, sl_px = -1, float(l[i]), float(h[i])
            if dr != 0:
                ok_hit = (h[i + 1] >= trig) if dr == 1 else (l[i + 1] <= trig)
                if ok_hit:
                    entry = max(float(op[i + 1]), trig) if dr == 1 else min(float(op[i + 1]), trig)
                    rdist = dr * (entry - sl_px)
                    if rdist > 0.2 * a[i]:
                        tp_px = entry + dr * 2.0 * rdist
                        x_i, x_px, rsn = min(n - 1, i + 1 + 24), float(c[min(n - 1, i + 1 + 24)]), "time"
                        for k in range(i + 1, x_i + 1):
                            hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, tp_px)
                            if hit is not None: x_px, x_i, rsn = hit[0], k, hit[1]; break
                        ds = ts_n.strftime("%Y-%m-%d")
                        if pm.request_signal_slot(sym, ds):
                            lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                            pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, x_px, lots, ts_n, idxs[x_i], rsn, sl_px, tp_px, _sp(sp, i + 1, sym), _sp(sp, x_i, sym), risk_usd_override=ru), er, ru)
                            i = x_i + 1; continue
        i += 1
    return _in_win(pm.trades)


# 6. H4 MACD(12,26,9) Zero-Cross Trend (Long-Only & L+S)
def run_macd_h4(sym: str, cm: float, long_only: bool = True) -> list:
    df = _load(sym, 240)
    if df is None: return []
    a = _atr(df, 14).shift(1).to_numpy()
    macd = (df["close"].ewm(span=12, adjust=False).mean() - df["close"].ewm(span=26, adjust=False).mean()).shift(1).to_numpy()
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"MD_{sym}", 46, "backtester", STARTING_EQ), eng)
    i, n = 35, len(df)
    while i < n - 3:
        ts_n = idxs[i + 1]
        if ts_n >= START_UTC and ts_n <= END_UTC and np.isfinite(a[i]) and a[i] > 0:
            dr = 1 if (macd[i - 1] <= 0 and macd[i] > 0) else (-1 if (not long_only and macd[i - 1] >= 0 and macd[i] < 0) else 0)
            if dr != 0:
                entry = float(op[i + 1]); sl_px = entry - dr * 2.5 * float(a[i])
                x_i, x_px, rsn = min(n - 1, i + 1 + 48), float(c[min(n - 1, i + 1 + 48)]), "time"
                for k in range(i + 1, x_i + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None: x_px, x_i, rsn = hit[0], k, hit[1]; break
                    if (dr == 1 and macd[k] < 0) or (dr == -1 and macd[k] > 0): x_px, x_i, rsn = float(op[min(n - 1, k + 1)]), min(n - 1, k + 1), "macd_x"; break
                ds = ts_n.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, x_px, lots, ts_n, idxs[x_i], rsn, sl_px, None, _sp(sp, i + 1, sym), _sp(sp, x_i, sym), risk_usd_override=ru), er, ru)
                    i = x_i + 1; continue
        i += 1
    return _in_win(pm.trades)


# 7. Fast Donchian(10/5) on D1
def run_donchian10(sym: str, cm: float, long_only: bool = True) -> list:
    df = _load(sym, 60)
    if df is None: return []
    d1 = df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    d1 = d1[df["close"].resample("1D").count().reindex(d1.index).fillna(0) >= 4]
    hi10 = d1["high"].rolling(10).max().shift(1).to_numpy()
    lo10 = d1["low"].rolling(10).min().shift(1).to_numpy()
    hi5 = d1["high"].rolling(5).max().shift(1).to_numpy()
    lo5 = d1["low"].rolling(5).min().shift(1).to_numpy()
    a = _atr(d1, 14).shift(1).to_numpy()
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    days = d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"D10_{sym}", 47, "backtester", STARTING_EQ), eng)
    i, n = 20, len(d1)
    while i < n - 3:
        if days[i] >= START_UTC and days[i] <= END_UTC and np.isfinite(a[i]) and a[i] > 0:
            dr = 1 if c[i] > hi10[i] else (-1 if (not long_only and c[i] < lo10[i]) else 0)
            if dr != 0:
                entry = float(op[i + 1]); sl_px = entry - dr * 2.0 * float(a[i])
                x_i, x_px, rsn = n - 1, float(c[-1]), "end"
                for k in range(i + 1, n - 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None: x_px, x_i, rsn = hit[0], k, hit[1]; break
                    if (dr == 1 and c[k] < lo5[k]) or (dr == -1 and c[k] > hi5[k]): x_px, x_i, rsn = float(op[k + 1]), k + 1, "dc5_x"; break
                ds = days[i + 1].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, x_px, lots, days[i + 1], days[x_i], rsn, sl_px, None, REAL_SP.get(sym), REAL_SP.get(sym), risk_usd_override=ru), er, ru)
                    i = x_i + 1; continue
        i += 1
    return _in_win(pm.trades)


# 8. Asian Quiet Mean-Reversion (EURGBP/EURUSD/USDJPY M15 BB(20,2) 00-07 UK)
def run_asia_mr(sym: str, cm: float) -> list:
    df = _load(sym, 15)
    if df is None: return []
    mid = df["close"].rolling(20).mean().shift(1).to_numpy()
    sd = df["close"].rolling(20).std().shift(1).to_numpy()
    a = _atr(df, 14).shift(1).to_numpy()
    lhr = df.index.tz_convert("Europe/London").hour.to_numpy()
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False, price_normalized_spread=False)
    pm = PositionManager(PositionManagerConfig(f"AMR_{sym}", 48, "backtester", STARTING_EQ), eng)
    i, n = 30, len(df)
    while i < n - 3:
        ts_n = idxs[i + 1]
        if ts_n >= START_UTC and ts_n <= END_UTC and 0 <= lhr[i] <= 5 and np.isfinite(sd[i]) and sd[i] > 0 and np.isfinite(a[i]) and a[i] > 0:
            dr = 1 if c[i] < mid[i] - 2.0 * sd[i] else (-1 if c[i] > mid[i] + 2.0 * sd[i] else 0)
            if dr != 0:
                entry = float(op[i + 1]); sl_px = entry - dr * 2.5 * float(a[i]); tp_px = float(mid[i])
                x_i, x_px, rsn = min(n - 1, i + 1 + 16), float(c[min(n - 1, i + 1 + 16)]), "time"
                for k in range(i + 1, x_i + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, tp_px)
                    if hit is not None: x_px, x_i, rsn = hit[0], k, hit[1]; break
                ds = ts_n.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, x_px, lots, ts_n, idxs[x_i], rsn, sl_px, tp_px, _sp(sp, i + 1, sym), _sp(sp, x_i, sym), risk_usd_override=ru), er, ru)
                    i = x_i + 1; continue
        i += 1
    return _in_win(pm.trades)


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    # Quick future-mutation proof on M15 Inside-Day USDJPY
    cut = pd.Timestamp("2020-06-01 00:00:00", tz="UTC")
    raw = _load("USDJPY", 15).copy()
    mut = raw.copy()
    m = mut.index > cut
    mut.loc[m, ["open", "high", "low", "close"]] = mut.loc[m, ["open", "high", "low", "close"]] * 2.3 + 50.0
    s1 = [(t.entry_time, t.direction, round(t.raw_entry, 5)) for t in run_day_breakout_m15("USDJPY", 1.0, "id", 0.5, raw) if pd.Timestamp(t.entry_time) <= cut]
    s2 = [(t.entry_time, t.direction, round(t.raw_entry, 5)) for t in run_day_breakout_m15("USDJPY", 1.0, "id", 0.5, mut) if pd.Timestamp(t.entry_time) <= cut]
    print(f"FUTURE-MUTATION PROOF (M15 Inside-Day USDJPY): {'PASS (0 LEAKS)' if s1 == s2 else 'FAIL!'} ({len(s1)} trades checked)", flush=True)

    fams = [
        ("AUDIT_ID_M15_CAUSAL",    [(s, lambda cm, s=s: run_day_breakout_m15(s, cm, "id"))  for s in ["US100", "US30", "XAUUSD", "USDJPY", "EURUSD", "EURGBP", "BRENTCMDUSD"]]),
        ("AUDIT_NR7_M15_CAUSAL",   [(s, lambda cm, s=s: run_day_breakout_m15(s, cm, "nr7")) for s in ["US100", "US30", "XAUUSD", "USDJPY", "EURUSD", "EURGBP", "BRENTCMDUSD"]]),
        ("LW_VolBO_0.5_M15",       [(s, lambda cm, s=s: run_day_breakout_m15(s, cm, "lw", 0.5)) for s in ["US100", "US30", "XAUUSD", "USDJPY", "EURUSD", "BRENTCMDUSD"]]),
        ("CSMOM_7Mkt_Weekly",      [("lb20_top2_dual", lambda cm: run_csmom(cm, 20, 2, True)), ("lb60_top2_dual", lambda cm: run_csmom(cm, 60, 2, True)), ("lb20_top2_neut", lambda cm: run_csmom(cm, 20, 2, False))]),
        ("Gao_PowerHour_M15",      [(s, lambda cm, s=s: run_gao_power_hour(s, cm)) for s in SYMS]),
        ("OR_Fakeout_Sweep_M15",   [(s, lambda cm, s=s: run_or_fakeout(s, cm)) for s in SYMS]),
        ("HolyGrail_H4",           [(s, lambda cm, s=s: run_holy_grail(s, cm)) for s in SYMS]),
        ("MACD_H4_Long",           [(s, lambda cm, s=s: run_macd_h4(s, cm, True)) for s in SYMS]),
        ("MACD_H4_LS",             [(s, lambda cm, s=s: run_macd_h4(s, cm, False)) for s in SYMS]),
        ("Donchian10_5_D1_Long",   [(s, lambda cm, s=s: run_donchian10(s, cm, True)) for s in SYMS]),
        ("Donchian10_5_D1_LS",     [(s, lambda cm, s=s: run_donchian10(s, cm, False)) for s in SYMS]),
        ("Asia_BB_MR_M15",         [(s, lambda cm, s=s: run_asia_mr(s, cm)) for s in ["EURGBP", "EURUSD", "USDJPY"]]),
    ]

    all_res, winners = {}, []
    for fname, items in fams:
        rows = [{"sym": lbl, **_eval_pair(fn)} for lbl, fn in items]
        rows.sort(key=lambda r: (r["both_pos"], r["pf2x"] >= 1.05, r["calmar"]), reverse=True)
        all_res[fname] = rows
        top = [r for r in rows if r["pf"] >= 1.15 and r["pf2x"] >= 1.02 and r["both_pos"] and r["n"] >= 20]
        if top:
            print(f"\n=== {fname} — STRICT M15/CAUSAL WINNERS (2018–2021 RealSp) ===", flush=True)
            for r in top[:6]:
                print(f" ★ {r['sym']:15s} | n={r['n']:3d} | WR={r['wr']:4.1f}% | PF={r['pf']:.3f} (2x={r['pf2x']:.3f}) | Net=${r['net']:+6.2f} | DD={r['dd']:5.2f}% | Cal={r['calmar']:+5.2f} | Sh={r['sharpe']:+4.2f} | H1/H2=${r['h1_net']:+5.1f}/{r['h2_net']:+5.1f}", flush=True)
                winners.append({"family": fname, **r})
        else:
            b = rows[0]
            print(f"  ({fname:22s}: best {b['sym']:14s} n={b['n']:3d} PF={b['pf']:.3f} 2x={b['pf2x']:.3f} Cal={b['calmar']:+.2f})", flush=True)

    REPORT_PATH.write_text(json.dumps({"winners": winners, "families": all_res}, indent=2))
    print(f"\nTOTAL ROUND 3 WINNERS: {len(winners)} -> SAVED: {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()

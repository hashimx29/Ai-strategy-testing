"""WAVE 7: ZARHD Plateau & L/S Balance, LDN+NY Zero-Swap ZARHD (FX/Au/Br), EOM_REV Basket, & Real-Yield Shock (DEV 2018-2021).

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
    true_daily_drawdown_pct,
)
from BacktesterScripts.goal_holdout_2022_2023 import STARTING_EQ, _clip, _sp
from BacktesterScripts.promax_holdout_2022_2023 import NORM_SYMS, REAL_SPREAD_FLOOR, _trade_metrics

DEV_START = pd.Timestamp("2018-01-01 00:00:00", tz="UTC")
DEV_END = pd.Timestamp("2022-01-01 00:00:00", tz="UTC")
DAYS_DEV = pd.date_range("2018-01-01", "2021-12-31", freq="D", tz="UTC")
OUT_JSON = REPO_ROOT / "reports" / "w7_non_equity_and_zar_ext_dev_2x.json"

MKTS = ["US100", "US30", "XAUUSD", "BRENTCMDUSD", "USDJPY", "EURUSD", "EURGBP"]
_BC: dict[tuple[str, int], pd.DataFrame] = {}
_DC: dict[str, pd.DataFrame] = {}


def _bars(sym: str, tf: int = 15) -> pd.DataFrame:
    k = (sym, tf)
    if k not in _BC:
        df, _ = load_bars(sym, tf, "pre2023")
        df = df[(df.index >= pd.Timestamp("2017-06-01", tz="UTC")) & (df.index < DEV_END)].copy()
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
    d1["chg_atr"] = (d1["close"] - d1["close"].shift(1)) / d1["atr"].replace(0, np.nan)
    d1["sma50"] = d1["close"].rolling(50).mean()
    d1["ret1"] = d1["close"].pct_change(1)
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
    c2 = cost_decomposition(t2)
    d2 = _daily(t2)
    nr2 = compute_normalized_return(d2, goal_monthly_pct=3.0, starting_eq=STARTING_EQ, shave_frac=0.70)
    dd2 = true_daily_drawdown_pct(d2, STARTING_EQ)
    h1 = float(d2.loc[d2.index < pd.Timestamp("2020-01-01", tz="UTC")].sum())
    h2 = float(d2.loc[d2.index >= pd.Timestamp("2020-01-01", tz="UTC")].sum())
    pl2 = sum(float(t.net_pnl_usd) for t in t2 if t.direction == 1)
    ps2 = sum(float(t.net_pnl_usd) for t in t2 if t.direction == -1)
    return {
        "name": name, "fam": fam, "sym": sym, "n": len(t1),
        "nl": sum(1 for t in t1 if t.direction == 1),
        "ns": sum(1 for t in t1 if t.direction == -1),
        "pl2": round(pl2, 2), "ps2": round(ps2, 2),
        "pf1": round(m1["pf"], 3), "pf2": round(m2["pf"], 3),
        "net1": round(m1["net"], 2), "net2": round(m2["net"], 2),
        "sh_med_m2": nr2.shaved_above_median_mo_pct,
        "yr2": nr2.annual_pnl, "yp2": nr2.years_positive,
        "h1": round(h1, 2), "h2": round(h2, 2),
        "dd2": dd2, "fr1": c1["fric_pct_of_gross"], "swp2": c2["swap_usd"], "swp_pct": c1["swap_pct_of_fric"],
    }


def _sess_blocks(sym: str, tz_name: str, open_min: int, flat_min: int) -> list[dict]:
    df = _bars(sym, 15)
    ts_loc = df.index.tz_convert(tz_name)
    ts_utc = df.index
    days = ts_loc.normalize().tz_localize(None)
    mods = (ts_loc.hour * 60 + ts_loc.minute).to_numpy()
    op, hi, lo, cl = df["open"].to_numpy(float), df["high"].to_numpy(float), df["low"].to_numpy(float), df["close"].to_numpy(float)
    sp = df["spread"].to_numpy(float) if "spread" in df.columns else np.full(len(df), np.nan)
    cuts = np.flatnonzero(np.diff(days.asi8) != 0) + 1
    starts, ends = np.insert(cuts, 0, 0), np.append(cuts, len(df))
    out = []
    for s, e in zip(starts, ends):
        d = days[s]
        if d < pd.Timestamp("2017-10-01") or d >= pd.Timestamp("2022-01-01"):
            continue
        w = np.flatnonzero((mods[s:e] >= open_min) & (mods[s:e] <= flat_min))
        if len(w) < 8:
            continue
        idx = s + w
        out.append({"d": d, "ts": ts_utc[idx], "mod": mods[idx], "op": op[idx], "hi": hi[idx], "lo": lo[idx], "cl": cl[idx], "sp": sp[idx]})
    return out


# 1. ZARHD full plateau (lb_days x band_mult x stop_w) + LDN+NY on ALL 7 markets!
def run_zar_hd(blocks: list[dict], sym: str, cm: float, band_mult: float = 1.25, lb_days: int = 14, sl_mult: float = 0.5, stop_mode: str = "eod_sl") -> list:
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"ZAR7_{sym}_{band_mult}_{lb_days}_{sl_mult}", 1301, "backtester", STARTING_EQ), eng)
    mod_hist: dict[int, list[float]] = {}
    prev_close = np.nan
    for b in blocks:
        d, op, hi, lo, cl, mod, ts, sp = b["d"], b["op"], b["hi"], b["lo"], b["cl"], b["mod"], b["ts"], b["sp"]
        o0 = float(op[0])
        if o0 <= 0:
            prev_close = float(cl[-1])
            continue
        ub_base = max(o0, prev_close) if np.isfinite(prev_close) else o0
        lb_base = min(o0, prev_close) if np.isfinite(prev_close) else o0
        if d >= pd.Timestamp("2018-01-01") and len(mod_hist) >= 4:
            for k in range(2, len(op) - 3):
                m = int(mod[k])
                if m % 30 != 15:
                    continue
                hs = mod_hist.get(m)
                if not hs or len(hs) < lb_days:
                    continue
                sig_m = float(np.mean(hs[-lb_days:])) * band_mult
                if sig_m <= 0:
                    continue
                ub = ub_base * (1.0 + sig_m)
                lb = lb_base * (1.0 - sig_m)
                px = float(cl[k])
                dr = 1 if px > ub else (-1 if px < lb else 0)
                if dr != 0:
                    ei = k + 1
                    ent_px = float(op[ei])
                    risk_w = max(sl_mult * abs(ub - lb), o0 * 0.0025)
                    sl_px = ent_px - dr * risk_w
                    xp, tout, rsn, xi = float(cl[-1]), ts[-1], "eod", len(cl) - 1
                    for j in range(ei, len(op)):
                        hit = eng.resolve_bar_exit(dr, float(op[j]), float(hi[j]), float(lo[j]), sl_px, None)
                        if hit is not None:
                            xp, rsn, tout, xi = hit[0], hit[1], ts[j], j
                            break
                        if stop_mode == "curr_band" and j < len(op) - 1 and (int(mod[j]) % 30 == 15):
                            hs2 = mod_hist.get(int(mod[j]))
                            if hs2 and len(hs2) >= lb_days:
                                sm2 = float(np.mean(hs2[-lb_days:])) * band_mult
                                lvl = ub_base * (1.0 + sm2) if dr == 1 else lb_base * (1.0 - sm2)
                                if (dr == 1 and cl[j] < lvl) or (dr == -1 and cl[j] > lvl):
                                    xp, rsn, tout, xi = float(op[j + 1]), "band_x", ts[j + 1], j + 1
                                    break
                    ds = d.strftime("%Y-%m-%d")
                    if pm.request_signal_slot(sym, ds):
                        lots, ru, er_r = pm.calculate_position_size(sym, ent_px, sl_px, 0.01)
                        pm.log_trade_from_execution(
                            sym, ds,
                            eng.execute_trade(sym, dr, ent_px, xp, lots, ts[ei], tout, rsn, sl_px, None, _bar_sp(sp, ei, sym), _bar_sp(sp, xi, sym), risk_usd_override=ru),
                            er_r, ru,
                        )
                    break
        for k in range(len(cl)):
            mod_hist.setdefault(int(mod[k]), []).append(abs(float(cl[k]) / o0 - 1.0))
        prev_close = float(cl[-1])
    return pm.trades


# 2. Vol-Expansion Filtered ATRBO (only trade when RV10/RV60 >= rth, L+S, D1!)
def run_atrbo_vol(sym: str, cm: float, rth: float = 1.0, atr_th: float = 1.0, hold_d: int = 10) -> list:
    d1 = _d1(sym)
    op, hi, lo, cl = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    a, z, rv10, rv60, sp, days = d1["atr"].to_numpy(), d1["chg_atr"].to_numpy(), d1["rv10"].to_numpy(), d1["rv60"].to_numpy(), d1["sp"].to_numpy(), d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"AV_{sym}_{rth}", 1302, "backtester", STARTING_EQ), eng)
    i, n = 65, len(d1)
    while i < n - 3:
        if DEV_START <= days[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(z[i]) and np.isfinite(rv60[i]) and rv60[i] > 0:
            if (rv10[i] / rv60[i]) >= rth and abs(z[i]) >= atr_th:
                dr = 1 if z[i] > 0 else -1
                ei = i + 1
                entry = float(op[ei])
                sl_px = entry - dr * 2.0 * float(a[i])
                xi_max = min(n - 1, ei + hold_d)
                xi, xp, rsn = xi_max, float(cl[xi_max]), f"t{hold_d}d"
                for k in range(ei, xi_max + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(hi[k]), float(lo[k]), sl_px, None)
                    if hit is not None:
                        xp, xi, rsn = hit[0], k, hit[1]
                        break
                ds = days[ei].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(
                        sym, ds,
                        eng.execute_trade(sym, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru),
                        er_r, ru,
                    )
                    i = xi + 1
                    continue
        i += 1
    return pm.trades


# 3. Cross-Asset Real-Yield Shock: XAUUSD up >= 0.75*ATR & USDJPY down <= -0.50*ATR (flight to safety!)
def run_real_yield_shock(tgt_sym: str, dr: int, cm: float, hold_d: int = 5, mode: str = "safe_haven") -> list:
    au, yj, tgt = _d1("XAUUSD"), _d1("USDJPY"), _d1(tgt_sym)
    idx = tgt.index
    z_au = au["chg_atr"].reindex(idx).to_numpy()
    z_yj = yj["chg_atr"].reindex(idx).to_numpy()
    op, hi, lo, cl = tgt["open"].to_numpy(), tgt["high"].to_numpy(), tgt["low"].to_numpy(), tgt["close"].to_numpy()
    a, sp, days = tgt["atr"].to_numpy(), tgt["sp"].to_numpy(), idx
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(tgt_sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"RYS_{tgt_sym}_{mode}", 1303, "backtester", STARTING_EQ), eng)
    i, n = 25, len(tgt)
    while i < n - 3:
        if DEV_START <= days[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(z_au[i]) and np.isfinite(z_yj[i]):
            fire = (z_au[i] >= 0.75 and z_yj[i] <= -0.50) if mode == "safe_haven" else (z_au[i] <= -0.75 and z_yj[i] >= 0.50)
            if fire:
                ei = i + 1
                entry = float(op[ei])
                sl_px = entry - dr * 2.5 * float(a[i])
                xi_max = min(n - 1, ei + hold_d)
                xi, xp, rsn = xi_max, float(cl[xi_max]), f"t{hold_d}d"
                for k in range(ei, xi_max + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(hi[k]), float(lo[k]), sl_px, None)
                    if hit is not None:
                        xp, xi, rsn = hit[0], k, hit[1]
                        break
                ds = days[ei].strftime("%Y-%m-%d")
                if pm.request_signal_slot(tgt_sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(tgt_sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(
                        tgt_sym, ds,
                        eng.execute_trade(tgt_sym, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, tgt_sym), _sp(sp, xi, tgt_sym), risk_usd_override=ru),
                        er_r, ru,
                    )
                    i = xi + 1
                    continue
        i += 1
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

    # 1a. ZARHD US100 & US30 3x3 Plateau (lb_days in {10, 14, 20} x band_mult in {1.0, 1.25, 1.50}, eod_sl!)
    ny_us1 = _sess_blocks("US100", "America/New_York", 570, 960)
    ny_us3 = _sess_blocks("US30", "America/New_York", 570, 960)
    for s, blks in [("US100", ny_us1), ("US30", ny_us3)]:
        for lb in [10, 14, 20]:
            for bm in [1.0, 1.25, 1.50]:
                add(f"ZAR_NY_{s}_l{lb}_b{bm}", f"ZAR_NY_{s}", s,
                    lambda cm, b=blks, s=s, lb=lb, bm=bm: run_zar_hd(b, s, cm, bm, lb, 0.5, "eod_sl"))

    # 1b. ZARHD LDN+NY (08:00-19:30 UTC, ZERO SWAP) across ALL 7 mkts!
    for s in MKTS:
        blks = _sess_blocks(s, "UTC", 8 * 60, 19 * 60 + 30)
        for bm in [1.25, 1.50]:
            add(f"ZAR_LN_{s}_b{bm}", f"ZAR_LN_{bm}", s,
                lambda cm, b=blks, s=s, bm=bm: run_zar_hd(b, s, cm, bm, 14, 0.5, "eod_sl"))

    # 2. Vol-Expansion Filtered ATRBO across ALL 7 mkts (L+S, D1!)
    for rth in [1.0, 1.15]:
        for s in MKTS:
            add(f"AV_{s}_r{rth}", f"AV_{rth}", s, lambda cm, s=s, rth=rth: run_atrbo_vol(s, cm, rth, 1.0, 10))

    # 3. Real-Yield Shock (Gold up & USDJPY down -> flight to safety!)
    for sym, dr, lbl in [("XAUUSD", 1, "AU_L"), ("USDJPY", -1, "UJ_S"), ("USDJPY", 1, "UJ_L"), ("US100", 1, "US1_L"), ("BRENTCMDUSD", -1, "BR_S"), ("EURUSD", 1, "EU_L")]:
        add(f"RYS_SH_{lbl}_5d", "RYS_SH", sym, lambda cm, s=sym, dr=dr: run_real_yield_shock(s, dr, cm, 5, "safe_haven"), min_n=12)
        add(f"RYS_RO_{lbl}_5d", "RYS_RO", sym, lambda cm, s=sym, dr=dr: run_real_yield_shock(s, dr, cm, 5, "risk_on"), min_n=12)

    OUT_JSON.write_text(json.dumps({"period": "DEV_ONLY_2018_2021", "n_tests": len(results), "all_results": results}, indent=2))

    print(f"\n=== WAVE 7 ZARHD PLATEAU / LDN+NY / VOL-EXP / REAL-YIELD DEV (2018-2021) | N={len(results)} ===")
    for tag in ["ZAR_NY_US100", "ZAR_NY_US30", "ZAR_LN_", "AV_", "RYS_"]:
        rows = [r for r in results if r["fam"].startswith(tag)]
        pos2 = sum(1 for r in rows if r["pf2"] > 1.0 and r["net2"] > 0)
        print(f"\n--- {tag} ({pos2}/{len(rows)} positive @ 2x) ---")
        for r in sorted(rows, key=lambda x: x["pf2"], reverse=True)[:12]:
            print(f"  {r['name']:<24} N={r['n']:3d} (L{r['nl']}/S{r['ns']}, L2={r['pl2']:+5.1f} S2={r['ps2']:+5.1f}) PF1={r['pf1']:.2f} PF2={r['pf2']:.2f} Net2={r['net2']:+5.1f} YP={r['yp2']} H1/2={r['h1']:+4.1f}/{r['h2']:+4.1f} Fr1={r['fr1']:4.1f}%")


if __name__ == "__main__":
    main()

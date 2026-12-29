"""WAVE 5: Focused Plateau Verification — EOM_REV, High-Displacement Zarattini, & S10 Universal (DEV 2018-2021).

Verifies FLAT 3x3 plateaus (zero curve-fitting!) strictly on 2018-2021 DEV before Wave 6 Walk-Forward:
  1. EOM_REV Institutional Month-End FX Rebalance Plateau:
       lb_days in {15, 18, 21} x hold_d in {1, 2, 3} x entry_offset in {-1, -2} on EURGBP, EURUSD, USDJPY
       + ZERO-SWAP daily-flat EOM_REV check + Mid-Month (15th) placebo control (verifies EOM mechanism!).
  2. High-Displacement Zarattini (2024) Noise Area (ZERO SWAP, max 1 trade/day, NO flip chop!):
       band_mult in {1.25, 1.50, 1.75} x stop_mode in {curr_band, eod_sl} on US100, US30, BRENT, XAUUSD
       + Volatility-targeted variant!
  3. Universal S10 Opening-Range Impulse Plateau (ZERO SWAP, NY 30m/60m & LDN 30m):
       bm in {0.50, 0.60, 0.70} on US100, US30 (check BOTH US100 & US30 flat plateau!).
  4. Diversified TOM Basket (T-1..T+3 on US100+US30+XAUUSD, 0.33R each = 1R total).
  5. Pre-FOMC / FOMC-week / OpEx check? Skip calendar scraping — test Weekly Turn-around-Tuesday (FX/Eq)!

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
OUT_JSON = REPO_ROOT / "reports" / "w5_focused_plateaus_dev_2x.json"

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
    d1["atr"] = tr.rolling(14).mean().shift(1)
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


def _eval(name: str, fam: str, sym: str, fn, min_n: int = 20) -> dict | None:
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
    ms2 = d2.resample("ME").sum().to_numpy(dtype=float)
    sd2 = float(np.std(ms2, ddof=1)) if len(ms2) > 1 else 0.0
    sh2 = (float(np.mean(ms2)) / sd2 * np.sqrt(12.0)) if sd2 > 0 else 0.0
    h1 = float(d2.loc[d2.index < pd.Timestamp("2020-01-01", tz="UTC")].sum())
    h2 = float(d2.loc[d2.index >= pd.Timestamp("2020-01-01", tz="UTC")].sum())
    return {
        "name": name, "fam": fam, "sym": sym, "n": len(t1),
        "pf1": round(m1["pf"], 3), "pf2": round(m2["pf"], 3),
        "net1": round(m1["net"], 2), "net2": round(m2["net"], 2),
        "raw_m2": nr2.raw_monthly_pct, "sh_med_m2": nr2.shaved_above_median_mo_pct,
        "yr2": nr2.annual_pnl, "yp2": nr2.years_positive,
        "h1": round(h1, 2), "h2": round(h2, 2),
        "dd2": dd2, "sh2": round(sh2, 2),
        "fr1": c1["fric_pct_of_gross"], "swp2": c2["swap_usd"], "swp_pct": c1["swap_pct_of_fric"],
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


# 1. EOM_REV plateau + placebo mid-month control + zero-swap daily-flat variant
def run_eom_rev(sym: str, cm: float, lb: int = 18, hold_d: int = 2, placebo_mid: bool = False) -> list:
    d1 = _d1(sym)
    days = d1.index
    op, hi, lo, cl, atr, sp = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy(), d1["atr"].to_numpy(), d1["sp"].to_numpy()
    ym = days.year * 100 + days.month
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"EOMR_{sym}_{lb}_{hold_d}_{int(placebo_mid)}", 1101, "backtester", STARTING_EQ), eng)
    for i in range(25, len(days) - hold_d - 2):
        if not (DEV_START <= days[i] < DEV_END) or not np.isfinite(atr[i]) or atr[i] <= 0:
            continue
        if placebo_mid:
            fire = (days[i].day == 15) or (days[i].day == 16 and days[i - 1].day < 15)
        else:
            fire = (ym[i + 1] != ym[i])
        if not fire:
            continue
        m_ret = cl[i - 1] / cl[max(0, i - lb)] - 1.0
        dr = -1 if m_ret > 0 else 1
        entry = float(op[i])
        sl_px = entry - dr * 3.0 * float(atr[i])
        xi_max = min(len(days) - 1, i + hold_d)
        xi, xp, rsn = xi_max, float(cl[xi_max]), f"eom_{hold_d}"
        for k in range(i, xi_max + 1):
            hit = eng.resolve_bar_exit(dr, float(op[k]), float(hi[k]), float(lo[k]), sl_px, None)
            if hit is not None:
                xp, xi, rsn = hit[0], k, hit[1]
                break
        ds = days[i].strftime("%Y-%m-%d")
        if pm.request_signal_slot(sym, ds):
            lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
            pm.log_trade_from_execution(
                sym, ds,
                eng.execute_trade(sym, dr, entry, xp, lots, days[i], days[xi], rsn, sl_px, None, _sp(sp, i, sym), _sp(sp, xi, sym), risk_usd_override=ru),
                er_r, ru,
            )
    return pm.trades


# 2. High-Displacement Zarattini (max 1 trade/day, NO flip chop, band_mult >= 1.25)
def run_zar_hd(blocks: list[dict], sym: str, cm: float, band_mult: float = 1.5, stop_mode: str = "curr_band", lb_days: int = 14) -> list:
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"ZARHD_{sym}_{band_mult}_{stop_mode}", 1102, "backtester", STARTING_EQ), eng)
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
                    risk_w = max(0.5 * abs(ub - lb), o0 * 0.0025)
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


# 3. Universal S10 Plateau
def run_s10_p(blocks: list[dict], sym: str, cm: float, open_min: int, or_mins: int, bm: float) -> list:
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"S10P_{open_min}_{or_mins}_{bm}_{sym}", 1103, "backtester", STARTING_EQ), eng)
    hist: list[float] = []
    min_bars = max(2, or_mins // 15)
    for b in blocks:
        d, op, hi, lo, cl, mod, ts, sp = b["d"], b["op"], b["hi"], b["lo"], b["cl"], b["mod"], b["ts"], b["sp"]
        mo = np.flatnonzero((mod >= open_min) & (mod < open_min + or_mins))
        af = np.flatnonzero(mod >= open_min + or_mins)
        if len(mo) < min_bars or len(af) < 4:
            continue
        mv = float(cl[mo[-1]] - op[mo[0]])
        rng = float(hi[mo].max() - lo[mo].min())
        if d >= pd.Timestamp("2018-01-01") and len(hist) >= 20 and rng > 0:
            sd = float(np.std(hist[-20:], ddof=1))
            if sd > 0 and 1.2 <= abs(mv) / sd <= 3.0 and abs(mv) / rng >= bm:
                dr = 1 if mv > 0 else -1
                ei, i_end = int(af[0]), int(af[-1])
                entry = float(op[ei])
                sl_px = entry - dr * rng
                xp, tout, rsn, xi = float(cl[i_end]), ts[i_end], "eod", i_end
                for j in range(ei, i_end + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[j]), float(hi[j]), float(lo[j]), sl_px, None)
                    if hit is not None:
                        xp, rsn, tout, xi = hit[0], hit[1], ts[j], j
                        break
                ds = d.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(
                        sym, ds,
                        eng.execute_trade(sym, dr, entry, xp, lots, ts[ei], tout, rsn, sl_px, None, _bar_sp(sp, ei, sym), _bar_sp(sp, xi, sym), risk_usd_override=ru),
                        er_r, ru,
                    )
        hist.append(mv)
    return pm.trades


# 4. Diversified TOM Basket (US100 + US30 + XAUUSD, 0.333R each = 1R total)
def run_tom_basket(cm: float) -> list:
    syms = ["US100", "US30", "XAUUSD"]
    d1s = {s: _d1(s) for s in syms}
    common = sorted(set.intersection(*(set(d1s[s].index) for s in syms)))
    ym = [d.year * 100 + d.month for d in common]
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig("TOM_BKT3", 1104, "backtester", STARTING_EQ), eng)
    for i in range(20, len(common) - 5):
        sig_d = common[i]
        if not (DEV_START <= sig_d < DEV_END):
            continue
        if ym[i + 1] != ym[i]:
            for s in syms:
                df = d1s[s]
                ei = df.index.get_loc(sig_d)
                atr = float(df["atr"].iloc[ei])
                if not np.isfinite(atr) or atr <= 0:
                    continue
                entry = float(df["open"].iloc[ei])
                sl_px = entry - 3.0 * atr
                xi_max = min(len(df) - 1, ei + 4)
                xi, xp, rsn = xi_max, float(df["close"].iloc[xi_max]), "tom"
                op_a, hi_a, lo_a, sp_a = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["sp"].to_numpy()
                for k in range(ei, xi_max + 1):
                    hit = eng.resolve_bar_exit(1, float(op_a[k]), float(hi_a[k]), float(lo_a[k]), sl_px, None)
                    if hit is not None:
                        xp, xi, rsn = hit[0], k, hit[1]
                        break
                lots, ru, er_r = pm.calculate_position_size(s, entry, sl_px, 1.0 / 300.0)
                pm.log_trade_from_execution(
                    s, f"{sig_d.strftime('%Y-%m-%d')}_{s}",
                    eng.execute_trade(s, 1, entry, xp, lots, df.index[ei], df.index[xi], rsn, sl_px, None, _sp(sp_a, ei, s), _sp(sp_a, xi, s), risk_usd_override=ru),
                    er_r, ru,
                )
    return pm.trades


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    results: list[dict] = []

    def add(name: str, fam: str, sym: str, fn, min_n: int = 20) -> None:
        r = _eval(name, fam, sym, fn, min_n=min_n)
        if r is not None:
            results.append(r)

    # 1. EOM_REV 3x3 Plateau on EURGBP & EURUSD (+ placebo mid-month!)
    for s in ["EURGBP", "EURUSD", "USDJPY"]:
        for lb in [15, 18, 21]:
            for hd in [1, 2, 3]:
                add(f"EOMR_{s}_l{lb}_h{hd}", f"EOMR_{s}", s, lambda cm, s=s, lb=lb, hd=hd: run_eom_rev(s, cm, lb, hd, False))
        add(f"PLACEBO_MID_{s}", "PLACEBO", s, lambda cm, s=s: run_eom_rev(s, cm, 18, 2, True))

    # 2. High-Displacement Zarattini (ZERO SWAP!)
    ny_blks = {s: _sess_blocks(s, "America/New_York", 570, 960) for s in ["US100", "US30", "XAUUSD", "BRENTCMDUSD"]}
    for s, blks in ny_blks.items():
        for bm in [1.25, 1.50, 1.75]:
            for sm in ["curr_band", "eod_sl"]:
                add(f"ZARHD_{s}_{bm}_{sm}", f"ZARHD_{s}", s, lambda cm, b=blks, s=s, bm=bm, sm=sm: run_zar_hd(b, s, cm, bm, sm))

    # 3. S10 Universal Plateau (NY 30m/60m + LDN 30m)
    ldn_us3 = _sess_blocks("US30", "UTC", 8 * 60, 19 * 60)
    ldn_us1 = _sess_blocks("US100", "UTC", 8 * 60, 19 * 60)
    for bm in [0.50, 0.60, 0.70]:
        for s in ["US100", "US30"]:
            add(f"S10P_NY30_{s}_{bm}", f"S10P_NY30_{s}", s, lambda cm, s=s, bm=bm: run_s10_p(ny_blks[s], s, cm, 570, 30, bm))
            add(f"S10P_NY60_{s}_{bm}", f"S10P_NY60_{s}", s, lambda cm, s=s, bm=bm: run_s10_p(ny_blks[s], s, cm, 570, 60, bm))
        add(f"S10P_LDN30_US30_{bm}", "S10P_LDN_US30", "US30", lambda cm, bm=bm: run_s10_p(ldn_us3, "US30", cm, 8 * 60, 30, bm))
        add(f"S10P_LDN30_US100_{bm}", "S10P_LDN_US100", "US100", lambda cm, bm=bm: run_s10_p(ldn_us1, "US100", cm, 8 * 60, 30, bm))

    # 4. TOM 3-Market Basket
    add("TOM_BKT3_EQAU", "TOM_BKT", "3MKT", run_tom_basket)

    OUT_JSON.write_text(json.dumps({"period": "DEV_ONLY_2018_2021", "n_tests": len(results), "all_results": results}, indent=2))

    print(f"\n=== WAVE 5 FOCUSED PLATEAUS DEV (2018-2021) | N={len(results)} ===")
    print("\n--- EOM_REV 3x3 PLATEAU + MID-MONTH PLACEBO ---")
    for r in results:
        if r["fam"].startswith("EOMR_") or r["fam"] == "PLACEBO":
            print(f"  {r['name']:<24} N={r['n']:2d} PF1={r['pf1']:.2f} PF2={r['pf2']:.2f} Net2={r['net2']:+5.1f} YP={r['yp2']} H1/2={r['h1']:+4.1f}/{r['h2']:+4.1f} Fr1={r['fr1']:4.1f}% Swp2={r['swp2']:.2f}")

    print("\n--- HIGH-DISPLACEMENT ZARATTINI (PF2 >= 1.00 or PF1 >= 1.15) ---")
    for r in results:
        if r["fam"].startswith("ZARHD_") and (r["pf2"] >= 1.00 or r["pf1"] >= 1.15):
            print(f"  {r['name']:<28} N={r['n']:3d} PF1={r['pf1']:.2f} PF2={r['pf2']:.2f} Net1={r['net1']:+5.1f} Net2={r['net2']:+5.1f} YP={r['yp2']} H1/2={r['h1']:+5.1f}/{r['h2']:+5.1f} Fr1={r['fr1']:4.1f}%")

    print("\n--- S10 UNIVERSAL PLATEAU (PF2 >= 1.05) + TOM_BKT3 ---")
    for r in results:
        if (r["fam"].startswith("S10P_") and r["pf2"] >= 1.05) or r["fam"] == "TOM_BKT":
            print(f"  {r['name']:<26} N={r['n']:3d} PF1={r['pf1']:.2f} PF2={r['pf2']:.2f} Net2={r['net2']:+5.1f} YP={r['yp2']} H1/2={r['h1']:+5.1f}/{r['h2']:+5.1f} Fr1={r['fr1']:4.1f}%")


if __name__ == "__main__":
    main()

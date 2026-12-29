"""Step 3: PRO MAX One-at-a-Time Ablation + Cross-Pair Scan for Top 2 Calmar Book Sleeves.

STRICTLY 2018-01-01 .. 2021-12-31 UTC! ZERO >= 2022-01-01 data loaded or consulted!
ALL tests enforce:
  - REAL observed bid/ask spreads (with REAL_SPREAD_FLOOR fallback = 3.07 pts US100, NOT 0.48 YAML!)
  - Positive IC-Markets commissions ($3.50/lot/side), 2x slippage, swaps, SL-first, gap-through stops
  - Sub-half consistency check (2018-2019 H1 vs 2020-2021 H2) to prevent lucky-year curve-fitting!
  - 2x cost stress PF & net P&L on every single variant
  - Starting balance $100.00 USD everywhere

Covers ALL 6 sleeves in #1 Core 4 and #2 Top 6:
  S01_TokyoCoil, S03_Apollo, S08_BO43h, S10_OpenMom, S11_IBS, S12_FR
Saves full JSON to reports/promax_ablate_top6_2018_2021.json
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
REPORT_PATH = REPO_ROOT / "reports" / "promax_ablate_top6_2018_2021.json"

# 8 instruments that ALSO have full 2023 validation slices (apples-to-apples holdout!)
HOLDOUT_SYMS = ["US100", "US30", "XAUUSD", "USDJPY", "EURUSD", "EURGBP", "BRENTCMDUSD", "DAX"]
REAL_SPREAD_FLOOR = {
    "US100": 3.07,
    "US30": 2.55,
    "XAUUSD": 0.32,
    "USDJPY": 0.009,
    "EURUSD": 0.00008,
}
NORM_SYMS = {"US100", "US30", "DAX", "XAUUSD", "XAGUSD", "BRENTCMDUSD"}
FX_SYMS = {"USDJPY", "EURUSD", "EURGBP", "GBPUSD", "GBPJPY", "EURJPY", "USDCAD", "USDCHF"}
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
    df = _CACHE[k]
    return df if len(df) >= 200 else None


def _sp(sp_arr: Optional[np.ndarray], i: int, sym: str) -> Optional[float]:
    if sp_arr is not None:
        v = sp_arr[i]
        if np.isfinite(v) and v > 0:
            return float(v)
    return REAL_SPREAD_FLOOR.get(sym)


def _atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def _adx(df: pd.DataFrame, n: int = 14) -> pd.Series:
    up = df["high"].diff()
    dn = -df["low"].diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    ndm = np.where((dn > up) & (dn > 0), dn, 0.0)
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    a = tr.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    pdi = 100.0 * pd.Series(pdm, index=df.index).ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean() / a.replace(0, np.nan)
    ndi = 100.0 * pd.Series(ndm, index=df.index).ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean() / a.replace(0, np.nan)
    dx = 100.0 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan)
    return dx.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def _rsi(s: pd.Series, n: int = 2) -> pd.Series:
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    rs = up / dn.replace(0, np.nan)
    return 100.0 - 100.0 / (1.0 + rs)


def _causal_pivots(h: np.ndarray, l: np.ndarray, left: int, right: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(h)
    ph = np.full(n, np.nan)
    pl = np.full(n, np.nan)
    for i in range(left + right, n):
        c = i - right
        if np.all(h[c] >= h[c - left : c]) and np.all(h[c] > h[c + 1 : i + 1]):
            ph[i] = h[c]
        if np.all(l[c] <= l[c - left : c]) and np.all(l[c] < l[c + 1 : i + 1]):
            pl[i] = l[c]
    return ph, pl


def _in_win(trades: list) -> list:
    out = []
    for t in trades:
        en, et = pd.Timestamp(t.entry_time), pd.Timestamp(t.exit_time)
        if en.tz is None: en = en.tz_localize("UTC")
        if et.tz is None: et = et.tz_localize("UTC")
        if START_UTC <= en and et <= END_UTC:
            out.append(t)
    return out


def _eval(trades: list, years: float = 4.0) -> dict:
    if not trades:
        return {"n": 0, "wr": 0.0, "pf": 0.0, "net": 0.0, "dd": 0.0, "calmar": -99.0}
    ts = sorted(trades, key=lambda t: t.exit_time)
    eq, pk, mdd, gp, gl, wins = STARTING_EQ, STARTING_EQ, 0.0, 0.0, 0.0, 0
    for t in ts:
        p = float(t.net_pnl_usd)
        if p > 0: gp += p; wins += 1
        else: gl += abs(p)
        eq += p
        if eq > pk: pk = eq
        dd = (pk - eq) / pk * 100.0 if pk > 0 else 100.0
        if dd > mdd: mdd = dd
    net = eq - STARTING_EQ
    pf = gp / gl if gl > 0 else (9.99 if gp > 0 else 0.0)
    cal = ((net / STARTING_EQ) * 100.0 / years) / max(mdd, 0.5)
    return {"n": len(ts), "wr": round(wins / len(ts) * 100.0, 1), "pf": round(pf, 3), "net": round(net, 2), "dd": round(mdd, 2), "calmar": round(cal, 2)}


def _eval_full(fn) -> dict:
    t1 = fn(1.0)
    t2 = fn(2.0)
    m = _eval(t1, 4.0)
    m2 = _eval(t2, 4.0)
    h1 = [t for t in t1 if pd.Timestamp(t.entry_time) < MID_UTC]
    h2 = [t for t in t1 if pd.Timestamp(t.entry_time) >= MID_UTC]
    mh1 = _eval(h1, 2.0)
    mh2 = _eval(h2, 2.0)
    return {
        **m,
        "pf2x": m2["pf"],
        "net2x": m2["net"],
        "h1_pf": mh1["pf"],
        "h2_pf": mh2["pf"],
        "h1_net": mh1["net"],
        "h2_net": mh2["net"],
        "both_halves_pos": bool(mh1["net"] > 0 and mh2["net"] > 0),
    }


def _print_table(title: str, rows: list[dict], base_pf: float, base_cal: float) -> None:
    print(f"\n=== {title} (Base PF={base_pf:.3f}, Cal={base_cal:+.2f}) ===", flush=True)
    for r in rows:
        tag = "★" if (r["calmar"] >= base_cal * 1.20 and r["pf"] >= base_pf * 1.08 and r["pf2x"] >= 1.00 and r["both_halves_pos"] and r["n"] >= 20) else " "
        print(
            f" {tag} {r['variant']:26s} | n={r['n']:3d} | WR={r['wr']:4.1f}% | "
            f"PF={r['pf']:.3f} (2x={r['pf2x']:.3f}) | Net=${r['net']:+6.2f} | DD={r['dd']:5.2f}% | "
            f"Cal={r['calmar']:+5.2f} | H1/H2=${r['h1_net']:+5.1f}/{r['h2_net']:+5.1f}",
            flush=True,
        )


# =====================================================================
# 1. S01 TOKYO COIL C1 (USDJPY M5 + configurable levers)
# =====================================================================
def s01_run(sym: str = "USDJPY", cm: float = 1.0, **cfg) -> list:
    df = _load(sym, 5)
    if df is None:
        return []
    ny = df.copy()
    ny["ema100_h1"] = ny["close"].ewm(span=1200, adjust=False).mean().shift(1)
    ny.index = ny.index.tz_convert("America/New_York")
    ny["session"] = (ny.index - pd.Timedelta(hours=17)).normalize().tz_localize(None)
    ny["mod"] = ny.index.hour * 60 + ny.index.minute
    d1 = ny.groupby("session").agg(close=("close", "last"))
    d1["sma200"] = d1["close"].rolling(200, min_periods=50).mean().shift(1)
    d1["ema50"] = d1["close"].ewm(span=50, adjust=False).mean().shift(1)
    d1["prev_c"] = d1["close"].shift(1)

    rel_cap = cfg.get("rel_cap", 1.0)
    min_w = cfg.get("min_w", 0.02)
    tp_r = cfg.get("tp_r", None)
    be_r = cfg.get("be_r", None)
    exit_hr = cfg.get("exit_hr", 12)  # NY hour
    trend = cfg.get("trend", None)
    side = cfg.get("side", "both")
    dow_skip = cfg.get("dow_skip", set())
    close_conf = cfg.get("close_conf", False)
    use_brake = cfg.get("use_brake", True)
    mid_sl = cfg.get("mid_sl", False)

    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"S01_{sym}", 1, "backtester", STARTING_EQ, use_equity_brake=use_brake, brake_n=20, brake_floor_r=-4.0), eng)
    valid_widths: list[float] = []
    for sess, g in ny.groupby("session", sort=True):
        wd = sess.weekday()
        is_box_wd = wd == 6 or (0 <= wd <= 3)
        box = g[(g["mod"] >= 20 * 60) & (g["mod"] <= 22 * 60 + 55)]
        cnt = len(box)
        box_hi = float(box["high"].max()) if cnt else np.nan
        box_lo = float(box["low"].min()) if cnt else np.nan
        width = box_hi - box_lo if cnt else 0.0
        box_valid = is_box_wd and cnt >= 30 and width >= 0.02
        rel_w = (width / float(np.median(valid_widths[-20:]))) if (len(valid_widths) >= 10 and np.median(valid_widths[-20:]) > 0) else -1.0

        if box_valid and sess >= pd.Timestamp("2018-01-01") and 0 < rel_w < rel_cap and width >= min_w and wd not in dow_skip:
            trade_day = sess.strftime("%Y-%m-%d")
            win = g[(g["mod"] >= 23 * 60) | (g["mod"] < exit_hr * 60)]
            dr, entry_ts, entry_px, stop_px, tp_px, entry_sp, st_cur, be_done = 0, None, 0.0, 0.0, None, None, 0.0, False
            drow = d1.loc[sess] if sess in d1.index else None
            for pos_k, (ts_ny, row) in enumerate(win.iterrows()):
                mod_k = int(row["mod"])
                if dr == 0:
                    if not (mod_k >= 23 * 60 or mod_k < 3 * 60): break
                    if close_conf:
                        hu = row["close"] >= box_hi + 0.001
                        hd = row["close"] <= box_lo - 0.001
                    else:
                        hu = row["high"] >= box_hi + 0.001
                        hd = row["low"] <= box_lo - 0.001
                    if hu and hd: break
                    cand_dr = 1 if hu else (-1 if hd else 0)
                    if cand_dr == 0: continue
                    if side == "long" and cand_dr != 1: break
                    if side == "short" and cand_dr != -1: break
                    if trend == "sma200_d1" and drow is not None and np.isfinite(drow["sma200"]) and cand_dr * (drow["prev_c"] - drow["sma200"]) < 0: break
                    if trend == "ema50_d1" and drow is not None and np.isfinite(drow["ema50"]) and cand_dr * (drow["prev_c"] - drow["ema50"]) < 0: break
                    if trend == "ema100_h1" and np.isfinite(row["ema100_h1"]) and cand_dr * (row["close"] - row["ema100_h1"]) < 0: break

                    dr = cand_dr
                    if close_conf:
                        entry_px = float(row["close"])
                    else:
                        entry_px = max(float(row["open"]), box_hi + 0.001) if dr == 1 else min(float(row["open"]), box_lo - 0.001)
                    stop_px = 0.5 * (box_hi + box_lo) if mid_sl else (box_lo if dr == 1 else box_hi)
                    rdist = dr * (entry_px - stop_px)
                    if rdist <= 0: dr = 99; break
                    st_cur = stop_px
                    tp_px = (entry_px + dr * tp_r * rdist) if tp_r else None
                    entry_ts = ts_ny.tz_convert("UTC")
                    entry_sp = float(row["spread"]) if ("spread" in row and pd.notna(row["spread"]) and row["spread"] > 0) else REAL_SPREAD_FLOOR.get(sym)
                    hit_sl = eng.resolve_bar_exit(dr, float(row["open"]), float(row["high"]), float(row["low"]), stop_px, tp_px)
                    if hit_sl is not None:
                        lots, ru, er = pm.calculate_position_size(sym, entry_px, stop_px, 0.01)
                        if lots > 0 and pm.request_signal_slot(sym, trade_day):
                            res = eng.execute_trade(sym, dr, entry_px, hit_sl[0], lots, entry_ts, entry_ts, hit_sl[1], stop_px, tp_px, entry_sp, entry_sp, risk_usd_override=ru)
                            pm.log_trade_from_execution(sym, trade_day, res, er, ru)
                        dr = 99; break
                else:
                    hit = eng.resolve_bar_exit(dr, float(row["open"]), float(row["high"]), float(row["low"]), st_cur, tp_px)
                    if hit is not None:
                        xsp = float(row["spread"]) if ("spread" in row and pd.notna(row["spread"]) and row["spread"] > 0) else REAL_SPREAD_FLOOR.get(sym)
                        lots, ru, er = pm.calculate_position_size(sym, entry_px, stop_px, 0.01)
                        if lots > 0 and pm.request_signal_slot(sym, trade_day):
                            rsn_lbl = "be" if (be_done and hit[1] == "sl") else hit[1]
                            res = eng.execute_trade(sym, dr, entry_px, hit[0], lots, entry_ts, ts_ny.tz_convert("UTC"), rsn_lbl, stop_px, tp_px, entry_sp, xsp, risk_usd_override=ru)
                            pm.log_trade_from_execution(sym, trade_day, res, er, ru)
                        dr = 99; break
                    if be_r and not be_done:
                        rdist = dr * (entry_px - stop_px)
                        fav = float(row["high"]) if dr == 1 else float(row["low"])
                        if dr * (fav - entry_px) >= be_r * rdist:
                            st_cur = entry_px + dr * 0.005
                            be_done = True
            if dr in (1, -1):
                nb = g[(g["mod"] >= exit_hr * 60) & (g["mod"] < 17 * 60)]
                if len(nb):
                    x_ts, x_px = nb.index[0].tz_convert("UTC"), float(nb["open"].iloc[0])
                    xsp = float(nb["spread"].iloc[0]) if ("spread" in nb.columns and pd.notna(nb["spread"].iloc[0]) and nb["spread"].iloc[0] > 0) else REAL_SPREAD_FLOOR.get(sym)
                else:
                    x_ts, x_px, xsp = win.index[-1].tz_convert("UTC"), float(win["close"].iloc[-1]), REAL_SPREAD_FLOOR.get(sym)
                lots, ru, er = pm.calculate_position_size(sym, entry_px, stop_px, 0.01)
                if lots > 0 and pm.request_signal_slot(sym, trade_day):
                    res = eng.execute_trade(sym, dr, entry_px, x_px, lots, entry_ts, x_ts, f"time_{exit_hr}ny", stop_px, tp_px, entry_sp, xsp, risk_usd_override=ru)
                    pm.log_trade_from_execution(sym, trade_day, res, er, ru)
        if box_valid:
            valid_widths.append(width)
    return _in_win(pm.trades)


# =====================================================================
# 2. S03 APOLLO BUY-ONLY + SMA50 (configurable levers & markets)
# =====================================================================
def s03_run(sym: str = "US100", cm: float = 1.0, **cfg) -> list:
    tf = 15 if sym in ("US100", "US30") else 60
    df = _load(sym, tf)
    if df is None: return []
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
    if len(d1) < 80: return []
    tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()], axis=1).max(axis=1)
    d1["nd"] = tr.rolling(10).mean().shift(1)
    d1["sma50"] = d1["close"].rolling(50, min_periods=50).mean().shift(1)
    d1["sma100"] = d1["close"].rolling(100, min_periods=50).mean().shift(1)
    d1["sma200"] = d1["close"].rolling(200, min_periods=80).mean().shift(1)
    d1["rsi2"] = _rsi(d1["close"], 2)
    d1["ibs"] = (d1["close"] - d1["low"]) / (d1["high"] - d1["low"]).replace(0, np.nan)
    d1["adx"] = _adx(d1, 14)
    sp_arr = d1["sp"].to_numpy()

    trend = cfg.get("trend", "sma50")
    pb_filter = cfg.get("pb_filter", None)
    trig_k = cfg.get("trig_k", 0.54)
    sl_k = cfg.get("sl_k", 2.60)
    tp_k = cfg.get("tp_k", 2.45)
    hold_d = cfg.get("hold_d", 10)
    green_exit = cfg.get("green_exit", True)
    side_mode = cfg.get("side", "long")

    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"S03_{sym}", 3, "backtester", STARTING_EQ), eng)
    days = list(d1.index)
    i = 55
    while i < len(days) - 2:
        nd = float(d1["nd"].iloc[i])
        if days[i] >= pd.Timestamp("2018-01-01") and np.isfinite(nd) and nd > 0:
            cl, op_i = float(d1["close"].iloc[i]), float(d1["open"].iloc[i])
            sm = float(d1[trend].iloc[i]) if trend in d1.columns else np.nan
            t_ok = True if trend == "none" else (np.isfinite(sm) and cl >= sm)
            ok_long = t_ok and cl < op_i
            if pb_filter == "ibs_lt_050": ok_long = ok_long and float(d1["ibs"].iloc[i]) < 0.50
            elif pb_filter == "ibs_lt_035": ok_long = ok_long and float(d1["ibs"].iloc[i]) < 0.35
            elif pb_filter == "rsi2_lt_50": ok_long = ok_long and float(d1["rsi2"].iloc[i]) < 50
            elif pb_filter == "rsi2_lt_30": ok_long = ok_long and float(d1["rsi2"].iloc[i]) < 30
            elif pb_filter == "adx_lt_30":  ok_long = ok_long and np.isfinite(d1["adx"].iloc[i]) and float(d1["adx"].iloc[i]) < 30
            elif pb_filter == "slope_up":   ok_long = ok_long and i >= 5 and np.isfinite(d1["sma50"].iloc[i - 5]) and float(d1["sma50"].iloc[i]) > float(d1["sma50"].iloc[i - 5])
            elif pb_filter == "big_red":    ok_long = ok_long and (op_i - cl) >= 0.4 * nd

            if ok_long and side_mode in ("long", "both"):
                trig = cl + trig_k * nd
                if float(d1["high"].iloc[i + 1]) >= trig:
                    entry = max(float(d1["open"].iloc[i + 1]), trig)
                    sl_px = entry - sl_k * nd
                    tp_px = (entry + tp_k * nd) if tp_k else None
                    x_i, x_px, rsn = min(len(days) - 1, i + 1 + hold_d), float(d1["close"].iloc[min(len(days) - 1, i + 1 + hold_d)]), f"time_{hold_d}d"
                    for k in range(i + 1, x_i + 1):
                        hit = eng.resolve_bar_exit(1, float(d1["open"].iloc[k]), float(d1["high"].iloc[k]), float(d1["low"].iloc[k]), sl_px, tp_px)
                        if hit is not None: x_px, rsn, x_i = hit[0], hit[1], k; break
                        if green_exit and k > i + 1 and float(d1["close"].iloc[k - 1]) > float(d1["open"].iloc[k - 1]):
                            ext = float(d1["close"].iloc[k - 1]) - trig_k * nd
                            if float(d1["low"].iloc[k]) <= ext: x_px, rsn, x_i = min(float(d1["open"].iloc[k]), ext), "green_exit", k; break
                    ds = days[i + 1].strftime("%Y-%m-%d")
                    if pm.request_signal_slot(sym, ds):
                        lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                        res = eng.execute_trade(sym, 1, entry, x_px, lots, pd.Timestamp(days[i + 1], tz="UTC") + pd.Timedelta(hours=14), pd.Timestamp(days[x_i], tz="UTC") + pd.Timedelta(hours=21), rsn, sl_px, tp_px, _sp(sp_arr, i + 1, sym), _sp(sp_arr, x_i, sym), risk_usd_override=ru)
                        pm.log_trade_from_execution(sym, ds, res, er, ru)
                        i = x_i + 1; continue
        i += 1
    return _in_win(pm.trades)


# =====================================================================
# 3. S08 43h VOL-BAND ESCAPE (H1, configurable levers & markets)
# =====================================================================
def s08_run(sym: str = "US100", cm: float = 1.0, **cfg) -> list:
    df = _load(sym, 60)
    if df is None: return []
    a_s = _atr(df, 20).shift(1)
    mid = df["close"].rolling(20).mean().shift(1)
    k_bw = cfg.get("k_bw", 2.2)
    ua = (mid + k_bw * a_s).to_numpy()
    la = (mid - k_bw * a_s).to_numpy()
    a = a_s.to_numpy()
    ad = _adx(df, 14).shift(1).to_numpy()
    em200 = df["close"].ewm(span=200, adjust=False).mean().shift(1).to_numpy()
    em100 = df["close"].ewm(span=100, adjust=False).mean().shift(1).to_numpy()
    sma_d = df["close"].rolling(24 * 50, min_periods=24 * 20).mean().shift(1).to_numpy()
    atr_med = a_s.rolling(240, min_periods=60).median().to_numpy()
    lhr = df.index.tz_convert("Europe/London").hour.to_numpy()
    dow = df.index.weekday.to_numpy()
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index

    trend = cfg.get("trend", None)
    sess = cfg.get("sess", None)
    adx_min = cfg.get("adx_min", 0.0)
    sl_k = cfg.get("sl_k", 2.5)
    hold_h = cfg.get("hold_h", 43)
    tp_r = cfg.get("tp_r", None)
    be_r = cfg.get("be_r", None)
    trail_a = cfg.get("trail_a", None)
    body_min = cfg.get("body_min", 0.0)
    vol_mode = cfg.get("vol_mode", None)
    no_fri = cfg.get("no_fri", False)
    allow_short = cfg.get("allow_short", False)

    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"S08_{sym}", 8, "backtester", STARTING_EQ), eng)
    i, n = 60, len(df)
    while i < n - 3:
        ts_n = idxs[i + 1]
        if ts_n >= START_UTC and ts_n <= END_UTC and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(ua[i]):
            dr = 1 if (c[i - 1] <= ua[i - 1] and c[i] > ua[i]) else (-1 if (allow_short and c[i - 1] >= la[i - 1] and c[i] < la[i]) else 0)
            if dr != 0:
                ok = True
                if trend == "ema100" and np.isfinite(em100[i]) and dr * (c[i] - em100[i]) < 0: ok = False
                if trend == "ema200" and np.isfinite(em200[i]) and dr * (c[i] - em200[i]) < 0: ok = False
                if trend == "sma50d" and np.isfinite(sma_d[i]) and dr * (c[i] - sma_d[i]) < 0: ok = False
                if sess == "lon_ny" and not (7 <= lhr[i] <= 19): ok = False
                if sess == "ny" and not (13 <= lhr[i] <= 20): ok = False
                if adx_min > 0 and (not np.isfinite(ad[i]) or ad[i] < adx_min): ok = False
                if no_fri and dow[i] == 4: ok = False
                if body_min > 0:
                    rng_b = h[i] - l[i]
                    if rng_b <= 0 or (dr * (c[i] - op[i]) / rng_b) < body_min: ok = False
                if vol_mode == "atr_high" and np.isfinite(atr_med[i]) and a[i] < atr_med[i]: ok = False
                if vol_mode == "atr_low" and np.isfinite(atr_med[i]) and a[i] > atr_med[i]: ok = False
                if ok:
                    entry = float(op[i + 1])
                    rdist = sl_k * float(a[i])
                    sl_px = entry - dr * rdist
                    tp_px = (entry + dr * tp_r * rdist) if tp_r else None
                    st_cur, be_done, peak = sl_px, False, entry
                    x_i, x_px, rsn = min(n - 1, i + 1 + hold_h), float(c[min(n - 1, i + 1 + hold_h)]), f"time_{hold_h}h"
                    for k in range(i + 1, x_i + 1):
                        hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), st_cur, tp_px)
                        if hit is not None: x_px, rsn, x_i = hit[0], ("be" if be_done and hit[1] == "sl" else hit[1]), k; break
                        fav = float(h[k]) if dr == 1 else float(l[k])
                        if dr * (fav - peak) > 0: peak = fav
                        if be_r and not be_done and dr * (fav - entry) >= be_r * rdist:
                            st_cur, be_done = entry + dr * 0.05 * float(a[i]), True
                        if trail_a and dr * (peak - entry) >= 1.5 * float(a[i]):
                            cand = peak - dr * trail_a * float(a[i])
                            if dr * (cand - st_cur) > 0: st_cur = cand
                    ds = ts_n.strftime("%Y-%m-%d")
                    if pm.request_signal_slot(sym, ds):
                        lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                        res = eng.execute_trade(sym, dr, entry, x_px, lots, ts_n, idxs[x_i], rsn, sl_px, tp_px, _sp(sp, i + 1, sym), _sp(sp, x_i, sym), risk_usd_override=ru)
                        pm.log_trade_from_execution(sym, ds, res, er, ru)
                        i = x_i + 1; continue
        i += 1
    return _in_win(pm.trades)


# =====================================================================
# 4. S10 OPENING MOMENTUM DRIVE (M15, configurable levers & markets)
# =====================================================================
def s10_run(sym: str = "US100", cm: float = 1.0, **cfg) -> list:
    df = _load(sym, 15)
    if df is None: return []
    tz = "Europe/London" if sym in FX_SYMS else "America/New_York"
    sh, sm = (8, 0) if sym in FX_SYMS else ((8, 20) if sym == "XAUUSD" else ((9, 0) if sym == "DAX" else (9, 30)))
    if sym == "DAX": tz = "Europe/Berlin"
    ny = df.copy()
    ny.index = ny.index.tz_convert(tz)
    ny["day"] = ny.index.normalize().tz_localize(None)
    ny["mod"] = ny.index.hour * 60 + ny.index.minute
    win_m = cfg.get("win_m", 30)
    exit_h = cfg.get("exit_h", 16)
    s_m, e_m, f_m = sh * 60 + sm, sh * 60 + sm + win_m, exit_h * 60
    sess_c = ny[(ny["mod"] >= s_m) & (ny["mod"] <= f_m)].groupby("day")["close"].last()
    sma50_d = sess_c.rolling(50, min_periods=20).mean().shift(1)
    sma20_d = sess_c.rolling(20, min_periods=10).mean().shift(1)

    z_lo = cfg.get("z_lo", 1.2)
    z_hi = cfg.get("z_hi", 3.0)
    body_min = cfg.get("body_min", 0.70)
    side = cfg.get("side", "both")
    trend = cfg.get("trend", None)
    rng_cap = cfg.get("rng_cap", None)
    sl_k = cfg.get("sl_k", 1.0)
    tp_r = cfg.get("tp_r", None)
    be_r = cfg.get("be_r", None)
    dow_skip = cfg.get("dow_skip", set())

    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"S10_{sym}", 10, "backtester", STARTING_EQ), eng)
    hist_mv: list[float] = []
    hist_rng: list[float] = []
    for d, g in ny.groupby("day", sort=True):
        mo = g[(g["mod"] >= s_m) & (g["mod"] < e_m)]
        af = g[(g["mod"] >= e_m) & (g["mod"] <= f_m)]
        if len(mo) < max(1, win_m // 15) or len(af) < 4: continue
        mv = float(mo["close"].iloc[-1] - mo["open"].iloc[0])
        rng = float(mo["high"].max() - mo["low"].min())
        if d >= pd.Timestamp("2018-01-01") and len(hist_mv) >= 20 and rng > 0 and d.weekday() not in dow_skip:
            sd = float(np.std(hist_mv[-20:], ddof=1))
            med_r = float(np.median(hist_rng[-20:])) if len(hist_rng) >= 10 else np.nan
            if sd > 0 and z_lo <= (abs(mv) / sd) <= z_hi and (abs(mv) / rng >= body_min):
                if rng_cap is None or (np.isfinite(med_r) and rng <= rng_cap * med_r):
                    dr = 1 if mv > 0 else -1
                    ok = True
                    if side == "long" and dr != 1: ok = False
                    if side == "short" and dr != -1: ok = False
                    if trend == "sma20" and d in sma20_d.index and np.isfinite(sma20_d.loc[d]) and dr * (mo["open"].iloc[0] - sma20_d.loc[d]) < 0: ok = False
                    if trend == "sma50" and d in sma50_d.index and np.isfinite(sma50_d.loc[d]) and dr * (mo["open"].iloc[0] - sma50_d.loc[d]) < 0: ok = False
                    if ok:
                        entry = float(af["open"].iloc[0])
                        rdist = sl_k * rng
                        sl_px = entry - dr * rdist
                        tp_px = (entry + dr * tp_r * rdist) if tp_r else None
                        st_cur, be_done = sl_px, False
                        x_px, t_out, rsn = float(af["close"].iloc[-1]), af.index[-1].tz_convert("UTC"), "eod"
                        x_sp_raw = af["spread"].iloc[-1] if "spread" in af.columns else np.nan
                        for ts2, r2 in af.iterrows():
                            hit = eng.resolve_bar_exit(dr, float(r2["open"]), float(r2["high"]), float(r2["low"]), st_cur, tp_px)
                            if hit is not None:
                                x_px, rsn, t_out = hit[0], ("be" if be_done and hit[1] == "sl" else hit[1]), ts2.tz_convert("UTC")
                                x_sp_raw = r2["spread"] if "spread" in r2 else np.nan
                                break
                            if be_r and not be_done:
                                fav = float(r2["high"]) if dr == 1 else float(r2["low"])
                                if dr * (fav - entry) >= be_r * rdist:
                                    st_cur, be_done = entry + dr * 0.05 * rdist, True
                        ds = d.strftime("%Y-%m-%d")
                        if pm.request_signal_slot(sym, ds):
                            lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                            sp0 = float(af["spread"].iloc[0]) if ("spread" in af.columns and pd.notna(af["spread"].iloc[0]) and af["spread"].iloc[0] > 0) else REAL_SPREAD_FLOOR.get(sym)
                            spx = float(x_sp_raw) if (pd.notna(x_sp_raw) and x_sp_raw > 0) else REAL_SPREAD_FLOOR.get(sym)
                            res = eng.execute_trade(sym, dr, entry, x_px, lots, af.index[0].tz_convert("UTC"), t_out, rsn, sl_px, tp_px, sp0, spx, risk_usd_override=ru)
                            pm.log_trade_from_execution(sym, ds, res, er, ru)
        hist_mv.append(mv)
        hist_rng.append(rng)
    return _in_win(pm.trades)


# =====================================================================
# 5. S11 IBS MEAN REVERSION (D1 leak-fixed: gap SL + no Sunday tiny bars)
# =====================================================================
def s11_run(sym: str, cm: float = 1.0, **cfg) -> list:
    df = _load(sym, 60)
    if df is None: return []
    d1 = df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    d1["bc"] = df["close"].resample("1D").count().reindex(d1.index).fillna(0)
    d1["sp"] = df["spread"].resample("1D").median().reindex(d1.index) if "spread" in df.columns else np.nan
    d1 = d1[d1["bc"] >= 4].copy()
    if len(d1) < 80: return []
    tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()], axis=1).max(axis=1)
    d1["atr"] = tr.rolling(14).mean().shift(1)
    d1["sma200"] = d1["close"].rolling(200, min_periods=50).mean()
    d1["sma100"] = d1["close"].rolling(100, min_periods=50).mean()
    d1["sma50"] = d1["close"].rolling(50, min_periods=30).mean()
    d1["sma5"] = d1["close"].rolling(5).mean()
    d1["rsi2"] = _rsi(d1["close"], 2)
    d1["ibs"] = (d1["close"] - d1["low"]) / (d1["high"] - d1["low"]).replace(0, np.nan)
    sp_arr = d1["sp"].to_numpy()

    ibs_thr = cfg.get("ibs_thr", 0.20)
    trend = cfg.get("trend", "sma200")
    extra = cfg.get("extra", None)
    exit_m = cfg.get("exit_m", "prev_hi")
    sl_k = cfg.get("sl_k", 2.5)
    hold_d = cfg.get("hold_d", 5)
    allow_short = cfg.get("allow_short", False)

    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"S11_{sym}", 11, "backtester", STARTING_EQ), eng)
    days = list(d1.index)
    i = 55
    while i < len(days) - 10:
        a = float(d1["atr"].iloc[i])
        sm = float(d1[trend].iloc[i]) if trend != "none" else 0.0
        ibs = float(d1["ibs"].iloc[i])
        cl = float(d1["close"].iloc[i])
        if days[i] >= START_UTC and np.isfinite(a) and a > 0 and (trend == "none" or np.isfinite(sm)) and np.isfinite(ibs):
            dr = 0
            if (trend == "none" or cl > sm) and ibs < ibs_thr: dr = 1
            elif allow_short and (trend != "none" and cl < sm) and ibs > (1.0 - ibs_thr): dr = -1
            if dr != 0:
                if extra == "rsi2_25" and ((dr == 1 and float(d1["rsi2"].iloc[i]) >= 25) or (dr == -1 and float(d1["rsi2"].iloc[i]) <= 75)): dr = 0
                elif extra == "down_2d" and dr == 1 and not (cl < float(d1["close"].iloc[i - 1]) < float(d1["close"].iloc[i - 2])): dr = 0
                elif extra == "slope_up" and dr == 1 and trend != "none" and i >= 10 and np.isfinite(d1[trend].iloc[i - 10]) and float(d1[trend].iloc[i]) <= float(d1[trend].iloc[i - 10]): dr = 0
            if dr != 0:
                entry = float(d1["open"].iloc[i + 1])
                sl_px = entry - dr * sl_k * a
                x_i, x_px, rsn = min(len(days) - 1, i + 1 + hold_d), float(d1["close"].iloc[min(len(days) - 1, i + 1 + hold_d)]), f"time_{hold_d}d"
                for k in range(i + 1, x_i + 1):
                    hit = eng.resolve_bar_exit(dr, float(d1["open"].iloc[k]), float(d1["high"].iloc[k]), float(d1["low"].iloc[k]), sl_px, None)
                    if hit is not None: x_px, x_i, rsn = hit[0], k, hit[1]; break
                    if k > i + 1:
                        ck = float(d1["close"].iloc[k])
                        if exit_m == "prev_hi" and ((dr == 1 and ck > float(d1["high"].iloc[k - 1])) or (dr == -1 and ck < float(d1["low"].iloc[k - 1]))):
                            x_px, x_i, rsn = ck, k, "prev_hi"; break
                        elif exit_m == "sma5" and ((dr == 1 and ck > float(d1["sma5"].iloc[k])) or (dr == -1 and ck < float(d1["sma5"].iloc[k]))):
                            x_px, x_i, rsn = ck, k, "sma5"; break
                        elif exit_m == "ibs_75" and ((dr == 1 and float(d1["ibs"].iloc[k]) > 0.75) or (dr == -1 and float(d1["ibs"].iloc[k]) < 0.25)):
                            x_px, x_i, rsn = ck, k, "ibs_75"; break
                ds = days[i + 1].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    res = eng.execute_trade(sym, dr, entry, x_px, lots, days[i + 1], days[x_i], rsn, sl_px, None, _sp(sp_arr, i + 1, sym), _sp(sp_arr, x_i, sym), risk_usd_override=ru)
                    pm.log_trade_from_execution(sym, ds, res, er, ru)
                    i = x_i + 1; continue
        i += 1
    return _in_win(pm.trades)


# =====================================================================
# 6. S12 FRONT-RUNNER (US100 H1/H4 — rescue test under REAL 3.07pt spread!)
# =====================================================================
def s12_run(sym: str = "US100", cm: float = 1.0, **cfg) -> list:
    tf = cfg.get("tf", 60)
    df = _load(sym, tf)
    if df is None: return []
    left, right = cfg.get("piv", (10, 5))
    sl_k = cfg.get("sl_k", 4.5)
    be_buf = cfg.get("be_buf", 0.15)
    trail_k = cfg.get("trail_k", 1.0)
    min_d = cfg.get("min_d", 0.25)
    sess = cfg.get("sess", "lon_ny")
    trend = cfg.get("trend", None)
    adx_min = cfg.get("adx_min", 0.0)
    atr_hi = cfg.get("atr_hi", False)
    side = cfg.get("side", "both")

    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"S12_{sym}", 12, "backtester", STARTING_EQ, max_trades_per_day_per_pair=10), eng)
    a_s = _atr(df, 14).shift(1)
    atr = a_s.to_numpy()
    amed = a_s.rolling(200, min_periods=50).median().to_numpy()
    ad = _adx(df, 14).shift(1).to_numpy()
    em100 = df["close"].ewm(span=100, adjust=False).mean().shift(1).to_numpy()
    lhr = df.index.tz_convert("Europe/London").hour.to_numpy()
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    ph, pl = _causal_pivots(h, l, left, right)
    ahi, alo = [], []
    i, n = 45, len(df)
    while i < n - 3:
        if np.isfinite(ph[i]): ahi.append((float(ph[i]), i))
        if np.isfinite(pl[i]): alo.append((float(pl[i]), i))
        ahi = [(p, ci) for (p, ci) in ahi if (i - ci) <= 140 and h[i] < p]
        alo = [(p, ci) for (p, ci) in alo if (i - ci) <= 140 and l[i] > p]
        ts_n = idxs[i + 1]
        if ts_n < START_UTC: i += 1; continue
        if ts_n > END_UTC: break
        a = float(atr[i])
        if not (np.isfinite(a) and a > 0): i += 1; continue
        if sess == "lon_ny" and not (7 <= lhr[i] <= 19): i += 1; continue
        if sess == "ny" and not (13 <= lhr[i] <= 19): i += 1; continue
        if adx_min > 0 and (not np.isfinite(ad[i]) or ad[i] < adx_min): i += 1; continue
        if atr_hi and np.isfinite(amed[i]) and a < amed[i]: i += 1; continue
        cn, cp = float(c[i]), float(c[i - 2])
        dr, lvl, entry = 0, 0.0, 0.0
        hi_c = [(p - cn, p) for (p, _) in ahi if min_d * a <= (p - cn) <= 2.0 * a]
        lo_c = [(cn - p, p) for (p, _) in alo if min_d * a <= (cn - p) <= 2.0 * a]
        if hi_c and cn > cp and side in ("both", "long") and (trend != "ema100" or (np.isfinite(em100[i]) and cn > em100[i])):
            _, lvl = min(hi_c, key=lambda x: x[0]); trig = lvl - 0.30 * a
            if h[i + 1] >= trig and op[i + 1] < lvl: dr, entry = 1, max(float(op[i + 1]), trig)
        elif lo_c and cn < cp and side in ("both", "short") and (trend != "ema100" or (np.isfinite(em100[i]) and cn < em100[i])):
            _, lvl = min(lo_c, key=lambda x: x[0]); trig = lvl + 0.30 * a
            if l[i + 1] <= trig and op[i + 1] > lvl: dr, entry = -1, min(float(op[i + 1]), trig)
        if dr != 0:
            sl_px = entry - dr * sl_k * a
            st, hit_sw, peak = sl_px, False, entry
            skey, ds = f"{sym}_{ts_n.strftime('%Y-%m-%d_%H')}", ts_n.strftime("%Y-%m-%d")
            if pm.request_signal_slot(skey, ds):
                lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.005)
                x_i, x_px, rsn = min(n - 1, i + 1 + 120), float(c[min(n - 1, i + 1 + 120)]), "time_limit"
                for k in range(i + 1, x_i + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), st if k > i + 1 else sl_px, None)
                    if hit is not None:
                        x_px, x_i = hit[0], k
                        if not hit_sw: rsn = "sl_init"
                        break
                    fav = float(h[k]) if dr == 1 else float(l[k])
                    if dr * (fav - peak) > 0: peak = fav
                    if not hit_sw and dr * (fav - lvl) >= 0: hit_sw, st, rsn = True, entry + dr * be_buf * a, "be"
                    if hit_sw and dr * (peak - lvl) > 0.2 * a:
                        cand = peak - dr * trail_k * a
                        if dr * (cand - st) > 0: st, rsn = cand, "trail"
                if dr == 1: ahi = [(p, ci) for (p, ci) in ahi if p != lvl]
                else: alo = [(p, ci) for (p, ci) in alo if p != lvl]
                res = eng.execute_trade(sym, dr, entry, x_px, lots, ts_n, idxs[x_i], rsn, sl_px, None, _sp(sp, i + 1, sym), _sp(sp, x_i, sym), risk_usd_override=ru)
                pm.log_trade_from_execution(skey, ds, res, er, ru)
                i = x_i + 1; continue
        i += 1
    return _in_win(pm.trades)


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    results = {}

    # 1. S01 Tokyo Coil
    s01_vars = [
        ("BASE_exact",       {}),
        ("no_brake",         {"use_brake": False}),
        ("rel_080",          {"rel_cap": 0.80}),
        ("rel_065",          {"rel_cap": 0.65}),
        ("min_w_010",        {"min_w": 0.10}),
        ("min_w_015",        {"min_w": 0.15}),
        ("ema50_d1",         {"trend": "ema50_d1"}),
        ("sma200_d1",        {"trend": "sma200_d1"}),
        ("ema100_h1",        {"trend": "ema100_h1"}),
        ("tp_2R",            {"tp_r": 2.0}),
        ("tp_3R",            {"tp_r": 3.0}),
        ("be_1R",            {"be_r": 1.0}),
        ("mid_sl",           {"mid_sl": True}),
        ("exit_8ny",         {"exit_hr": 8}),
        ("exit_15ny",        {"exit_hr": 15}),
        ("close_conf",       {"close_conf": True}),
        ("long_only",        {"side": "long"}),
        ("short_only",       {"side": "short"}),
        ("skip_sun_thu",     {"dow_skip": {3, 6}}),
    ]
    r01 = [{"variant": v, **_eval_full(lambda cm, c=c: s01_run("USDJPY", cm, **c))} for v, c in s01_vars]
    _print_table("S01 TOKYO COIL (USDJPY M5, RealSp)", r01, r01[0]["pf"], r01[0]["calmar"])
    results["S01"] = r01

    # 2. S03 Apollo
    s03_vars = [
        ("BASE_US100_sma50", {}),
        ("trend_none",       {"trend": "none"}),
        ("trend_sma100",     {"trend": "sma100"}),
        ("trend_sma200",     {"trend": "sma200"}),
        ("pb_ibs_lt_050",    {"pb_filter": "ibs_lt_050"}),
        ("pb_ibs_lt_035",    {"pb_filter": "ibs_lt_035"}),
        ("pb_rsi2_lt_50",    {"pb_filter": "rsi2_lt_50"}),
        ("pb_adx_lt_30",     {"pb_filter": "adx_lt_30"}),
        ("pb_slope_up",      {"pb_filter": "slope_up"}),
        ("pb_big_red",       {"pb_filter": "big_red"}),
        ("no_green_exit",    {"green_exit": False}),
        ("no_tp_10d",        {"tp_k": None}),
        ("no_tp_15d",        {"tp_k": None, "hold_d": 15}),
        ("tp_35nd",          {"tp_k": 3.5}),
        ("trig_035",         {"trig_k": 0.35}),
        ("sl_20nd",          {"sl_k": 2.0}),
        ("sl_32nd",          {"sl_k": 3.2}),
    ]
    r03 = [{"variant": v, **_eval_full(lambda cm, c=c: s03_run("US100", cm, **c))} for v, c in s03_vars]
    _print_table("S03 APOLLO (US100 D1, RealSp)", r03, r03[0]["pf"], r03[0]["calmar"])
    r03_px = [{"variant": f"PAIR_{s}", **_eval_full(lambda cm, sy=s: s03_run(sy, cm))} for s in HOLDOUT_SYMS]
    _print_table("S03 APOLLO CROSS-PAIR (8 Holdout-Capable Markets)", r03_px, r03[0]["pf"], r03[0]["calmar"])
    results["S03"] = r03
    results["S03_pairs"] = r03_px

    # 3. S08 43h Vol-Band Escape
    s08_vars = [
        ("BASE_US100",       {}),
        ("trend_ema100",     {"trend": "ema100"}),
        ("trend_ema200",     {"trend": "ema200"}),
        ("trend_sma50d",     {"trend": "sma50d"}),
        ("sess_lon_ny",      {"sess": "lon_ny"}),
        ("sess_ny",          {"sess": "ny"}),
        ("adx_20",           {"adx_min": 20}),
        ("adx_25",           {"adx_min": 25}),
        ("body_055",         {"body_min": 0.55}),
        ("vol_atr_high",     {"vol_mode": "atr_high"}),
        ("vol_atr_low",      {"vol_mode": "atr_low"}),
        ("no_fri",           {"no_fri": True}),
        ("sl_20",            {"sl_k": 2.0}),
        ("sl_30",            {"sl_k": 3.0}),
        ("hold_24",          {"hold_h": 24}),
        ("hold_60",          {"hold_h": 60}),
        ("hold_72",          {"hold_h": 72}),
        ("tp_3R",            {"tp_r": 3.0}),
        ("be_15R",           {"be_r": 1.5}),
        ("trail_20a",        {"trail_a": 2.0}),
        ("k_20",             {"k_bw": 2.0}),
        ("k_25",             {"k_bw": 2.5}),
        ("long_short",       {"allow_short": True}),
    ]
    r08 = [{"variant": v, **_eval_full(lambda cm, c=c: s08_run("US100", cm, **c))} for v, c in s08_vars]
    _print_table("S08 BO43h (US100 H1, RealSp)", r08, r08[0]["pf"], r08[0]["calmar"])
    r08_px = [{"variant": f"PAIR_{s}", **_eval_full(lambda cm, sy=s: s08_run(sy, cm))} for s in HOLDOUT_SYMS]
    _print_table("S08 BO43h CROSS-PAIR (8 Holdout-Capable Markets)", r08_px, r08[0]["pf"], r08[0]["calmar"])
    results["S08"] = r08
    results["S08_pairs"] = r08_px

    # 4. S10 Opening Momentum Drive
    s10_vars = [
        ("BASE_US100",       {}),
        ("long_only",        {"side": "long"}),
        ("short_only",       {"side": "short"}),
        ("trend_sma20",      {"trend": "sma20"}),
        ("trend_sma50",      {"trend": "sma50"}),
        ("z_10_30",          {"z_lo": 1.0, "z_hi": 3.0}),
        ("z_09_35",          {"z_lo": 0.9, "z_hi": 3.5}),
        ("body_060",         {"body_min": 0.60}),
        ("body_065",         {"body_min": 0.65}),
        ("body_075",         {"body_min": 0.75}),
        ("rng_cap_13",       {"rng_cap": 1.3}),
        ("sl_075rng",        {"sl_k": 0.75}),
        ("sl_125rng",        {"sl_k": 1.25}),
        ("tp_20R",           {"tp_r": 2.0}),
        ("tp_30R",           {"tp_r": 3.0}),
        ("be_10R",           {"be_r": 1.0}),
        ("win_15m",          {"win_m": 15}),
        ("win_45m",          {"win_m": 45}),
        ("no_fri",           {"dow_skip": {4}}),
        ("no_mon",           {"dow_skip": {0}}),
    ]
    r10 = [{"variant": v, **_eval_full(lambda cm, c=c: s10_run("US100", cm, **c))} for v, c in s10_vars]
    _print_table("S10 OPEN MOM (US100 M15, RealSp)", r10, r10[0]["pf"], r10[0]["calmar"])
    r10_px = [{"variant": f"PAIR_{s}", **_eval_full(lambda cm, sy=s: s10_run(sy, cm))} for s in HOLDOUT_SYMS]
    _print_table("S10 OPEN MOM CROSS-PAIR (8 Holdout-Capable Markets)", r10_px, r10[0]["pf"], r10[0]["calmar"])
    results["S10"] = r10
    results["S10_pairs"] = r10_px

    # 5. S11 IBS Mean Reversion (tested on US100 first, then ALL 8 markets!)
    s11_vars = [
        ("BASE_US100",       {}),
        ("ibs_015",          {"ibs_thr": 0.15}),
        ("ibs_025",          {"ibs_thr": 0.25}),
        ("ibs_030",          {"ibs_thr": 0.30}),
        ("trend_sma100",     {"trend": "sma100"}),
        ("trend_sma50",      {"trend": "sma50"}),
        ("extra_rsi2_25",    {"extra": "rsi2_25"}),
        ("extra_down_2d",    {"extra": "down_2d"}),
        ("extra_slope_up",   {"extra": "slope_up"}),
        ("exit_sma5",        {"exit_m": "sma5"}),
        ("exit_ibs75",       {"exit_m": "ibs_75"}),
        ("hold_7d",          {"hold_d": 7}),
        ("hold_10d",         {"hold_d": 10}),
        ("sl_20a",           {"sl_k": 2.0}),
        ("sl_35a",           {"sl_k": 3.5}),
        ("long_short",       {"allow_short": True}),
    ]
    r11 = [{"variant": v, **_eval_full(lambda cm, c=c: s11_run("US100", cm, **c))} for v, c in s11_vars]
    _print_table("S11 IBS (US100 D1, RealSp+Gap+NoSun)", r11, r11[0]["pf"], r11[0]["calmar"])
    r11_px = [{"variant": f"PAIR_{s}", **_eval_full(lambda cm, sy=s: s11_run(sy, cm))} for s in HOLDOUT_SYMS]
    _print_table("S11 IBS CROSS-PAIR (8 Holdout-Capable Markets)", r11_px, r11[0]["pf"], r11[0]["calmar"])
    results["S11"] = r11
    results["S11_pairs"] = r11_px

    # 6. S12 Front-Runner Rescue (US100 H1/H4 under REAL 3.07pt spread!)
    s12_vars = [
        ("BASE_H1_p10_5",    {}),
        ("tf_H4_p5_3",       {"tf": 240, "piv": (5, 3), "sess": "all"}),
        ("tf_H4_p8_4",       {"tf": 240, "piv": (8, 4), "sess": "all"}),
        ("piv_15_7",         {"piv": (15, 7)}),
        ("piv_20_10",        {"piv": (20, 10)}),
        ("trend_ema100",     {"trend": "ema100"}),
        ("adx_20",           {"adx_min": 20}),
        ("atr_high",         {"atr_hi": True}),
        ("ny_only",          {"sess": "ny"}),
        ("long_only",        {"side": "long"}),
        ("min_d_050",        {"min_d": 0.50}),
        ("min_d_080",        {"min_d": 0.80}),
        ("be_035a",          {"be_buf": 0.35}),
        ("be_050a",          {"be_buf": 0.50}),
        ("trail_15a",        {"trail_k": 1.5}),
        ("trail_20a",        {"trail_k": 2.0}),
        ("sl_60a",           {"sl_k": 6.0}),
    ]
    r12 = [{"variant": v, **_eval_full(lambda cm, c=c: s12_run("US100", cm, **c))} for v, c in s12_vars]
    _print_table("S12 FR RESCUE (US100, RealSp 3.07pt!)", r12, r12[0]["pf"], r12[0]["calmar"])
    results["S12"] = r12

    REPORT_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nSAVED: {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()

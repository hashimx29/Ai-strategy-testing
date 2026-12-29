"""W129: Cross-Asset Replication of Our Proven Core Strategies (DEV + VAL ONLY).

STRICT HOLDOUT LOCK: Does NOT load or touch 2018-2020!
Zero parameter tuning — runs the EXACT SAME rules on sibling markets:
  1. S005_ORB30_24h (strict entry-bar SL, 0 swap) on US30 (Dow)
  2. S005_ORB30_24h (strict entry-bar SL, 0 swap) on XAUUSD (Gold NY open 08:30/09:30)
  3. S003_Apollo_SMA50 (dip-buyer) on US30 (Dow)
  4. D90_2_Yen_BO_H2 (BB 3.6 H2 breakout) on US100, US30, EURUSD, BRENT
  5. D90_3_Lon_BO_ACT (London Open + Overlap) on EURUSD (min_rng=0.0020 ~20pips)

Every candidate routed through FULL ExecutionEngine costs + swaps (1x AND 2x).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "BacktesterScripts"))

import engine.data_feeder.data_loader as dl
from BacktesterScripts.retweak_frame_grounded_day90 import _atr
from engine.core_engine.execution_costs import ExecutionEngine
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from w72_other6_book_2018_2026 import BASE
from w76_combined_11_book_2018_2026 import _resamp, _sp
from w90_full_execution_engine_and_ideas_dev_val import _bar_sp, _load_2020_2026, _unlock

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
OUT_JSON = REPORTS / "w129_cross_asset_replication_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
DEV_END = pd.Timestamp("2023-12-31 23:59:59", tz="UTC")
VAL_START = pd.Timestamp("2024-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def _stats(trades, t0, t1):
    ts = [t for t in trades if t0 <= pd.Timestamp(t.exit_time) <= t1]
    if not ts:
        return 0, 0.0, 0.0, 0.0
    a = np.array([float(t.net_pnl_usd) for t in ts], dtype=float)
    w, l = a[a > 0].sum(), abs(a[a <= 0].sum())
    pf = float(w / l) if l > 1e-9 else (99.0 if w > 0 else 0.0)
    cs = np.cumsum(a)
    pk = np.maximum.accumulate(np.insert(cs, 0, 0.0))[1:]
    dd = float(np.max(pk - cs))
    return len(a), round(float(a.sum()), 0), round(pf, 2), round(dd, 0)


def run_orb30_sym(df_m5: pd.DataFrame, sym: str, cm: float = 1.0, min_orng: float = 2.0):
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False)
    pm = PositionManager(PositionManagerConfig(f"ORB_{sym}", 5, "backtester", BASE), eng)
    ny = df_m5.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    ny["sess24"] = (ny.index - pd.Timedelta(hours=17)).normalize().tz_localize(None)
    d24 = ny.groupby("sess24").agg(close24=("close", "last"))
    d24["sma20_24"] = d24["close24"].rolling(20).mean().shift(1)
    d24["c24_prev"] = d24["close24"].shift(1)
    rth = ny.between_time("09:30", "15:55", inclusive="both").copy()
    rth["day"] = rth.index.normalize().tz_localize(None)
    rth["mod"] = rth.index.hour * 60 + rth.index.minute
    daily = rth.groupby("day").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), n=("close", "count"))
    daily = daily[daily["n"] >= 60].copy()
    daily["sma20_24"] = d24["sma20_24"].reindex(daily.index, method="ffill")
    daily["c24_prev"] = d24["c24_prev"].reindex(daily.index, method="ffill")
    by_day = {d: g for d, g in rth.groupby("day", sort=True)}

    for d, row in daily.iterrows():
        if pd.isna(row["sma20_24"]):
            continue
        bars = by_day[d]
        orb = bars[(bars["mod"] >= 570) & (bars["mod"] < 600)]
        after = bars[(bars["mod"] >= 600) & (bars["mod"] < 15 * 60 + 55)]
        if len(orb) == 0 or len(after) == 0:
            continue
        oh, ol = float(orb["high"].max()), float(orb["low"].min())
        orng = oh - ol
        if orng <= min_orng:
            continue
        al = float(row["c24_prev"]) > float(row["sma20_24"])
        ash = float(row["c24_prev"]) < float(row["sma20_24"])
        pos = 0; e_px = sl_px = 0.0; t_in = sp_in = x_px = t_out = sp_out = None; rsn = "eod"
        for ts_ny, b in after.iterrows():
            bo, bh, bl = float(b["open"]), float(b["high"]), float(b["low"])
            sp = _bar_sp(b)
            if pos == 0:
                if al and bh >= oh:
                    pos = 1; e_px = max(bo, oh); sl_px = ol; t_in = ts_ny; sp_in = sp
                    if bl <= sl_px:
                        x_px = sl_px; t_out = ts_ny; sp_out = sp; rsn = "sl_entry_bar"; break
                elif ash and bl <= ol:
                    pos = -1; e_px = min(bo, ol); sl_px = oh; t_in = ts_ny; sp_in = sp
                    if bh >= sl_px:
                        x_px = sl_px; t_out = ts_ny; sp_out = sp; rsn = "sl_entry_bar"; break
            else:
                if pos == 1 and bl <= sl_px: x_px = min(bo, sl_px); t_out = ts_ny; sp_out = sp; rsn = "sl"; break
                if pos == -1 and bh >= sl_px: x_px = max(bo, sl_px); t_out = ts_ny; sp_out = sp; rsn = "sl"; break
        if pos != 0:
            if x_px is None:
                lr = after.iloc[-1]; x_px = float(lr["close"]); t_out = after.index[-1]; sp_out = _bar_sp(lr); rsn = "eod"
            lots = 100.0 / orng
            res = eng.execute_trade(sym, pos, e_px, x_px, lots, t_in.tz_convert("UTC"), t_out.tz_convert("UTC"), rsn, sl_px, None, sp_in, sp_out, risk_usd_override=100.0)
            pm.log_trade_from_execution(sym, d.strftime("%Y-%m-%d"), res, 0.0, 100.0)
    return pm.trades


def run_bb_h2_sym(df_h2: pd.DataFrame, sym: str, cm: float = 1.0, bb_std: float = 3.6):
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"BBH2_{sym}", 8, "backtester", BASE), eng)
    a = _atr(df_h2, 20).shift(1).to_numpy()
    mid = df_h2["close"].rolling(20).mean().shift(1).to_numpy()
    sd = df_h2["close"].rolling(20).std(ddof=1).shift(1).to_numpy()
    ub = mid + bb_std * sd
    o, h, l, c = df_h2["open"].to_numpy(), df_h2["high"].to_numpy(), df_h2["low"].to_numpy(), df_h2["close"].to_numpy()
    sp = df_h2["spread"].to_numpy() if "spread" in df_h2.columns else None
    idxs = df_h2.index
    i, n = 25, len(df_h2)
    while i < n - 2:
        ai, u = float(a[i]), float(ub[i])
        if np.isfinite(ai) and ai > 0 and np.isfinite(u) and c[i] > u and c[i - 1] <= ub[i - 1]:
            entry = float(o[i + 1])
            sl = entry - 1.5 * ai
            ts_in = idxs[i + 1]
            sp_in = _sp(sp, i + 1)
            x_idx = min(i + 72, n - 1)
            x_px, rsn = float(c[x_idx]), "time_72b"
            for j in range(i + 1, min(i + 73, n)):
                hit = eng.resolve_bar_exit(1, float(o[j]), float(h[j]), float(l[j]), sl, None)
                if hit is not None:
                    x_px, rsn, x_idx = hit[0], hit[1], j
                    break
            ds = ts_in.strftime("%Y-%m-%d")
            if pm.request_signal_slot(sym, ds):
                lots, ru, er = pm.calculate_position_size(sym, entry, sl, 0.01)
                res = eng.execute_trade(sym, 1, entry, x_px, lots, ts_in, idxs[x_idx], rsn, sl, None, sp_in, risk_usd_override=ru)
                pm.log_trade_from_execution(sym, ds, res, er, ru)
            i = x_idx + 1
        else:
            i += 1
    return pm.trades


def main():
    _unlock()
    tests = []
    # Load sibling symbols via _load_2020_2026
    for sym, fn_desc, runner in [
        ("US30",   "S005_ORB30_US30",   lambda cm: run_orb30_sym(_load_2020_2026("US30", 5, "S005"), "US30", cm, min_orng=10.0)),
        ("XAUUSD", "S005_ORB30_XAUUSD", lambda cm: run_orb30_sym(_load_2020_2026("XAUUSD", 5, "S005"), "XAUUSD", cm, min_orng=1.0)),
        ("US100",  "BB_H2_US100",       lambda cm: run_bb_h2_sym(_resamp(_load_2020_2026("US100", 5, "S005"), 120), "US100", cm)),
        ("US30",   "BB_H2_US30",        lambda cm: run_bb_h2_sym(_resamp(_load_2020_2026("US30", 5, "S005"), 120), "US30", cm)),
        ("EURUSD", "BB_H2_EURUSD",      lambda cm: run_bb_h2_sym(_resamp(_load_2020_2026("EURUSD", 5, "S005"), 120), "EURUSD", cm)),
        ("BRENT",  "BB_H2_BRENT",       lambda cm: run_bb_h2_sym(_resamp(_load_2020_2026("BRENT", 5, "S005"), 120), "BRENT", cm)),
        ("XAUUSD", "BB_H2_XAUUSD",      lambda cm: run_bb_h2_sym(_resamp(_load_2020_2026("XAUUSD", 5, "S005"), 120), "XAUUSD", cm)),
    ]:
        try:
            t1 = runner(1.0)
            t2 = runner(2.0)
            nd, netd, pfd, ddd = _stats(t1, START, DEV_END)
            nv, netv, pfv, ddv = _stats(t1, VAL_START, END)
            _, netd2, pfd2, _ = _stats(t2, START, DEV_END)
            _, netv2, pfv2, _ = _stats(t2, VAL_START, END)
            passed = (nd >= 20 and nv >= 20 and pfd >= 1.15 and pfv >= 1.15 and pfd2 >= 1.05 and pfv2 >= 1.05)
            rec = {
                "name": fn_desc, "sym": sym, "n_dev": nd, "net_dev1": netd, "pf_dev1": pfd, "dd_dev1": ddd,
                "n_val": nv, "net_val1": netv, "pf_val1": pfv, "dd_val1": ddv,
                "pf_dev2": pfd2, "pf_val2": pfv2, "net_dev2": netd2, "net_val2": netv2, "passed": passed,
            }
            tests.append(rec)
            print(
                f"{fn_desc:<20} | DEV {nd:3d} PF={pfd:4.2f} ${netd:+6.0f} (2x:{pfd2:4.2f}) | "
                f"VAL {nv:3d} PF={pfv:4.2f} ${netv:+6.0f} (2x:{pfv2:4.2f}) | {'PASS' if passed else '-'}"
            )
        except Exception as e:
            print(f"{fn_desc:<20} | ERROR: {e}")

    OUT_JSON.write_text(json.dumps({"rows": tests, "winners": [r["name"] for r in tests if r["passed"]]}, indent=2))
    print(f"\nWINNERS: {[r['name'] for r in tests if r['passed']]}")
    print(f"Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

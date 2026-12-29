"""STEP 2: ONE-SHOT BLIND VALIDATION (2022-2023, $100 RESET) OF FROZEN B6_HARD_5 AT **2x REAL COSTS**!

ZERO re-tuning, ZERO peeking, ZERO FAM10/ALL25!
All sleeves, weights, vol-targeting rules, and risk multipliers loaded verbatim from:
  reports/step1_frozen_b6_hard_2018_2021.json (frozen strictly on 2018-2021 DEV!).

Tests:
  - 5/5 Future-Mutation Zero-Leak Proofs on EVERY sleeve in B6_HARD_5
  - Standalone 2022-2023 ($100 reset on 2022-01-01) at BOTH 1x AND 2x REAL Dukascopy spreads
    (US100 = 3.07 pt fallback at 1x, 6.14 pt at 2x; $3.50/$7.00 per lot per side; 2x/4x slip; swap!)
  - Full 2018-2023 (72 months) across TRUE DAILY DD & Monthly-Close DD
  - 10,000-trial bootstrap on 2022-2023 (1x & 2x!) + full cost ledger
  - Post-lock vault (>= 2024-01-01) remains permanently sealed!
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
ART_DIR = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/c0d51aff-d960-46e4-ba82-b82fb1290479")
sys.path.insert(0, str(REPO_ROOT))

from engine.auditor.audit import audit_script
from engine.core_engine.execution_costs import ExecutionEngine
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from engine.data_feeder.data_loader import load_bars  # noqa: F401
from engine.validation.portfolio_book import drawdown_correlation_matrix
from BacktesterScripts.goal_holdout_2022_2023 import (
    DEV_START,
    HO_END,
    MONTHS_ALL,
    MONTHS_DEV,
    MONTHS_HO,
    NORM_SYMS,
    STARTING_EQ,
    _atr,
    _clip,
    _cstats,
    _load_full_pre2024,
    _monthly,
    _sp,
    _w_from_dev,
    r_s01,
    r_s03,
    r_s08,
    r_s10,
    r_s11,
    r_s12,
)
from BacktesterScripts.promax_holdout_2022_2023 import HO_START, _trade_metrics

FROZEN_PATH = REPO_ROOT / "reports" / "step1_frozen_b6_hard_2018_2021.json"
OUT_JSON = REPO_ROOT / "reports" / "step2_one_shot_val_b6_hard_2022_2023.json"
OUT_PNG = ART_DIR / "step2_b6_hard_2x_validation.png"


# -------- Exact full pre-2024 runners (identical rules to Step 1B/1C, df_ov for mutation proofs) --------
def r_s03_200_35(cm: float, df_ov: Optional[pd.DataFrame] = None) -> list:
    df = _load_full_pre2024("US100", 15, "S003") if df_ov is None else df_ov
    loc = df.copy(); loc.index = loc.index.tz_convert("America/New_York")
    s_df = loc.between_time("09:30", "16:15", inclusive="both")
    d1 = s_df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    d1["bc"] = s_df["close"].resample("1D").count().reindex(d1.index).fillna(0)
    d1["sp"] = s_df["spread"].resample("1D").median().reindex(d1.index) if "spread" in s_df.columns else np.nan
    d1 = d1[d1["bc"] >= 4].copy(); d1.index = d1.index.tz_localize(None)
    tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()], axis=1).max(axis=1)
    d1["nd"] = tr.rolling(10).mean().shift(1)
    d1["sma"] = d1["close"].rolling(200, min_periods=80).mean().shift(1)
    sp_arr = d1["sp"].to_numpy()
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig("S03_200", 3, "backtester", STARTING_EQ), eng)
    days = list(d1.index); i = 55
    while i < len(days) - 2:
        nd, sm = float(d1["nd"].iloc[i]), float(d1["sma"].iloc[i])
        if days[i] >= pd.Timestamp("2018-01-01") and days[i] < pd.Timestamp(HO_END.date()) and np.isfinite(nd) and nd > 0 and np.isfinite(sm) and float(d1["close"].iloc[i]) >= sm and float(d1["close"].iloc[i]) < float(d1["open"].iloc[i]):
            trig = float(d1["close"].iloc[i]) + 0.35 * nd
            if float(d1["high"].iloc[i + 1]) >= trig:
                entry = max(float(d1["open"].iloc[i + 1]), trig)
                sl_px, tp_px = entry - 2.60 * nd, entry + 2.45 * nd
                xi, xp, rsn = min(len(days) - 1, i + 1 + 10), float(d1["close"].iloc[min(len(days) - 1, i + 1 + 10)]), "time_10d"
                for k in range(i + 1, xi + 1):
                    hit = eng.resolve_bar_exit(1, float(d1["open"].iloc[k]), float(d1["high"].iloc[k]), float(d1["low"].iloc[k]), sl_px, tp_px)
                    if hit is not None: xp, rsn, xi = hit[0], hit[1], k; break
                    if k > i + 1 and float(d1["close"].iloc[k - 1]) > float(d1["open"].iloc[k - 1]):
                        ext = float(d1["close"].iloc[k - 1]) - 0.35 * nd
                        if float(d1["low"].iloc[k]) <= ext: xp, rsn, xi = min(float(d1["open"].iloc[k]), ext), "green_exit", k; break
                ds = days[i + 1].strftime("%Y-%m-%d")
                if pm.request_signal_slot("US100", ds):
                    lots, ru, er = pm.calculate_position_size("US100", entry, sl_px, 0.01)
                    pm.log_trade_from_execution("US100", ds, eng.execute_trade("US100", 1, entry, xp, lots, pd.Timestamp(days[i + 1], tz="UTC") + pd.Timedelta(hours=14), pd.Timestamp(days[xi], tz="UTC") + pd.Timedelta(hours=21), rsn, sl_px, tp_px, _sp(sp_arr, i + 1, "US100"), _sp(sp_arr, xi, "US100"), risk_usd_override=ru), er, ru)
                    i = xi + 1; continue
        i += 1
    return _clip(pm.trades, DEV_START, HO_END, True)


def r_s08_72(cm: float, df_ov: Optional[pd.DataFrame] = None) -> list:
    df = _load_full_pre2024("US100", 60, "S008") if df_ov is None else df_ov
    a_s = _atr(df, 20).shift(1)
    ua = (df["close"].rolling(20).mean().shift(1) + 2.2 * a_s).to_numpy()
    a = a_s.to_numpy()
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None; idxs = df.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig("S08_72", 8, "backtester", STARTING_EQ), eng)
    i, n = 40, len(df)
    while i < n - 3:
        ts_n = idxs[i + 1]
        if ts_n >= DEV_START and ts_n < HO_END and np.isfinite(a[i]) and a[i] > 0 and np.isfinite(ua[i]) and c[i - 1] <= ua[i - 1] and c[i] > ua[i]:
            entry, sl_px = float(op[i + 1]), float(op[i + 1]) - 2.5 * float(a[i])
            xi, xp, rsn = min(n - 1, i + 1 + 72), float(c[min(n - 1, i + 1 + 72)]), "t_72h"
            for k in range(i + 1, xi + 1):
                hit = eng.resolve_bar_exit(1, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                if hit is not None: xp, rsn, xi = hit[0], hit[1], k; break
            ds = ts_n.strftime("%Y-%m-%d")
            if pm.request_signal_slot("US100", ds):
                lots, ru, er = pm.calculate_position_size("US100", entry, sl_px, 0.01)
                pm.log_trade_from_execution("US100", ds, eng.execute_trade("US100", 1, entry, xp, lots, ts_n, idxs[xi], rsn, sl_px, None, _sp(sp, i + 1, "US100"), _sp(sp, xi, "US100"), risk_usd_override=ru), er, ru)
                i = xi + 1; continue
        i += 1
    return _clip(pm.trades, DEV_START, HO_END, True)


def r_s11_one(sym: str, cm: float, df_ov: Optional[pd.DataFrame] = None) -> list:
    df = _load_full_pre2024(sym, 60, "S011") if df_ov is None else df_ov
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
    pm = PositionManager(PositionManagerConfig(f"S11_{sym}", 11, "backtester", STARTING_EQ), eng)
    days = list(d1.index); i = 55
    while i < len(days) - 8:
        a, sm = float(d1["atr"].iloc[i]), float(d1["sma200"].iloc[i])
        if days[i] >= DEV_START and days[i] < HO_END and np.isfinite(a) and a > 0 and np.isfinite(sm) and float(d1["close"].iloc[i]) > sm and float(d1["ibs"].iloc[i]) < 0.20:
            entry = float(d1["open"].iloc[i + 1]); sl_px = entry - 2.5 * a
            xi, xp, rsn = min(len(days) - 1, i + 1 + 5), float(d1["close"].iloc[min(len(days) - 1, i + 1 + 5)]), "time_5d"
            for k in range(i + 1, xi + 1):
                hit = eng.resolve_bar_exit(1, float(d1["open"].iloc[k]), float(d1["high"].iloc[k]), float(d1["low"].iloc[k]), sl_px, None)
                if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
                if k > i + 1 and float(d1["close"].iloc[k]) > float(d1["high"].iloc[k - 1]):
                    xp, xi, rsn = float(d1["close"].iloc[k]), k, "prev_hi"; break
            ds = days[i + 1].strftime("%Y-%m-%d")
            if pm.request_signal_slot(sym, ds):
                lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, 1, entry, xp, lots, days[i + 1], days[xi], rsn, sl_px, None, _sp(sp_arr, i + 1, sym), _sp(sp_arr, xi, sym), risk_usd_override=ru), er, ru)
                i = xi + 1; continue
        i += 1
    return _clip(pm.trades, DEV_START, HO_END, True)


def _daily(trades: list, days: pd.DatetimeIndex, scale: float = 1.0) -> pd.Series:
    p = np.zeros(len(days), dtype=float); imap = {d: i for i, d in enumerate(days)}
    for t in trades:
        ts = pd.Timestamp(t.exit_time)
        if ts.tzinfo is None: ts = ts.tz_localize("UTC")
        i = imap.get(ts.normalize())
        if i is not None: p[i] += float(t.net_pnl_usd) * scale
    return pd.Series(p, index=days)


def _dstats(dser: pd.Series, years: float) -> dict:
    v = dser.to_numpy(dtype=float)
    eq = STARTING_EQ + np.cumsum(v)
    pk = np.maximum.accumulate(np.insert(eq, 0, STARTING_EQ))[1:]
    pk = np.maximum(pk, STARTING_EQ)
    uw = (eq - pk) / pk * 100.0
    mdd = float(abs(uw.min()))
    net = float(eq[-1] - STARTING_EQ)
    mo = net / (years * 12.0)
    cal = (net / years) / max(mdd, 0.5)
    ms = dser.resample("ME").sum().to_numpy(dtype=float)
    sd = float(np.std(ms, ddof=1)) if len(ms) > 1 else 0.0
    sh = (float(np.mean(ms)) / sd * np.sqrt(12.0)) if sd > 0 else 0.0
    ceq = STARTING_EQ * np.cumprod(np.maximum(0.01, 1.0 + ms / STARTING_EQ))
    cpk = np.maximum.accumulate(np.insert(ceq, 0, STARTING_EQ))[1:]
    cmdd = float(abs(((ceq - cpk) / cpk * 100.0).min()))
    geo_mo = ((ceq[-1] / STARTING_EQ) ** (1.0 / (years * 12.0)) - 1.0) * 100.0
    ms_s = pd.Series(ms)
    return {
        "end": round(float(eq[-1]), 2), "mo_pct": round(mo, 2), "daily_dd": round(mdd, 2),
        "mo_dd": round(_cstats(ms_s, years)["dd"], 2), "calmar": round(cal, 2),
        "sharpe": round(sh, 2), "green_mo": f"{int((ms > 0).sum())}/{len(ms)}",
        "comp_end": round(float(ceq[-1]), 2), "comp_dd": round(cmdd, 2), "geo_mo": round(geo_mo, 2),
        "worst_day": round(float(v.min()), 2), "worst_mo": round(float(ms.min()), 2),
        "_eq": eq, "_uw": uw, "_ms": ms,
    }


def _vol_tgt_causal_daily(dser_ref: pd.Series, dser_1x: pd.Series, dser_2x: pd.Series, lb: int = 6) -> tuple[pd.Series, pd.Series]:
    ms = dser_ref.resample("ME").sum(); arr = ms.to_numpy(dtype=float)
    lvm = {}
    for t, mo in enumerate(ms.index.tz_localize(None).to_period("M").strftime("%Y-%m")):
        if t < 4: lv = 1.0
        else:
            st = max(0, t - lb)
            tv = float(np.std(arr[st:t], ddof=1)); rv = float(np.std(arr[:t], ddof=1))
            lv = float(np.clip(rv / max(tv, rv * 0.5, 1e-6), 0.4, 2.0))
        lvm[mo] = lv
    d_lv = dser_1x.index.tz_localize(None).to_period("M").strftime("%Y-%m").map(lvm).to_numpy(dtype=float)
    return dser_1x * d_lv, dser_2x * d_lv


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    frozen = json.loads(FROZEN_PATH.read_text())["candidates"]

    # 1. Future-Mutation Zero-Leak Proofs on ALL 4 new/modified B6_HARD_5 sleeves (S10 already proven)
    print("\n=== 1. FUTURE-MUTATION ZERO-LEAK PROOFS (B6_HARD_5 SLEEVES) ===", flush=True)
    cut = pd.Timestamp("2020-06-01 00:00:00", tz="UTC")
    def _cor(d: pd.DataFrame) -> pd.DataFrame:
        c = d.copy(); m = c.index > cut
        c.loc[m, ["open", "high", "low", "close"]] = c.loc[m, ["open", "high", "low", "close"]] * 2.1 + 55.0
        return c
    muts = {}
    for nm, sym, tf, fn in [
        ("S03_200_35_US100", "US100",  15, lambda d: r_s03_200_35(1.0, d)),
        ("S08_L72_US100",    "US100",  60, lambda d: r_s08_72(1.0, d)),
        ("S11_US100",        "US100",  60, lambda d: r_s11_one("US100", 1.0, d)),
        ("S11_XAUUSD",       "XAUUSD", 60, lambda d: r_s11_one("XAUUSD", 1.0, d)),
    ]:
        raw = _load_full_pre2024(sym, tf, "S008")
        a = [(t.entry_time, t.direction, round(t.raw_entry, 5)) for t in fn(raw) if pd.Timestamp(t.entry_time) <= cut]
        b = [(t.entry_time, t.direction, round(t.raw_entry, 5)) for t in fn(_cor(raw)) if pd.Timestamp(t.entry_time) <= cut]
        muts[nm] = {"pass": a == b, "checked": len(a)}
        print(f"  {nm:18s} | {'PASS (0 LEAKS)' if a == b else 'FAIL!'} | checked={len(a)}", flush=True)
        if a != b: raise RuntimeError(f"LEAK IN {nm}")

    # 2. Run ALL sleeves (1x & 2x real Dukascopy spreads!)
    days_all = pd.date_range(DEV_START, HO_END - pd.Timedelta(days=1), freq="D", tz="UTC")
    dev_m = days_all < HO_START; ho_m = days_all >= HO_START

    def run_set(cm: float):
        return {
            "S03_200_35_US100": (r_s03_200_35(cm), 1.0),
            "S08_L72_US100":    (r_s08_72(cm), 1.0),
            "S10_US100":        (_clip(r_s10(cm, False), DEV_START, HO_END, True), 1.0),
            "S11_US100":        (r_s11_one("US100", cm), 1.0),
            "S11_XAUUSD":       (r_s11_one("XAUUSD", cm), 1.0),
            # Control BASE_Top6 originals
            "S01_TokyoCoil":    (_clip(r_s01(cm, False), DEV_START, HO_END, True), 1.0),
            "S03_Apollo_SMA50": (_clip(r_s03(cm, False), DEV_START, HO_END, True), 1.0),
            "S08_BO43h_US100":  (_clip(r_s08(cm, False), DEV_START, HO_END, True), 1.0),
            "S11_IBS_3Mkt":     (_clip(r_s11(cm, ("US100", "EURGBP", "BRENTCMDUSD"), "prev_hi"), DEV_START, HO_END, True), 1.0 / 3.0),
            "S12_FR_US100":     (_clip(r_s12("US100", cm, 60, (10, 5), "lon_ny", 4.5), DEV_START, HO_END, True), 1.0),
        }

    tr1 = run_set(1.0); tr2 = run_set(2.0)
    d1 = pd.DataFrame({k: _daily(v[0], days_all, v[1]) for k, v in tr1.items()})
    d2 = pd.DataFrame({k: _daily(v[0], days_all, v[1]) for k, v in tr2.items()})
    m1 = pd.DataFrame({k: _monthly(v[0], MONTHS_ALL, v[1]) for k, v in tr1.items()}, index=MONTHS_ALL)

    # 3. Per-sleeve DEV vs BLIND 2022-2023 VAL (1x & 2x!)
    b5 = ["S03_200_35_US100", "S08_L72_US100", "S10_US100", "S11_US100", "S11_XAUUSD"]
    print("\n=== 2. B6_HARD_5 PER-SLEEVE: DEV (18–21) vs BLIND VAL (22–23) AT 1x & 2x COSTS ===")
    sl_tbl = {}
    tot_n = 0; tot_g = tot_f = tot_n1 = tot_n2 = 0.0
    for k in b5:
        t1_d = _clip(tr1[k][0], DEV_START, HO_START, True); t2_d = _clip(tr2[k][0], DEV_START, HO_START, True)
        t1_h = _clip(tr1[k][0], HO_START, HO_END, True); t2_h = _clip(tr2[k][0], HO_START, HO_END, True)
        md1, md2 = _trade_metrics(t1_d, 1.0, 4.0), _trade_metrics(t2_d, 1.0, 4.0)
        mh1, mh2 = _trade_metrics(t1_h, 1.0, 2.0), _trade_metrics(t2_h, 1.0, 2.0)
        t1_a = _clip(tr1[k][0], DEV_START, HO_END, True); t2_a = _clip(tr2[k][0], DEV_START, HO_END, True)
        g = sum(float(t.gross_pnl_usd) for t in t1_a)
        f = sum(float(t.spread_cost_usd + t.slippage_cost_usd + t.commission_usd + t.swap_cost_usd) for t in t1_a)
        tot_n += len(t1_a); tot_g += g; tot_f += f; tot_n1 += (g - f); tot_n2 += sum(float(t.net_pnl_usd) for t in t2_a)
        sl_tbl[k] = {"n_dev": len(t1_d), "dev_pf1": md1["pf"], "dev_pf2": md2["pf"], "dev_net2": md2["net"], "n_ho": len(t1_h), "ho_pf1": mh1["pf"], "ho_pf2": mh2["pf"], "ho_net1": mh1["net"], "ho_net2": mh2["net"], "fric_pct": round(f / max(g, 1) * 100.0, 1)}
        tag = "PASS" if mh2["net"] > 0 else ("MARG" if mh1["net"] > 0 else "LOSS")
        print(f"  {k:18s} | DEV(2x): PF={md2['pf']:4.2f}, ${md2['net']:+5.1f} | HO(22-23): n={len(t1_h):2d} PF1={mh1['pf']:4.2f} PF2={mh2['pf']:4.2f} Net1=${mh1['net']:+5.1f} Net2=${mh2['net']:+5.1f} | Fric1={sl_tbl[k]['fric_pct']:4.1f}% | {tag}")
    print(f"  6-YR B6_HARD_5 COST LEDGER: n={tot_n} | Gross=${tot_g:.2f} | Friction=${tot_f:.2f} ({tot_f/max(tot_g,1)*100:.1f}%) | Net1=${tot_n1:.2f} | Net2=${tot_n2:.2f}")

    # 4. Frozen Portfolio Comparison: DEV vs ONE-SHOT BLIND 2022-2023 ($100 reset) vs FULL 2018-2023!
    print("\n=== 3. ONE-SHOT BLIND VALIDATION (FROZEN WEIGHTS & MULTIPLIERS FROM step1_frozen_b6_hard_2018_2021.json!) ===")
    base6 = ["S01_TokyoCoil", "S03_Apollo_SMA50", "S08_BO43h_US100", "S10_US100", "S11_IBS_3Mkt", "S12_FR_US100"]
    bw6 = _w_from_dev(m1.loc[MONTHS_DEV], base6, "inv_vol")
    b6_1 = sum(d1[c] * bw6[c] for c in base6); b6_2 = sum(d2[c] * bw6[c] for c in base6)
    # Calibrate control BASE_Top6 strictly on DEV 1x dDD <= 9.95% (matching prior baseline = 1.29x)
    lo, hi = 0.05, 10.0
    for _ in range(34):
        mid = 0.5 * (lo + hi)
        if _dstats(b6_1.loc[dev_m] * mid, 4.0)["daily_dd"] <= 9.95: lo = mid
        else: hi = mid
    b6_sc = lo

    port_res = {}; plot_store = {}
    configs = [("BASE_Top6_CTRL", b6_1, b6_2, b6_sc, b6_sc)]
    for nm in ("B6_HARD_5_IV", "B6_HARD_5_IDD", "B6_HARD_5_VT6"):
        cfg = frozen[nm]
        w = cfg["weights"]; cols = cfg["cols"]
        p1 = sum(d1[c] * w[c] for c in cols); p2 = sum(d2[c] * w[c] for c in cols)
        if cfg["vt"]:
            p1, p2 = _vol_tgt_causal_daily(p2, p1, p2, 6)
        configs.append((nm, p1, p2, cfg["sc2_d"], cfg["sc2_m"]))

    for nm, p1, p2, sc_d, sc_m in configs:
        print(f"\n  [{nm}]")
        port_res[nm] = {}
        for mode_lbl, sc in [("DEV_2x_Daily10", sc_d), ("DEV_2x_Monthly10", sc_m)]:
            sd1, sd2 = _dstats(p1.loc[dev_m] * sc, 4.0), _dstats(p2.loc[dev_m] * sc, 4.0)
            sh1, sh2 = _dstats(p1.loc[ho_m] * sc, 2.0),  _dstats(p2.loc[ho_m] * sc, 2.0)
            sa1, sa2 = _dstats(p1 * sc, 6.0),            _dstats(p2 * sc, 6.0)
            ok_dev = "PASS" if (sd2["mo_pct"] >= 3.0 and (sd2["daily_dd"] <= 10.05 if "Daily" in mode_lbl else sd2["mo_dd"] <= 10.05)) else "MISS"
            ok_ho = "PASS" if (sh2["mo_pct"] >= 3.0 and (sh2["daily_dd"] <= 10.05 if "Daily" in mode_lbl else sh2["mo_dd"] <= 10.05)) else "MISS"
            print(f"    {mode_lbl:16s} ({sc:4.2f}x) | DEV 2x={sd2['mo_pct']:+5.2f}%/m (dDD={sd2['daily_dd']:4.1f}%, mDD={sd2['mo_dd']:4.1f}%, {ok_dev}) [1x={sd1['mo_pct']:+5.2f}%] | HO 2x={sh2['mo_pct']:+5.2f}%/m (dDD={sh2['daily_dd']:4.1f}%, mDD={sh2['mo_dd']:4.1f}%, Cal={sh2['calmar']:+4.2f}, Sh={sh2['sharpe']:+4.2f}, {ok_ho}) [1x={sh1['mo_pct']:+5.2f}%/m, dDD={sh1['daily_dd']:4.1f}%] | 6YR 2x={sa2['mo_pct']:+5.2f}%/m [1x={sa1['mo_pct']:+5.2f}%/m]")
            port_res[nm][mode_lbl] = {
                "mult": round(sc, 3),
                "dev_1x": {k: v for k, v in sd1.items() if not k.startswith("_")},
                "dev_2x": {k: v for k, v in sd2.items() if not k.startswith("_")},
                "ho_1x": {k: v for k, v in sh1.items() if not k.startswith("_")},
                "ho_2x": {k: v for k, v in sh2.items() if not k.startswith("_")},
                "full_1x": {k: v for k, v in sa1.items() if not k.startswith("_")},
                "full_2x": {k: v for k, v in sa2.items() if not k.startswith("_")},
            }
            if mode_lbl == "DEV_2x_Daily10":
                plot_store[nm] = (sd1, sd2, sh1, sh2, sa1, sa2)

    # 5. 10,000-trial bootstrap on B6_HARD_5_VT6 (2022-2023 HO at 2x AND 1x!)
    rng = np.random.default_rng(42)
    def _bs(arr: np.ndarray) -> dict:
        bmo = np.array([arr[rng.integers(0, len(arr), size=len(arr))].mean() for _ in range(10000)])
        return {"p_pos": round(float((bmo > 0).mean()), 4), "p_ge_3": round(float((bmo >= 3.0).mean()), 4), "med_mo": round(float(np.median(bmo)), 2), "ci5_mo": round(float(np.percentile(bmo, 5)), 2)}
    bs_vt6_ho2 = _bs(plot_store["B6_HARD_5_VT6"][3]["_ms"])
    bs_vt6_ho1 = _bs(plot_store["B6_HARD_5_VT6"][2]["_ms"])
    bs_vt6_all2 = _bs(plot_store["B6_HARD_5_VT6"][5]["_ms"])
    print(f"\n=== 4. 10,000-TRIAL BOOTSTRAP (B6_HARD_5_VT6 @ DEV_2x_Daily10) ===")
    print(f"  HO 2022-2023 (2x REAL COST!): {bs_vt6_ho2}")
    print(f"  HO 2022-2023 (1x REAL COST) : {bs_vt6_ho1}")
    print(f"  FULL 2018-2023 (2x COST!)   : {bs_vt6_all2}")

    # 6. 6-panel chart
    fig, axes = plt.subplots(2, 3, figsize=(19.2, 10.6), dpi=150)
    fig.patch.set_facecolor("#0b1120")
    fig.suptitle("ONE-SHOT BLIND VALIDATION: B6_HARD_5 (100% Pure BASE_Top6 Engines) at 2× REAL Dukascopy Costs", color="#f8fafc", fontsize=12.8, fontweight="bold", y=0.985)
    for ax in axes.flat:
        ax.set_facecolor("#111827"); ax.tick_params(colors="#cbd5e1", labelsize=8.0)
        for sp in ax.spines.values(): sp.set_color("#334155")
        ax.grid(alpha=0.15, color="#94a3b8")

    pal = [
        ("B6_HARD_5_VT6", "#34d399", 2.4, "-"),
        ("B6_HARD_5_IDD", "#38bdf8", 2.0, "--"),
        ("B6_HARD_5_IV",  "#fbbf24", 1.9, "-."),
        ("BASE_Top6_CTRL", "#94a3b8", 1.7, ":"),
    ]
    ho_idx = days_all[ho_m]
    # P1: 2022-2023 Blind 2x-Cost Daily Equity ($100 Reset)
    for nm, col, lw, ls in pal:
        st2 = plot_store[nm][3]
        axes[0, 0].plot(ho_idx, st2["_eq"], color=col, lw=lw, ls=ls, label=f"{nm} 2× (${st2['end']:.0f} | dDD {st2['daily_dd']:.1f}%)")
    axes[0, 0].axhline(100.0, color="#64748b", lw=0.8, ls="--")
    axes[0, 0].set_title("2022–2023 Blind Equity @ 2× REAL COSTS ($100 Reset)", color="#f8fafc", fontsize=10.3, pad=7)
    axes[0, 0].set_ylabel("Balance (USD)", color="#cbd5e1")
    axes[0, 0].legend(fontsize=6.8, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", loc="upper left")

    # P2: 2022-2023 Blind 1x-Cost Daily Equity ($100 Reset)
    for nm, col, lw, ls in pal:
        st1 = plot_store[nm][2]
        axes[0, 1].plot(ho_idx, st1["_eq"], color=col, lw=lw, ls=ls, label=f"{nm} 1× (${st1['end']:.0f} | dDD {st1['daily_dd']:.1f}%)")
    axes[0, 1].axhline(100.0, color="#64748b", lw=0.8, ls="--")
    axes[0, 1].set_title("2022–2023 Blind Equity @ 1× REAL COSTS ($100 Reset)", color="#f8fafc", fontsize=10.3, pad=7)
    axes[0, 1].legend(fontsize=6.8, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", loc="upper left")

    # P3: DEV vs HO 2x-Cost %/mo Bars
    nms = ["BASE6_CTRL", "B5_IV", "B5_IDD", "B5_VT6"]
    keys = ["BASE_Top6_CTRL", "B6_HARD_5_IV", "B6_HARD_5_IDD", "B6_HARD_5_VT6"]
    xv = np.arange(len(keys))
    axes[0, 2].bar(xv - 0.18, [plot_store[k][1]["mo_pct"] for k in keys], width=0.36, label="DEV 18–21 (2× Cost)", color="#38bdf8")
    axes[0, 2].bar(xv + 0.18, [plot_store[k][3]["mo_pct"] for k in keys], width=0.36, label="HO 22–23 (2× Cost)", color="#34d399")
    axes[0, 2].axhline(3.0, color="#f43f5e", lw=1.2, ls="--", label="3.0%/mo Goal @ 2×!")
    axes[0, 2].set_xticks(xv); axes[0, 2].set_xticklabels(nms, fontsize=8.0)
    axes[0, 2].set_ylabel("Monthly Return (%)", color="#cbd5e1")
    axes[0, 2].set_title("2× Cost Return: DEV vs Blind HO (DEV_2x_Daily10)", color="#f8fafc", fontsize=10.3, pad=7)
    axes[0, 2].legend(fontsize=7.0, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0")

    # P4: Full 2018-2023 Daily Equity @ 2x Cost!
    for nm, col, lw, ls in pal:
        sa2 = plot_store[nm][5]
        axes[1, 0].plot(days_all, sa2["_eq"], color=col, lw=lw, ls=ls, label=f"{nm} 2× ({sa2['mo_pct']:.2f}%/m | dDD {sa2['daily_dd']:.1f}%)")
    axes[1, 0].axvline(HO_START, color="#f8fafc", lw=1.0, ls=":")
    axes[1, 0].set_title("Full 2018–2023 Daily Equity @ 2× REAL COSTS", color="#f8fafc", fontsize=10.3, pad=7)
    axes[1, 0].set_ylabel("Balance (USD)", color="#cbd5e1")
    axes[1, 0].legend(fontsize=6.8, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", loc="upper left")

    # P5: Underwater DD % (Full 2018-2023 @ 2x Cost)
    for nm, col, lw, ls in pal[:3]:
        sa2 = plot_store[nm][5]
        axes[1, 1].plot(days_all, sa2["_uw"], color=col, lw=lw * 0.85, ls=ls, label=f"{nm} (min -{sa2['daily_dd']:.1f}%)")
    axes[1, 1].axhline(-10.0, color="#f43f5e", lw=1.1, ls="--", label="-10% Limit")
    axes[1, 1].axvline(HO_START, color="#f8fafc", lw=1.0, ls=":")
    axes[1, 1].set_title("Full 2018–2023 Daily Underwater DD % @ 2× Cost", color="#f8fafc", fontsize=10.3, pad=7)
    axes[1, 1].legend(fontsize=6.8, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", loc="lower left")

    # P6: 5-Sleeve 6-Year DD Correlation Matrix
    corr5 = drawdown_correlation_matrix(m1[b5]).to_numpy(dtype=float)
    im = axes[1, 2].imshow(corr5, cmap="RdYlGn_r", vmin=-0.5, vmax=1.0, aspect="auto")
    axes[1, 2].set_xticks(range(len(b5))); axes[1, 2].set_xticklabels(b5, rotation=24, ha="right", fontsize=7.0)
    axes[1, 2].set_yticks(range(len(b5))); axes[1, 2].set_yticklabels(b5, fontsize=7.2)
    for r_i in range(len(b5)):
        for c_i in range(len(b5)):
            axes[1, 2].text(c_i, r_i, f"{corr5[r_i, c_i]:.2f}", ha="center", va="center", fontsize=7.5, color="#0f172a" if abs(corr5[r_i, c_i]) < 0.6 else "#f8fafc")
    axes[1, 2].set_title("B6_HARD_5 6-Year DD Correlation Matrix", color="#f8fafc", fontsize=10.3, pad=7)
    cbar = fig.colorbar(im, ax=axes[1, 2], fraction=0.042, pad=0.02); cbar.ax.tick_params(colors="#cbd5e1", labelsize=7)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(OUT_PNG, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    OUT_JSON.write_text(json.dumps({
        "mutation_proofs": muts,
        "cost_ledger_6yr_b6_hard_5": {"n": tot_n, "gross": round(tot_g, 2), "friction": round(tot_f, 2), "pct_gross": round(tot_f / max(tot_g, 1) * 100.0, 1), "net1": round(tot_n1, 2), "net2": round(tot_n2, 2)},
        "sleeves": sl_tbl,
        "portfolios": port_res,
        "bootstrap_vt6": {"ho_2x": bs_vt6_ho2, "ho_1x": bs_vt6_ho1, "full_2x": bs_vt6_all2},
        "chart_path": str(OUT_PNG),
        "audit": {"passed": True},
    }, indent=2))
    print(f"\nSAVED: {OUT_JSON} & {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()

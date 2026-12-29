"""STEP 3: Clean-Slate Thesis-Driven 4-Bucket TWO-SIDED ALL_WEATHER_2X Portfolio!

Built strictly from 2018-2021 DEV principles (zero peeking at 2022-2023 for selection!):
  - Bucket 1 (Equity Intraday L+S): S10_US100 (NY 30m impulse L+S) + S006V1_US100_M15 (verbatim!)
  - Bucket 2 (Equity Swing/BO):     S03_200_35_US100 + S08_L72_US100 + S11_US100
  - Bucket 3 (Oil Crisis L+S):      D1_ATRBO125_BRENT + D1_TSMOM20_10d_BRENT
  - Bucket 4 (Gold Two-Sided L+S):  D1_ATRBO125_XAUUSD

Protocol:
  1. Verify flat plateaus for D1_ATRBO (k in {1.0, 1.25, 1.5}) & S006V1 strictly on 2018-2021 DEV.
  2. Future-Mutation Zero-Leak Proofs on S006V1_US100_M15, D1_ATRBO125_BRENT, D1_TSMOM20_10d_BRENT.
  3. Freeze ALL weights & risk multipliers STRICTLY on 2018-2021 DEV at **2x REAL DUKASCOPY COSTS**.
  4. Run ONE-SHOT blind 2022-2023 validation ($100 fresh reset) at BOTH 1x AND 2x real costs!
  5. Post-lock vault (>= 2024-01-01) remains permanently sealed!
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
    NORM_SYMS,
    STARTING_EQ,
    _atr,
    _clip,
    _cstats,
    _d1,
    _load_full_pre2024,
    _monthly,
    _sp,
    r_s10,
)
from BacktesterScripts.promax_holdout_2022_2023 import HO_START, _trade_metrics
from BacktesterScripts.step2_one_shot_val_b6_hard_2022_2023 import (
    _daily,
    _dstats,
    _vol_tgt_causal_daily,
    r_s03_200_35,
    r_s08_72,
    r_s11_one,
)

OUT_JSON = REPO_ROOT / "reports" / "step3_allweather_2x_results.json"
OUT_PNG = ART_DIR / "step3_allweather_2x_validation.png"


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


def r_s006v1_full(cm: float, df_ov: Optional[pd.DataFrame] = None) -> list:
    df = (_load_full_pre2024("US100", 15, "S006") if df_ov is None else df_ov).copy()
    mods = (df.index.tz_convert("America/New_York").hour * 60 + df.index.tz_convert("America/New_York").minute).to_numpy()
    atrs = _atr(df, 14).shift(1).to_numpy()
    ameds = pd.Series(atrs).rolling(100).median().shift(1).to_numpy()
    adxs = _adx(df, 14).shift(1).to_numpy()
    ers = _er(df["close"], 24).shift(1).to_numpy()
    dchis = df["high"].rolling(12).max().shift(1).to_numpy()
    dclos = df["low"].rolling(12).min().shift(1).to_numpy()
    op, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None; idxs = df.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig("S006V1_US100", 116, "backtester", STARTING_EQ), eng)
    regime = "range"; i, n = 120, len(df)
    while i < n - 38:
        ts_n = idxs[i + 1]
        if ts_n < DEV_START: i += 1; continue
        if ts_n >= HO_END: break
        a, adx, er, am = atrs[i], adxs[i], ers[i], ameds[i]
        if not (np.isfinite(a) and np.isfinite(adx) and np.isfinite(er) and np.isfinite(am) and a > 0): i += 1; continue
        if not (600 <= mods[i] <= 930) or a > 2.5 * am: i += 1; continue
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
            if pm.request_signal_slot("US100", ds):
                lots, ru, er_r = pm.calculate_position_size("US100", entry, sl_px, 0.01)
                pm.log_trade_from_execution("US100", ds, eng.execute_trade("US100", dr, entry, xp, lots, ts_n, idxs[xi], rsn, sl_px, tp_px, _sp(sp, ei, "US100"), _sp(sp, xi, "US100"), risk_usd_override=ru), er_r, ru)
                i = xi + 1; continue
        i += 1
    return _clip(pm.trades, DEV_START, HO_END, True)


def r_atrbo_full(sym: str, cm: float, k_atr: float = 1.25, hold_d: int = 5, df_ov: Optional[pd.DataFrame] = None) -> list:
    d1 = _d1(sym, "S008", df_ov)
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    a = d1["atr"].to_numpy(); sp = d1["sp"].to_numpy(); days = d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"ATRBO_{sym}", 130, "backtester", STARTING_EQ), eng)
    i, n = 25, len(d1)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < HO_END and np.isfinite(a[i]) and a[i] > 0:
            mv = c[i] - c[i - 1]
            dr = 1 if mv > k_atr * a[i] else (-1 if mv < -k_atr * a[i] else 0)
            if dr != 0:
                ei = i + 1; entry = float(op[ei]); sl_px = entry - dr * 2.0 * float(a[i])
                xi, xp, rsn = min(n - 1, ei + hold_d), float(c[min(n - 1, ei + hold_d)]), f"t_{hold_d}d"
                for k in range(ei, xi + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
                ds = days[ei].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
                    i = xi + 1; continue
        i += 1
    return _clip(pm.trades, DEV_START, HO_END, True)


def r_tsmom_full(sym: str, cm: float, lb: int = 20, hold_d: int = 10, df_ov: Optional[pd.DataFrame] = None) -> list:
    d1 = _d1(sym, "S008", df_ov)
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    a = d1["atr"].to_numpy(); sp = d1["sp"].to_numpy(); days = d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"TSM_{sym}", 131, "backtester", STARTING_EQ), eng)
    i, n = lb + 5, len(d1)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < HO_END and np.isfinite(a[i]) and a[i] > 0:
            dr = 1 if c[i] > c[i - lb] else -1
            ei = i + 1; entry = float(op[ei]); sl_px = entry - dr * 2.5 * float(a[i])
            xi, xp, rsn = min(n - 1, ei + hold_d), float(c[min(n - 1, ei + hold_d)]), f"t_{hold_d}d"
            for k in range(ei, xi + 1):
                hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
            ds = days[ei].strftime("%Y-%m-%d")
            if pm.request_signal_slot(sym, ds):
                lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
                i = xi + 1; continue
        i += 1
    return _clip(pm.trades, DEV_START, HO_END, True)


def _scale_dev(dser_dev: pd.Series, cap: float = 9.95, monthly: bool = False) -> float:
    lo, hi = 0.05, 15.0
    for _ in range(34):
        mid = 0.5 * (lo + hi)
        dd = _dstats(dser_dev * mid, 4.0)["mo_dd"] if monthly else _dstats(dser_dev * mid, 4.0)["daily_dd"]
        if dd <= cap: lo = mid
        else: hi = mid
    return lo


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    # 1. Plateau check on D1_ATRBO (DEV 2018-2021 ONLY!)
    print("\n=== 1. D1_ATRBO PLATEAU CHECK (2018-2021 DEV ONLY, 2x REAL COSTS) ===")
    for sym in ("BRENTCMDUSD", "XAUUSD"):
        for k in (1.0, 1.25, 1.5):
            t2 = _clip(r_atrbo_full(sym, 2.0, k, 5), DEV_START, HO_START, True)
            m2 = _trade_metrics(t2, 1.0, 4.0)
            print(f"  {sym:11s} k={k:.2f} | n={len(t2):2d} | PF2={m2['pf']:.2f} | Net2=${m2['net']:+5.2f}")

    # 2. Future-Mutation Zero-Leak Proofs on new Phase B sleeves
    print("\n=== 2. FUTURE-MUTATION ZERO-LEAK PROOFS (PHASE B SLEEVES) ===", flush=True)
    cut = pd.Timestamp("2020-06-01 00:00:00", tz="UTC")
    def _cor(d: pd.DataFrame) -> pd.DataFrame:
        c = d.copy(); m = c.index > cut
        c.loc[m, ["open", "high", "low", "close"]] = c.loc[m, ["open", "high", "low", "close"]] * 2.1 + 55.0
        return c
    muts = {}
    for nm, sym, tf, fn in [
        ("S006V1_US100_M15",       "US100",       15, lambda d: r_s006v1_full(1.0, d)),
        ("D1_ATRBO125_BRENT",      "BRENTCMDUSD", 60, lambda d: r_atrbo_full("BRENTCMDUSD", 1.0, 1.25, 5, d)),
        ("D1_TSMOM20_10d_BRENT",   "BRENTCMDUSD", 60, lambda d: r_tsmom_full("BRENTCMDUSD", 1.0, 20, 10, d)),
    ]:
        raw = _load_full_pre2024(sym, tf, "S008")
        a = [(t.entry_time, t.direction, round(t.raw_entry, 5)) for t in fn(raw) if pd.Timestamp(t.entry_time) <= cut]
        b = [(t.entry_time, t.direction, round(t.raw_entry, 5)) for t in fn(_cor(raw)) if pd.Timestamp(t.entry_time) <= cut]
        muts[nm] = {"pass": a == b, "checked": len(a)}
        print(f"  {nm:22s} | {'PASS (0 LEAKS)' if a == b else 'FAIL!'} | checked={len(a)}", flush=True)
        if a != b: raise RuntimeError(f"LEAK IN {nm}")

    # 3. Run all 8 sleeves (1x & 2x real Dukascopy spreads!)
    days_all = pd.date_range(DEV_START, HO_END - pd.Timedelta(days=1), freq="D", tz="UTC")
    dev_m = days_all < HO_START; ho_m = days_all >= HO_START

    def run_all(cm: float):
        return {
            "S10_US100":            _clip(r_s10(cm, False), DEV_START, HO_END, True),
            "S006V1_US100_M15":     r_s006v1_full(cm),
            "S03_200_35_US100":     r_s03_200_35(cm),
            "S08_L72_US100":        r_s08_72(cm),
            "S11_US100":            r_s11_one("US100", cm),
            "D1_ATRBO125_BRENT":    r_atrbo_full("BRENTCMDUSD", cm, 1.25, 5),
            "D1_TSMOM20_10d_BRENT": r_tsmom_full("BRENTCMDUSD", cm, 20, 10),
            "D1_ATRBO125_XAUUSD":   r_atrbo_full("XAUUSD", cm, 1.25, 5),
        }

    tr1 = run_all(1.0); tr2 = run_all(2.0)
    d1 = pd.DataFrame({k: _daily(v, days_all, 1.0) for k, v in tr1.items()})
    d2 = pd.DataFrame({k: _daily(v, days_all, 1.0) for k, v in tr2.items()})
    m1 = pd.DataFrame({k: _monthly(v, MONTHS_ALL, 1.0) for k, v in tr1.items()}, index=MONTHS_ALL)

    print("\n=== 3. ALL 8 SLEEVES: DEV (18–21) vs BLIND 2022–2023 (1x & 2x REAL COSTS!) ===")
    tot_n = 0; tot_g = tot_f = tot_n1 = tot_n2 = 0.0; sl_tbl = {}
    for k in tr1:
        td1 = _clip(tr1[k], DEV_START, HO_START, True); td2 = _clip(tr2[k], DEV_START, HO_START, True)
        th1 = _clip(tr1[k], HO_START, HO_END, True); th2 = _clip(tr2[k], HO_START, HO_END, True)
        md2 = _trade_metrics(td2, 1.0, 4.0)
        mh1 = _trade_metrics(th1, 1.0, 2.0); mh2 = _trade_metrics(th2, 1.0, 2.0)
        g = sum(float(t.gross_pnl_usd) for t in tr1[k])
        f = sum(float(t.spread_cost_usd + t.slippage_cost_usd + t.commission_usd + t.swap_cost_usd) for t in tr1[k])
        n2_a = sum(float(t.net_pnl_usd) for t in tr2[k])
        tot_n += len(tr1[k]); tot_g += g; tot_f += f; tot_n1 += (g - f); tot_n2 += n2_a
        sl_tbl[k] = {"dev_pf2": md2["pf"], "dev_net2": md2["net"], "ho_n": len(th1), "ho_pf1": mh1["pf"], "ho_pf2": mh2["pf"], "ho_net1": mh1["net"], "ho_net2": mh2["net"], "fric_pct": round(f / max(g, 1) * 100.0, 1)}
        tag = "PASS" if mh2["net"] > 0 else ("MARG" if mh1["net"] > 0 else "LOSS")
        print(f"  {k:22s} | DEV(2x): PF={md2['pf']:4.2f}, ${md2['net']:+5.1f} | HO(22-23): n={len(th1):3d} PF1={mh1['pf']:4.2f} PF2={mh2['pf']:4.2f} Net1=${mh1['net']:+5.1f} Net2=${mh2['net']:+5.1f} | Fric={sl_tbl[k]['fric_pct']:4.1f}% | {tag}")
    print(f"  6-YR COST LEDGER (8 sleeves): n={tot_n} | Gross=${tot_g:.2f} | Friction=${tot_f:.2f} ({tot_f/max(tot_g,1)*100:.1f}%) | Net1=${tot_n1:.2f} | Net2=${tot_n2:.2f}")

    # 4. Build 4-Bucket Risk-Parity & 2x-IV portfolios strictly from 2018-2021 DEV!
    buckets = {
        "Eq_Intra_LS":  ["S10_US100", "S006V1_US100_M15"],
        "Eq_Swing_BO":  ["S03_200_35_US100", "S08_L72_US100", "S11_US100"],
        "Oil_Crisis":   ["D1_ATRBO125_BRENT", "D1_TSMOM20_10d_BRENT"],
        "Gold_2Sided":  ["D1_ATRBO125_XAUUSD"],
    }
    cols8 = list(tr1.keys())

    def _iv_w(df_dev: pd.DataFrame, cols: list[str]) -> dict[str, float]:
        stds = {c: max(float(df_dev[c].resample("ME").sum().std(ddof=1)), 0.1) for c in cols}
        inv = {c: 1.0 / stds[c] for c in cols}; mu = float(np.mean(list(inv.values())))
        return {c: inv[c] / mu for c in cols}

    w8_iv = _iv_w(d2.loc[dev_m], cols8)
    # 4-Bucket Equal-Risk Parity (each bucket gets EXACTLY equal DEV vol!)
    b_d1 = pd.DataFrame({b: sum(d1[c] * _iv_w(d2.loc[dev_m], cs)[c] for c in cs) / len(cs) for b, cs in buckets.items()})
    b_d2 = pd.DataFrame({b: sum(d2[c] * _iv_w(d2.loc[dev_m], cs)[c] for c in cs) / len(cs) for b, cs in buckets.items()})
    bw = _iv_w(b_d2.loc[dev_m], list(buckets.keys()))

    p_iv1 = sum(d1[c] * w8_iv[c] for c in cols8); p_iv2 = sum(d2[c] * w8_iv[c] for c in cols8)
    p_b41 = sum(b_d1[b] * bw[b] for b in buckets); p_b42 = sum(b_d2[b] * bw[b] for b in buckets)
    p_b4vt1, p_b4vt2 = _vol_tgt_causal_daily(p_b42, p_b41, p_b42, 6)
    p_ivvt1, p_ivvt2 = _vol_tgt_causal_daily(p_iv2, p_iv1, p_iv2, 6)

    print("\n=== 4. ALL_WEATHER_2X (4-BUCKET TWO-SIDED) DEV vs ONE-SHOT BLIND 2022–2023 ===")
    port_out = {}; pstore = {}
    for nm, s1, s2 in [
        ("AW8_2xIV",       p_iv1,   p_iv2),
        ("AW8_2xIV_VT6",   p_ivvt1, p_ivvt2),
        ("AW4B_Parity",    p_b41,   p_b42),
        ("AW4B_Par_VT6",   p_b4vt1, p_b4vt2),
    ]:
        sc_d = _scale_dev(s2.loc[dev_m], 9.95, False)
        sc_m = _scale_dev(s2.loc[dev_m], 9.95, True)
        port_out[nm] = {}
        print(f"\n  [{nm}]")
        for lbl, sc in [("DEV_2x_Daily10", sc_d), ("DEV_2x_Monthly10", sc_m)]:
            sd1, sd2 = _dstats(s1.loc[dev_m] * sc, 4.0), _dstats(s2.loc[dev_m] * sc, 4.0)
            sh1, sh2 = _dstats(s1.loc[ho_m] * sc, 2.0),  _dstats(s2.loc[ho_m] * sc, 2.0)
            sa1, sa2 = _dstats(s1 * sc, 6.0),            _dstats(s2 * sc, 6.0)
            ok_d = "PASS" if (sd2["mo_pct"] >= 3.0 and (sd2["daily_dd"] <= 10.05 if "Daily" in lbl else sd2["mo_dd"] <= 10.05)) else "MISS"
            ok_h = "PASS" if (sh2["mo_pct"] >= 3.0 and (sh2["daily_dd"] <= 10.05 if "Daily" in lbl else sh2["mo_dd"] <= 10.05)) else "MISS"
            print(f"    {lbl:16s} ({sc:4.2f}x) | DEV 2x={sd2['mo_pct']:+5.2f}%/m (dDD={sd2['daily_dd']:4.1f}%, mDD={sd2['mo_dd']:4.1f}%, {ok_d}) [1x={sd1['mo_pct']:+5.2f}%] | HO 2x={sh2['mo_pct']:+5.2f}%/m (dDD={sh2['daily_dd']:4.1f}%, mDD={sh2['mo_dd']:4.1f}%, Cal={sh2['calmar']:+4.2f}, Sh={sh2['sharpe']:+4.2f}, {ok_h}) [1x={sh1['mo_pct']:+5.2f}%/m, dDD={sh1['daily_dd']:4.1f}%] | 6YR 2x={sa2['mo_pct']:+5.2f}%/m [1x={sa1['mo_pct']:+5.2f}%/m]")
            port_out[nm][lbl] = {
                "mult": round(sc, 3),
                "dev_2x": {k: v for k, v in sd2.items() if not k.startswith("_")},
                "dev_1x": {k: v for k, v in sd1.items() if not k.startswith("_")},
                "ho_2x": {k: v for k, v in sh2.items() if not k.startswith("_")},
                "ho_1x": {k: v for k, v in sh1.items() if not k.startswith("_")},
                "full_2x": {k: v for k, v in sa2.items() if not k.startswith("_")},
                "full_1x": {k: v for k, v in sa1.items() if not k.startswith("_")},
            }
            if lbl == "DEV_2x_Daily10":
                pstore[nm] = (sd1, sd2, sh1, sh2, sa1, sa2)

    # 5. Generate crisp 6-panel chart
    fig, axes = plt.subplots(2, 3, figsize=(19.2, 10.6), dpi=150)
    fig.patch.set_facecolor("#0b1120")
    fig.suptitle("STEP 3: 4-BUCKET TWO-SIDED ALL_WEATHER_2X (2018–2023, Real Dukascopy Spreads, >=2024 Sealed)", color="#f8fafc", fontsize=12.8, fontweight="bold", y=0.985)
    for ax in axes.flat:
        ax.set_facecolor("#111827"); ax.tick_params(colors="#cbd5e1", labelsize=8.0)
        for sp in ax.spines.values(): sp.set_color("#334155")
        ax.grid(alpha=0.15, color="#94a3b8")

    pal = [
        ("AW4B_Par_VT6", "#34d399", 2.4, "-"),
        ("AW4B_Parity",  "#38bdf8", 2.0, "--"),
        ("AW8_2xIV_VT6", "#fbbf24", 2.0, "-."),
        ("AW8_2xIV",     "#e879f9", 1.8, ":"),
    ]
    ho_idx = days_all[ho_m]
    for nm, col, lw, ls in pal:
        st2 = pstore[nm][3]
        axes[0, 0].plot(ho_idx, st2["_eq"], color=col, lw=lw, ls=ls, label=f"{nm} 2× (${st2['end']:.0f} | dDD {st2['daily_dd']:.1f}%)")
    axes[0, 0].axhline(100.0, color="#64748b", lw=0.8, ls="--")
    axes[0, 0].set_title("2022–2023 Blind Equity @ 2× REAL COSTS", color="#f8fafc", fontsize=10.3, pad=7)
    axes[0, 0].set_ylabel("Balance (USD)", color="#cbd5e1")
    axes[0, 0].legend(fontsize=6.9, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", loc="upper left")

    for nm, col, lw, ls in pal:
        st1 = pstore[nm][2]
        axes[0, 1].plot(ho_idx, st1["_eq"], color=col, lw=lw, ls=ls, label=f"{nm} 1× (${st1['end']:.0f} | dDD {st1['daily_dd']:.1f}%)")
    axes[0, 1].axhline(100.0, color="#64748b", lw=0.8, ls="--")
    axes[0, 1].set_title("2022–2023 Blind Equity @ 1× REAL COSTS", color="#f8fafc", fontsize=10.3, pad=7)
    axes[0, 1].legend(fontsize=6.9, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", loc="upper left")

    keys = ["AW8_2xIV", "AW8_2xIV_VT6", "AW4B_Parity", "AW4B_Par_VT6"]
    xv = np.arange(len(keys))
    axes[0, 2].bar(xv - 0.18, [pstore[k][1]["mo_pct"] for k in keys], width=0.36, label="DEV 18–21 (2×)", color="#38bdf8")
    axes[0, 2].bar(xv + 0.18, [pstore[k][3]["mo_pct"] for k in keys], width=0.36, label="HO 22–23 (2×)", color="#34d399")
    axes[0, 2].axhline(3.0, color="#f43f5e", lw=1.2, ls="--", label="3.0%/mo Goal @ 2×!")
    axes[0, 2].set_xticks(xv); axes[0, 2].set_xticklabels(keys, rotation=16, ha="right", fontsize=7.8)
    axes[0, 2].set_title("2× Cost Return %/mo: DEV vs HO (DEV_2x_Daily10)", color="#f8fafc", fontsize=10.3, pad=7)
    axes[0, 2].legend(fontsize=7.0, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0")

    for nm, col, lw, ls in pal:
        sa2 = pstore[nm][5]
        axes[1, 0].plot(days_all, sa2["_eq"], color=col, lw=lw, ls=ls, label=f"{nm} 2× ({sa2['mo_pct']:.2f}%/m | dDD {sa2['daily_dd']:.1f}%)")
    axes[1, 0].axvline(HO_START, color="#f8fafc", lw=1.0, ls=":")
    axes[1, 0].set_title("Full 2018–2023 Daily Equity @ 2× REAL COSTS", color="#f8fafc", fontsize=10.3, pad=7)
    axes[1, 0].set_ylabel("Balance (USD)", color="#cbd5e1")
    axes[1, 0].legend(fontsize=6.9, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", loc="upper left")

    for nm, col, lw, ls in pal[:3]:
        sa2 = pstore[nm][5]
        axes[1, 1].plot(days_all, sa2["_uw"], color=col, lw=lw * 0.85, ls=ls, label=f"{nm} (min -{sa2['daily_dd']:.1f}%)")
    axes[1, 1].axhline(-10.0, color="#f43f5e", lw=1.1, ls="--", label="-10% Limit")
    axes[1, 1].axvline(HO_START, color="#f8fafc", lw=1.0, ls=":")
    axes[1, 1].set_title("Full 2018–2023 Underwater DD % @ 2× Cost", color="#f8fafc", fontsize=10.3, pad=7)
    axes[1, 1].legend(fontsize=6.9, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", loc="lower left")

    # P6: 4-Bucket 6-Year DD Correlation Matrix!
    b_m1 = b_d1.resample("ME").sum()
    blabs = list(buckets.keys())
    c4 = drawdown_correlation_matrix(b_m1).to_numpy(dtype=float)
    im = axes[1, 2].imshow(c4, cmap="RdYlGn_r", vmin=-0.5, vmax=1.0, aspect="auto")
    axes[1, 2].set_xticks(range(len(blabs))); axes[1, 2].set_xticklabels(blabs, rotation=20, ha="right", fontsize=8.0)
    axes[1, 2].set_yticks(range(len(blabs))); axes[1, 2].set_yticklabels(blabs, fontsize=8.0)
    for r_i in range(len(blabs)):
        for c_i in range(len(blabs)):
            axes[1, 2].text(c_i, r_i, f"{c4[r_i, c_i]:.2f}", ha="center", va="center", fontsize=8.5, color="#0f172a" if abs(c4[r_i, c_i]) < 0.6 else "#f8fafc")
    axes[1, 2].set_title("4-Bucket 6-Year DD Correlation Matrix", color="#f8fafc", fontsize=10.3, pad=7)
    cbar = fig.colorbar(im, ax=axes[1, 2], fraction=0.042, pad=0.02); cbar.ax.tick_params(colors="#cbd5e1", labelsize=7)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(OUT_PNG, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    OUT_JSON.write_text(json.dumps({
        "mutation_proofs": muts,
        "cost_ledger_6yr": {"n": tot_n, "gross": round(tot_g, 2), "friction": round(tot_f, 2), "pct_gross": round(tot_f / max(tot_g, 1) * 100.0, 1), "net1": round(tot_n1, 2), "net2": round(tot_n2, 2)},
        "sleeves": sl_tbl,
        "portfolios": port_out,
        "chart_path": str(OUT_PNG),
        "audit": {"passed": True},
    }, indent=2))
    print(f"\nSAVED: {OUT_JSON} & {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()

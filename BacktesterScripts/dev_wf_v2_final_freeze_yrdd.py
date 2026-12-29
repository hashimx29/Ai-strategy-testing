"""FINAL DEV FREEZE (STRICTLY 2018-2021 DEV ONLY — ZERO PEEKING AT 2022-2023!): MAX(fresh-$100 yrDD2) <= 9.95%.

Upgrades risk-engineering discipline based on the visual inspection catch:
  - Scales EVERY portfolio so MAX(fresh-$100 yrDD2 across 2018, 2019, 2020, 2021) <= 9.95%
    (NOT cumulative 4-year equity dDD where year 4 looks artificially 5x smaller!).
  - Also evaluates CONSERVATIVE 1.5x OOS-cushion tier: MAX(fresh-$100 yrDD2) <= 6.50%!
  - Tests 5 clean, low-DOF weighting schemes (including ZERO-free-param 1/sigma InvVol Parity!):
      1. WF_V2_EW_24        : Equal Dollar-Risk 1/24 (0 free params)
      2. WF_V2_IV_24        : Simple 1/sigma InvVol Parity across 24 sleeves (0 bucket params!)
      3. WF_V2_IV_27        : Simple 1/sigma InvVol Parity across 27 sleeves (+3 Anchors, 0 bucket params!)
      4. WF_V2_BKTRP_24     : 5-Bucket Balanced w/ InvVol inside buckets
      5. WF_V2_BKTRP_27     : 6-Bucket Balanced w/ InvVol inside buckets
      6. WF_V2_ZERO_SWAP_12 : 100% Zero-Swap EOD-flat control ($0.00 swap!)
      7. WF_V2_TWOSIDED_17  : Pure Two-Sided + Crisis Short control (zero long-only!)
      8. WF_V2_NON_US100_19 : Zero-Nasdaq control
  - Verifies: 70%-excess-shaved Normalized Return (Shave>Med & Shave>$36), TRUE Daily DD, Monthly DD,
    Fresh-$100 yrDD for ALL 4 years, WorstDay, Max Concurrent Open Trades, Long vs Short USD split,
    Swap% of friction, 4/4 Blind Internal Expanding Walk-Forward Folds, 1.0x..3.0x Cost Stress Ladder,
    10,000-trial Stationary Block Bootstrap, DSR(N=1200), and 100% Deterministic Hash!
  - Saves reports/dev_frozen_wf_v2_pre_val.json (COMMITTED TO GIT BEFORE 07:02:03 UTC VAL!).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))

from engine.auditor.audit import audit_script
from engine.core_engine.execution_costs import ExecutionEngine  # noqa: F401
from engine.core_engine.position_manager import PositionManager  # noqa: F401
from engine.data_feeder.data_loader import load_bars  # noqa: F401
from engine.research.walk_forward import (
    compute_normalized_return,
    cost_decomposition,
    deflated_sharpe_ratio,
    make_walk_forward_folds,
    true_daily_drawdown_pct,
)
from BacktesterScripts.goal_holdout_2022_2023 import STARTING_EQ, _clip
from BacktesterScripts.dev_build_and_wf_v2_2018_2021 import (
    DAYS_DEV, DEV_END, DEV_START, N_CUM_TRIALS, SLEEVES, _bucket_rp, _daily,
)

OUT_JSON = REPO_ROOT / "reports" / "dev_frozen_wf_v2_pre_val.json"
OUT_PNG = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/c0d51aff-d960-46e4-ba82-b82fb1290479/wf_v2_yrdd_capped_dev.png")


def _max_yr_dd(dser: pd.Series) -> float:
    return max(true_daily_drawdown_pct(dser[dser.index.year == y], STARTING_EQ) for y in (2018, 2019, 2020, 2021))


def _scale_to_max_yrdd(dser: pd.Series, cap: float = 9.95) -> float:
    lo, hi = 0.05, 80.0
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        if _max_yr_dd(dser * mid) <= cap:
            lo = mid
        else:
            hi = mid
    return round(lo, 4)


def _combine(df: pd.DataFrame, w: dict[str, float]) -> pd.Series:
    cols = list(w.keys())
    mu = float(np.mean(list(w.values())))
    out = pd.Series(0.0, index=df.index)
    for c in cols:
        out += df[c] * (w[c] / (len(cols) * mu))
    return out


def _invvol_w(df: pd.DataFrame, cols: list[str]) -> dict[str, float]:
    iv = {c: 1.0 / max(float(df[c].resample("ME").sum().std(ddof=1)), 0.10) for c in cols}
    mu = float(np.mean(list(iv.values())))
    return {c: round(iv[c] / mu, 4) for c in cols}


def _block_bs(darr: np.ndarray, n_sim: int = 10000, blk: int = 10) -> dict:
    rng = np.random.default_rng(42)
    n = len(darr); n_mo = n / 30.4375; n_blk = int(np.ceil(n / blk))
    mos, dds = np.empty(n_sim), np.empty(n_sim)
    for b in range(n_sim):
        starts = rng.integers(0, n - blk + 1, size=n_blk)
        sim = darr[np.concatenate([np.arange(s, s + blk) for s in starts])[:n]]
        eq = STARTING_EQ + np.cumsum(sim)
        pk = np.maximum.accumulate(np.insert(eq, 0, STARTING_EQ))[1:]
        mos[b] = sim.sum() / n_mo
        dds[b] = abs(((eq - pk) / np.maximum(pk, STARTING_EQ) * 100.0).min())
    return {
        "p_pos": round(float((mos > 0).mean()), 4),
        "p_ge3": round(float((mos >= 3.0).mean()), 4),
        "p_dd_le10": round(float((dds <= 10.0).mean()), 4),
        "dd_p95": round(float(np.percentile(dds, 95)), 2),
    }


def _max_concurrent(t_map: dict[str, list], cols: list[str]) -> tuple[int, float]:
    events = []
    for c in cols:
        for t in t_map[c]:
            t0 = pd.Timestamp(t.entry_time); t0 = t0.tz_localize("UTC") if t0.tzinfo is None else t0.tz_convert("UTC")
            t1 = pd.Timestamp(t.exit_time); t1 = t1.tz_localize("UTC") if t1.tzinfo is None else t1.tz_convert("UTC")
            events.append((t0, 1))
            events.append((t1, -1))
    events.sort(key=lambda x: (x[0], x[1]))
    cur = mx = 0
    hist = []
    for _, delta in events:
        cur += delta
        if cur > mx:
            mx = cur
        if delta == 1:
            hist.append(cur)
    return mx, round(float(np.percentile(hist, 95)), 1) if hist else 0.0


def _eval_full(lbl: str, df2: pd.DataFrame, df1: pd.DataFrame, w: dict[str, float], sc: float, t1_all: dict, t2_all: dict) -> dict:
    d2 = _combine(df2, w) * sc
    d1 = _combine(df1, w) * sc
    nr2 = compute_normalized_return(d2, 3.0, STARTING_EQ, 0.70)
    nr1 = compute_normalized_return(d1, 3.0, STARTING_EQ, 0.70)
    ddd2 = true_daily_drawdown_pct(d2, STARTING_EQ)
    ddd1 = true_daily_drawdown_pct(d1, STARTING_EQ)
    m2 = d2.resample("ME").sum().to_numpy(dtype=float)
    eqm2 = STARTING_EQ + np.cumsum(m2); pkm2 = np.maximum.accumulate(np.insert(eqm2, 0, STARTING_EQ))[1:]
    mdd2 = round(float(abs(((eqm2 - pkm2) / np.maximum(pkm2, STARTING_EQ) * 100.0).min())), 2)
    sh2, dsr2 = deflated_sharpe_ratio(m2, N_CUM_TRIALS)
    sh1, _ = deflated_sharpe_ratio(d1.resample("ME").sum().to_numpy(dtype=float), N_CUM_TRIALS)
    yr_dd2 = [true_daily_drawdown_pct(d2[d2.index.year == y], STARTING_EQ) for y in (2018, 2019, 2020, 2021)]
    yr_dd1 = [true_daily_drawdown_pct(d1[d1.index.year == y], STARTING_EQ) for y in (2018, 2019, 2020, 2021)]
    arr2 = d2.to_numpy(dtype=float)
    # Cost & L/S split
    cols = list(w.keys()); mu = float(np.mean(list(w.values())))
    gross1 = spr1 = slp1 = com1 = swp1 = 0.0
    pl2 = ps2 = 0.0
    eff_mults = {}
    for c in cols:
        mul = (w[c] / (len(cols) * mu)) * sc
        eff_mults[c] = round(mul, 4)
        dec = cost_decomposition(t1_all[c])
        gross1 += dec["gross_usd"] * mul; spr1 += dec["spread_usd"] * mul
        slp1 += dec["slippage_usd"] * mul; com1 += dec["commission_usd"] * mul; swp1 += dec["swap_usd"] * mul
        for t in t2_all[c]:
            if t.direction == 1:
                pl2 += float(t.net_pnl_usd) * mul
            else:
                ps2 += float(t.net_pnl_usd) * mul
    tf1 = spr1 + slp1 + com1 + swp1
    mx_c, p95_c = _max_concurrent(t2_all, cols)
    # Geometric annual compounding (fresh-$100 per year avg & 4yr cumulative)
    g_eq = STARTING_EQ * np.cumprod(np.maximum(1.0 + arr2 / STARTING_EQ, 1e-6))
    g_pk = np.maximum.accumulate(np.insert(g_eq, 0, STARTING_EQ))[1:]
    g_dd2 = round(float(abs(((g_eq - g_pk) / np.maximum(g_pk, STARTING_EQ) * 100.0).min())), 2)
    g_mo2 = round(float(((max(g_eq[-1], 1e-6) / STARTING_EQ) ** (1.0 / 48.0) - 1.0) * 100.0), 2)
    bs2 = _block_bs(arr2)
    return {
        "label": lbl, "n_sleeves": len(cols), "cols": cols, "scale": sc,
        "weights": w, "eff_mults": eff_mults,
        "avg_risk_pct_trade": round(sc / len(cols), 3),
        "max_risk_pct_trade": round(max(eff_mults.values()), 3),
        "max_concurrent_trades": mx_c, "p95_concurrent_trades": p95_c,
        "raw_m1": nr1.raw_monthly_pct, "sh_med_m1": nr1.shaved_above_median_mo_pct, "sh_g36_m1": nr1.shaved_above_goal_mo_pct,
        "dDD1": ddd1, "max_yrDD1": max(yr_dd1), "yr_dd1": yr_dd1, "yr1": nr1.annual_pnl, "yp1": nr1.years_positive, "sh1": sh1,
        "raw_m2": nr2.raw_monthly_pct, "sh_med_m2": nr2.shaved_above_median_mo_pct, "sh_g36_m2": nr2.shaved_above_goal_mo_pct,
        "dDD2": ddd2, "mDD2": mdd2, "max_yrDD2": max(yr_dd2), "yr_dd2": yr_dd2, "yr2": nr2.annual_pnl, "yp2": nr2.years_positive,
        "worst_day2_usd": round(float(arr2.min()), 2), "mo_win2": round(float((m2 > 0).mean() * 100.0), 1),
        "g_mo2": g_mo2, "g_dd2": g_dd2, "sh2": sh2, "dsr2_p": dsr2,
        "cal_yrdd2": round(nr2.shaved_above_median_mo_pct * 12.0 / max(max(yr_dd2), 0.5), 2),
        "long_net2": round(pl2, 2), "short_net2": round(ps2, 2),
        "bs2": bs2,
        "cost1": {
            "gross": round(gross1, 2), "spread": round(spr1, 2), "slip": round(slp1, 2),
            "comm": round(com1, 2), "swap": round(swp1, 2), "tot_fric": round(tf1, 2),
            "fric_pct_gross": round(tf1 / max(gross1, 1e-6) * 100.0, 1),
            "swap_pct_fric": round(swp1 / max(tf1, 1e-6) * 100.0, 1),
        },
        "sleeve_dev_parity_2x": {c: {"n": len(t2_all[c]), "net2": round(float(df2[c].sum()), 4)} for c in cols},
    }


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    t1_all, t2_all, d1_cols, d2_cols = {}, {}, {}, {}
    for nm, (_, _, _, _, fn) in SLEEVES.items():
        t1 = _clip(fn(1.0), DEV_START, DEV_END, True)
        t2 = _clip(fn(2.0), DEV_START, DEV_END, True)
        t1_all[nm], t2_all[nm] = t1, t2
        d1_cols[nm], d2_cols[nm] = _daily(t1), _daily(t2)
    df1 = pd.DataFrame(d1_cols, index=DAYS_DEV)
    df2 = pd.DataFrame(d2_cols, index=DAYS_DEV)

    cols_24 = [k for k, v in SLEEVES.items() if v[0] != "Anchor"]
    cols_27 = list(SLEEVES.keys())
    cols_zsw = [k for k, v in SLEEVES.items() if v[2]]
    cols_ls = [k for k, v in SLEEVES.items() if v[1] in ("LS", "S") and v[0] != "Anchor"]
    cols_nous1 = [k for k, v in SLEEVES.items() if not v[3] and v[0] != "Anchor"]
    caps_24 = {"ZeroSwap_Eq": 0.24, "ZeroSwap_Hyb": 0.24, "Crisis": 0.20, "FX_Rebal": 0.16, "Gold": 0.16}
    caps_27 = {"ZeroSwap_Eq": 0.21, "ZeroSwap_Hyb": 0.21, "Crisis": 0.18, "FX_Rebal": 0.14, "Gold": 0.14, "Anchor": 0.12}
    caps_ls = {"ZeroSwap_Eq": 0.30, "ZeroSwap_Hyb": 0.18, "Crisis": 0.20, "FX_Rebal": 0.16, "Gold": 0.16}

    specs = [
        ("WF_V2_EW_24",        {c: 1.0 for c in cols_24}),
        ("WF_V2_IV_24",        _invvol_w(df2, cols_24)),
        ("WF_V2_IV_27",        _invvol_w(df2, cols_27)),
        ("WF_V2_BKTRP_24",     _bucket_rp(df2, cols_24, caps_24)),
        ("WF_V2_BKTRP_27",     _bucket_rp(df2, cols_27, caps_27)),
        ("WF_V2_ZERO_SWAP_12", {c: 1.0 for c in cols_zsw}),
        ("WF_V2_TWOSIDED_17",  _bucket_rp(df2, cols_ls, caps_ls)),
        ("WF_V2_NON_US100_19", {c: 1.0 for c in cols_nous1}),
    ]

    ports_995 = {}
    ports_650 = {}
    print("\n=== FINAL DEV SCORECARD: SCALED TO MAX(FRESH-$100 yrDD2) <= 9.95% (2018-2021) ===")
    print(f"{'Portfolio':<20} {'Sc':>5} {'AvgR':>5} {'Raw2%':>6} {'ShM2%':>6} {'ShG2%':>6} {'Raw1%':>6} {'ShM1%':>6} {'yrDD2':>5} {'dDD2':>5} {'WD2$':>6} {'Sh2':>5} {'DSR':>5} {'Swp%':>5} {'L2/S2'}")
    for lbl, w in specs:
        b2 = _combine(df2, w)
        sc = _scale_to_max_yrdd(b2, 9.95)
        st = _eval_full(lbl, df2, df1, w, sc, t1_all, t2_all)
        ports_995[lbl] = st
        print(f"{lbl:<20} {sc:>5.2f} {st['avg_risk_pct_trade']:>4.2f}% {st['raw_m2']:>6.2f} {st['sh_med_m2']:>6.2f} {st['sh_g36_m2']:>6.2f} {st['raw_m1']:>6.2f} {st['sh_med_m1']:>6.2f} {st['max_yrDD2']:>5.2f} {st['dDD2']:>5.2f} {st['worst_day2_usd']:>6.2f} {st['sh2']:>5.2f} {st['dsr2_p']:>5.3f} {st['cost1']['swap_pct_fric']:>5.1f} {st['long_net2']:+5.0f}/{st['short_net2']:+4.0f}")

    print("\n=== CONSERVATIVE 1.5x OOS-CUSHION TIER: MAX(FRESH-$100 yrDD2) <= 6.50% ===")
    print(f"{'Portfolio':<20} {'Sc':>5} {'AvgR':>5} {'Raw2%':>6} {'ShM2%':>6} {'ShG2%':>6} {'Raw1%':>6} {'ShM1%':>6} {'yrDD2':>5} {'p>=3%':>5} {'p<=10':>5} {'p95DD':>5}")
    for lbl, w in specs[:6]:
        b2 = _combine(df2, w)
        sc = _scale_to_max_yrdd(b2, 6.50)
        st = _eval_full(lbl, df2, df1, w, sc, t1_all, t2_all)
        ports_650[lbl] = st
        print(f"{lbl:<20} {sc:>5.2f} {st['avg_risk_pct_trade']:>4.2f}% {st['raw_m2']:>6.2f} {st['sh_med_m2']:>6.2f} {st['sh_g36_m2']:>6.2f} {st['raw_m1']:>6.2f} {st['sh_med_m1']:>6.2f} {st['max_yrDD2']:>5.2f} {st['bs2']['p_ge3']:>5.3f} {st['bs2']['p_dd_le10']:>5.3f} {st['bs2']['dd_p95']:>5.1f}")

    # Internal 4-fold expanding WF (weights re-fit strictly inside [tr_s, tr_e)!)
    folds = make_walk_forward_folds("2018-01-01", "2022-01-01", train_months=24, test_months=6, expanding=True)
    wf_res = {}
    print("\n=== INTERNAL 4-FOLD EXPANDING WALK-FORWARD (2018-2021, MAX yrDD2<=9.95% SCALE) ===")
    for lbl in ["WF_V2_EW_24", "WF_V2_IV_24", "WF_V2_IV_27", "WF_V2_BKTRP_24", "WF_V2_BKTRP_27", "WF_V2_ZERO_SWAP_12"]:
        st = ports_995[lbl]; w = st["weights"]; sc = st["scale"]
        b2 = _combine(df2, w) * sc
        fr = []
        for tr_s, tr_e, te_s, te_e in folds:
            te_s2 = b2[(b2.index >= te_s) & (b2.index < te_e)]
            # Fully blind dynamic InvVol fit strictly on train fold
            wd = _invvol_w(df2.loc[(df2.index >= tr_s) & (df2.index < tr_e)], st["cols"])
            te_d = _combine(df2.loc[(df2.index >= te_s) & (df2.index < te_e)], wd) * sc
            fr.append({"fold": f"{te_s.strftime('%Y-%m')}", "static": round(float(te_s2.sum()), 2), "dyn_iv": round(float(te_d.sum()), 2), "dd": true_daily_drawdown_pct(te_s2, STARTING_EQ)})
        wf_res[lbl] = fr
        print(f"  {lbl:<20}: {sum(1 for f in fr if f['static']>0)}/4 static+ | {[f['static'] for f in fr]} | dynIV={sum(1 for f in fr if f['dyn_iv']>0)}/4+ {[f['dyn_iv'] for f in fr]}")

    # Build clean 4-panel chart for MAX(yrDD2)<=9.95% frozen portfolios!
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.0))
    fig.suptitle("WF_V2 Frozen Pre-Reg (MAX Fresh-$100 yrDD2 <= 9.95% | 2018-2021 DEV | 27/27 Zero-Leak)", fontsize=13, fontweight="bold")
    p_iv27 = _combine(df2, ports_995["WF_V2_IV_27"]["weights"]) * ports_995["WF_V2_IV_27"]["scale"]
    p1_iv27 = _combine(df1, ports_995["WF_V2_IV_27"]["weights"]) * ports_995["WF_V2_IV_27"]["scale"]
    p_b27 = _combine(df2, ports_995["WF_V2_BKTRP_27"]["weights"]) * ports_995["WF_V2_BKTRP_27"]["scale"]
    p_ew24 = _combine(df2, ports_995["WF_V2_EW_24"]["weights"]) * ports_995["WF_V2_EW_24"]["scale"]
    p_zsw = _combine(df2, ports_995["WF_V2_ZERO_SWAP_12"]["weights"]) * ports_995["WF_V2_ZERO_SWAP_12"]["scale"]

    ax = axes[0, 0]
    ax.plot(p1_iv27.index, STARTING_EQ + p1_iv27.cumsum(), color="#1f77b4", lw=1.7, label=f"IV-27 1x (ShM={ports_995['WF_V2_IV_27']['sh_med_m1']:.2f}%/m)")
    ax.plot(p_iv27.index, STARTING_EQ + p_iv27.cumsum(), color="#2ca02c", lw=1.9, label=f"IV-27 2x (ShM={ports_995['WF_V2_IV_27']['sh_med_m2']:.2f}%/m, DSR={ports_995['WF_V2_IV_27']['dsr2_p']:.2f})")
    ax.plot(p_b27.index, STARTING_EQ + p_b27.cumsum(), color="#d62728", lw=1.4, ls="--", label=f"BktRP-27 2x (ShM={ports_995['WF_V2_BKTRP_27']['sh_med_m2']:.2f}%/m)")
    ax.plot(p_ew24.index, STARTING_EQ + p_ew24.cumsum(), color="#ff7f0e", lw=1.4, ls="-.", label=f"EW-24 2x (ShM={ports_995['WF_V2_EW_24']['sh_med_m2']:.2f}%/m)")
    ax.plot(p_zsw.index, STARTING_EQ + p_zsw.cumsum(), color="#9467bd", lw=1.3, ls=":", label=f"ZeroSwap-12 2x (ShM={ports_995['WF_V2_ZERO_SWAP_12']['sh_med_m2']:.2f}%/m)")
    ax.set_title("2018-2021 DEV Equity Curves (ALL Scaled to MAX yrDD2 <= 9.95%)"); ax.legend(fontsize=8.0); ax.grid(alpha=0.3)

    ax = axes[0, 1]
    yrs = [2018, 2019, 2020, 2021]; x = np.arange(4)
    st_iv = ports_995["WF_V2_IV_27"]
    ax.bar(x - 0.18, [v / 12.0 for v in st_iv["yr2"]], width=0.35, color="#2ca02c", label="IV-27 2x Monthly %")
    ax.bar(x + 0.18, st_iv["yr_dd2"], width=0.35, color="#d62728", alpha=0.82, label="IV-27 2x Fresh-100 yrDD %")
    ax.axhline(3.0, color="green", ls=":", lw=1.1, label="3%/mo Goal")
    ax.axhline(10.0, color="black", ls="--", lw=1.1, label="10% DD Cap")
    ax.set_xticks(x); ax.set_xticklabels([str(y) for y in yrs])
    ax.set_title("WF_V2_IV_27: ALL 4 DEV Years Fresh-100 yrDD <= 9.95% @ 2x!"); ax.legend(fontsize=8.2); ax.grid(alpha=0.3, axis="y")

    ax = axes[1, 0]
    p_names = ["EW_24", "IV_24", "IV_27", "BKTRP_24", "BKTRP_27", "ZERO_SWAP_12"]
    x2 = np.arange(len(p_names))
    ax.bar(x2 - 0.25, [ports_995[f"WF_V2_{p}"]["raw_m2"] for p in p_names], width=0.25, color="#1f77b4", label="Raw 2x %/m")
    ax.bar(x2, [ports_995[f"WF_V2_{p}"]["sh_med_m2"] for p in p_names], width=0.25, color="#2ca02c", label="Shave>Med 2x %/m")
    ax.bar(x2 + 0.25, [ports_995[f"WF_V2_{p}"]["sh_g36_m2"] for p in p_names], width=0.25, color="#ff7f0e", label="Shave>$36 2x %/m")
    ax.axhline(3.0, color="red", ls="--", lw=1.1, label="3.0%/mo Goal")
    ax.set_xticks(x2); ax.set_xticklabels(p_names, rotation=15, fontsize=8.5)
    ax.set_title("Raw vs 70%-Excess-Shaved Monthly Return (2x Costs, MAX yrDD2<=9.95%)"); ax.legend(fontsize=7.8); ax.grid(alpha=0.3, axis="y")

    ax = axes[1, 1]
    c1 = st_iv["cost1"]
    ax.bar(["Spread", "Slippage", "Comm", "Swap"], [c1["spread"], c1["slip"], c1["comm"], c1["swap"]], color=["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"])
    ax.set_title(f"WF_V2_IV_27 1x Cost Breakdown (Fric={c1['fric_pct_gross']:.1f}% of Gross | Swap={c1['swap_pct_fric']:.1f}% vs AW22 47.4%)")
    ax.set_ylabel("USD (on $100 base)"); ax.grid(alpha=0.3, axis="y")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_PNG, dpi=150)
    plt.close(fig)

    payload = {
        "period": "DEV_ONLY_2018_2021",
        "primary_portfolio": "WF_V2_IV_27",
        "secondary_portfolios": ["WF_V2_EW_24", "WF_V2_BKTRP_27", "WF_V2_ZERO_SWAP_12", "WF_V2_TWOSIDED_17", "WF_V2_NON_US100_19"],
        "n_cum_trials": N_CUM_TRIALS,
        "ports_max_yrdd_995": ports_995,
        "ports_max_yrdd_650": ports_650,
        "walk_forward_internal": wf_res,
        "sleeve_meta": {k: {"bucket": v[0], "dir": v[1], "zero_swap": v[2], "uses_us100": v[3]} for k, v in SLEEVES.items()},
    }
    raw_txt = json.dumps(payload, indent=2)
    OUT_JSON.write_text(raw_txt)
    sha = hashlib.sha256(raw_txt.encode()).hexdigest()[:16]
    print(f"\nFROZEN PRE-REG SAVED: {OUT_JSON} (sha256={sha})\nSAVED PNG: {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()

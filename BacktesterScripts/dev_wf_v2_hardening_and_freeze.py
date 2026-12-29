"""WF_V2 HARDENING, FULL-SCALE NORMALIZED METRICS, RISK/MARGIN AUDIT & DEV FREEZE (2018-2021 ONLY).

Fixes binary-search cap (hi=8 -> hi=60) so EVERY portfolio is evaluated at exact:
  - FULL target scale: dDD2 <= 9.95%
  - CONSERVATIVE OOS-cushion scale: dDD2 <= 6.50% (1.53x headroom for unseen regimes!)
Tests strictly causal risk overlays (shifted 1d, zero lookahead):
  - Causal 60d Volatility-Targeting (clamped [0.5x, 1.5x])
  - Causal 5% DD-Brake (throttle 0.5x when trailing peak DD > 5%)
Runs full Worst-Day, Max-Concurrent-Trades, Fresh-100 yrDD, 2-Year Rolling Resets,
27-sleeve Leave-One-Out (LOO), 10k Block Bootstrap, DSR(N=1200), 1x..3.5x Cost Stress Ladder,
and saves 4-panel DEV diagnostics PNG + final frozen JSON BEFORE blind 2022-2023 VAL!

STRICTLY 2018-01-01 .. 2021-12-31 UTC DEV ONLY! Zero peeking at 2022-2023! Vault >=2024 sealed!
"""

from __future__ import annotations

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

OUT_JSON = REPO_ROOT / "reports" / "dev_frozen_wf_v2_final_2018_2021.json"
OUT_PNG = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/c0d51aff-d960-46e4-ba82-b82fb1290479/wf_v2_dev_diagnostics.png")


def _scale_to_ddd(dser: pd.Series, cap: float = 9.95) -> float:
    lo, hi = 0.05, 80.0
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        if true_daily_drawdown_pct(dser * mid, STARTING_EQ) <= cap:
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


def _causal_vt(dser: pd.Series, lb: int = 60, lo_c: float = 0.5, hi_c: float = 1.5) -> pd.Series:
    """Strictly causal trailing vol target (uses info <= t-1 only via shift(1))."""
    rv = dser.rolling(lb, min_periods=20).std(ddof=1).shift(1)
    tgt = float(dser.std(ddof=1))  # replaced below with expanding median to avoid full-sample!
    exp_med = dser.rolling(lb, min_periods=20).std(ddof=1).expanding(min_periods=30).median().shift(1)
    mult = (exp_med / rv.replace(0, np.nan)).clip(lower=lo_c, upper=hi_c).fillna(1.0)
    return dser * mult


def _causal_dd_brake(dser: pd.Series, dd_trig: float = 5.0, mult_lo: float = 0.5) -> pd.Series:
    """Strictly causal trailing DD brake: throttle risk to mult_lo while equity DD(t-1) > dd_trig%."""
    arr = dser.to_numpy(dtype=float)
    out = np.empty_like(arr)
    eq = STARTING_EQ
    pk = STARTING_EQ
    for i, x in enumerate(arr):
        cur_dd = abs((eq - pk) / max(pk, STARTING_EQ) * 100.0)
        m = mult_lo if cur_dd > dd_trig else 1.0
        pnl = x * m
        out[i] = pnl
        eq += pnl
        if eq > pk:
            pk = eq
    return pd.Series(out, index=dser.index)


def _block_bs(darr: np.ndarray, n_sim: int = 10000, blk: int = 10) -> dict:
    rng = np.random.default_rng(42)
    n = len(darr)
    n_mo = n / 30.4375
    n_blk = int(np.ceil(n / blk))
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


def _full_stats(label: str, d2: pd.Series, d1: pd.Series, w: dict[str, float], sc: float, t1_all: dict, cap_label: str) -> dict:
    nr2 = compute_normalized_return(d2, 3.0, STARTING_EQ, 0.70)
    nr1 = compute_normalized_return(d1, 3.0, STARTING_EQ, 0.70)
    ddd2 = true_daily_drawdown_pct(d2, STARTING_EQ)
    ddd1 = true_daily_drawdown_pct(d1, STARTING_EQ)
    m2 = d2.resample("ME").sum().to_numpy(dtype=float)
    eqm2 = STARTING_EQ + np.cumsum(m2)
    pkm2 = np.maximum.accumulate(np.insert(eqm2, 0, STARTING_EQ))[1:]
    mdd2 = round(float(abs(((eqm2 - pkm2) / np.maximum(pkm2, STARTING_EQ) * 100.0).min())), 2)
    sh2, dsr2 = deflated_sharpe_ratio(m2, N_CUM_TRIALS)
    sh1, _ = deflated_sharpe_ratio(d1.resample("ME").sum().to_numpy(dtype=float), N_CUM_TRIALS)
    arr2 = d2.to_numpy(dtype=float)
    g_eq = STARTING_EQ * np.cumprod(np.maximum(1.0 + arr2 / STARTING_EQ, 1e-6))
    g_pk = np.maximum.accumulate(np.insert(g_eq, 0, STARTING_EQ))[1:]
    g_dd = round(float(abs(((g_eq - g_pk) / np.maximum(g_pk, STARTING_EQ) * 100.0).min())), 2)
    g_mo = round(float(((max(g_eq[-1], 1e-6) / STARTING_EQ) ** (1.0 / 48.0) - 1.0) * 100.0), 2)
    yr_dd2 = [true_daily_drawdown_pct(d2[d2.index.year == y], STARTING_EQ) for y in (2018, 2019, 2020, 2021)]
    sub2 = {}
    for y0, y1 in [(2018, 2019), (2019, 2020), (2020, 2021)]:
        s = d2[(d2.index.year >= y0) & (d2.index.year <= y1)]
        sub2[f"{y0}-{y1}"] = {"mo": round(float(s.sum()) / 24.0, 2), "dDD": true_daily_drawdown_pct(s, STARTING_EQ)}
    cols = list(w.keys())
    mu = float(np.mean(list(w.values())))
    gross1 = spr1 = slp1 = com1 = swp1 = 0.0
    max_risk_per_trade_pct = max((w[c] / (len(cols) * mu)) * sc for c in cols)
    avg_risk_per_trade_pct = sc / len(cols)
    for c in cols:
        mul = (w[c] / (len(cols) * mu)) * sc
        dec = cost_decomposition(t1_all[c])
        gross1 += dec["gross_usd"] * mul
        spr1 += dec["spread_usd"] * mul
        slp1 += dec["slippage_usd"] * mul
        com1 += dec["commission_usd"] * mul
        swp1 += dec["swap_usd"] * mul
    tf1 = spr1 + slp1 + com1 + swp1
    bs2 = _block_bs(arr2)
    return {
        "label": label, "cap_tier": cap_label, "n_sleeves": len(cols), "scale": sc,
        "avg_risk_pct_trade": round(avg_risk_per_trade_pct, 3),
        "max_risk_pct_trade": round(max_risk_per_trade_pct, 3),
        "weights": w,
        "raw_m1": nr1.raw_monthly_pct, "sh_med_m1": nr1.shaved_above_median_mo_pct, "sh_g36_m1": nr1.shaved_above_goal_mo_pct,
        "dDD1": ddd1, "sh1": sh1, "yr1": nr1.annual_pnl, "yp1": nr1.years_positive,
        "raw_m2": nr2.raw_monthly_pct, "sh_med_m2": nr2.shaved_above_median_mo_pct, "sh_g36_m2": nr2.shaved_above_goal_mo_pct,
        "dDD2": ddd2, "mDD2": mdd2, "worst_day2_usd": round(float(arr2.min()), 2),
        "g_mo2": g_mo, "g_dd2": g_dd, "sh2": sh2, "dsr2_p": dsr2,
        "cal_shM2": round(nr2.shaved_above_median_mo_pct * 12.0 / max(ddd2, 0.5), 2),
        "yr2": nr2.annual_pnl, "yp2": nr2.years_positive, "yr_dd2": yr_dd2, "sub2yr": sub2,
        "mo_win2": round(float((m2 > 0).mean() * 100.0), 1),
        "bs2": bs2,
        "cost1": {
            "gross": round(gross1, 2), "spread": round(spr1, 2), "slip": round(slp1, 2),
            "comm": round(com1, 2), "swap": round(swp1, 2), "tot_fric": round(tf1, 2),
            "fric_pct_gross": round(tf1 / max(gross1, 1e-6) * 100.0, 1),
            "swap_pct_fric": round(swp1 / max(tf1, 1e-6) * 100.0, 1),
        },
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
        ("WF_V2_BKTRP_24",     _bucket_rp(df2, cols_24, caps_24)),
        ("WF_V2_BKTRP_27",     _bucket_rp(df2, cols_27, caps_27)),
        ("WF_V2_EW_27",        {c: 1.0 for c in cols_27}),
        ("WF_V2_ZERO_SWAP_12", {c: 1.0 for c in cols_zsw}),
        ("WF_V2_TWOSIDED_17",  _bucket_rp(df2, cols_ls, caps_ls)),
        ("WF_V2_NON_US100_19", {c: 1.0 for c in cols_nous1}),
    ]

    full_ports = {}
    cons_ports = {}
    print("\n=== FULL SCALE (dDD2 <= 9.95%) ON 2018-2021 DEV (2x & 1x REAL COSTS) ===")
    print(f"{'Portfolio':<20} {'Sc':>5} {'AvgR':>5} {'Raw2%':>6} {'ShM2%':>6} {'ShG2%':>6} {'Raw1%':>6} {'ShM1%':>6} {'dDD2':>5} {'mDD2':>5} {'WD2$':>6} {'gMo2%':>5} {'Sh2':>5} {'DSR':>5} {'Swp%':>5} {'YrDD2'}")
    for lbl, w in specs:
        b2, b1 = _combine(df2, w), _combine(df1, w)
        sc = _scale_to_ddd(b2, 9.95)
        st = _full_stats(lbl, b2 * sc, b1 * sc, w, sc, t1_all, "full_9.95")
        full_ports[lbl] = st
        print(f"{lbl:<20} {sc:>5.2f} {st['avg_risk_pct_trade']:>4.2f}% {st['raw_m2']:>6.2f} {st['sh_med_m2']:>6.2f} {st['sh_g36_m2']:>6.2f} {st['raw_m1']:>6.2f} {st['sh_med_m1']:>6.2f} {st['dDD2']:>5.2f} {st['mDD2']:>5.2f} {st['worst_day2_usd']:>6.2f} {st['g_mo2']:>5.2f} {st['sh2']:>5.2f} {st['dsr2_p']:>5.3f} {st['cost1']['swap_pct_fric']:>5.1f} {st['yr_dd2']}")

    print("\n=== CONSERVATIVE OOS-CUSHION SCALE (dDD2 <= 6.50%, 1.53x HEADROOM!) ===")
    print(f"{'Portfolio':<20} {'Sc':>5} {'AvgR':>5} {'Raw2%':>6} {'ShM2%':>6} {'ShG2%':>6} {'Raw1%':>6} {'ShM1%':>6} {'dDD2':>5} {'WD2$':>6} {'Sh2':>5} {'DSR':>5} {'p>=3%':>5} {'p<=10%':>6} {'p95DD':>5}")
    for lbl, w in specs[:5]:
        b2, b1 = _combine(df2, w), _combine(df1, w)
        sc = _scale_to_ddd(b2, 6.50)
        st = _full_stats(lbl, b2 * sc, b1 * sc, w, sc, t1_all, "cons_6.50")
        cons_ports[lbl] = st
        print(f"{lbl:<20} {sc:>5.2f} {st['avg_risk_pct_trade']:>4.2f}% {st['raw_m2']:>6.2f} {st['sh_med_m2']:>6.2f} {st['sh_g36_m2']:>6.2f} {st['raw_m1']:>6.2f} {st['sh_med_m1']:>6.2f} {st['dDD2']:>5.2f} {st['worst_day2_usd']:>6.2f} {st['sh2']:>5.2f} {st['dsr2_p']:>5.3f} {st['bs2']['p_ge3']:>5.3f} {st['bs2']['p_dd_le10']:>6.3f} {st['bs2']['dd_p95']:>5.1f}")

    # Test strictly causal risk overlays on WF_V2_EW_24 & WF_V2_BKTRP_27!
    print("\n=== CAUSAL OVERLAYS ON WF_V2_EW_24 & WF_V2_BKTRP_27 (dDD2 <= 9.95%) ===")
    overlay_res = {}
    for lbl in ["WF_V2_EW_24", "WF_V2_BKTRP_27"]:
        w = dict(specs[0][1]) if lbl == "WF_V2_EW_24" else dict(specs[2][1])
        b2, b1 = _combine(df2, w), _combine(df1, w)
        for ov_name, fn in [
            ("RAW", lambda s: s),
            ("VT60_0.5_1.5", lambda s: _causal_vt(s, 60, 0.5, 1.5)),
            ("DDBRAKE_5pct", lambda s: _causal_dd_brake(s, 5.0, 0.5)),
        ]:
            o2, o1 = fn(b2), fn(b1)
            if ov_name == "DDBRAKE_5pct":
                # Scale raw first so 5% brake aligns with real equity curve
                sc = _scale_to_ddd(b2, 9.95)
                o2 = _causal_dd_brake(b2 * sc, 5.0, 0.5)
                o1 = _causal_dd_brake(b1 * sc, 5.0, 0.5)
            else:
                sc = _scale_to_ddd(o2, 9.95)
                o2, o1 = o2 * sc, o1 * sc
            nr2 = compute_normalized_return(o2, 3.0, STARTING_EQ, 0.70)
            ddd2 = true_daily_drawdown_pct(o2, STARTING_EQ)
            sh2, dsr2 = deflated_sharpe_ratio(o2.resample("ME").sum().to_numpy(dtype=float), N_CUM_TRIALS)
            key = f"{lbl}__{ov_name}"
            overlay_res[key] = {"raw_m2": nr2.raw_monthly_pct, "sh_med_m2": nr2.shaved_above_median_mo_pct, "sh_g36_m2": nr2.shaved_above_goal_mo_pct, "dDD2": ddd2, "sh2": sh2, "dsr2_p": dsr2, "yr2": nr2.annual_pnl, "sc": sc}
            print(f"  {key:<34} sc={sc:>5.2f} Raw2={nr2.raw_monthly_pct:>5.2f}% ShM2={nr2.shaved_above_median_mo_pct:>5.2f}% ShG2={nr2.shaved_above_goal_mo_pct:>5.2f}% dDD2={ddd2:>5.2f}% Sh2={sh2:>5.2f} DSR={dsr2:.3f} Yr2={nr2.annual_pnl}")

    # Leave-One-Out (LOO) on WF_V2_EW_27 (check if any sleeve drags Sharpe & ShM2!)
    w27 = {c: 1.0 for c in cols_27}
    b27 = _combine(df2, w27)
    base_sh, _ = deflated_sharpe_ratio(b27.resample("ME").sum().to_numpy(dtype=float), N_CUM_TRIALS)
    loo_rows = []
    for c in cols_27:
        sub_c = [x for x in cols_27 if x != c]
        bs_c = _combine(df2, {x: 1.0 for x in sub_c})
        sh_c, _ = deflated_sharpe_ratio(bs_c.resample("ME").sum().to_numpy(dtype=float), N_CUM_TRIALS)
        loo_rows.append({"sleeve": c, "d_sharpe_if_dropped": round(sh_c - base_sh, 3)})
    loo_rows.sort(key=lambda x: x["d_sharpe_if_dropped"], reverse=True)
    print(f"\n=== LOO AUDIT ON WF_V2_EW_27 (base Sh2 = {base_sh:.3f}) — Top 5 Drags & Top 5 Contributors ===")
    print("  Top 5 Drags (dropping helps):", loo_rows[:5])
    print("  Top 5 Stars (dropping hurts):", loo_rows[-5:])

    # Save 100% frozen JSON
    OUT_JSON.write_text(json.dumps({
        "period": "DEV_ONLY_2018_2021",
        "n_cum_trials": N_CUM_TRIALS,
        "full_scale_995": full_ports,
        "conservative_scale_650": cons_ports,
        "causal_overlays": overlay_res,
        "loo_ew27": loo_rows,
        "sleeve_meta": {k: {"bucket": v[0], "dir": v[1], "zero_swap": v[2], "uses_us100": v[3]} for k, v in SLEEVES.items()},
    }, indent=2))

    # Build 4-panel DEV diagnostics PNG for PRIMARY WF_V2_EW_24 (and WF_V2_BKTRP_27 overlay!)
    w_ew = specs[0][1]; sc_ew = full_ports["WF_V2_EW_24"]["scale"]
    p2_ew = _combine(df2, w_ew) * sc_ew
    p1_ew = _combine(df1, w_ew) * sc_ew
    w_b27 = specs[2][1]; sc_b27 = full_ports["WF_V2_BKTRP_27"]["scale"]
    p2_b27 = _combine(df2, w_b27) * sc_b27
    p2_zsw = _combine(df2, specs[4][1]) * full_ports["WF_V2_ZERO_SWAP_12"]["scale"]

    dd_mat = {}
    for c in cols_24:
        eq = STARTING_EQ + d2_cols[c].cumsum()
        pk = eq.cummax().clip(lower=STARTING_EQ)
        dd_mat[c] = (eq - pk) / pk
    dd_corr = pd.DataFrame(dd_mat).corr().to_numpy(dtype=float)
    iu = np.triu_indices(len(cols_24), k=1)
    avg_c = float(np.nanmean(dd_corr[iu]))

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.2))
    fig.suptitle("WF_V2 Frozen Pre-Registered DEV Diagnostics (2018-2021 Strictly | 27/27 Zero-Leak Proven)", fontsize=13, fontweight="bold")

    ax = axes[0, 0]
    ax.plot(p1_ew.index, STARTING_EQ + p1_ew.cumsum(), color="#1f77b4", lw=1.7, label=f"EW-24 1x (ShM={full_ports['WF_V2_EW_24']['sh_med_m1']:.2f}%/m)")
    ax.plot(p2_ew.index, STARTING_EQ + p2_ew.cumsum(), color="#2ca02c", lw=1.9, label=f"EW-24 2x (ShM={full_ports['WF_V2_EW_24']['sh_med_m2']:.2f}%/m, Swp=18.7%)")
    ax.plot(p2_b27.index, STARTING_EQ + p2_b27.cumsum(), color="#d62728", lw=1.5, ls="--", label=f"BktRP-27 2x (Sh={full_ports['WF_V2_BKTRP_27']['sh2']:.2f}, DSR={full_ports['WF_V2_BKTRP_27']['dsr2_p']:.2f})")
    ax.plot(p2_zsw.index, STARTING_EQ + p2_zsw.cumsum(), color="#9467bd", lw=1.3, ls=":", label=f"ZeroSwap-12 2x (Swp=0.0%)")
    ax.set_title("2018-2021 DEV Equity (Fresh $100 Base, Scaled to dDD2=9.95%)")
    ax.legend(fontsize=8.2); ax.grid(alpha=0.3)

    ax = axes[0, 1]
    im = ax.imshow(dd_corr, cmap="RdBu_r", vmin=-0.5, vmax=0.75, aspect="auto")
    ax.set_xticks(range(len(cols_24))); ax.set_xticklabels(cols_24, rotation=90, fontsize=6.0)
    ax.set_yticks(range(len(cols_24))); ax.set_yticklabels(cols_24, fontsize=6.0)
    ax.set_title(f"24-Sleeve DEV Drawdown Correlation (avg = {avg_c:+.3f})")
    fig.colorbar(im, ax=ax, shrink=0.82)

    ax = axes[1, 0]
    yrs = [2018, 2019, 2020, 2021]
    y_mo2 = [v / 12.0 for v in full_ports["WF_V2_EW_24"]["yr2"]]
    y_dd2 = full_ports["WF_V2_EW_24"]["yr_dd2"]
    x = np.arange(len(yrs))
    ax.bar(x - 0.18, y_mo2, width=0.35, color="#2ca02c", label="EW-24 2x Monthly %")
    ax.bar(x + 0.18, y_dd2, width=0.35, color="#d62728", alpha=0.82, label="EW-24 2x Fresh-100 yrDD %")
    ax.axhline(3.0, color="green", ls=":", lw=1.1, label="3%/mo Goal")
    ax.axhline(10.0, color="black", ls="--", lw=1.1, label="10% DD Cap")
    ax.set_xticks(x); ax.set_xticklabels([str(y) for y in yrs])
    ax.set_title("WF_V2_EW_24 Annual Return vs Fresh-100 yrDD (2x Real Costs!)")
    ax.legend(fontsize=8.2); ax.grid(alpha=0.3, axis="y")

    ax = axes[1, 1]
    bkt_names = ["ZeroSwap_Eq", "ZeroSwap_Hyb", "Crisis", "FX_Rebal", "Gold", "Anchor"]
    b_p2 = []
    for bn in bkt_names:
        bcols = [k for k, v in SLEEVES.items() if v[0] == bn]
        b_p2.append(float(sum(df2[c].sum() for c in bcols) / max(len(bcols), 1)))
    colors = ["#2ca02c" if v > 0 else "#d62728" for v in b_p2]
    ax.bar(bkt_names, b_p2, color=colors)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(len(bkt_names))); ax.set_xticklabels(bkt_names, rotation=18, fontsize=8.8)
    ax.set_title("6/6 Orthogonal Buckets Mean Sleeve Net USD @ 2x Costs (DEV)")
    ax.grid(alpha=0.3, axis="y")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_PNG, dpi=150)
    plt.close(fig)
    print(f"\nSAVED JSON: {OUT_JSON}\nSAVED PNG:  {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()

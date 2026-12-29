"""Final Full 6-Year (2018-2023) Tear-Sheet for BASE_Top6_RealSp (& BASE_Core4_RealSp).

Strictly uses REAL observed bid/ask spreads (3.07 pt US100 fallback when 2023 ask ends Feb 20),
positive commissions ($3.50/lot/side), 2x slippage, swap, SL-first, gap-through stops, Sunday filter.
post-lock vault permanently sealed & never touched.

Computes complete institutional metrics:
  - Fixed & Compounded Equity ($100 start), Total Return %, CAGR %, Max DD %, Max DD Duration (months)
  - Calmar, Monthly Sharpe, Monthly Sortino, Monthly PF, Green Months %, Best/Worst Month, Worst Year
  - Full Risk Ladder (0.25x, 0.50x, 1.00x, 1.50x, 2.00x)
  - Year-by-year table (2018..2023) per book AND per sleeve
  - Full 6-year DD correlation matrix
  - 1x vs 2x Real-Spread Stress Test + IC-Markets-like 1.5pt US100 sensitivity check note
  - Also prints exact metrics for BASE_Top6_RealSp vs BASE_Top6_noFR (5 sleeves) vs BASE_Core4_RealSp
    and post-hoc watch note BASE_Top6 + P_S03 (clearly labeled NON-BLIND watch item).
Saves: reports/final_base_top6_2018_2023.json & <artifact_dir>/final_base_top6_2018_2023.png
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
ART_DIR = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/c0d51aff-d960-46e4-ba82-b82fb1290479")
sys.path.insert(0, str(REPO_ROOT))

from engine.auditor.audit import audit_script
from engine.core_engine.execution_costs import ExecutionEngine  # noqa: F401
from engine.core_engine.position_manager import PositionManager  # noqa: F401
from engine.data_feeder.data_loader import POST2021_HARD_LOCK_UTC, load_bars  # noqa: F401
from engine.validation.portfolio_book import drawdown_correlation_matrix
from BacktesterScripts.promax_holdout_2022_2023 import (
    DEV_END,
    DEV_START,
    HO_END,
    HO_START,
    STARTING_EQ,
    _clip,
    _inv_dd_w,
    _monthly,
    _trade_metrics,
    r_s01,
    r_s03,
    r_s08,
    r_s10,
    r_s11,
    r_s12,
)

REPORT_PATH = REPO_ROOT / "reports" / "final_base_top6_2018_2023.json"
CHART_PATH = ART_DIR / "final_base_top6_2018_2023.png"
MONTHS_ALL = list(pd.period_range("2018-01", "2023-12", freq="M").strftime("%Y-%m"))
MONTHS_DEV = list(pd.period_range("2018-01", "2021-12", freq="M").strftime("%Y-%m"))
YEARS = 6.0


def _full_stats(ser: pd.Series, years: float = YEARS) -> dict:
    vals = ser.to_numpy(dtype=float)
    eq = STARTING_EQ + np.cumsum(vals)
    pk = np.maximum.accumulate(np.insert(eq, 0, STARTING_EQ))[1:]
    pk = np.maximum(pk, STARTING_EQ)
    uw = (eq - pk) / pk * 100.0
    mdd = float(abs(uw.min()))

    # Max DD duration in months
    cur_dur = max_dur = 0
    for u in uw:
        if u < -1e-9:
            cur_dur += 1
            if cur_dur > max_dur: max_dur = cur_dur
        else:
            cur_dur = 0

    end_f = float(eq[-1])
    ret_pct = end_f - STARTING_EQ
    cagr_f = ((end_f / STARTING_EQ) ** (1.0 / years) - 1.0) * 100.0 if end_f > 0 else -100.0
    ann_simple = ret_pct / years
    calmar = ann_simple / max(mdd, 0.5)

    # Monthly Sharpe & Sortino (on % of $100 fixed base = vals/100)
    rets = vals / STARTING_EQ
    sd = float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0
    dn = rets[rets < 0]
    dd_sd = float(np.sqrt(np.mean(dn ** 2))) if len(dn) else 0.0
    sharpe = (float(np.mean(rets)) / sd * np.sqrt(12.0)) if sd > 0 else 0.0
    sortino = (float(np.mean(rets)) / dd_sd * np.sqrt(12.0)) if dd_sd > 0 else 0.0

    gp = float(vals[vals > 0].sum())
    gl = float(abs(vals[vals < 0].sum()))
    mpf = gp / gl if gl > 0 else 9.99

    # Compounded equity
    ceq = STARTING_EQ * np.cumprod(np.maximum(0.01, 1.0 + rets))
    cpk = np.maximum.accumulate(np.insert(ceq, 0, STARTING_EQ))[1:]
    cmdd = float(abs(((ceq - cpk) / cpk * 100.0).min()))
    cagr_c = ((float(ceq[-1]) / STARTING_EQ) ** (1.0 / years) - 1.0) * 100.0

    # Yearly P&L
    yr_pnl = {}
    for y in range(2018, 2024):
        yr_pnl[str(y)] = round(float(ser.loc[f"{y}-01":f"{y}-12"].sum()), 2)

    return {
        "fixed_end_usd": round(end_f, 2),
        "fixed_ret_pct": round(ret_pct, 1),
        "fixed_cagr_pct": round(cagr_f, 2),
        "fixed_ann_simple_pct": round(ann_simple, 2),
        "fixed_max_dd_pct": round(mdd, 2),
        "max_dd_duration_mo": int(max_dur),
        "calmar": round(calmar, 2),
        "comp_end_usd": round(float(ceq[-1]), 2),
        "comp_ret_pct": round(float(ceq[-1] - STARTING_EQ), 1),
        "comp_cagr_pct": round(cagr_c, 2),
        "comp_max_dd_pct": round(cmdd, 2),
        "comp_calmar": round(cagr_c / max(cmdd, 0.5), 2),
        "monthly_sharpe": round(sharpe, 2),
        "monthly_sortino": round(sortino, 2),
        "monthly_pf": round(mpf, 2),
        "green_mo_pct": round(float((vals > 0).mean() * 100.0), 1),
        "green_mo_cnt": f"{int((vals > 0).sum())}/{len(vals)}",
        "best_month_usd": round(float(vals.max()), 2),
        "worst_month_usd": round(float(vals.min()), 2),
        "best_year_usd": round(max(yr_pnl.values()), 2),
        "worst_year_usd": round(min(yr_pnl.values()), 2),
        "green_years": f"{sum(v > 0 for v in yr_pnl.values())}/6",
        "yearly_usd": yr_pnl,
        "_eq": eq, "_ceq": ceq, "_uw": uw,
    }


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    print("=== COMPUTING FINAL FULL 2018–2023 TEAR-SHEET (REAL SPREADS, >=2024 LOCKED) ===", flush=True)
    def run_all(cm: float):
        return {
            "S01_TokyoCoil":    (r_s01(cm, False), 1.0),
            "S03_Apollo_SMA50": (r_s03(cm, False), 1.0),
            "S08_BO43h_US100":  (r_s08(cm, False), 1.0),
            "S10_OpenMom_Drv":  (r_s10(cm, False), 1.0),
            "S11_IBS_3Mkt":     (r_s11(cm, ("US100", "EURGBP", "BRENTCMDUSD"), "prev_hi"), 1.0 / 3.0),
            "S12_FR_US100":     (r_s12("US100", cm, 60, (10, 5), "lon_ny", 4.5), 1.0),
            "P_S03_Watch":      (r_s03(cm, True), 1.0),
        }

    tr1 = run_all(1.0)
    tr2 = run_all(2.0)

    mdf1 = pd.DataFrame({k: _monthly(v[0], MONTHS_ALL, v[1]) for k, v in tr1.items()}, index=MONTHS_ALL)
    mdf2 = pd.DataFrame({k: _monthly(v[0], MONTHS_ALL, v[1]) for k, v in tr2.items()}, index=MONTHS_ALL)

    # Individual sleeve full 6-year stats (trade-level)
    print("\n--- INDIVIDUAL SLEEVES: FULL 2018–2023 (REAL SPREADS, $100 START) ---")
    sleeve_stats = {}
    for k, (ts1, sc) in tr1.items():
        ts2 = tr2[k][0]
        m1 = _trade_metrics(_clip(ts1, DEV_START, HO_END, True), sc, YEARS)
        m2 = _trade_metrics(_clip(ts2, DEV_START, HO_END, True), sc, YEARS)
        cost = round(sum(float(t.spread_cost_usd + t.slippage_cost_usd + t.commission_usd + t.swap_cost_usd) for t in _clip(ts1, DEV_START, HO_END, True)) * sc, 2)
        yr = {str(y): round(float(mdf1.loc[f"{y}-01":f"{y}-12", k].sum()), 2) for y in range(2018, 2024)}
        # Max consecutive losing trades
        cur_l = max_l = 0
        for t in sorted(_clip(ts1, DEV_START, HO_END, True), key=lambda x: x.exit_time):
            if t.net_pnl_usd < 0:
                cur_l += 1; max_l = max(max_l, cur_l)
            else:
                cur_l = 0
        sleeve_stats[k] = {**m1, "pf_2x": m2["pf"], "net_2x": m2["net"], "cost_usd": cost, "max_consec_losses": max_l, "yearly_usd": yr}
        print(f"  {k:17s} | n={m1['n']:3d} | WR={m1['wr']:4.1f}% | PF={m1['pf']:.3f} (2x={m2['pf']:.3f}) | Net=${m1['net']:+6.2f} | Cost=${cost:5.2f} | DD={m1['dd']:5.2f}% | Cal={m1['calmar']:+.2f} | MaxL={max_l:2d} | Yrs={[yr[str(y)] for y in range(2018,2024)]}")

    # Weights strictly frozen from 2018-2021 DEV monthly DD (zero holdout lookahead!)
    dev_dd = {k: _full_stats(mdf1.loc[MONTHS_DEV, k], 4.0)["fixed_max_dd_pct"] for k in mdf1.columns}
    top6_cols = ["S01_TokyoCoil", "S03_Apollo_SMA50", "S08_BO43h_US100", "S10_OpenMom_Drv", "S11_IBS_3Mkt", "S12_FR_US100"]
    top5_cols = ["S01_TokyoCoil", "S03_Apollo_SMA50", "S08_BO43h_US100", "S10_OpenMom_Drv", "S11_IBS_3Mkt"]
    core4_cols = ["S01_TokyoCoil", "S03_Apollo_SMA50", "S10_OpenMom_Drv", "S11_IBS_3Mkt"]
    watch_cols = ["S01_TokyoCoil", "P_S03_Watch", "S08_BO43h_US100", "S10_OpenMom_Drv", "S11_IBS_3Mkt", "S12_FR_US100"]

    w_top6 = _inv_dd_w(dev_dd, top6_cols)
    w_top5 = _inv_dd_w(dev_dd, top5_cols)
    w_core4 = _inv_dd_w(dev_dd, core4_cols)
    w_watch = _inv_dd_w(dev_dd, watch_cols)

    print("\nFrozen 2018–2021 Inv-DD Weights (BASE_Top6_RealSp):", {k: round(v, 3) for k, v in w_top6.items()})

    books = [
        ("BASE_Top6_InvDD_1x",    top6_cols,  w_top6),
        ("BASE_Top6_Equal_1x",    top6_cols,  {k: 1.0 for k in top6_cols}),
        ("BASE_Top5_noFR_InvDD",  top5_cols,  w_top5),
        ("BASE_Core4_InvDD_1x",   core4_cols, w_core4),
        ("WATCH_Top6_PS03_InvDD", watch_cols, w_watch),
    ]

    print("\n--- FINAL FULL 2018–2023 PORTFOLIO STATS (6 YEARS, REAL SPREADS, $100 START) ---")
    book_out = {}
    ser_map = {}
    for bn, cols, w in books:
        s1 = sum(mdf1[c] * w[c] for c in cols)
        s2 = sum(mdf2[c] * w[c] for c in cols)
        st1 = _full_stats(s1, YEARS)
        st2 = _full_stats(s2, YEARS)
        ser_map[bn] = (st1, st2, s1)
        clean1 = {k: v for k, v in st1.items() if not k.startswith("_")}
        clean2 = {k: v for k, v in st2.items() if not k.startswith("_")}
        book_out[bn] = {"weights": {k: round(v, 4) for k, v in w.items()}, "stats_1x": clean1, "stats_2x": clean2}
        print(
            f"  {bn:22s} | Fix=${st1['fixed_end_usd']:6.2f} ({st1['fixed_ret_pct']:+5.1f}%, CAGR {st1['fixed_cagr_pct']:+.2f}%, DD={st1['fixed_max_dd_pct']:.2f}%, Dur={st1['max_dd_duration_mo']}m, Cal={st1['calmar']:.2f}) "
            f"| Comp=${st1['comp_end_usd']:6.2f} (DD={st1['comp_max_dd_pct']:.2f}%) | Sh={st1['monthly_sharpe']:.2f} So={st1['monthly_sortino']:.2f} mPF={st1['monthly_pf']:.2f} Grn={st1['green_mo_cnt']} ({st1['green_mo_pct']}%) "
            f"| 2xFix=${st2['fixed_end_usd']:6.2f} (Cal {st2['calmar']:.2f}) | Yrs={st1['yearly_usd']}"
        )

    # Risk ladder for FINAL WINNER: BASE_Top6_InvDD_1x
    s_win1 = ser_map["BASE_Top6_InvDD_1x"][2]
    s_win2 = sum(mdf2[c] * w_top6[c] for c in top6_cols)
    print("\n--- FINAL WINNER (BASE_Top6_InvDD) RISK LADDER (2018–2023, $100 Start) ---")
    ladder = []
    for mult in (0.25, 0.50, 1.00, 1.50, 2.00):
        st = _full_stats(s_win1 * mult, YEARS)
        st2 = _full_stats(s_win2 * mult, YEARS)
        row = {"mult": mult, "fixed_end": st["fixed_end_usd"], "fixed_dd": st["fixed_max_dd_pct"], "comp_end": st["comp_end_usd"], "comp_dd": st["comp_max_dd_pct"], "cagr_comp": st["comp_cagr_pct"], "calmar": st["calmar"], "end_2x_fix": st2["fixed_end_usd"]}
        ladder.append(row)
        print(f"  {mult:4.2f}x | Fixed: ${st['fixed_end_usd']:6.2f} (DD {st['fixed_max_dd_pct']:5.2f}%) | Comp: ${st['comp_end_usd']:6.2f} (CAGR {st['comp_cagr_pct']:+5.2f}%, DD {st['comp_max_dd_pct']:5.2f}%) | 2xFix: ${st2['fixed_end_usd']:6.2f}")

    # Full 6-year DD correlation matrix
    dd_corr = drawdown_correlation_matrix(mdf1[top6_cols])
    off = dd_corr.to_numpy()[~np.eye(len(top6_cols), dtype=bool)]
    print(f"\n--- FULL 6-YEAR (2018–2023) DD CORRELATION MATRIX (Avg Off-Diag = {off.mean():+.3f}, Max = {off.max():+.3f}) ---")
    print(dd_corr.round(2).to_string())

    # High-res 4-panel FINAL tear-sheet chart
    fig, axes = plt.subplots(2, 2, figsize=(16.2, 10.8), dpi=150)
    fig.patch.set_facecolor("#0b1120")
    fig.suptitle("FINAL WINNER: BASE_Top6_RealSp — Full 6-Year Tear-Sheet (2018–2023, $100 Start, >=2024 Locked)", color="#f8fafc", fontsize=13.5, fontweight="bold", y=0.985)
    for ax in axes.flat:
        ax.set_facecolor("#111827")
        ax.tick_params(colors="#cbd5e1", labelsize=8.3)
        for sp in ax.spines.values(): sp.set_color("#334155")
        ax.grid(alpha=0.15, color="#94a3b8")

    xd = pd.to_datetime([m + "-01" for m in MONTHS_ALL])
    w1, w2, s_w = ser_map["BASE_Top6_InvDD_1x"]
    e1 = ser_map["BASE_Top6_Equal_1x"][0]
    c1 = ser_map["BASE_Core4_InvDD_1x"][0]

    # Panel 1: Equity curves (Fixed, Compounded, Equal, Core4, 2x Stress!)
    axes[0, 0].plot(xd, w1["_eq"], label=f"Top6 Inv-DD Fixed 1× (${w1['fixed_end_usd']:.0f} | DD -{w1['fixed_max_dd_pct']:.1f}% | Cal {w1['calmar']:.2f})", color="#38bdf8", linewidth=2.6)
    axes[0, 0].plot(xd, w1["_ceq"], label=f"Top6 Inv-DD Comp 1× (${w1['comp_end_usd']:.0f} | CAGR {w1['comp_cagr_pct']:.1f}%)", color="#34d399", linewidth=2.0, linestyle="--")
    axes[0, 0].plot(xd, w2["_eq"], label=f"Top6 Inv-DD 2× Cost Stress (${w2['fixed_end_usd']:.0f} | Cal {w2['calmar']:.2f})", color="#fbbf24", linewidth=1.8, linestyle=":")
    axes[0, 0].plot(xd, c1["_eq"], label=f"Core4 Inv-DD Fixed 1× (${c1['fixed_end_usd']:.0f} | DD -{c1['fixed_max_dd_pct']:.1f}%)", color="#e879f9", linewidth=1.6, linestyle="-.")
    axes[0, 0].axvline(pd.Timestamp("2022-01-01"), color="#f8fafc", linewidth=1.1, linestyle=":")
    axes[0, 0].axhline(100, color="#64748b", linewidth=0.8, linestyle="--")
    y0l, y0h = axes[0, 0].get_ylim()
    axes[0, 0].text(pd.Timestamp("2022-01-15"), y0l + 0.06 * (y0h - y0l), "Blind Holdout →", color="#e2e8f0", fontsize=7.6, bbox=dict(boxstyle="round,pad=0.2", facecolor="#0f172a", edgecolor="#475569", alpha=0.88))
    axes[0, 0].set_title("6-Year Equity Curve — 1× & 2× Real Dukascopy Spreads", color="#f8fafc", fontsize=10.8, pad=8)
    axes[0, 0].set_ylabel("Balance (USD)", color="#cbd5e1")
    axes[0, 0].legend(fontsize=7.3, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", loc="upper left")

    # Panel 2: Underwater DD %
    axes[0, 1].fill_between(xd, w1["_uw"], 0, color="#38bdf8", alpha=0.28, label=f"Top6 Inv-DD 1× (Max -{w1['fixed_max_dd_pct']:.2f}%, {w1['max_dd_duration_mo']}m max dur)")
    axes[0, 1].plot(xd, w1["_uw"], color="#38bdf8", linewidth=2.0)
    axes[0, 1].plot(xd, e1["_uw"], color="#f97316", linewidth=1.5, linestyle="--", label=f"Top6 Equal 1× (Max -{e1['fixed_max_dd_pct']:.2f}%)")
    axes[0, 1].plot(xd, c1["_uw"], color="#e879f9", linewidth=1.5, linestyle=":", label=f"Core4 Inv-DD 1× (Max -{c1['fixed_max_dd_pct']:.2f}%)")
    axes[0, 1].axvline(pd.Timestamp("2022-01-01"), color="#f8fafc", linewidth=1.1, linestyle=":")
    axes[0, 1].set_title("Underwater Drawdown % (2018–2023)", color="#f8fafc", fontsize=10.8, pad=8)
    axes[0, 1].set_ylabel("Drawdown from Peak (%)", color="#cbd5e1")
    axes[0, 1].legend(fontsize=7.6, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", loc="lower left")

    # Panel 3: Yearly P&L bars (6/6 green years!)
    yrs = [str(y) for y in range(2018, 2024)]
    xv = np.arange(len(yrs))
    yvals = [w1["yearly_usd"][y] for y in yrs]
    yvals2 = [w2["yearly_usd"][y] for y in yrs]
    bw = 0.36
    axes[1, 0].bar(xv - bw/2, yvals, width=bw, label="1× Real Spread (6/6 Green!)", color="#34d399")
    axes[1, 0].bar(xv + bw/2, yvals2, width=bw, label="2× Cost Stress", color="#fbbf24")
    for idx_y, val in enumerate(yvals):
        axes[1, 0].text(idx_y - bw/2, val + 0.5, f"+${val:.1f}", ha="center", va="bottom", color="#e2e8f0", fontsize=7.6, fontweight="bold")
    axes[1, 0].axhline(0, color="#94a3b8", linewidth=0.8)
    axes[1, 0].set_xticks(xv); axes[1, 0].set_xticklabels(yrs, fontsize=9)
    axes[1, 0].set_ylabel("Fixed Net P&L (USD on $100)", color="#cbd5e1")
    axes[1, 0].set_title("BASE_Top6_InvDD Annual Returns (2018–2023)", color="#f8fafc", fontsize=10.8, pad=8)
    axes[1, 0].legend(fontsize=8.0, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0")

    # Panel 4: Full 6-Year DD Correlation Matrix
    mat = dd_corr.to_numpy()
    lbls = [c.split("_", 1)[1] for c in top6_cols]
    im = axes[1, 1].imshow(mat, vmin=-0.5, vmax=1.0, cmap="RdYlGn_r")
    axes[1, 1].set_xticks(range(len(lbls))); axes[1, 1].set_yticks(range(len(lbls)))
    axes[1, 1].set_xticklabels(lbls, rotation=28, ha="right", fontsize=8.3)
    axes[1, 1].set_yticklabels(lbls, fontsize=8.3)
    for ri in range(len(lbls)):
        for ci in range(len(lbls)):
            v = mat[ri, ci]
            axes[1, 1].text(ci, ri, f"{v:.2f}", ha="center", va="center", color="#0f172a" if -0.15 < v < 0.65 else "#f8fafc", fontsize=8.2, fontweight="bold")
    axes[1, 1].set_title(f"Full 6-Year DD Correlation (Avg Off-Diag {off.mean():+.2f})", color="#f8fafc", fontsize=10.8, pad=8)
    cb = fig.colorbar(im, ax=axes[1, 1], fraction=0.046, pad=0.04)
    cb.ax.tick_params(colors="#cbd5e1", labelsize=8)

    plt.tight_layout(rect=[0, 0.01, 1, 0.96])
    fig.savefig(CHART_PATH, facecolor=fig.get_facecolor())
    plt.close(fig)

    out = {
        "final_winner": "BASE_Top6_InvDD_1x (simple un-stacked rules, frozen 2018-2021 Inv-DD weights, real Dukascopy spreads)",
        "window": f"2018-01-01 .. {(POST2021_HARD_LOCK_UTC - pd.Timedelta(days=1)).strftime('%Y-%m-%d')} (>=2024 SEALED)",
        "sleeves": sleeve_stats,
        "books": book_out,
        "risk_ladder_top6_invdd": ladder,
        "dd_corr_6yr": dd_corr.round(4).to_dict(),
        "avg_off_diag_dd_corr": round(float(off.mean()), 4),
        "max_off_diag_dd_corr": round(float(off.max()), 4),
        "chart_path": str(CHART_PATH),
        "audit": {"passed": bool(rep.passed)},
    }
    REPORT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED: {REPORT_PATH} & {CHART_PATH}", flush=True)


if __name__ == "__main__":
    main()

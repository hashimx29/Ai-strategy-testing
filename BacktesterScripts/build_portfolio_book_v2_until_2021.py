"""Portfolio Book v2 — STRICTLY UNTIL 2021-12-31 (2018-01-01 .. 2021-12-31, $100.00 Start).

Combines the best structural winners + cross-market Calmar upgrades from our entire session:
  1. S001_TokyoCoil_C1     (USDJPY M5, exact PDF rules)
  2. S002_Gotobi_USDJPY    (USDJPY M1, exact CASE01 PDF rules, 0.001 lot)
  3. S003_Apollo_SMA50     (US100 D1, Apollo Buy-Only + SMA50)
  4. S007_Squeeze_XAU      (XAUUSD H1, BB-in-Keltner squeeze, L+S, Lon/NY 07-19h)
  5. S008_BO43h_US100      (US100 H1, 43h vol-band escape, cross-market winner)
  6. S008_BO43h_USDJPY     (USDJPY H1, 43h vol-band escape, native)
  7. S009_LonBO_MidSL      (USDJPY M15, skip <0.25 JPY coils + mid-SL)
  8. S010_OpenMom_Drive    (US100 M5, 30m |mv|/rng >= 0.70, z in [1.2, 3.0], EOD)
  9. S011_IBS020_Basket    (US100 + EURGBP + BRENTCMDUSD D1, IBS<0.20 -> prev_hi)
 10. S012_13_FR_US100      (US100 H1, 3-stage neg-RR trail, p10_5, Lon/NY 07-19h)
 11. S015_H4_ADX20_4Pair   (GBPJPY + USDJPY + GBPUSD + USDCHF H4, Calmar-UP winner)

ZERO >= 2022-01-01 data used anywhere in Book v2! (All trades strictly filtered <= 2021-12-31 23:59:59 UTC.)
Starting equity = $100.00 USD everywhere. Full positive costs enforced.
Saves:
  - Chart: /home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/c0d51aff-d960-46e4-ba82-b82fb1290479/portfolio_book_v2_until_2021.png
  - JSON:  reports/portfolio_book_v2_until_2021.json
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
from engine.core_engine.execution_costs import ExecutionEngine  # noqa: F401 (delegated via audited sleeves)
from engine.core_engine.logger import ResearchLogger
from engine.core_engine.position_manager import PositionManager  # noqa: F401 (delegated via audited sleeves)
from engine.data_feeder.data_loader import load_bars
from engine.validation.portfolio_book import drawdown_correlation_matrix, simulate_risk_ladder
from BacktesterScripts.run_exact_s001_to_s005 import run_s001_tokyo_coil, run_s002_gotobi
from BacktesterScripts.cross_pair_calmar_and_custom_variants import (
    _calmar_from_trades,
    strat_apollo,
    strat_front_runner,
    strat_h4_adx_ema,
    strat_ibs_dip,
    strat_open_mom,
    strat_squeeze_bo,
    strat_yen_bo_h1,
)
from BacktesterScripts.structural_variations_all_failed import v_s009

STARTING_EQ = 100.0
START_UTC = pd.Timestamp("2018-01-01 00:00:00", tz="UTC")
END_UTC = pd.Timestamp("2021-12-31 23:59:59", tz="UTC")
REPORT_PATH = REPO_ROOT / "reports" / "portfolio_book_v2_until_2021.json"
CHART_PATH = ART_DIR / "portfolio_book_v2_until_2021.png"


def _filter_window(trades: list, start: pd.Timestamp = START_UTC, end: pd.Timestamp = END_UTC) -> list:
    out = []
    for t in trades:
        et = pd.Timestamp(t.exit_time)
        en = pd.Timestamp(t.entry_time)
        if et.tz is None: et = et.tz_localize("UTC")
        if en.tz is None: en = en.tz_localize("UTC")
        if start <= en and et <= end:
            out.append(t)
    return out


def _collect_pre2023(fn) -> list:
    """Gather trades from dev + validation splits strictly clipped to 2018-01-01..2021-12-31."""
    tr = []
    for sp in ("dev", "validation"):
        tr.extend(fn(sp))
    return _filter_window(tr)


def _monthly_pnl_df(sleeve_trades: dict[str, list], start_ym: str = "2018-01", end_ym: str = "2021-12") -> pd.DataFrame:
    idx = pd.period_range(start_ym, end_ym, freq="M").strftime("%Y-%m")
    mdf = pd.DataFrame(0.0, index=idx, columns=list(sleeve_trades.keys()))
    for name, tr in sleeve_trades.items():
        for t in tr:
            ym = pd.Timestamp(t.exit_time).strftime("%Y-%m")
            if ym in mdf.index:
                mdf.loc[ym, name] += float(t.net_pnl_usd)
    return mdf


def _underwater_pct(monthly_pnl: pd.Series, start_eq: float = 100.0) -> np.ndarray:
    eq = start_eq + monthly_pnl.cumsum().to_numpy()
    peak = np.maximum.accumulate(np.insert(eq, 0, start_eq))[1:]
    peak = np.maximum(peak, start_eq)
    return (eq - peak) / peak * 100.0


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    logger = ResearchLogger(REPO_ROOT)

    print("=== BUILDING PORTFOLIO BOOK v2 (2018-01-01 .. 2021-12-31, $100 START) ===", flush=True)
    # 1. Exact PDF S001 Tokyo Coil C1
    s1_d = run_s001_tokyo_coil("dev", logger, cost_mult=1.0, include_swap=True, sleeve="C1")[1]
    s1_v = run_s001_tokyo_coil("validation", logger, cost_mult=1.0, include_swap=True, sleeve="C1")[1]
    # 2. Exact PDF S002 Gotobi USDJPY M1 (fixed 0.001 lot)
    s2_d = run_s002_gotobi("dev", logger, cost_mult=1.0, ordinary_days=False, symbol_list=[("USDJPY", 1)])[1]
    s2_v = run_s002_gotobi("validation", logger, cost_mult=1.0, ordinary_days=False, symbol_list=[("USDJPY", 1)])[1]
    # 3. S003 Apollo + SMA50
    s3_tr = _collect_pre2023(lambda sp: strat_apollo("US100", sp, 1.0, "sma50"))
    # 4. S007 Squeeze Gold H1 L+S Lon/NY
    s7_tr = _collect_pre2023(lambda sp: strat_squeeze_bo("XAUUSD", sp, 1.0, "lon_ny"))
    # 5. S008 43h BO US100 H1 (cross-market winner)
    s8_u_tr = _collect_pre2023(lambda sp: strat_yen_bo_h1("US100", sp, 1.0, "base"))
    # 6. S008 43h BO USDJPY H1 (native)
    s8_j_tr = _collect_pre2023(lambda sp: strat_yen_bo_h1("USDJPY", sp, 1.0, "base"))
    # 7. S009 London BO L1 (minrng >= 0.25 + mid SL)
    s9_tr = _collect_pre2023(lambda sp: v_s009(sp, "L1_minrng025_midsl", 1.0)[1])
    # 8. S010 Opening Mom Drive (US100)
    s10_tr = _collect_pre2023(lambda sp: strat_open_mom("US100", sp, 1.0, "base"))
    # 9. S011 IBS<0.20 Basket (US100 + EURGBP + BRENTCMDUSD, equal 1/3 weight per sleeve)
    s11_raw = []
    for sym in ("US100", "EURGBP", "BRENTCMDUSD"):
        s11_raw.extend(_collect_pre2023(lambda sp, s=sym: strat_ibs_dip(s, sp, 1.0, "base")))
    # 10. S012/13 Front-Runner US100 H1 (Lon/NY 07-19h, 3-stage neg-RR trail)
    s12_tr = _collect_pre2023(lambda sp: strat_front_runner("US100", sp, 1.0, "lon_ny"))
    # 11. S015 H4 ADX>20 EMA 10/50 4-Pair (+USDCHF Calmar-UP winner!)
    s15_raw = []
    for sym in ("GBPJPY", "USDJPY", "GBPUSD", "USDCHF"):
        s15_raw.extend(_collect_pre2023(lambda sp, s=sym: strat_h4_adx_ema(s, sp, 1.0, "base")))

    # Scale multi-market baskets to 1% total risk parity per family (exact risk parity vs single-market sleeves!)
    sleeve_map = {
        "S01_TokyoCoil":   (_filter_window(s1_d + s1_v), 1.0),
        "S02_Gotobi_UJ":   (_filter_window(s2_d + s2_v), 1.0),
        "S03_Apollo_SMA50": (s3_tr, 1.0),
        "S07_Squeeze_XAU": (s7_tr, 1.0),
        "S08_BO43h_US100": (s8_u_tr, 1.0),
        "S08_BO43h_UJ":    (s8_j_tr, 1.0),
        "S09_LonBO_MidSL": (s9_tr, 1.0),
        "S10_OpenMom_Drv": (s10_tr, 1.0),
        "S11_IBS_3Mkt":    (s11_raw, 1.0 / 3.0),
        "S12_FR_US100":    (s12_tr, 1.0),
        "S15_H4ADX_4Pair": (s15_raw, 1.0 / 4.0),
    }

    sleeve_stats = []
    scaled_trades: dict[str, list] = {}
    raw_monthly: dict[str, pd.Series] = {}
    for name, (trs, sc) in sleeve_map.items():
        m = _calmar_from_trades(trs, STARTING_EQ, scale=sc, min_years=2.0)
        # Build scaled monthly series manually without mutating TradeRecord objects
        idx = pd.period_range("2018-01", "2021-12", freq="M").strftime("%Y-%m")
        ser = pd.Series(0.0, index=idx, name=name)
        for t in trs:
            ym = pd.Timestamp(t.exit_time).strftime("%Y-%m")
            if ym in ser.index:
                ser.loc[ym] += float(t.net_pnl_usd) * sc
        raw_monthly[name] = ser
        row = {"sleeve": name, "scale": round(sc, 3), **m}
        sleeve_stats.append(row)
        print(f"  {name:18s} | n={m['n']:4d} | PF={m['pf']:.3f} | Net=${m['net']:+7.2f} | DD={m['max_dd_pct']:5.2f}% | Calmar={m['calmar']:+.2f}", flush=True)

    mdf = pd.DataFrame(raw_monthly)
    dd_corr = drawdown_correlation_matrix(mdf)
    ret_corr = mdf.corr()

    # Portfolio Book v2 Risk Ladder (strictly 2018-2021, $100 start)
    ladder = simulate_risk_ladder(mdf, {
        "conservative_0.15x": 0.15,
        "low_0.25x": 0.25,
        "moderate_0.33x": 0.33,
        "balanced_0.50x": 0.50,
        "full_1.00x": 1.00,
    }, starting_equity=STARTING_EQ)

    print("\n--- PORTFOLIO BOOK v2 RISK LADDER ($100.00 START, 2018–2021 ONLY) ---", flush=True)
    for row in ladder:
        ann_f = row["fixed_ret_pct"] / 4.0
        cal_f = ann_f / max(row["fixed_max_dd_pct"], 0.5)
        print(f"  {row['tier']:20s} | Fixed: ${row['fixed_end_usd']:7.2f} ({row['fixed_ret_pct']:+6.1f}%, DD={row['fixed_max_dd_pct']:4.1f}%, Cal={cal_f:.2f}) | Comp: ${row['comp_end_usd']:8.2f} ({row['comp_ret_pct']:+7.1f}%, DD={row['comp_max_dd_pct']:4.1f}%)", flush=True)

    # Compute Book v2 0.50x & 1.00x monthly stats + worst individual sleeve for underwater comparison
    book_ser_1x = mdf.sum(axis=1)
    book_ser_05x = book_ser_1x * 0.50
    green_mo_pct = round(float((book_ser_1x > 0).mean() * 100.0), 1)
    worst_sleeve_row = max(sleeve_stats, key=lambda r: r["max_dd_pct"])
    worst_col = worst_sleeve_row["sleeve"]
    mean_off_diag = float(dd_corr.to_numpy()[~np.eye(len(dd_corr), dtype=bool)].mean())

    # ------------------------------------------------------------------
    # HIGH-RES 4-PANEL VISUAL CHART (Dark Quantitative Dashboard)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.0), dpi=150)
    fig.patch.set_facecolor("#0b1120")
    fig.suptitle(
        f"Portfolio Book v2 (2018–2021 ONLY, $100 Start)  |  11 Sleeves  |  {green_mo_pct}% Green Months  |  Avg Off-Diag DD Corr = {mean_off_diag:+.2f}",
        color="#f8fafc", fontsize=13.5, fontweight="bold", y=0.985,
    )

    for ax in axes.flat:
        ax.set_facecolor("#111827")
        ax.tick_params(colors="#cbd5e1", labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.grid(alpha=0.16, color="#94a3b8")

    x_dates = pd.to_datetime(mdf.index + "-01")
    palette = [
        "#38bdf8", "#a78bfa", "#34d399", "#fbbf24", "#fb7185",
        "#f97316", "#22d3ee", "#818cf8", "#4ade80", "#facc15", "#e879f9",
    ]

    # Panel 1: Individual Sleeves ($100 Fixed Start)
    ax1 = axes[0, 0]
    for idx, col in enumerate(mdf.columns):
        eq = STARTING_EQ + mdf[col].cumsum().to_numpy()
        ax1.plot(x_dates, eq, label=col, linewidth=1.45, color=palette[idx % len(palette)], alpha=0.88)
    ax1.axhline(STARTING_EQ, color="#64748b", linewidth=0.8, linestyle="--")
    ax1.set_title("Individual Sleeves (Fixed Risk, $100 Start, 2018–2021)", color="#f8fafc", fontsize=11, pad=8)
    ax1.set_ylabel("Balance (USD)", color="#cbd5e1")
    ax1.legend(fontsize=6.8, ncol=2, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", loc="upper left")

    # Panel 2: Combined Book v2 Risk Ladder (Fixed & Compounded)
    ax2 = axes[0, 1]
    book_eq_033 = STARTING_EQ + (book_ser_1x * 0.33).cumsum().to_numpy()
    book_eq_050 = STARTING_EQ + book_ser_05x.cumsum().to_numpy()
    book_eq_100 = STARTING_EQ + book_ser_1x.cumsum().to_numpy()
    comp_eq_050 = STARTING_EQ * np.cumprod(1.0 + (book_ser_05x.to_numpy() / STARTING_EQ))
    ax2.plot(x_dates, book_eq_033, label=f"Fixed 0.33× (${book_eq_033[-1]:.0f})", linewidth=1.8, color="#38bdf8")
    ax2.plot(x_dates, book_eq_050, label=f"Fixed 0.50× (${book_eq_050[-1]:.0f})", linewidth=2.2, color="#34d399")
    ax2.plot(x_dates, book_eq_100, label=f"Fixed 1.00× (${book_eq_100[-1]:.0f})", linewidth=2.5, color="#f8fafc")
    ax2.plot(x_dates, comp_eq_050, label=f"Comp  0.50× (${comp_eq_050[-1]:.0f})", linewidth=2.0, color="#fbbf24", linestyle="--")
    ax2.axhline(STARTING_EQ, color="#64748b", linewidth=0.8, linestyle="--")
    ax2.set_title("Combined Book v2 Equity Curves (2018–2021)", color="#f8fafc", fontsize=11, pad=8)
    ax2.set_ylabel("Balance (USD)", color="#cbd5e1")
    ax2.legend(fontsize=8.2, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", loc="upper left")

    # Panel 3: Underwater Drawdown Graph (Book v2 vs Worst Single Sleeve!)
    ax3 = axes[1, 0]
    uw_worst = _underwater_pct(mdf[worst_col], STARTING_EQ)
    uw_book_1x = _underwater_pct(book_ser_1x, STARTING_EQ)
    uw_book_05x = _underwater_pct(book_ser_05x, STARTING_EQ)
    ax3.fill_between(x_dates, uw_worst, 0, color="#fb7185", alpha=0.22, label=f"Worst Sleeve: {worst_col} (Max {uw_worst.min():.1f}%)")
    ax3.plot(x_dates, uw_worst, color="#fb7185", linewidth=1.2, alpha=0.85)
    ax3.fill_between(x_dates, uw_book_1x, 0, color="#38bdf8", alpha=0.35, label=f"Book v2 1.00× (Max {uw_book_1x.min():.1f}%)")
    ax3.plot(x_dates, uw_book_1x, color="#38bdf8", linewidth=2.0)
    ax3.plot(x_dates, uw_book_05x, color="#34d399", linewidth=1.6, linestyle="--", label=f"Book v2 0.50× (Max {uw_book_05x.min():.1f}%)")
    ax3.set_title("Underwater Drawdown % — Diversification Proof (2018–2021)", color="#f8fafc", fontsize=11, pad=8)
    ax3.set_ylabel("Drawdown from Peak (%)", color="#cbd5e1")
    ax3.legend(fontsize=8.0, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", loc="lower left")

    # Panel 4: Drawdown Correlation Matrix Heatmap
    ax4 = axes[1, 1]
    mat = dd_corr.to_numpy()
    labels = list(dd_corr.columns)
    im = ax4.imshow(mat, vmin=-0.5, vmax=1.0, cmap="RdYlGn_r")
    ax4.set_xticks(range(len(labels)))
    ax4.set_yticks(range(len(labels)))
    ax4.set_xticklabels(labels, rotation=40, ha="right", fontsize=7.5)
    ax4.set_yticklabels(labels, fontsize=7.5)
    for r_i in range(len(labels)):
        for c_i in range(len(labels)):
            val = mat[r_i, c_i]
            ax4.text(
                c_i, r_i, f"{val:.2f}",
                ha="center", va="center",
                color="#0f172a" if -0.15 < val < 0.65 else "#f8fafc",
                fontsize=6.5, fontweight="bold",
            )
    ax4.set_title("Drawdown Correlation Matrix (Day 45 Metric, 2018–2021)", color="#f8fafc", fontsize=11, pad=8)
    cbar = fig.colorbar(im, ax=ax4, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(colors="#cbd5e1", labelsize=8)

    plt.tight_layout(rect=[0, 0.01, 1, 0.96])
    fig.savefig(CHART_PATH, facecolor=fig.get_facecolor())
    plt.close(fig)

    out = {
        "window_utc": "2018-01-01T00:00:00Z .. 2021-12-31T23:59:59Z (NO >=2022 data!)",
        "starting_equity": STARTING_EQ,
        "green_months_pct_1x": green_mo_pct,
        "avg_off_diag_dd_corr": round(mean_off_diag, 4),
        "worst_sleeve_dd": {"sleeve": worst_col, "max_dd_pct": round(float(uw_worst.min()), 2)},
        "book_1x_max_dd_pct": round(float(uw_book_1x.min()), 2),
        "book_05x_max_dd_pct": round(float(uw_book_05x.min()), 2),
        "sleeves": sleeve_stats,
        "risk_ladder_100usd": ladder,
        "dd_correlation": dd_corr.round(4).to_dict(),
        "ret_correlation": ret_corr.round(4).to_dict(),
        "chart_path": str(CHART_PATH),
        "audit": {"passed": bool(rep.passed)},
    }
    REPORT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED: {REPORT_PATH} & {CHART_PATH}", flush=True)


if __name__ == "__main__":
    main()

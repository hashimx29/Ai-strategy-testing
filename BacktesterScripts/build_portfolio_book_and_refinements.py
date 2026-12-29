"""Targeted Dev-only refinement (Gold Breakout & Frontrunner, max 3 variants each,
labeled CORROBORATION_ONLY on 2020-2022) + Portfolio Book v1 ($100 starting balance)
with Day 45 drawdown-correlation matrix, Day 90 risk ladder, and equity curve charts.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from BacktesterScripts.run_ambiguous_s006_to_s015 import (
    _atr,
    run_s009_usdjpy_london_bo,
    run_s010_us100_open_mom,
    run_vol_band_breakout,
)
from BacktesterScripts.run_exact_s001_to_s005 import (
    run_s001_tokyo_coil,
    run_s002_gotobi,
    run_s003_apollo,
)
from engine.core_engine.execution_costs import ExecutionEngine
from engine.core_engine.logger import ResearchLogger
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from engine.data_feeder.data_loader import load_bars
from engine.validation.portfolio_book import (
    build_monthly_matrix,
    drawdown_correlation_matrix,
    simulate_risk_ladder,
)
from engine.validation.statistical_rigor import deflated_sharpe_ratio

REPO = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
REPORTS = REPO / "reports"
ART_DIR = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/c0d51aff-d960-46e4-ba82-b82fb1290479")
STARTING_EQ = 100.0


def run_frontrunner_v(symbol: str, split: str, lookback: int, pre_off_atr: float, sl_atr: float, tp_beyond_atr: float, name: str):
    df, _ = load_bars(symbol, tf_minutes=60, split=split)
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(PositionManagerConfig(name, 120, "backtester", STARTING_EQ), eng)
    if len(df) < 120:
        return pm.finalize(), pm.trades
    atr = _atr(df, 14).shift(1).to_numpy()
    sw_hi = df["high"].rolling(lookback).max().shift(1).to_numpy()
    op, hi, lo, cl = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    i = lookback + 5
    while i < len(df) - 36:
        a, lvl = atr[i], sw_hi[i]
        if np.isfinite(a) and a > 0 and np.isfinite(lvl):
            dist = lvl - cl[i]
            if 0.2 * a <= dist <= 1.5 * a and cl[i] > cl[i - 3]:
                trig = lvl - pre_off_atr * a
                if hi[i + 1] >= trig and trig >= op[i + 1] - 0.1 * a:
                    entry = max(float(op[i + 1]), float(trig))
                    sl_px = entry - sl_atr * float(a)
                    tp_px = lvl + tp_beyond_atr * float(a)
                    if tp_px > entry:
                        d_str = idxs[i + 1].strftime("%Y-%m-%d")
                        if pm.request_signal_slot(symbol, d_str):
                            lots, risk_usd, eff_r = pm.calculate_position_size(symbol, entry, sl_px, 0.01)
                            x_i = min(len(df) - 1, i + 1 + 36)
                            x_px, rsn = float(cl[x_i]), "time_36h"
                            for k in range(i + 1, x_i + 1):
                                hit = eng.resolve_bar_exit(1, float(op[k]), float(hi[k]), float(lo[k]), sl_px, tp_px)
                                if hit is not None:
                                    x_px, rsn = hit
                                    x_i = k
                                    break
                            res = eng.execute_trade(symbol, 1, entry, x_px, lots, idxs[i + 1], idxs[x_i], rsn, sl_px, tp_px, float(sp[i + 1]) if sp is not None else None, float(sp[x_i]) if sp is not None else None, risk_usd_override=risk_usd)
                            pm.log_trade_from_execution(symbol, d_str, res, eff_r, risk_usd)
                            i = x_i + 1
                            continue
        i += 1
    return pm.finalize(), pm.trades


def main() -> None:
    logger = ResearchLogger(REPO)
    refinements = []

    print("=== TARGETED REFINEMENTS (MAX 3 VARIANTS, CORROBORATION_ONLY ON 2020-2022) ===", flush=True)
    # Gold Breakout (S007) — Day 90 frame said "wide vol stop, 3.07x win/loss"
    gold_vars = [
        ("V1_k2.0_sl3.5_h72", 2.0, 3.5, 72),
        ("V2_k2.5_sl3.0_h72", 2.5, 3.0, 72),
        ("V3_k2.5_sl3.5_h96", 2.5, 3.5, 96),
    ]
    for vn, kb, slm, hb in gold_vars:
        sd, _, _ = run_vol_band_breakout("XAUUSD", 70, f"S007_{vn}", [30, 60, 240], "dev", k_band=kb, sl_atr=slm, max_hold_bars=hb)
        sv, trv, _ = run_vol_band_breakout("XAUUSD", 70, f"S007_{vn}", [30, 60, 240], "validation", k_band=kb, sl_atr=slm, max_hold_bars=hb)
        logger.record_trial(f"S007_{vn}", "dev_refine")
        refinements.append({"name": f"S007_{vn}", "dev_pf": sd.profit_factor, "dev_r": sd.total_r, "val_pf_corrob": sv.profit_factor, "val_r_corrob": sv.total_r, "val_net": sv.total_net_pnl_usd})
        print(f"S007_{vn:18s} | DEV PF={sd.profit_factor:.3f} (R={sd.total_r:+6.2f}) | VAL[CORROB] PF={sv.profit_factor:.3f} (R={sv.total_r:+6.2f}, ${sv.total_net_pnl_usd:+6.2f})", flush=True)

    # Frontrunner (S012/S013) — V1-V3 with larger TP beyond liquidity level to fix 0.5:1 R:R
    fr_vars = [
        ("XAUUSD", "FR_Gold_V1_lb20_tp1.5", 20, 0.25, 1.0, 1.5),
        ("XAUUSD", "FR_Gold_V2_lb40_tp2.0", 40, 0.15, 1.0, 2.0),
        ("USDJPY", "FR_UJ_V1_lb20_tp1.5", 20, 0.25, 1.0, 1.5),
        ("USDJPY", "FR_UJ_V2_lb40_tp2.0", 40, 0.15, 1.0, 2.0),
    ]
    for sym, vn, lb, off, slm, tpb in fr_vars:
        sd, _ = run_frontrunner_v(sym, "dev", lb, off, slm, tpb, vn)
        sv, _ = run_frontrunner_v(sym, "validation", lb, off, slm, tpb, vn)
        logger.record_trial(vn, "dev_refine")
        refinements.append({"name": vn, "dev_pf": sd.profit_factor, "dev_r": sd.total_r, "val_pf_corrob": sv.profit_factor, "val_r_corrob": sv.total_r, "val_net": sv.total_net_pnl_usd})
        print(f"{vn:22s} | DEV PF={sd.profit_factor:.3f} (WR={sd.win_rate_pct:.1f}%, R={sd.total_r:+6.2f}) | VAL[CORROB] PF={sv.profit_factor:.3f} (WR={sv.win_rate_pct:.1f}%, R={sv.total_r:+6.2f}, ${sv.total_net_pnl_usd:+6.2f})", flush=True)

    # ================================================================
    # PORTFOLIO BOOK v1 ($100.00 USD) — 6 Clean Positive Pre-2023 Sleeves
    # ================================================================
    print("\n=== PORTFOLIO BOOK v1 (VALIDATION 2020-2022, $100 START) ===", flush=True)
    sleeves = []
    s1, _, _ = run_s001_tokyo_coil("validation", logger, cost_mult=1.0, include_swap=True, sleeve="C1")
    sleeves.append(("S001_TokyoCoil_C1", s1))
    s2, _, _ = run_s002_gotobi("validation", logger, cost_mult=1.0, ordinary_days=False, symbol_list=[("USDJPY", 1)])
    sleeves.append(("S002_Gotobi_USDJPY_M1", s2))
    s3, _, _ = run_s003_apollo("validation", cost_mult=1.0, include_swap=True, price_norm=True, side=1, name_suffix="Long")
    sleeves.append(("S003_Apollo_US100", s3))
    s8, _, _ = run_vol_band_breakout("USDJPY", 8, "S008_USDJPY_BO_H1", [60], "validation", k_band=2.0, sl_atr=2.5, max_hold_bars=48, cost_mult=1.0)
    sleeves.append(("S008_USDJPY_BO_H1", s8))
    s9, _, _ = run_s009_usdjpy_london_bo("validation", cost_mult=1.0)
    sleeves.append(("S009_USDJPY_LondonBO", s9))
    s10, _, _ = run_s010_us100_open_mom("validation", z_min=1.5, z_max=3.0, cost_mult=1.0)
    sleeves.append(("S010_US100_OpenMom", s10))

    # Rename summaries cleanly for matrix display
    clean_sums = []
    for lbl, sm in sleeves:
        sm.strategy_name = lbl
        clean_sums.append(sm)
        print(f"  SLEEVE {lbl:22s} | net=${sm.total_net_pnl_usd:+6.2f} | PF={sm.profit_factor:.3f} | DD={sm.max_drawdown_pct:5.2f}% | mo={sm.average_monthly_return_pct:+.2f}%", flush=True)

    mdf = build_monthly_matrix(clean_sums)
    dd_corr = drawdown_correlation_matrix(mdf)
    ret_corr = mdf.corr()
    ladder = simulate_risk_ladder(mdf, {
        "conservative_0.20x": 0.20,
        "low_0.33x": 0.33,
        "moderate_0.50x": 0.50,
        "balanced_1.00x": 1.00,
    }, starting_equity=STARTING_EQ)

    print("\n--- DRAWDOWN CORRELATION MATRIX (Day 45 metric: lower = better!) ---")
    print(dd_corr.round(2).to_string())
    print("\n--- RISK LADDER ($100.00 START, 2020-2022 VALIDATION) ---")
    for row in ladder:
        print(f"  {row['tier']:20s} | Fixed: ${row['fixed_end_usd']:7.2f} ({row['fixed_ret_pct']:+6.1f}%, DD={row['fixed_max_dd_pct']:5.1f}%) | Comp: ${row['comp_end_usd']:7.2f} ({row['comp_ret_pct']:+6.1f}%, DD={row['comp_max_dd_pct']:5.1f}%)")

    # Save visual charts to artifact dir!
    # 1. Sleeve + Book Equity Curves (2020-2022, $100 start, 0.50x moderate scale)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=140)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes:
        ax.set_facecolor("#111827")
        ax.tick_params(colors="#cbd5e1")
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.grid(alpha=0.18, color="#94a3b8")

    # Individual sleeves (fixed $)
    x_dates = pd.to_datetime(mdf.index + "-01")
    palette = ["#38bdf8", "#a78bfa", "#34d399", "#fbbf24", "#fb7185", "#f97316"]
    for idx, col in enumerate(mdf.columns):
        eq = STARTING_EQ + mdf[col].cumsum().to_numpy()
        axes[0].plot(x_dates, eq, label=col.split("_", 1)[1], linewidth=1.6, color=palette[idx % len(palette)], alpha=0.85)
    book_eq = STARTING_EQ + (mdf.sum(axis=1) * 0.5).cumsum().to_numpy()
    axes[0].plot(x_dates, book_eq, label="BOOK v1 (0.5x)", linewidth=2.8, color="#f8fafc", linestyle="-")
    axes[0].set_title("Validation (2020–2022): Sleeves vs Book v1 ($100 Start)", color="#f8fafc", fontsize=11, pad=10)
    axes[0].set_ylabel("Account Balance (USD, fixed risk)", color="#cbd5e1")
    axes[0].legend(fontsize=7.5, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", loc="upper left")

    # 2. Drawdown Correlation Heatmap
    mat = dd_corr.to_numpy()
    short_labels = [c.split("_", 1)[1] for c in dd_corr.columns]
    im = axes[1].imshow(mat, vmin=-0.5, vmax=1.0, cmap="RdYlGn_r")
    axes[1].set_xticks(range(len(short_labels)))
    axes[1].set_yticks(range(len(short_labels)))
    axes[1].set_xticklabels(short_labels, rotation=35, ha="right", fontsize=8)
    axes[1].set_yticklabels(short_labels, fontsize=8)
    for r_i in range(len(short_labels)):
        for c_i in range(len(short_labels)):
            axes[1].text(c_i, r_i, f"{mat[r_i, c_i]:.2f}", ha="center", va="center", color="#0f172a" if -0.1 < mat[r_i, c_i] < 0.7 else "#f8fafc", fontsize=8, fontweight="bold")
    axes[1].set_title("Drawdown Correlation Matrix (Day 45 Metric)", color="#f8fafc", fontsize=11, pad=10)
    cbar = fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    cbar.ax.tick_params(colors="#cbd5e1")

    plt.tight_layout()
    chart_path = ART_DIR / "portfolio_book_v1_validation.png"
    fig.savefig(chart_path, facecolor=fig.get_facecolor())
    plt.close(fig)

    out_json = REPORTS / "portfolio_book_v1_and_refinements.json"
    out_json.write_text(json.dumps({
        "starting_equity": STARTING_EQ,
        "cumulative_trials_dsr": logger.cumulative_trials(),
        "refinements": refinements,
        "dd_correlation": dd_corr.round(4).to_dict(),
        "ret_correlation": ret_corr.round(4).to_dict(),
        "risk_ladder_100usd": ladder,
        "monthly_returns_pct": mdf.round(4).to_dict(),
        "chart_path": str(chart_path),
    }, indent=2))
    print(f"\nSAVED: {out_json} & {chart_path}", flush=True)


if __name__ == "__main__":
    main()

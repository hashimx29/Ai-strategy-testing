"""Steps 2-4: Assemble Orthogonal Multi-Asset Portfolios Strictly on 2018-2021 (Real Dukascopy Spreads!).

ZERO >= 2022-01-01 data loaded or consulted!
Checks:
  1. Full 16-sleeve orthogonal pool (6 original Top6 + 10 NEW causal Round 1-3 winners!).
  2. Strict 2018-2021 DD correlation matrix & avg off-diagonal correlation.
  3. 4 principled non-overfit weighting schemes:
       - Equal-Weight
       - Inv-DD (1 / MaxDD)
       - Inv-Vol / Volatility-Parity (1 / monthly_std) — textbook All-Weather!
       - Inverse-Variance / Risk-Parity (1 / monthly_var, shrunk)
  4. Scales each book strictly to Target 10.0% Max DD (based on 2018-2021 DD!) so we can compare
     apples-to-apples Monthly Return % @ 10% DD vs the user's >= 3.0%/mo goal!
  5. Saves frozen configs & weights to reports/goal_frozen_2018_2021.json for ONE-SHOT
     blind 2022-2023 validation!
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
from engine.core_engine.execution_costs import ExecutionEngine  # noqa: F401
from engine.core_engine.position_manager import PositionManager  # noqa: F401
from engine.data_feeder.data_loader import load_bars  # noqa: F401
from engine.validation.portfolio_book import drawdown_correlation_matrix
from BacktesterScripts.promax_ablate_top6_2018_2021 import (
    STARTING_EQ,
    s01_run,
    s03_run,
    s08_run,
    s10_run,
    s11_run,
    s12_run,
)
from BacktesterScripts.alpha_lab_round1_2018_2021 import (
    run_connors_rsi2,
    run_donchian,
    run_tom,
    run_weekly_mom,
)
from BacktesterScripts.alpha_lab_round2_causal_2018_2021 import (
    run_dow,
    run_h4_sma_cross,
)
from BacktesterScripts.alpha_lab_round3_orthogonal_2018_2021 import (
    run_day_breakout_m15,
    run_donchian10,
)

MONTHS = list(pd.period_range("2018-01", "2021-12", freq="M").strftime("%Y-%m"))
REPORT_PATH = REPO_ROOT / "reports" / "goal_frozen_2018_2021.json"


def _monthly(trades: list, scale: float = 1.0) -> pd.Series:
    ser = pd.Series(0.0, index=MONTHS)
    for t in trades:
        ym = pd.Timestamp(t.exit_time).strftime("%Y-%m")
        if ym in ser.index:
            ser.loc[ym] += float(t.net_pnl_usd) * scale
    return ser


def _stats(ser: pd.Series, years: float = 4.0) -> dict:
    v = ser.to_numpy(dtype=float)
    eq = STARTING_EQ + np.cumsum(v)
    pk = np.maximum.accumulate(np.insert(eq, 0, STARTING_EQ))[1:]
    pk = np.maximum(pk, STARTING_EQ)
    mdd = float(abs(((eq - pk) / pk * 100.0).min()))
    net = float(eq[-1] - STARTING_EQ)
    mo_pct = net / (years * 12.0)
    cal = (net / years) / max(mdd, 0.5)
    sd = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
    sh = (float(np.mean(v)) / sd * np.sqrt(12.0)) if sd > 0 else 0.0
    return {
        "end_usd": round(float(eq[-1]), 2),
        "mo_pct_fix": round(mo_pct, 3),
        "dd_pct": round(mdd, 2),
        "calmar": round(cal, 2),
        "sharpe": round(sh, 2),
        "std_mo": round(sd, 3),
        "green_mo_pct": round(float((v > 0).mean() * 100.0), 1),
    }


def _weights(mdf: pd.DataFrame, cols: list[str], mode: str) -> dict[str, float]:
    sub = mdf[cols]
    if mode == "equal":
        w = np.ones(len(cols))
    elif mode == "inv_dd":
        dds = np.array([max(_stats(sub[c])["dd_pct"], 1.0) for c in cols])
        w = 1.0 / dds
    elif mode == "inv_vol":
        stds = np.array([max(float(sub[c].std(ddof=1)), 0.3) for c in cols])
        w = 1.0 / stds
    elif mode == "inv_var":
        stds = np.array([max(float(sub[c].std(ddof=1)), 0.3) for c in cols])
        w = 1.0 / (stds ** 2)
    else:
        raise ValueError(mode)
    # Normalize so sum(w) == len(cols) (same average sleeve size as equal-weight 1.0x)
    w = w / w.mean()
    return {c: float(w[i]) for i, c in enumerate(cols)}


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    print("=== BUILDING 16-SLEEVE ORTHOGONAL POOL (2018–2021 ONLY, REAL DUKASCOPY SPREADS) ===", flush=True)

    def run_pool(cm: float) -> dict[str, pd.Series]:
        return {
            # Original BASE_Top6
            "S01_TokyoCoil":     _monthly(s01_run("USDJPY", cm)),
            "S03_Apollo_SMA50":  _monthly(s03_run("US100", cm, trend="sma50")),
            "S08_BO43h_US100":   _monthly(s08_run("US100", cm)),
            "S10_OpenMom_US100": _monthly(s10_run("US100", cm)),
            "S11_IBS_3Mkt":      _monthly(s11_run("US100", cm) + s11_run("EURGBP", cm) + s11_run("BRENTCMDUSD", cm), 1.0 / 3.0),
            "S12_FR_US100":      _monthly(s12_run("US100", cm)),
            # NEW Causal Round 1-3 Textbook Orthogonal Winners (ALL 2x cost positive, H1 & H2 green!)
            "N_ID_USDJPY":       _monthly(run_day_breakout_m15("USDJPY", cm, "id")),
            "N_ID_XAUUSD":       _monthly(run_day_breakout_m15("XAUUSD", cm, "id")),
            "N_NR7_EURUSD":      _monthly(run_day_breakout_m15("EURUSD", cm, "nr7")),
            "N_NR7_US100":       _monthly(run_day_breakout_m15("US100", cm, "nr7")),
            "N_H4SMA_US100":     _monthly(run_h4_sma_cross("US100", cm, True)),
            "N_DC10_US100":      _monthly(run_donchian10("US100", cm, True)),
            "N_DC20_BRENT":      _monthly(run_donchian("BRENTCMDUSD", cm, False)),
            "N_WK_Mom4_US100":   _monthly(run_weekly_mom("US100", cm, True)),
            "N_TOM_XAUUSD":      _monthly(run_tom("XAUUSD", cm, False)),
            "N_FriS_USDJPY":     _monthly(run_dow("USDJPY", cm, 4, 4, -1)),
            "N_CRSI2_BRENT":     _monthly(run_connors_rsi2("BRENTCMDUSD", cm, False)),
            "N_CumRSI2_US30":    _monthly(run_connors_rsi2("US30", cm, True)),
        }

    m1 = pd.DataFrame(run_pool(1.0), index=MONTHS)
    m2 = pd.DataFrame(run_pool(2.0), index=MONTHS)

    print("\n--- INDIVIDUAL SLEEVE MONTHLY STATS (2018–2021, RealSp) ---")
    s_stats = {}
    for c in m1.columns:
        s = _stats(m1[c]); s2 = _stats(m2[c])
        s_stats[c] = {**s, "end_2x": s2["end_usd"]}
        print(f"  {c:19s} | End=${s['end_usd']:6.2f} | DD={s['dd_pct']:5.2f}% | Cal={s['calmar']:+5.2f} | Sh={s['sharpe']:+4.2f} | SD=${s['std_mo']:4.2f} | 2xEnd=${s2['end_usd']:6.2f}")

    dd_corr = drawdown_correlation_matrix(m1)
    print("\n--- FULL 18x18 DD CORRELATION SUMMARY (AVG OFF-DIAG CORR WITH REST) ---")
    for c in m1.columns:
        others = [x for x in m1.columns if x != c]
        print(f"  {c:19s} | avg_dd_corr={dd_corr.loc[c, others].mean():+.3f} | max_dd_corr={dd_corr.loc[c, others].max():+.3f}")

    base6 = ["S01_TokyoCoil", "S03_Apollo_SMA50", "S08_BO43h_US100", "S10_OpenMom_US100", "S11_IBS_3Mkt", "S12_FR_US100"]
    top5_no_fr = ["S01_TokyoCoil", "S03_Apollo_SMA50", "S08_BO43h_US100", "S10_OpenMom_US100", "S11_IBS_3Mkt"]
    new_only = [c for c in m1.columns if c.startswith("N_")]
    all17_no_fr = top5_no_fr + new_only
    ortho_12 = [
        "S01_TokyoCoil", "S03_Apollo_SMA50", "S08_BO43h_US100", "S10_OpenMom_US100", "S11_IBS_3Mkt",
        "N_ID_USDJPY", "N_ID_XAUUSD", "N_NR7_EURUSD", "N_H4SMA_US100", "N_DC20_BRENT", "N_TOM_XAUUSD", "N_FriS_USDJPY",
    ]
    ortho_14 = ortho_12 + ["N_WK_Mom4_US100", "N_CumRSI2_US30"]
    all_18 = list(m1.columns)

    books = {
        "BASE_Top6":     base6,
        "NEW_Only_12":   new_only,
        "ORTHO_12":      ortho_12,
        "ORTHO_14":      ortho_14,
        "ALL_17_noFR":   all17_no_fr,
        "ALL_18_Full":   all_18,
    }

    print("\n--- PORTFOLIO MATRIX (2018–2021 ONLY, REAL SPREADS) — WITH IMPLIED %/MO @ 10% FIXED DD! ---")
    out_books = {}
    for bn, cols in books.items():
        arr_c = drawdown_correlation_matrix(m1[cols]).to_numpy()
        off = arr_c[~np.eye(len(cols), dtype=bool)]
        out_books[bn] = {"cols": cols, "avg_dd_corr": round(float(off.mean()), 3), "modes": {}}
        for mode in ("equal", "inv_dd", "inv_vol", "inv_var"):
            w = _weights(m1, cols, mode)
            ser1 = sum(m1[c] * w[c] for c in cols)
            ser2 = sum(m2[c] * w[c] for c in cols)
            s = _stats(ser1); s2 = _stats(ser2)
            # Implied fixed %/mo when scaled linearly to EXACTLY 10.0% Max DD on 2018-2021
            scale10 = 10.0 / max(s["dd_pct"], 0.5)
            mo_at_10 = s["mo_pct_fix"] * scale10
            end2x_at_10 = STARTING_EQ + (s2["end_usd"] - STARTING_EQ) * scale10
            out_books[bn]["modes"][mode] = {
                "weights": {k: round(v, 4) for k, v in w.items()},
                "raw_1x": s, "raw_2x_end": s2["end_usd"],
                "scale_to_10dd": round(scale10, 3),
                "mo_pct_at_10dd": round(mo_at_10, 2),
                "end_2x_at_10dd": round(end2x_at_10, 2),
            }
            tag = "★" if mo_at_10 >= 3.0 and end2x_at_10 > 120.0 else " "
            print(
                f" {tag} {bn:12s} | {mode:7s} | 1x: ${s['end_usd']:6.1f} (DD={s['dd_pct']:5.2f}%, Cal={s['calmar']:5.2f}, Sh={s['sharpe']:.2f}, 2x=${s2['end_usd']:6.1f}) "
                f"| @10%DD: {mo_at_10:5.2f}%/mo (2x=${end2x_at_10:6.1f}) | Corr={off.mean():+.2f}",
                flush=True,
            )

    REPORT_PATH.write_text(json.dumps({"window": "2018-01-01 .. 2021-12-31 ONLY", "sleeves": s_stats, "books": out_books}, indent=2))
    print(f"\nSAVED: {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()

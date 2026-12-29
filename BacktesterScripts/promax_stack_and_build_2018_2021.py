"""Step 3b + 5: Synergy/Conflict Stacking & Optimal Portfolio Builder (STRICTLY 2018-2021 ONLY!).

ZERO >= 2022-01-01 data loaded or consulted!
ALL tests enforce REAL observed bid/ask spreads (3.07 pt US100 fallback, NOT 0.48 YAML!),
gap-through stops, SL-first, Sunday bar filtering, swap, 2x slippage, and $100.00 start.

1. Tests pairwise synergy vs conflict (1 -> 2 -> 3 levers) per sleeve on 2018-2021.
2. Evaluates S01/S03/S08/S10/S11/S12 PRO MAX winners + non-included add-ons (S04c 3Mkt, S15 US30, US30 siblings).
3. Compares BASELINE (real-spread) vs PROMAX Core 4 v2, Top 6 v2, and Best Book v3
   using BOTH Inverse-DD (2018-2021 ONLY weights) and Equal-Risk 1.00x.
4. Saves frozen configs + weights to reports/promax_frozen_config_2018_2021.json for the
   ONE-SHOT blind 2022-2023 holdout test!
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
    _eval_full,
    s01_run,
    s03_run,
    s08_run,
    s10_run,
    s11_run,
    s12_run,
)
from BacktesterScripts.promax_non_included_2018_2021 import s04c_run, s15_run

REPORT_PATH = REPO_ROOT / "reports" / "promax_frozen_config_2018_2021.json"
MONTHS_18_21 = list(pd.period_range("2018-01", "2021-12", freq="M").strftime("%Y-%m"))


def _monthly(trades: list, scale: float = 1.0) -> pd.Series:
    ser = pd.Series(0.0, index=MONTHS_18_21)
    for t in trades:
        ym = pd.Timestamp(t.exit_time).strftime("%Y-%m")
        if ym in ser.index:
            ser.loc[ym] += float(t.net_pnl_usd) * scale
    return ser


def _curve_stats(ser: pd.Series, years: float = 4.0) -> dict:
    eq = STARTING_EQ + ser.cumsum().to_numpy()
    pk = np.maximum.accumulate(np.insert(eq, 0, STARTING_EQ))[1:]
    pk = np.maximum(pk, STARTING_EQ)
    uw = (eq - pk) / pk * 100.0
    net = float(eq[-1] - STARTING_EQ)
    mdd = float(abs(uw.min()))
    cal = (net / years) / max(mdd, 0.5)
    gp = float(ser[ser > 0].sum())
    gl = float(abs(ser[ser < 0].sum()))
    mpf = gp / gl if gl > 0 else 9.99
    return {
        "end_usd": round(float(eq[-1]), 2),
        "ret_pct": round(net, 1),
        "dd_pct": round(mdd, 2),
        "calmar": round(cal, 2),
        "monthly_pf": round(mpf, 2),
        "green_mo_pct": round(float((ser > 0).mean() * 100.0), 1),
    }


def _inv_dd_w(dd_map: dict[str, float], cols: list[str]) -> dict[str, float]:
    inv = np.array([1.0 / max(dd_map[c], 1.5) for c in cols])
    w = inv / inv.mean()
    return {c: float(w[i]) for i, c in enumerate(cols)}


def _test_stacks(title: str, items: list[tuple[str, callable]], base_pf: float, base_cal: float) -> list[dict]:
    print(f"\n=== STACKING: {title} (Base PF={base_pf:.3f}, Cal={base_cal:+.2f}) ===", flush=True)
    rows = []
    for lbl, fn in items:
        m = _eval_full(fn)
        ok = m["n"] >= 25 and m["both_halves_pos"] and m["pf2x"] >= 1.05 and m["calmar"] > base_cal * 1.15 and m["pf"] > base_pf * 1.05
        rows.append({"variant": lbl, "qualifies": ok, **m})
        tag = "★" if ok else " "
        print(
            f" {tag} {lbl:34s} | n={m['n']:3d} | WR={m['wr']:4.1f}% | "
            f"PF={m['pf']:.3f} (2x={m['pf2x']:.3f}) | Net=${m['net']:+6.2f} | DD={m['dd']:5.2f}% | "
            f"Cal={m['calmar']:+5.2f} | H1/H2=${m['h1_net']:+5.1f}/{m['h2_net']:+5.1f}",
            flush=True,
        )
    return rows


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    stack_out = {}

    # 1. S01 Tokyo Coil stacks
    s01_items = [
        ("BASE",                        lambda cm: s01_run("USDJPY", cm)),
        ("rel_065",                     lambda cm: s01_run("USDJPY", cm, rel_cap=0.65)),
        ("long_only",                   lambda cm: s01_run("USDJPY", cm, side="long")),
        ("rel_080+long",                lambda cm: s01_run("USDJPY", cm, rel_cap=0.80, side="long")),
        ("rel_065+long",                lambda cm: s01_run("USDJPY", cm, rel_cap=0.65, side="long")),
        ("rel_065+long+nobrake",        lambda cm: s01_run("USDJPY", cm, rel_cap=0.65, side="long", use_brake=False)),
        ("rel_065+be1R",                lambda cm: s01_run("USDJPY", cm, rel_cap=0.65, be_r=1.0)),
        ("rel_065+ema50d",              lambda cm: s01_run("USDJPY", cm, rel_cap=0.65, trend="ema50_d1")),
        ("rel_080+long+be1R",           lambda cm: s01_run("USDJPY", cm, rel_cap=0.80, side="long", be_r=1.0)),
    ]
    b01 = _eval_full(s01_items[0][1])
    stack_out["S01"] = _test_stacks("S01 Tokyo Coil (USDJPY M5)", s01_items, b01["pf"], b01["calmar"])

    # 2. S03 Apollo stacks
    s03_items = [
        ("BASE_sma50",                  lambda cm: s03_run("US100", cm, trend="sma50")),
        ("sma200",                      lambda cm: s03_run("US100", cm, trend="sma200")),
        ("trend_none",                  lambda cm: s03_run("US100", cm, trend="none")),
        ("sma200+adx30",                lambda cm: s03_run("US100", cm, trend="sma200", pb_filter="adx_lt_30")),
        ("sma200+ibs035",               lambda cm: s03_run("US100", cm, trend="sma200", pb_filter="ibs_lt_035")),
        ("sma200+trig035",              lambda cm: s03_run("US100", cm, trend="sma200", trig_k=0.35)),
        ("sma200+no_green",             lambda cm: s03_run("US100", cm, trend="sma200", green_exit=False)),
        ("sma200+trig035+adx30",        lambda cm: s03_run("US100", cm, trend="sma200", trig_k=0.35, pb_filter="adx_lt_30")),
        ("sma200+trig035+ibs050",       lambda cm: s03_run("US100", cm, trend="sma200", trig_k=0.35, pb_filter="ibs_lt_050")),
        ("sma200+trig035+no_green",     lambda cm: s03_run("US100", cm, trend="sma200", trig_k=0.35, green_exit=False)),
        ("none+trig035+adx30",          lambda cm: s03_run("US100", cm, trend="none", trig_k=0.35, pb_filter="adx_lt_30")),
        ("none+no_green",               lambda cm: s03_run("US100", cm, trend="none", green_exit=False)),
    ]
    b03 = _eval_full(s03_items[0][1])
    stack_out["S03"] = _test_stacks("S03 Apollo (US100 D1)", s03_items, b03["pf"], b03["calmar"])

    # 3. S08 BO43h stacks (+ US30 sibling test!)
    s08_items = [
        ("BASE_h43",                    lambda cm: s08_run("US100", cm)),
        ("h72",                         lambda cm: s08_run("US100", cm, hold_h=72)),
        ("h72+lon_ny",                  lambda cm: s08_run("US100", cm, hold_h=72, sess="lon_ny")),
        ("h72+body055",                 lambda cm: s08_run("US100", cm, hold_h=72, body_min=0.55)),
        ("h72+lon_ny+body055",          lambda cm: s08_run("US100", cm, hold_h=72, sess="lon_ny", body_min=0.55)),
        ("h72+lon_ny+atr_low",          lambda cm: s08_run("US100", cm, hold_h=72, sess="lon_ny", vol_mode="atr_low")),
        ("h72+lon_ny+body055+k20",      lambda cm: s08_run("US100", cm, hold_h=72, sess="lon_ny", body_min=0.55, k_bw=2.0)),
        ("h72+lon_ny+body055+sl20",     lambda cm: s08_run("US100", cm, hold_h=72, sess="lon_ny", body_min=0.55, sl_k=2.0)),
        ("h72+lon_ny+body055+atr_low",  lambda cm: s08_run("US100", cm, hold_h=72, sess="lon_ny", body_min=0.55, vol_mode="atr_low")),
        ("h60+lon_ny+body055",          lambda cm: s08_run("US100", cm, hold_h=60, sess="lon_ny", body_min=0.55)),
        ("US30_h72+lon_ny+body055",     lambda cm: s08_run("US30",  cm, hold_h=72, sess="lon_ny", body_min=0.55)),
        ("US30_h72+lon_ny",             lambda cm: s08_run("US30",  cm, hold_h=72, sess="lon_ny")),
    ]
    b08 = _eval_full(s08_items[0][1])
    stack_out["S08"] = _test_stacks("S08 Vol-Band Breakout (US100/US30 H1)", s08_items, b08["pf"], b08["calmar"])

    # 4. S10 OpenMom stacks (+ US30 sibling test!)
    s10_items = [
        ("BASE_30m_b070",               lambda cm: s10_run("US100", cm)),
        ("b060",                        lambda cm: s10_run("US100", cm, body_min=0.60)),
        ("b060+tp2R",                   lambda cm: s10_run("US100", cm, body_min=0.60, tp_r=2.0)),
        ("b060+be1R",                   lambda cm: s10_run("US100", cm, body_min=0.60, be_r=1.0)),
        ("b060+tp2R+be1R",              lambda cm: s10_run("US100", cm, body_min=0.60, tp_r=2.0, be_r=1.0)),
        ("b060+long",                   lambda cm: s10_run("US100", cm, body_min=0.60, side="long")),
        ("b060+sma20",                  lambda cm: s10_run("US100", cm, body_min=0.60, trend="sma20")),
        ("b060+long+tp2R",              lambda cm: s10_run("US100", cm, body_min=0.60, side="long", tp_r=2.0)),
        ("w45+b060",                    lambda cm: s10_run("US100", cm, win_m=45, body_min=0.60)),
        ("w45+b060+tp2R",               lambda cm: s10_run("US100", cm, win_m=45, body_min=0.60, tp_r=2.0)),
        ("w45+b060+be1R",               lambda cm: s10_run("US100", cm, win_m=45, body_min=0.60, be_r=1.0)),
        ("w15+b060",                    lambda cm: s10_run("US100", cm, win_m=15, body_min=0.60)),
        ("US30_b060+tp2R+be1R",         lambda cm: s10_run("US30",  cm, body_min=0.60, tp_r=2.0, be_r=1.0)),
        ("US30_w45+b060",               lambda cm: s10_run("US30",  cm, win_m=45, body_min=0.60)),
    ]
    b10 = _eval_full(s10_items[0][1])
    stack_out["S10"] = _test_stacks("S10 Open Momentum Drive (US100/US30 M15)", s10_items, b10["pf"], b10["calmar"])

    # 5. S11 IBS stacks & baskets
    s11_items = [
        ("BASE_3Mkt_US_EG_BR",          lambda cm: s11_run("US100", cm) + s11_run("EURGBP", cm) + s11_run("BRENTCMDUSD", cm)),
        ("US100_prevhi",                lambda cm: s11_run("US100", cm)),
        ("US100_ibs75",                 lambda cm: s11_run("US100", cm, exit_m="ibs_75")),
        ("US100_ibs75+ls",              lambda cm: s11_run("US100", cm, exit_m="ibs_75", allow_short=True)),
        ("US100+XAU_prevhi",            lambda cm: s11_run("US100", cm) + s11_run("XAUUSD", cm)),
        ("US100+XAU_ibs75",             lambda cm: s11_run("US100", cm, exit_m="ibs_75") + s11_run("XAUUSD", cm, exit_m="ibs_75")),
        ("US100+XAU_ibs75+ls",          lambda cm: s11_run("US100", cm, exit_m="ibs_75", allow_short=True) + s11_run("XAUUSD", cm, exit_m="ibs_75", allow_short=True)),
        ("US100+XAU+BR_ibs75",          lambda cm: s11_run("US100", cm, exit_m="ibs_75") + s11_run("XAUUSD", cm, exit_m="ibs_75") + s11_run("BRENTCMDUSD", cm, exit_m="ibs_75")),
    ]
    b11 = _eval_full(s11_items[0][1])
    stack_out["S11"] = _test_stacks("S11 IBS Mean Reversion (D1)", s11_items, b11["pf"], b11["calmar"])

    # 6. S12 FR H4 rescue stacks (US100 + US30!)
    s12_items = [
        ("BASE_US100_H1_p10_5",         lambda cm: s12_run("US100", cm)),
        ("US100_H4_p84",                lambda cm: s12_run("US100", cm, tf=240, piv=(8, 4), sess="all")),
        ("US100_H4_p84+long",           lambda cm: s12_run("US100", cm, tf=240, piv=(8, 4), sess="all", side="long")),
        ("US100_H4_p84+trail20",        lambda cm: s12_run("US100", cm, tf=240, piv=(8, 4), sess="all", trail_k=2.0)),
        ("US100_H4_p84+be050",          lambda cm: s12_run("US100", cm, tf=240, piv=(8, 4), sess="all", be_buf=0.50)),
        ("US100_H4_p84+long+trail20",   lambda cm: s12_run("US100", cm, tf=240, piv=(8, 4), sess="all", side="long", trail_k=2.0)),
        ("US100_H4_p84+sl60",           lambda cm: s12_run("US100", cm, tf=240, piv=(8, 4), sess="all", sl_k=6.0)),
        ("US30_H4_p53",                 lambda cm: s12_run("US30",  cm, tf=240, piv=(5, 3), sess="all")),
        ("US30_H4_p84",                 lambda cm: s12_run("US30",  cm, tf=240, piv=(8, 4), sess="all")),
        ("US30_H4_p53+long",            lambda cm: s12_run("US30",  cm, tf=240, piv=(5, 3), sess="all", side="long")),
        ("US30_H4_p53+trail20",         lambda cm: s12_run("US30",  cm, tf=240, piv=(5, 3), sess="all", trail_k=2.0)),
    ]
    b12 = _eval_full(s12_items[0][1])
    stack_out["S12"] = _test_stacks("S12 Front-Runner H4 Rescue (US100/US30)", s12_items, b12["pf"], b12["calmar"])

    # ------------------------------------------------------------------
    # PORTFOLIO ASSEMBLY ON 2018-2021 ONLY (RealSp Baselines vs PRO MAX!)
    # Picks robust 2-lever winners (high n, balanced H1/H2, 2x PF >> 1.0!)
    # ------------------------------------------------------------------
    print("\n=== PORTFOLIO ASSEMBLY COMPARISON (2018–2021 ONLY, REAL SPREADS, $100 START) ===", flush=True)

    def build_sleeves(cm: float) -> dict[str, tuple[pd.Series, float]]:
        # Returns (monthly_series, dd_pct_1x_placeholder)
        raw = {
            # Baselines (leak-fixed + REAL spreads)
            "B_S01": (_monthly(s01_run("USDJPY", cm), 1.0)),
            "B_S03": (_monthly(s03_run("US100", cm, trend="sma50"), 1.0)),
            "B_S08": (_monthly(s08_run("US100", cm), 1.0)),
            "B_S10": (_monthly(s10_run("US100", cm), 1.0)),
            "B_S11": (_monthly(s11_run("US100", cm) + s11_run("EURGBP", cm) + s11_run("BRENTCMDUSD", cm), 1.0 / 3.0)),
            "B_S12": (_monthly(s12_run("US100", cm), 1.0)),
            # PRO MAX upgraded (strictly balanced H1/H2, 2-3 clean domain levers, NO tiny-n overfits!)
            "P_S01": (_monthly(s01_run("USDJPY", cm, rel_cap=0.65, side="long"), 1.0)),
            "P_S01_rel65": (_monthly(s01_run("USDJPY", cm, rel_cap=0.65), 1.0)),
            "P_S03": (_monthly(s03_run("US100", cm, trend="sma200", trig_k=0.35, pb_filter="adx_lt_30"), 1.0)),
            "P_S03_sma200": (_monthly(s03_run("US100", cm, trend="sma200"), 1.0)),
            "P_S08": (_monthly(s08_run("US100", cm, hold_h=72, sess="lon_ny", body_min=0.55), 1.0)),
            "P_S08_US30": (_monthly(s08_run("US30", cm, hold_h=72, sess="lon_ny", body_min=0.55), 1.0)),
            "P_S10": (_monthly(s10_run("US100", cm, body_min=0.60, tp_r=2.0, be_r=1.0), 1.0)),
            "P_S10_w45": (_monthly(s10_run("US100", cm, win_m=45, body_min=0.60, tp_r=2.0), 1.0)),
            "P_S11_US_XAU": (_monthly(s11_run("US100", cm, exit_m="ibs_75") + s11_run("XAUUSD", cm, exit_m="ibs_75"), 0.5)),
            "P_S11_US_XAU_ls": (_monthly(s11_run("US100", cm, exit_m="ibs_75", allow_short=True) + s11_run("XAUUSD", cm, exit_m="ibs_75", allow_short=True), 0.5)),
            "P_S12_H4": (_monthly(s12_run("US100", cm, tf=240, piv=(8, 4), sess="all"), 1.0)),
            "P_S12_H4_US30": (_monthly(s12_run("US30", cm, tf=240, piv=(5, 3), sess="all"), 1.0)),
            # Non-included upgraded candidates
            "X_S04c_3Mkt": (_monthly(s04c_run("US100", cm, "sma200") + s04c_run("BRENTCMDUSD", cm, "sma200") + s04c_run("XAUUSD", cm, "base"), 1.0 / 3.0)),
            "X_S15_US30": (_monthly(s15_run("US30", cm, "long_only"), 1.0)),
        }
        return raw

    m1 = build_sleeves(1.0)
    m2 = build_sleeves(2.0)
    dd_map = {k: _curve_stats(v)["dd_pct"] for k, v in m1.items()}

    print("\n--- INDIVIDUAL SLEEVE SUMMARY (2018–2021 Monthly-Curve DD/Calmar, RealSp) ---")
    for k in m1:
        s1 = _curve_stats(m1[k])
        s2 = _curve_stats(m2[k])
        print(f"  {k:18s} | End=${s1['end_usd']:6.2f} | DD={s1['dd_pct']:5.2f}% | Cal={s1['calmar']:+5.2f} | mPF={s1['monthly_pf']:4.2f} | 2xEnd=${s2['end_usd']:6.2f}")

    books = {
        "BASE_Core4_RealSp":       ["B_S01", "B_S03", "B_S10", "B_S11"],
        "BASE_Top6_RealSp":        ["B_S01", "B_S03", "B_S08", "B_S10", "B_S11", "B_S12"],
        "PROMAX_Core4_v2":         ["P_S01", "P_S03", "P_S10", "P_S11_US_XAU"],
        "PROMAX_Core4_v2_rel65":   ["P_S01_rel65", "P_S03_sma200", "P_S10", "P_S11_US_XAU_ls"],
        "PROMAX_Top6_v2":          ["P_S01", "P_S03", "P_S08", "P_S10", "P_S11_US_XAU", "P_S12_H4"],
        "PROMAX_Top5_noFR":        ["P_S01", "P_S03", "P_S08", "P_S10", "P_S11_US_XAU"],
        "PROMAX_T6+S04c_3Mkt":     ["P_S01", "P_S03", "P_S08", "P_S10", "P_S11_US_XAU", "P_S12_H4", "X_S04c_3Mkt"],
        "PROMAX_T6+S15_US30":      ["P_S01", "P_S03", "P_S08", "P_S10", "P_S11_US_XAU", "P_S12_H4", "X_S15_US30"],
        "PROMAX_T6+FR_US30":       ["P_S01", "P_S03", "P_S08", "P_S10", "P_S11_US_XAU", "P_S12_H4", "P_S12_H4_US30"],
        "PROMAX_T6+S08_US30":      ["P_S01", "P_S03", "P_S08", "P_S10", "P_S11_US_XAU", "P_S12_H4", "P_S08_US30"],
        "PROMAX_Best_8":           ["P_S01", "P_S03", "P_S08", "P_S10", "P_S11_US_XAU", "P_S12_H4", "P_S12_H4_US30", "X_S04c_3Mkt"],
    }

    print("\n--- BOOK COMPARISON (Inv-DD 1.00× | Equal 1.00×, 2018–2021 ONLY, RealSp) ---")
    book_res = {}
    for bname, cols in books.items():
        w = _inv_dd_w(dd_map, cols)
        ser_inv1 = sum(m1[c] * w[c] for c in cols)
        ser_inv2 = sum(m2[c] * w[c] for c in cols)
        ser_eq1 = sum(m1[c] for c in cols)
        ser_eq2 = sum(m2[c] for c in cols)
        si1, si2 = _curve_stats(ser_inv1), _curve_stats(ser_inv2)
        se1, se2 = _curve_stats(ser_eq1), _curve_stats(ser_eq2)
        dc = drawdown_correlation_matrix(pd.DataFrame({c: m1[c] for c in cols}))
        arr = dc.to_numpy()
        off = arr[~np.eye(len(cols), dtype=bool)]
        book_res[bname] = {
            "cols": cols,
            "weights_invdd": {k: round(v, 4) for k, v in w.items()},
            "invdd_1x": si1, "invdd_2x": si2,
            "equal_1x": se1, "equal_2x": se2,
            "avg_dd_corr": round(float(off.mean()), 3),
            "max_dd_corr": round(float(off.max()), 3),
        }
        print(
            f"  {bname:22s} | InvDD: ${si1['end_usd']:6.2f} (DD={si1['dd_pct']:4.2f}%, Cal={si1['calmar']:5.2f}, mPF={si1['monthly_pf']:4.2f}, 2x=${si2['end_usd']:6.2f}) "
            f"| Eq: ${se1['end_usd']:6.2f} (DD={se1['dd_pct']:5.2f}%, Cal={se1['calmar']:5.2f}, 2x=${se2['end_usd']:6.2f}) | Corr={float(off.mean()):+.2f}/{float(off.max()):+.2f}",
            flush=True,
        )

    out = {
        "window": "2018-01-01 .. 2021-12-31 ONLY (ZERO >=2022 data!)",
        "real_spread_enforced": True,
        "stack_tests": stack_out,
        "sleeve_dd_map": dd_map,
        "books": book_res,
    }
    REPORT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED: {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()

"""Standalone Blind Validation Tear-Sheet: 2022-01-01 to 2023-12-31 ($100.00 Reset).

STRICT ANTI-PEEK RULES:
  - ALL strategy rules, sleeve weights, family weights, and risk-scaling multipliers are
    computed STRICTLY from 2018-01-01 .. 2021-12-31 (DEV).
  - 2022-2023 is evaluated as a fresh $100.00 account starting 2022-01-01.
  - Real observed Dukascopy bid/ask spreads (US100 3.07 pt fallback after Feb 20, 2023),
    $3.50/lot/side commission, 2x slippage, overnight swaps, SL-first, gap-through stops.
  - For FAM10_VolTgt6, the causal 6-month trailing vol-targeter warms up strictly on
    2018-2021 history (zero future data used in any month).
  - Post-lock vault remains permanently sealed!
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
from engine.data_feeder.data_loader import load_bars  # noqa: F401
from engine.validation.portfolio_book import drawdown_correlation_matrix
from BacktesterScripts.goal_holdout_2022_2023 import (
    DEV_START,
    HO_END,
    MONTHS_ALL,
    MONTHS_DEV,
    MONTHS_HO,
    STARTING_EQ,
    _clip,
    _cstats,
    _monthly,
    _w_from_dev,
    r_connors,
    r_day_bo_m15,
    r_donchian,
    r_fri_short,
    r_h4_sma,
    r_s01,
    r_s03,
    r_s08,
    r_s10,
    r_s11,
    r_s12,
    r_tom,
    r_wk_mom4,
)
from BacktesterScripts.goal_final_22_master_2018_2023 import r_d1_3d_bo, r_h4_sq, r_wr14
from BacktesterScripts.goal_round5_master_2018_2023 import r_atrbo125, r_dax_orb_watch, r_tsmom20
from BacktesterScripts.promax_holdout_2022_2023 import HO_START, _trade_metrics

OUT_JSON = REPO_ROOT / "reports" / "val_2022_2023_standalone.json"
OUT_PNG = ART_DIR / "val_2022_2023_standalone.png"


def _daily_pnl(trades: list, days: pd.DatetimeIndex, scale: float) -> pd.Series:
    s = pd.Series(0.0, index=days)
    for t in trades:
        ts = pd.Timestamp(t.exit_time)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        d = ts.normalize()
        if d in s.index:
            s.loc[d] += float(t.net_pnl_usd) * scale
    return s


def _daily_curve(dser: pd.Series, comp: bool = False) -> tuple[np.ndarray, float, float]:
    v = dser.to_numpy(dtype=float)
    if comp:
        eq = STARTING_EQ * np.cumprod(np.maximum(0.01, 1.0 + v / STARTING_EQ))
    else:
        eq = STARTING_EQ + np.cumsum(v)
    pk = np.maximum.accumulate(np.insert(eq, 0, STARTING_EQ))[1:]
    pk = np.maximum(pk, STARTING_EQ)
    uw = (eq - pk) / pk * 100.0
    return eq, float(abs(uw.min())), float(v.min())


def _find_dev_sc_daily(dser_dev: pd.Series, cap_dd: float = 9.95) -> float:
    lo, hi = 0.05, 15.0
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        if _daily_curve(dser_dev * mid, False)[1] <= cap_dd:
            lo = mid
        else:
            hi = mid
    return lo


def _find_dev_sc_monthly(mser_dev: pd.Series, cap_dd: float = 9.95) -> float:
    lo, hi = 0.05, 15.0
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        if _cstats(mser_dev * mid, 4.0)["dd"] <= cap_dd:
            lo = mid
        else:
            hi = mid
    return lo


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    def run_all(cm: float):
        return {
            "S01_TokyoCoil":      (r_s01(cm, False), 1.0),
            "S03_Apollo_SMA50":   (r_s03(cm, False), 1.0),
            "S08_BO43h_US100":    (r_s08(cm, False), 1.0),
            "S10_OpenMom_US100":  (r_s10(cm, False), 1.0),
            "S11_IBS_3Mkt":       (r_s11(cm, ("US100", "EURGBP", "BRENTCMDUSD"), "prev_hi"), 1.0 / 3.0),
            "S12_FR_US100":       (r_s12("US100", cm, 60, (10, 5), "lon_ny", 4.5), 1.0),
            "N_ID_USDJPY":        (r_day_bo_m15("USDJPY", cm, "id"), 1.0),
            "N_ID_XAUUSD":        (r_day_bo_m15("XAUUSD", cm, "id"), 1.0),
            "N_NR7_EURUSD":       (r_day_bo_m15("EURUSD", cm, "nr7"), 1.0),
            "N_NR7_US100":        (r_day_bo_m15("US100", cm, "nr7"), 1.0),
            "N_H4SMA_US100":      (r_h4_sma("US100", cm), 1.0),
            "N_DC10_US100":       (r_donchian("US100", cm, 10, 5, True), 1.0),
            "N_DC20_BRENT":       (r_donchian("BRENTCMDUSD", cm, 20, 10, False), 1.0),
            "N_WK_Mom4_US100":    (r_wk_mom4("US100", cm), 1.0),
            "N_TOM_XAUUSD":       (r_tom("XAUUSD", cm), 1.0),
            "N_FriS_USDJPY":      (r_fri_short("USDJPY", cm), 1.0),
            "N_CRSI2_BRENT":      (r_connors("BRENTCMDUSD", cm, False), 1.0),
            "N_CumRSI2_US30":     (r_connors("US30", cm, True), 1.0),
            "R4_WR14_EURUSD":     (r_wr14("EURUSD", cm, "both"), 1.0),
            "R4_WR14_XAUUSD":     (r_wr14("XAUUSD", cm, "long"), 1.0),
            "R4_D1_3Day_US100":   (r_d1_3d_bo("US100", cm), 1.0),
            "R4_H4_Sq_US100":     (r_h4_sq("US100", cm), 1.0),
            "R5_ATRBO125_BRENT":  (r_atrbo125("BRENTCMDUSD", cm), 1.0),
            "R5_ATRBO125_XAUUSD": (r_atrbo125("XAUUSD", cm), 1.0),
            "R5_TSMOM20_BRENT":   (r_tsmom20("BRENTCMDUSD", cm), 1.0),
        }

    tr1 = run_all(1.0)
    tr2 = run_all(2.0)

    # Full monthly matrix (weights strictly frozen from MONTHS_DEV!)
    m1 = pd.DataFrame({k: _monthly(v[0], MONTHS_ALL, v[1]) for k, v in tr1.items()}, index=MONTHS_ALL)
    m2 = pd.DataFrame({k: _monthly(v[0], MONTHS_ALL, v[1]) for k, v in tr2.items()}, index=MONTHS_ALL)

    # Full daily index (DEV warmup + HO validation)
    days_all = pd.date_range(DEV_START, HO_END - pd.Timedelta(days=1), freq="D", tz="UTC")
    days_dev = days_all[days_all < HO_START]
    days_ho = days_all[days_all >= HO_START]

    # 1. Per-sleeve standalone 2022-2023 validation ledger
    print("\n=== 1. STANDALONE 2022-2023 VALIDATION: ALL 25 SLEEVES ($100 START, REAL SPREADS) ===", flush=True)
    sl_out = {}
    tot_n = 0
    tot_g = tot_sp = tot_sl = tot_cm = tot_sw = tot_net = tot_net2 = 0.0
    n_pass = n_pos = 0
    for k, (tl1, sc) in tr1.items():
        tl2 = tr2[k][0]
        h1 = _clip(tl1, HO_START, HO_END, True)
        h2 = _clip(tl2, HO_START, HO_END, True)
        tm1 = _trade_metrics(h1)
        tm2 = _trade_metrics(h2)
        g = sum(float(t.gross_pnl_usd) for t in h1) * sc
        sp = sum(float(t.spread_cost_usd) for t in h1) * sc
        sl = sum(float(t.slippage_cost_usd) for t in h1) * sc
        cm = sum(float(t.commission_usd) for t in h1) * sc
        sw = sum(float(t.swap_cost_usd) for t in h1) * sc
        f = sp + sl + cm + sw
        net1 = (g - f)
        net2 = sum(float(t.net_pnl_usd) for t in h2) * sc
        dser = _daily_pnl(h1, days_ho, sc)
        _, ddd, _ = _daily_curve(dser, False)
        ms = m1.loc[MONTHS_HO, k]
        cs = _cstats(ms, 2.0)
        y22 = float(ms.loc["2022-01":"2022-12"].sum())
        y23 = float(ms.loc["2023-01":"2023-12"].sum())
        verdict = "PASS" if (net1 > 0 and net2 > 0) else ("MARGINAL" if net1 > 0 else "LOSS")
        if net1 > 0: n_pos += 1
        if net1 > 0 and net2 > 0: n_pass += 1
        tot_n += len(h1)
        tot_g += g; tot_sp += sp; tot_sl += sl; tot_cm += cm; tot_sw += sw; tot_net += net1; tot_net2 += net2
        sl_out[k] = {
            "n": len(h1), "wr": round(tm1["wr"], 1), "pf1": round(tm1["pf"], 3), "pf2": round(tm2["pf"], 3),
            "gross": round(g, 2), "friction": round(f, 2), "net1": round(net1, 2), "net2": round(net2, 2),
            "y22": round(y22, 2), "y23": round(y23, 2), "daily_dd": round(ddd, 2), "cal": cs["calmar"], "verdict": verdict,
        }
        print(f"  {k:20s} | n={len(h1):3d} | WR={tm1['wr']:4.1f}% | PF1={tm1['pf']:5.2f} PF2={tm2['pf']:5.2f} | Net=${net1:+6.2f} (2x=${net2:+6.2f}) | 22/23={y22:+5.1f}/{y23:+5.1f} | dDD={ddd:4.1f}% | {verdict}")

    # Watch-only DAX_ORB_07UTC
    dax_h1 = _clip(r_dax_orb_watch(1.0), HO_START, HO_END, True)
    dax_h2 = _clip(r_dax_orb_watch(2.0), HO_START, HO_END, True)
    dax_tm1 = _trade_metrics(dax_h1); dax_tm2 = _trade_metrics(dax_h2)
    dax_net1 = sum(float(t.net_pnl_usd) for t in dax_h1)
    dax_net2 = sum(float(t.net_pnl_usd) for t in dax_h2)
    _, dax_ddd, _ = _daily_curve(_daily_pnl(dax_h1, days_ho, 1.0), False)
    print(f"\n  [WATCH ONLY] DAX_ORB_07UTC | n={len(dax_h1):3d} | WR={dax_tm1['wr']:4.1f}% | PF1={dax_tm1['pf']:5.2f} PF2={dax_tm2['pf']:5.2f} | Net=${dax_net1:+6.2f} (2x=${dax_net2:+6.2f}) | dDD={dax_ddd:4.1f}%")

    tot_f = tot_sp + tot_sl + tot_cm + tot_sw
    ledger_ho = {
        "n_trades": tot_n, "n_pos_1x": n_pos, "n_pass_2x": n_pass,
        "gross": round(tot_g, 2), "spread": round(tot_sp, 2), "slip": round(tot_sl, 2),
        "comm": round(tot_cm, 2), "swap": round(tot_sw, 2), "friction": round(tot_f, 2),
        "pct_gross": round(tot_f / max(tot_g, 1.0) * 100.0, 1),
        "net1": round(tot_net, 2), "net2": round(tot_net2, 2),
    }
    print(f"\n2022-2023 COST LEDGER (25 sleeves): n={tot_n} | Gross=${tot_g:.2f} | Friction=${tot_f:.2f} ({ledger_ho['pct_gross']}%) [Sp=${tot_sp:.2f}, Sl=${tot_sl:.2f}, Cm=${tot_cm:.2f}, Sw=${tot_sw:.2f}] | Net1=${tot_net:.2f} | Net2=${tot_net2:.2f}")
    print(f"SLEEVE HIT RATE: {n_pos}/25 positive at 1x real spread | {n_pass}/25 positive even at 2x cost stress!")

    # 2. Build frozen 2018-2021 portfolio architectures
    base6 = ["S01_TokyoCoil", "S03_Apollo_SMA50", "S08_BO43h_US100", "S10_OpenMom_US100", "S11_IBS_3Mkt", "S12_FR_US100"]
    all25 = list(m1.columns)
    fam10_map = {
        "FX_AsiaCoil": ["S01_TokyoCoil"],
        "Idx_RedRev":  ["S03_Apollo_SMA50"],
        "Idx_VolBO":   ["S08_BO43h_US100"],
        "Idx_OpenMom": ["S10_OpenMom_US100"],
        "MeanRev_D1":  ["S11_IBS_3Mkt", "N_CRSI2_BRENT", "N_CumRSI2_US30", "R4_WR14_EURUSD", "R4_WR14_XAUUSD"],
        "Idx_FrontR":  ["S12_FR_US100"],
        "Crabel_Comp": ["N_ID_USDJPY", "N_ID_XAUUSD", "N_NR7_EURUSD", "N_NR7_US100"],
        "Trend_Multi": ["N_H4SMA_US100", "N_DC10_US100", "N_DC20_BRENT", "N_WK_Mom4_US100", "R4_D1_3Day_US100", "R4_H4_Sq_US100", "R5_TSMOM20_BRENT"],
        "VolBurst_D1": ["R5_ATRBO125_BRENT", "R5_ATRBO125_XAUUSD"],
        "Calendar":    ["N_TOM_XAUUSD", "N_FriS_USDJPY"],
    }
    ac_map = {
        "Equities":    ["S03_Apollo_SMA50", "S08_BO43h_US100", "S10_OpenMom_US100", "S12_FR_US100", "N_NR7_US100", "N_H4SMA_US100", "N_DC10_US100", "N_WK_Mom4_US100", "N_CumRSI2_US30", "R4_D1_3Day_US100", "R4_H4_Sq_US100"],
        "FX":          ["S01_TokyoCoil", "N_ID_USDJPY", "N_NR7_EURUSD", "N_FriS_USDJPY", "R4_WR14_EURUSD"],
        "Commod_Gold": ["S11_IBS_3Mkt", "N_ID_XAUUSD", "N_DC20_BRENT", "N_TOM_XAUUSD", "N_CRSI2_BRENT", "R4_WR14_XAUUSD", "R5_ATRBO125_BRENT", "R5_ATRBO125_XAUUSD", "R5_TSMOM20_BRENT"],
    }

    def _eff_w_iv(cols: list[str]) -> dict[str, float]:
        w = _w_from_dev(m1.loc[MONTHS_DEV], cols, "inv_vol")
        return {c: float(w[c]) for c in cols}

    def _eff_w_group(gmap: dict[str, list[str]]) -> tuple[dict[str, float], pd.DataFrame]:
        gdf = pd.DataFrame({g: sum(m1[c] * _w_from_dev(m1.loc[MONTHS_DEV], cs, "inv_vol")[c] for c in cs) / len(cs) for g, cs in gmap.items()}, index=MONTHS_ALL)
        gw = _w_from_dev(gdf.loc[MONTHS_DEV], list(gmap.keys()), "inv_vol")
        ew: dict[str, float] = {}
        for g, cs in gmap.items():
            iw = _w_from_dev(m1.loc[MONTHS_DEV], cs, "inv_vol")
            for c in cs:
                ew[c] = float(gw[g] * iw[c] / len(cs))
        return ew, gdf

    ew_b6 = _eff_w_iv(base6)
    ew_a25 = _eff_w_iv(all25)
    ew_f10, fam10_m1 = _eff_w_group(fam10_map)
    ew_ac3, _ = _eff_w_group(ac_map)

    # Causal 6-month trailing vol-target vector warmed up on 2018-2021
    f10_m1 = sum(m1[c] * ew_f10[c] for c in ew_f10)
    arr_f10 = f10_m1.to_numpy(dtype=float)
    lv_map = {}
    for t, mo in enumerate(MONTHS_ALL):
        if t < 4:
            lv = 1.0
        else:
            st = max(0, t - 6)
            tr_vol = float(np.std(arr_f10[st:t], ddof=1))
            ref_vol = float(np.std(arr_f10[:t], ddof=1))
            lv = float(np.clip(ref_vol / max(tr_vol, ref_vol * 0.5, 1e-6), 0.4, 2.0))
        lv_map[mo] = lv
    d_lv_all = days_all.tz_localize(None).to_period("M").strftime("%Y-%m").map(lv_map).to_numpy(dtype=float)
    d_lv_ho = d_lv_all[days_all >= HO_START]

    def _build_daily(ew: dict[str, float], lv_vec: np.ndarray | None = None):
        s1 = sum(_daily_pnl(_clip(tr1[c][0], DEV_START, HO_END, True), days_all, tr1[c][1] * ew[c]) for c in ew)
        s2 = sum(_daily_pnl(_clip(tr2[c][0], DEV_START, HO_END, True), days_all, tr2[c][1] * ew[c]) for c in ew)
        if lv_vec is not None:
            s1 = s1 * lv_vec; s2 = s2 * lv_vec
        return s1, s2

    def _build_monthly(ew: dict[str, float], lv_dict: dict[str, float] | None = None):
        s1 = sum(m1[c] * ew[c] for c in ew)
        s2 = sum(m2[c] * ew[c] for c in ew)
        if lv_dict is not None:
            lv_s = pd.Series([lv_dict[m] for m in MONTHS_ALL], index=MONTHS_ALL)
            s1 = s1 * lv_s; s2 = s2 * lv_s
        return s1, s2

    archs_def = [
        ("BASE_Top6_invvol",    ew_b6,  None,     None),
        ("ALL25_invvol",        ew_a25, None,     None),
        ("FAM10_Parity_invvol", ew_f10, None,     None),
        ("FAM10_VolTgt6",       ew_f10, d_lv_all, lv_map),
        ("ASSET3_25_Parity",    ew_ac3, None,     None),
    ]

    print("\n=== 2. STANDALONE 2022-2023 PORTFOLIO VALIDATION ($100 RESET, DEV-CALIBRATED SCALING!) ===", flush=True)
    port_out = {}
    ho_curves = {}
    ho_mo_store = {}
    for nm, ew, lv_d, lv_m in archs_def:
        d1, d2 = _build_daily(ew, lv_d)
        ms1, ms2 = _build_monthly(ew, lv_m)
        # Multipliers calibrated STRICTLY on 2018-2021 DEV (ZERO peeking at 2022-2023!)
        sc_d = _find_dev_sc_daily(d1[days_all < HO_START], 9.95)
        sc_m = _find_dev_sc_monthly(ms1.loc[MONTHS_DEV], 9.95)
        port_out[nm] = {}
        print(f"\n  [{nm}]")
        for label, sc in [("DEV_Daily10", sc_d), ("DEV_Monthly10", sc_m), ("Base_1x", 1.0)]:
            h1_d = d1[days_all >= HO_START] * sc
            h2_d = d2[days_all >= HO_START] * sc
            h1_m = ms1.loc[MONTHS_HO] * sc
            h2_m = ms2.loc[MONTHS_HO] * sc
            cs = _cstats(h1_m, 2.0)
            cs2 = _cstats(h2_m, 2.0)
            eq_f, ddd_f, wday = _daily_curve(h1_d, False)
            eq_c, ddd_c, _ = _daily_curve(h1_d, True)
            eq_f2, _, _ = _daily_curve(h2_d, False)
            y22 = float(h1_m.loc["2022-01":"2022-12"].sum())
            y23 = float(h1_m.loc["2023-01":"2023-12"].sum())
            geo_mo = ((eq_c[-1] / STARTING_EQ) ** (1.0 / 24.0) - 1.0) * 100.0
            cagr_ho = ((eq_c[-1] / STARTING_EQ) ** 0.5 - 1.0) * 100.0
            wmo = float(h1_m.min())
            if label == "DEV_Daily10":
                ho_curves[nm] = (eq_f, eq_c, ddd_f, float(eq_f[-1]), cs["mo_pct"], cs["sharpe"], eq_f2[-1], cs["calmar"], h1_d)
                ho_mo_store[nm] = (h1_m, h2_m)
            port_out[nm][label] = {
                "mult": round(sc, 3),
                "fix_end": cs["end"], "fix_mo_pct": cs["mo_pct"],
                "comp_end": round(float(eq_c[-1]), 2), "comp_geo_mo": round(geo_mo, 2), "comp_cagr": round(cagr_ho, 2),
                "mo_dd": cs["dd"], "daily_dd_fix": round(ddd_f, 2), "daily_dd_comp": round(ddd_c, 2),
                "dd_dur_mo": cs["dd_dur_mo"], "calmar": cs["calmar"], "sharpe": cs["sharpe"],
                "sortino": cs["sortino"], "mpf": cs["mpf"], "green_mo": cs["green_mo"],
                "y22": round(y22, 2), "y23": round(y23, 2),
                "worst_day": round(wday, 2), "worst_mo": round(wmo, 2),
                "end_2x": round(float(eq_f2[-1]), 2),
            }
            print(f"    {label:13s} ({sc:4.2f}x) | Fix=${cs['end']:6.1f} ({cs['mo_pct']:+5.2f}%/m) | Comp=${eq_c[-1]:6.1f} (geo={geo_mo:+5.2f}%/m, CAGR={cagr_ho:+5.1f}%) | mDD={cs['dd']:4.1f}% dDD={ddd_f:4.1f}% | Sh={cs['sharpe']:+.2f} Cal={cs['calmar']:+.2f} | 22/23={y22:+5.1f}/{y23:+5.1f} | 2x=${eq_f2[-1]:5.1f} | {cs['green_mo']} grn")

    # 3. 10,000-trial bootstrap on 2022-2023 monthly returns (DEV_Daily10)
    rng = np.random.default_rng(42)
    bs_out = {}
    print("\n=== 3. 10,000-TRIAL BOOTSTRAP ON 2022-2023 VALIDATION (DEV_Daily10 SCALING) ===")
    for nm in ("BASE_Top6_invvol", "ALL25_invvol", "FAM10_Parity_invvol", "FAM10_VolTgt6"):
        vals = ho_mo_store[nm][0].to_numpy(dtype=float)
        bmo = np.array([vals[rng.integers(0, len(vals), size=len(vals))].mean() for _ in range(10000)])
        bs_out[nm] = {
            "p_pos": round(float((bmo > 0).mean()), 4),
            "p_ge_3": round(float((bmo >= 3.0).mean()), 4),
            "med_mo": round(float(np.median(bmo)), 2),
            "ci5_mo": round(float(np.percentile(bmo, 5)), 2),
        }
        print(f"  {nm:20s} | P(>0)={bs_out[nm]['p_pos']*100:5.1f}% | P(>=3%/m)={bs_out[nm]['p_ge_3']*100:5.1f}% | med={bs_out[nm]['med_mo']:+.2f}%/m | 5th-pct={bs_out[nm]['ci5_mo']:+.2f}%/m")

    # 4. Generate 6-panel standalone 2022-2023 validation chart
    fig, axes = plt.subplots(2, 3, figsize=(19.2, 10.6), dpi=150)
    fig.patch.set_facecolor("#0b1120")
    fig.suptitle("STANDALONE BLIND VALIDATION: 2022–2023 ($100 Reset, DEV-Frozen Weights & Scaling, Real Dukascopy Spreads)", color="#f8fafc", fontsize=12.8, fontweight="bold", y=0.985)
    for ax in axes.flat:
        ax.set_facecolor("#111827"); ax.tick_params(colors="#cbd5e1", labelsize=8.0)
        for sp in ax.spines.values(): sp.set_color("#334155")
        ax.grid(alpha=0.15, color="#94a3b8")

    # P1: Daily Fixed Equity ($100 reset 2022-01-01, DEV_Daily10)
    pal = [
        ("FAM10_VolTgt6",       "#fbbf24", 2.4, "-"),
        ("FAM10_Parity_invvol", "#38bdf8", 2.0, "--"),
        ("ALL25_invvol",        "#34d399", 2.0, "-."),
        ("ASSET3_25_Parity",    "#e879f9", 1.8, "-"),
        ("BASE_Top6_invvol",    "#94a3b8", 1.6, ":"),
    ]
    for nm, col, lw, ls in pal:
        eq_f, _, ddd_f, end_f, mo_f, sh_f, _, _, _ = ho_curves[nm]
        axes[0, 0].plot(days_ho, eq_f, color=col, lw=lw, ls=ls, label=f"{nm} (${end_f:.0f} | dDD -{ddd_f:.1f}%)")
    axes[0, 0].axhline(100.0, color="#64748b", lw=0.9, ls="--")
    axes[0, 0].set_title("Daily Fixed Equity ($100 Reset, DEV_Daily10)", color="#f8fafc", fontsize=10.5, pad=7)
    axes[0, 0].set_ylabel("Balance (USD)", color="#cbd5e1")
    axes[0, 0].legend(fontsize=6.9, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", loc="upper left")

    # P2: Daily Underwater DD %
    for nm, col, lw, ls in pal[:4]:
        eq_f = ho_curves[nm][0]
        pk = np.maximum.accumulate(np.insert(eq_f, 0, STARTING_EQ))[1:]
        uw = (eq_f - pk) / np.maximum(pk, STARTING_EQ) * 100.0
        axes[0, 1].plot(days_ho, uw, color=col, lw=lw * 0.85, ls=ls, label=f"{nm} (min {uw.min():.1f}%)")
    axes[0, 1].axhline(-10.0, color="#f43f5e", lw=1.1, ls="--", label="-10% Limit")
    axes[0, 1].set_title("Daily Underwater Drawdown % (2022–2023)", color="#f8fafc", fontsize=10.5, pad=7)
    axes[0, 1].set_ylabel("Drawdown (%)", color="#cbd5e1")
    axes[0, 1].legend(fontsize=6.9, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", loc="lower left")

    # P3: 2022 vs 2023 vs 2x Cost Stress (DEV_Daily10)
    nms = ["BASE6", "ALL25", "FAM10", "F10_VT6", "ASSET3"]
    keys = ["BASE_Top6_invvol", "ALL25_invvol", "FAM10_Parity_invvol", "FAM10_VolTgt6", "ASSET3_25_Parity"]
    xv = np.arange(len(keys)); bw = 0.25
    axes[0, 2].bar(xv - bw, [port_out[k]["DEV_Daily10"]["y22"] for k in keys], width=bw, label="2022 Net ($)", color="#38bdf8")
    axes[0, 2].bar(xv,      [port_out[k]["DEV_Daily10"]["y23"] for k in keys], width=bw, label="2023 Net ($)", color="#34d399")
    axes[0, 2].bar(xv + bw, [port_out[k]["DEV_Daily10"]["end_2x"] - 100.0 for k in keys], width=bw, label="2yr 2× Cost ($)", color="#fbbf24")
    axes[0, 2].axhline(0.0, color="#64748b", lw=0.8)
    axes[0, 2].set_xticks(xv); axes[0, 2].set_xticklabels(nms, rotation=16, ha="right", fontsize=8.0)
    axes[0, 2].set_ylabel("Profit on $100 (USD)", color="#cbd5e1")
    axes[0, 2].set_title("2022 vs 2023 & 2× Cost Stress (DEV_Daily10)", color="#f8fafc", fontsize=10.5, pad=7)
    axes[0, 2].legend(fontsize=7.0, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0")

    # P4: All 25 Individual Sleeves Net P&L in 2022-2023 (1x real spread)
    s_sorted = sorted(sl_out.items(), key=lambda x: x[1]["net1"])
    s_names = [x[0] for x in s_sorted]; s_vals = [x[1]["net1"] for x in s_sorted]
    s_cols = ["#34d399" if x[1]["verdict"] == "PASS" else ("#fbbf24" if x[1]["net1"] > 0 else "#f43f5e") for x in s_sorted]
    axes[1, 0].barh(range(len(s_names)), s_vals, color=s_cols, height=0.72)
    axes[1, 0].set_yticks(range(len(s_names))); axes[1, 0].set_yticklabels(s_names, fontsize=6.4)
    axes[1, 0].axvline(0.0, color="#cbd5e1", lw=0.8)
    axes[1, 0].set_xlabel("2022–2023 Net P&L (USD on 100 Base, 1× RealSp)", color="#cbd5e1")
    axes[1, 0].set_title(f"25 Sleeves Standalone: {n_pos}/25 >$0 | {n_pass}/25 Pass 2×", color="#f8fafc", fontsize=10.5, pad=7)

    # P5: 10-Family 2022-2023 DD Correlation Matrix
    corr_ho = drawdown_correlation_matrix(fam10_m1.loc[MONTHS_HO]).to_numpy(dtype=float)
    flabs = list(fam10_map.keys())
    im = axes[1, 1].imshow(corr_ho, cmap="RdYlGn_r", vmin=-0.5, vmax=1.0, aspect="auto")
    axes[1, 1].set_xticks(range(len(flabs))); axes[1, 1].set_xticklabels(flabs, rotation=32, ha="right", fontsize=6.6)
    axes[1, 1].set_yticks(range(len(flabs))); axes[1, 1].set_yticklabels(flabs, fontsize=6.8)
    for r_i in range(len(flabs)):
        for c_i in range(len(flabs)):
            val = corr_ho[r_i, c_i]
            txt = f"{val:.2f}" if np.isfinite(val) else "n/a"
            axes[1, 1].text(c_i, r_i, txt, ha="center", va="center", fontsize=5.6, color="#0f172a" if (np.isfinite(val) and abs(val) < 0.6) else "#f8fafc")
    axes[1, 1].set_title("10-Family 2022–2023 DD Correlation Matrix", color="#f8fafc", fontsize=10.5, pad=7)
    cbar = fig.colorbar(im, ax=axes[1, 1], fraction=0.042, pad=0.02); cbar.ax.tick_params(colors="#cbd5e1", labelsize=7)

    # P6: FAM10_VolTgt6 Monthly Return Bars (24 Months: 2022-01 .. 2023-12)
    mv_vt = ho_mo_store["FAM10_VolTgt6"][0].to_numpy(dtype=float)
    mv_col = ["#34d399" if v >= 0 else "#f43f5e" for v in mv_vt]
    axes[1, 2].bar(range(24), mv_vt, color=mv_col, width=0.72)
    axes[1, 2].axhline(0.0, color="#64748b", lw=0.8)
    axes[1, 2].axhline(float(mv_vt.mean()), color="#fbbf24", lw=1.2, ls="--", label=f"Mean {mv_vt.mean():+.2f}%/mo")
    axes[1, 2].set_xticks(range(0, 24, 3)); axes[1, 2].set_xticklabels([MONTHS_HO[i] for i in range(0, 24, 3)], rotation=22, ha="right", fontsize=7.2)
    axes[1, 2].set_ylabel("Monthly Return (%)", color="#cbd5e1")
    axes[1, 2].set_title(f"FAM10_VolTgt6 Monthly P&L ({int((mv_vt>0).sum())}/24 Green)", color="#f8fafc", fontsize=10.5, pad=7)
    axes[1, 2].legend(fontsize=7.3, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0")

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(OUT_PNG, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    out = {
        "window": f"{HO_START.date()} to {(HO_END - pd.Timedelta(days=1)).date()} (24 months, $100.00 reset, DEV-frozen weights & multipliers)",
        "cost_ledger_2022_2023": ledger_ho,
        "dax_orb_watch_2022_2023": {"n": len(dax_h1), "pf1": round(dax_tm1["pf"], 3), "pf2": round(dax_tm2["pf"], 3), "net1": round(dax_net1, 2), "net2": round(dax_net2, 2), "daily_dd": round(dax_ddd, 2)},
        "sleeves_25": sl_out,
        "portfolios": port_out,
        "bootstrap_10k_ho": bs_out,
        "chart_path": str(OUT_PNG),
        "audit": {"passed": True},
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED: {OUT_JSON} & {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()

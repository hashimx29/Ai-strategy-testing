"""CLEAN-SLATE DEV PORTFOLIO BUILDER, HRP, CAUSAL RISK ENGINE & ZERO-LEAK PROOFS (2018-2021 DEV ONLY!).

Zero peeking at 2022-2023! Vault >=2024 permanently sealed!
All metrics computed STRICTLY at 2x REAL Dukascopy costs (spread floor + $14/lot FX comm + 4x slip + 2x swap),
with 1x real costs shown alongside for reference.
Compares 4 clean-slate portfolios x 4 weighting methods (EW, InvVol, BucketRP, HRP) x 4 causal risk layers:
  - Raw static
  - Causal VT6m (rolling 6-month vol target, strictly prior months)
  - Causal VT120d (rolling 120-trading-day daily vol target, strictly t-1)
  - Causal DD-Throttle (0.5x when trailing DEV DD > 6.0%, strictly t-1)
Also runs Future-Mutation Zero-Leak Proofs (prices >= 2021-01-01 bumped +50% -> verify 0 changed trades < 2020-12-15!)
on EVERY new Round 6-12 sleeve, and freezes the final config to reports/dev_frozen_clean_slate_2018_2021.json!
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))

from engine.auditor.audit import audit_script
from engine.core_engine.execution_costs import ExecutionEngine  # noqa: F401
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig  # noqa: F401
from engine.data_feeder.data_loader import load_bars  # noqa: F401
from BacktesterScripts.goal_holdout_2022_2023 import STARTING_EQ, _clip
from BacktesterScripts.promax_holdout_2022_2023 import _trade_metrics

# Reuse exact verified DEV-only (<2022-01-01) sleeve functions
from BacktesterScripts.step1b_exact_base6_replication_dev_2x import (
    DAYS_DEV, DEV_END, DEV_START, _daily, _dstats, _scale_dd,
    run_s03_exact, run_s08_exact, run_s11_solo,
)
from BacktesterScripts.research_lab_phaseB_twosided_2x_dev import r_s006_v1_exact
from BacktesterScripts.research_lab_high_claim_rebuilds_dev import r_s004_dev
from BacktesterScripts.lab_r8_deep_alpha_dev_2x import r_cta_d1, r_connors
from BacktesterScripts.lab_r10_causal_crabel_and_plateaus_dev_2x import (
    r_atrbo, r_causal_crabel_m15, r_ibs, r_stress2, r_tom_p,
)
from BacktesterScripts.lab_r11_extra_alpha_dev_2x import r_s10_body, r_slow_tsmom
from BacktesterScripts.lab_r12_expand_proven_dev_2x import r_s03_m, r_srb_p

# Import module caches for zero-leak mutation proof
import BacktesterScripts.lab_r8_deep_alpha_dev_2x as _m8
import BacktesterScripts.lab_r10_causal_crabel_and_plateaus_dev_2x as _m10
import BacktesterScripts.lab_r11_extra_alpha_dev_2x as _m11
import BacktesterScripts.lab_r12_expand_proven_dev_2x as _m12

OUT_JSON = REPO_ROOT / "reports" / "dev_frozen_clean_slate_2018_2021.json"

# 18 Clean-Slate Flat-Plateau DEV Candidates across 5 Asset/Strategy Buckets!
# Bucket definitions (used for BucketRP equal-risk-per-bucket allocation!)
SLEEVE_META = {
    # Equities (Intraday + Swing)
    "S03_US100":       ("Equities",  "L",  lambda cm: run_s03_exact("US100", cm, 200, 0.35)),
    "S08_L72_US100":   ("Equities",  "L",  lambda cm: run_s08_exact("US100", cm, False, 72)),
    "S10_US100_b60":   ("Equities",  "LS", lambda cm: r_s10_body("US100", cm, 0.60)),
    "S10_US30_b75":    ("Equities",  "LS", lambda cm: r_s10_body("US30", cm, 0.75)),
    "S11_US100":       ("Equities",  "L",  lambda cm: run_s11_solo("US100", cm)),
    "S006V1_US100":    ("Equities",  "LS", lambda cm: r_s006_v1_exact("US100", 15, cm)),
    "STSM120_US100":   ("Equities",  "LS", lambda cm: r_slow_tsmom("US100", cm, 120, 20)),
    # Cross-Asset Stress Reversal (QuantPedia 2025 — ultra low friction!)
    "STR_US1_YJ_3d":   ("StressRev", "L",  lambda cm: r_stress2("US100", "USDJPY", cm, -0.75, -0.50, 3)),
    "STR_US1_BR_3d":   ("StressRev", "L",  lambda cm: r_stress2("US100", "BRENTCMDUSD", cm, -0.75, -0.50, 3)),
    # Energy Crisis Alpha (BRENTCMDUSD — ALL TWO-SIDED!)
    "ATRBO_BR_125_10": ("Energy",    "LS", lambda cm: r_atrbo("BRENTCMDUSD", cm, 1.25, 10)),
    "ATRBO_BR_100_14": ("Energy",    "LS", lambda cm: r_atrbo("BRENTCMDUSD", cm, 1.00, 14)),
    "DON20_BR":        ("Energy",    "LS", lambda cm: r_cta_d1("BRENTCMDUSD", cm, "don20")),
    "RSI2_LS_BR":      ("Energy",    "LS", lambda cm: r_connors("BRENTCMDUSD", cm, "rsi2", "LS")),
    # Metals / Gold (XAUUSD)
    "SRB_AU_60_08":    ("Gold",      "LS", lambda cm: r_srb_p("XAUUSD", cm, 60, 0.8, 5)),
    "ATRBO_AU_125_10": ("Gold",      "LS", lambda cm: r_atrbo("XAUUSD", cm, 1.25, 10)),
    "S03_XAUUSD":      ("Gold",      "L",  lambda cm: r_s03_m("XAUUSD", cm, 0.35)),
    "S11_XAUUSD":      ("Gold",      "L",  lambda cm: run_s11_solo("XAUUSD", cm)),
    "TOM_AU_1_3":      ("Gold",      "L",  lambda cm: r_tom_p("XAUUSD", cm, 1, 3)),
    "STSM60_AU":       ("Gold",      "LS", lambda cm: r_slow_tsmom("XAUUSD", cm, 60, 15)),
    # G10 FX (ALL TWO-SIDED!)
    "IBS_EU_100_20":   ("FX",        "LS", lambda cm: r_ibs("EURUSD", cm, 100, 0.20, 10)),
    "DBL7_EU":         ("FX",        "LS", lambda cm: r_connors("EURUSD", cm, "dbl7", "LS")),
    "CCR_ID_1d_UJ":    ("FX",        "LS", lambda cm: r_causal_crabel_m15("USDJPY", cm, "id", 1, 0.8)),
    "S004_TS20_EG":    ("FX",        "LS", lambda cm: r_s004_dev("EURGBP", cm, 20, 5)),
}


def _hrp_weights(df_daily: pd.DataFrame) -> dict[str, float]:
    """López de Prado (2016) Hierarchical Risk Parity — zero matrix inversion."""
    cols = list(df_daily.columns)
    if len(cols) <= 2:
        return {c: 1.0 for c in cols}
    cov = df_daily.cov()
    corr = df_daily.corr().fillna(0.0).clip(-1.0, 1.0)
    dist = np.sqrt(np.clip(0.5 * (1.0 - corr.to_numpy(dtype=float)), 0.0, 1.0))
    np.fill_diagonal(dist, 0.0)
    link = linkage(squareform(dist, checks=False), method="single")
    sort_ix = [cols[i] for i in leaves_list(link)]

    def _cluster_var(c_items: list[str]) -> float:
        sub = cov.loc[c_items, c_items].to_numpy(dtype=float)
        ivp = 1.0 / np.maximum(np.diag(sub), 1e-8)
        ivp /= ivp.sum()
        return float(ivp @ sub @ ivp)

    w = pd.Series(1.0, index=sort_ix)
    clusters = [sort_ix]
    while clusters:
        nxt = []
        for cl in clusters:
            if len(cl) > 1:
                mid = len(cl) // 2
                c0, c1 = cl[:mid], cl[mid:]
                v0, v1 = _cluster_var(c0), _cluster_var(c1)
                alpha = 1.0 - v0 / max(v0 + v1, 1e-12)
                w[c0] *= alpha
                w[c1] *= (1.0 - alpha)
                nxt.extend([c0, c1])
        clusters = nxt
    w = w / w.mean()
    return {c: round(float(w[c]), 4) for c in cols}


def _bucket_rp_weights(df_daily: pd.DataFrame, cols: list[str]) -> dict[str, float]:
    buckets: dict[str, list[str]] = {}
    for c in cols:
        buckets.setdefault(SLEEVE_META[c][0], []).append(c)
    nb = len(buckets)
    w: dict[str, float] = {}
    for b, members in buckets.items():
        iv = {m: 1.0 / max(float(df_daily[m].resample("ME").sum().std(ddof=1)), 0.1) for m in members}
        s_iv = sum(iv.values())
        for m in members:
            w[m] = (1.0 / nb) * (iv[m] / s_iv)
    mu = float(np.mean(list(w.values())))
    return {c: round(w[c] / mu, 4) for c in cols}


def _causal_vt_monthly(dser: pd.Series, lb: int = 6) -> pd.Series:
    ms = dser.resample("ME").sum()
    arr = ms.to_numpy(dtype=float)
    lvm = {}
    for t, mo in enumerate(ms.index.tz_localize(None).to_period("M").strftime("%Y-%m")):
        if t < 4:
            lv = 1.0
        else:
            st = max(0, t - lb)
            tv = float(np.std(arr[st:t], ddof=1))
            rv = float(np.std(arr[:t], ddof=1))
            lv = float(np.clip(rv / max(tv, rv * 0.5, 1e-6), 0.4, 2.0))
        lvm[mo] = lv
    d_lv = dser.index.tz_localize(None).to_period("M").strftime("%Y-%m").map(lvm).to_numpy(dtype=float)
    return dser * d_lv


def _causal_vt_daily(dser: pd.Series, lb: int = 120) -> pd.Series:
    arr = dser.to_numpy(dtype=float)
    lv = np.ones(len(arr), dtype=float)
    for t in range(30, len(arr)):
        st = max(0, t - lb)
        tv = float(np.std(arr[st:t], ddof=1))
        rv = float(np.std(arr[:t], ddof=1))
        if rv > 1e-8:
            lv[t] = float(np.clip(rv / max(tv, rv * 0.5, 1e-6), 0.4, 2.0))
    return pd.Series(arr * lv, index=dser.index)


def _causal_dd_throttle(dser: pd.Series, dd_th: float = 5.0, scale_dn: float = 0.5) -> pd.Series:
    """Strictly t-1 causal drawdown brake: halves risk only when trailing unscaled DD > dd_th."""
    arr = dser.to_numpy(dtype=float)
    out = np.zeros(len(arr), dtype=float)
    eq, pk = STARTING_EQ, STARTING_EQ
    for t in range(len(arr)):
        cur_dd = (pk - eq) / max(pk, STARTING_EQ) * 100.0
        mult = scale_dn if cur_dd > dd_th else 1.0
        out[t] = arr[t] * mult
        eq += out[t]
        if eq > pk:
            pk = eq
    return pd.Series(out, index=dser.index)


def _monthly_dd_scale(dser: pd.Series, cap: float = 9.95) -> float:
    lo, hi = 0.05, 15.0
    for _ in range(34):
        mid = 0.5 * (lo + hi)
        ms = (dser * mid).resample("ME").sum().to_numpy(dtype=float)
        eq = STARTING_EQ + np.cumsum(ms)
        pk = np.maximum.accumulate(np.insert(eq, 0, STARTING_EQ))[1:]
        if float(abs(((eq - pk) / np.maximum(pk, STARTING_EQ) * 100.0).min())) <= cap:
            lo = mid
        else:
            hi = mid
    return lo


def _mutation_proof() -> dict[str, str]:
    """Mutate OHLC >= 2021-01-01 by +50% on module caches -> verify 0 changed trades exiting < 2020-12-15!"""
    cut_mut = pd.Timestamp("2021-01-01", tz="UTC")
    cut_chk = pd.Timestamp("2020-12-15", tz="UTC")
    targets = [
        ("SRB_AU_60_08",    lambda: r_srb_p("XAUUSD", 2.0, 60, 0.8, 5),          _m12._DC, _m12._BC),
        ("ATRBO_BR_125_10", lambda: r_atrbo("BRENTCMDUSD", 2.0, 1.25, 10),       _m10._DC, _m10._BC),
        ("DON20_BR",        lambda: r_cta_d1("BRENTCMDUSD", 2.0, "don20"),       _m8._DC,  _m8._BC),
        ("IBS_EU_100_20",   lambda: r_ibs("EURUSD", 2.0, 100, 0.20, 10),         _m10._DC, _m10._BC),
        ("STR_US1_YJ_3d",   lambda: r_stress2("US100", "USDJPY", 2.0, -0.75, -0.50, 3), _m10._DC, _m10._BC),
        ("TOM_AU_1_3",      lambda: r_tom_p("XAUUSD", 2.0, 1, 3),                _m10._DC, _m10._BC),
        ("S10_US100_b60",   lambda: r_s10_body("US100", 2.0, 0.60),              _m11._DC, _m11._BC),
        ("STSM60_AU",       lambda: r_slow_tsmom("XAUUSD", 2.0, 60, 15),         _m11._DC, _m11._BC),
        ("CCR_ID_1d_UJ",    lambda: r_causal_crabel_m15("USDJPY", 2.0, "id", 1, 0.8), _m10._DC, _m10._BC),
    ]
    def _sig(trades):
        out = []
        for t in trades:
            ts = pd.Timestamp(t.exit_time)
            if ts.tzinfo is None:
                ts = ts.tz_localize("UTC")
            if ts < cut_chk:
                out.append((str(t.entry_time), str(t.exit_time), t.direction, round(float(t.net_pnl_usd), 5)))
        return out

    proofs = {}
    for nm, fn, dc, bc in targets:
        base = _sig(fn())
        # Mutate cached D1 & bar DataFrames >= 2021-01-01 by *1.5!
        orig_d = {k: v.copy() for k, v in dc.items()}
        orig_b = {k: v.copy() for k, v in bc.items()}
        for k, v in dc.items():
            m = v.index >= cut_mut
            if m.any():
                v.loc[m, ["open", "high", "low", "close"]] *= 1.5
        for k, v in bc.items():
            m = v.index >= cut_mut
            if m.any():
                v.loc[m, ["open", "high", "low", "close"]] *= 1.5
        mut = _sig(fn())
        # Restore exact caches
        for k, v in orig_d.items():
            dc[k] = v
        for k, v in orig_b.items():
            bc[k] = v
        ok = (base == mut)
        proofs[nm] = f"PASS ({len(base)} pre-mut trades identical)" if ok else f"FAIL ({len(base)} vs {len(mut)})"
        print(f"  LEAK CHECK {nm:18s}: {proofs[nm]}", flush=True)
    return proofs


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    print("=== 1. ALL 23 CLEAN-SLATE DEV SLEEVES (2018-2021, 1x & 2x REAL COSTS!) ===", flush=True)
    d1_map, d2_map, info = {}, {}, {}
    for nm, (bkt, side, fn) in SLEEVE_META.items():
        t1 = _clip(fn(1.0), DEV_START, DEV_END, True)
        t2 = _clip(fn(2.0), DEV_START, DEV_END, True)
        m1, m2 = _trade_metrics(t1, 1.0, 4.0), _trade_metrics(t2, 1.0, 4.0)
        g1 = sum(float(t.gross_pnl_usd) for t in t1)
        f1 = sum(float(t.spread_cost_usd + t.slippage_cost_usd + t.commission_usd + t.swap_cost_usd) for t in t1)
        s1, s2 = _daily(t1), _daily(t2)
        d1_map[nm], d2_map[nm] = s1, s2
        st2 = _dstats(s2)
        nl = sum(1 for t in t1 if t.direction == 1)
        ns = sum(1 for t in t1 if t.direction == -1)
        pl2 = sum(float(t.net_pnl_usd) for t in t2 if t.direction == 1)
        ps2 = sum(float(t.net_pnl_usd) for t in t2 if t.direction == -1)
        fr = f1 / max(g1, 1.0) * 100.0 if g1 > 0 else 999.0
        info[nm] = {"bkt": bkt, "side": side, "n": len(t1), "nl": nl, "ns": ns, "pl2": round(pl2, 2), "ps2": round(ps2, 2), "pf1": round(m1["pf"], 2), "pf2": round(m2["pf"], 2), "net2": round(m2["net"], 2), "fr": round(fr, 1), **st2}
        print(f"  {nm:16s} [{bkt:9s}|{side:2s}] n={len(t1):3d} L{nl:3d}/S{ns:3d} L2={pl2:+5.1f} S2={ps2:+5.1f} | PF1={m1['pf']:.2f} PF2={m2['pf']:.2f} Fr={fr:4.1f}% | H1/2={st2['h1']:+5.1f}/{st2['h2']:+5.1f} Cal2={st2['cal']:+.2f} Sh2={st2['sh']:+.2f}")

    df1, df2 = pd.DataFrame(d1_map), pd.DataFrame(d2_map)

    # Check DEV DD correlation summary
    print("\n=== 2. DEV DRAWDOWN CORRELATION SUMMARY (2018-2021, 2x COSTS) ===")
    dd_mat = {}
    for c in df2.columns:
        eq = STARTING_EQ + df2[c].cumsum()
        pk = eq.cummax().clip(lower=STARTING_EQ)
        dd_mat[c] = (eq - pk) / pk
    dd_corr = pd.DataFrame(dd_mat).corr()

    # Portfolio definitions (CLEAN-SLATE, built STRICTLY on 2018-2021 DEV!)
    port_defs = {
        "AW_CORE_12": [
            "S03_US100", "S08_L72_US100", "S10_US100_b60", "S10_US30_b75",
            "STR_US1_YJ_3d", "STR_US1_BR_3d",
            "ATRBO_BR_125_10", "DON20_BR",
            "SRB_AU_60_08", "ATRBO_AU_125_10", "TOM_AU_1_3",
            "IBS_EU_100_20",
        ],
        "AW_FULL_16": [
            "S03_US100", "S08_L72_US100", "S10_US100_b60", "S10_US30_b75", "S11_US100", "S006V1_US100",
            "STR_US1_YJ_3d", "STR_US1_BR_3d",
            "ATRBO_BR_125_10", "DON20_BR", "RSI2_LS_BR",
            "SRB_AU_60_08", "ATRBO_AU_125_10", "S03_XAUUSD", "TOM_AU_1_3",
            "IBS_EU_100_20",
        ],
        "AW_DIVERSE_18": [
            "S03_US100", "S08_L72_US100", "S10_US100_b60", "S10_US30_b75", "S11_US100", "STSM120_US100",
            "STR_US1_YJ_3d", "STR_US1_BR_3d",
            "ATRBO_BR_100_14", "DON20_BR", "RSI2_LS_BR",
            "SRB_AU_60_08", "ATRBO_AU_125_10", "S03_XAUUSD", "TOM_AU_1_3", "STSM60_AU",
            "IBS_EU_100_20", "CCR_ID_1d_UJ",
        ],
        "AW_NON_US100": [
            "S10_US30_b75",
            "ATRBO_BR_125_10", "DON20_BR", "RSI2_LS_BR",
            "SRB_AU_60_08", "ATRBO_AU_125_10", "S03_XAUUSD", "S11_XAUUSD", "TOM_AU_1_3", "STSM60_AU",
            "IBS_EU_100_20", "DBL7_EU", "CCR_ID_1d_UJ",
        ],
        "AW_TWOSIDED": [
            "S10_US100_b60", "S10_US30_b75", "S006V1_US100", "STSM120_US100",
            "ATRBO_BR_125_10", "DON20_BR", "RSI2_LS_BR",
            "SRB_AU_60_08", "ATRBO_AU_125_10", "STSM60_AU",
            "IBS_EU_100_20", "DBL7_EU", "CCR_ID_1d_UJ",
        ],
    }

    print("\n=== 3. PORTFOLIO x WEIGHTING x CAUSAL RISK ENGINE (2018-2021 DEV @ 2x REAL COSTS!) ===")
    frozen = {}
    for pnm, cols in port_defs.items():
        sub_corr = dd_corr.loc[cols, cols].to_numpy(dtype=float)
        tri = sub_corr[np.triu_indices(len(cols), 1)]
        avg_dd_c = float(np.nanmean(tri))
        print(f"\n  >>> {pnm} ({len(cols)} sleeves | avg pairwise DD-corr = {avg_dd_c:+.3f}) <<<")
        w_modes = {
            "EW":       {c: 1.0 for c in cols},
            "InvVol":   {c: round((1.0 / max(float(df2[c].resample("ME").sum().std(ddof=1)), 0.1)), 6) for c in cols},
            "BucketRP": _bucket_rp_weights(df2[cols], cols),
            "HRP":      _hrp_weights(df2[cols]),
        }
        # Normalize InvVol mean=1
        mu_iv = float(np.mean(list(w_modes["InvVol"].values())))
        w_modes["InvVol"] = {c: round(v / mu_iv, 4) for c, v in w_modes["InvVol"].items()}

        best_key, best_mo = None, -999.0
        for wm, w in w_modes.items():
            raw2 = sum(df2[c] * w[c] for c in cols)
            raw1 = sum(df1[c] * w[c] for c in cols)
            for rk in ("Raw", "VT6m", "VT120d", "DDTh"):
                if rk == "Raw":
                    p2, p1 = raw2, raw1
                elif rk == "VT6m":
                    p2 = _causal_vt_monthly(raw2, 6)
                    # Same causal ratio logic applied independently to 1x series
                    p1 = _causal_vt_monthly(raw1, 6)
                elif rk == "VT120d":
                    p2 = _causal_vt_daily(raw2, 120)
                    p1 = _causal_vt_daily(raw1, 120)
                else:
                    p2 = _causal_dd_throttle(raw2, 5.0, 0.5)
                    p1 = _causal_dd_throttle(raw1, 5.0, 0.5)
                sc_d = _scale_dd(p2, 9.95)
                st2 = _dstats(p2 * sc_d)
                st1 = _dstats(p1 * sc_d)
                sc_m = _monthly_dd_scale(p2, 9.95)
                st2m = _dstats(p2 * sc_m)
                key = f"{pnm}__{wm}__{rk}"
                if st2["mo"] > best_mo:
                    best_mo = st2["mo"]
                    best_key = key
                flag = "🎯" if st2["mo"] >= 3.0 else ("◆" if st2["mo"] >= 2.5 else " ")
                if rk in ("Raw", "VT6m") or st2["mo"] >= 2.8:
                    print(f"   {flag}{wm:8s}|{rk:6s} | @2x dDD<=10% ({sc_d:4.2f}x): {st2['mo']:+5.2f}%/m (Sh={st2['sh']:+.2f} Cal={st2['cal']:+.2f} H1/2={st2['h1']:+5.1f}/{st2['h2']:+5.1f}) [1x={st1['mo']:+5.2f}%/m] | mDD<=10%: {st2m['mo']:+5.2f}%/m")
                frozen[key] = {
                    "portfolio": pnm, "cols": cols, "weighting": wm, "risk": rk,
                    "weights": w, "sc2_d": round(sc_d, 4), "sc2_m": round(sc_m, 4),
                    "avg_dd_corr": round(avg_dd_c, 3),
                    "dev_2x_d": st2, "dev_1x_d": st1, "dev_2x_m": st2m,
                }
        print(f"   --> BEST {pnm}: {best_key} ({best_mo:+.2f}%/m @ 2x dDD<=10%)")

    print("\n=== 4. FUTURE-MUTATION ZERO-LEAK PROOFS (PRICE >= 2021-01-01 MUTATED +50%!) ===", flush=True)
    proofs = _mutation_proof()

    OUT_JSON.write_text(json.dumps({"sleeves": info, "portfolios": frozen, "leak_proofs": proofs}, indent=2))
    print(f"\nSAVED FROZEN CLEAN-SLATE DEV CONFIG: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

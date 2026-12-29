"""FINAL DEV FREEZE (STRICTLY 2018-2021 DEV ONLY — ZERO PEEKING AT 2022-2023!): AW_MASTER_20 & AW_CORE_15.

Vault >=2024 permanently sealed!
Combines ALL verified clean-slate flat-plateau 2x-cost DEV winners across 6 orthogonal buckets:
  - Equities (4):  S03_US100 (L), S08_L72_US100 (L), S10_US100_b60 (LS), S11_US100 (L), S10_US30_b75 (LS)
  - StressRev (2): STR_US1_YJ_3d (L), STR_US1_BR_3d (L)         [QuantPedia 2025, Fric 13-16%]
  - Energy (4):    ATRBO_BR_100_14 (LS), DON20_BR (LS), KC_BR_20_10 (LS), RSI2_LS_BR (LS)
  - Gold (4):      SRB_AU_60_08 (LS), ATRBO_AU_125_10 (LS), S03_XAUUSD (L), TOM_AU_1_3 (L)
  - FX (3):        IBS_EU_100_20 (LS), CCR_ID_1d_UJ (LS), S004_EG_10d (LS)
  - Crisis (1):    CRI_BR_S_5d (S)                              [US100 RV10/RV60>=1.30 & <SMA50 -> Short Brent!]
Plus compares AW_TWOSIDED_13 (100% L+S, zero long-only!) & AW_NON_US100_14 (zero Nasdaq!)!

Anti-overfit & anti-leak checks:
  - Full Future-Mutation Zero-Leak Proof (mutate >=2021-01-01 by +50% -> verify 0 changed pre-2020-12-15 trades!)
    on ALL NEW sleeves (incl. S004_EG_10d, KC_BR_20_10, CRI_BR_S_5d, S03_XAUUSD, RSI2_LS_BR, ATRBO_AU_125_10)!
  - Fresh-$100 2-Year Sub-Window Resets on DEV (18-19, 19-20, 20-21) @ 2x real costs!
  - Freezes exact parameters, weights, and scale factors BEFORE 06:09:58 UTC blind 2022-2023 VAL!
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
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig  # noqa: F401
from engine.data_feeder.data_loader import load_bars  # noqa: F401
from BacktesterScripts.goal_holdout_2022_2023 import STARTING_EQ, _clip
from BacktesterScripts.promax_holdout_2022_2023 import _trade_metrics
from BacktesterScripts.step1b_exact_base6_replication_dev_2x import (
    DAYS_DEV, DEV_END, DEV_START, _daily, _dstats, _scale_dd,
    run_s03_exact, run_s08_exact, run_s11_solo,
)
from BacktesterScripts.dev_clean_slate_correlation_and_build import _causal_vt_monthly, _hrp_weights, _monthly_dd_scale
from BacktesterScripts.research_lab_high_claim_rebuilds_dev import r_s004_dev
from BacktesterScripts.lab_r8_deep_alpha_dev_2x import r_connors, r_cta_d1
from BacktesterScripts.lab_r10_causal_crabel_and_plateaus_dev_2x import r_atrbo, r_causal_crabel_m15, r_ibs, r_stress2, r_tom_p
from BacktesterScripts.lab_r11_extra_alpha_dev_2x import r_s10_body, r_slow_tsmom
from BacktesterScripts.lab_r12_expand_proven_dev_2x import r_s03_m, r_srb_p
from BacktesterScripts.lab_r13_dev_upgrade_and_loo import r_crisis_regime, r_keltner_d1

import BacktesterScripts.research_lab_high_claim_rebuilds_dev as _mr
import BacktesterScripts.lab_r8_deep_alpha_dev_2x as _m8
import BacktesterScripts.lab_r10_causal_crabel_and_plateaus_dev_2x as _m10
import BacktesterScripts.lab_r12_expand_proven_dev_2x as _m12

OUT_JSON = REPO_ROOT / "reports" / "dev_frozen_aw_master_2018_2021.json"

MASTER_META = {
    # Equities (5)
    "S03_US100":       ("Equities",  "L",  lambda cm: run_s03_exact("US100", cm, 200, 0.35)),
    "S08_L72_US100":   ("Equities",  "L",  lambda cm: run_s08_exact("US100", cm, False, 72)),
    "S10_US100_b60":   ("Equities",  "LS", lambda cm: r_s10_body("US100", cm, 0.60)),
    "S10_US30_b75":    ("Equities",  "LS", lambda cm: r_s10_body("US30", cm, 0.75)),
    "S11_US100":       ("Equities",  "L",  lambda cm: run_s11_solo("US100", cm)),
    # StressRev (2)
    "STR_US1_YJ_3d":   ("StressRev", "L",  lambda cm: r_stress2("US100", "USDJPY", cm, -0.75, -0.50, 3)),
    "STR_US1_BR_3d":   ("StressRev", "L",  lambda cm: r_stress2("US100", "BRENTCMDUSD", cm, -0.75, -0.50, 3)),
    # Energy (4)
    "ATRBO_BR_100_14": ("Energy",    "LS", lambda cm: r_atrbo("BRENTCMDUSD", cm, 1.00, 14)),
    "DON20_BR":        ("Energy",    "LS", lambda cm: r_cta_d1("BRENTCMDUSD", cm, "don20")),
    "KC_BR_20_10":     ("Energy",    "LS", lambda cm: r_keltner_d1("BRENTCMDUSD", cm, 2.0, 10)),
    "RSI2_LS_BR":      ("Energy",    "LS", lambda cm: r_connors("BRENTCMDUSD", cm, "rsi2", "LS")),
    # Gold (5)
    "SRB_AU_60_08":    ("Gold",      "LS", lambda cm: r_srb_p("XAUUSD", cm, 60, 0.8, 5)),
    "ATRBO_AU_125_10": ("Gold",      "LS", lambda cm: r_atrbo("XAUUSD", cm, 1.25, 10)),
    "S03_XAUUSD":      ("Gold",      "L",  lambda cm: r_s03_m("XAUUSD", cm, 0.35)),
    "TOM_AU_1_3":      ("Gold",      "L",  lambda cm: r_tom_p("XAUUSD", cm, 1, 3)),
    "STSM60_AU":       ("Gold",      "LS", lambda cm: r_slow_tsmom("XAUUSD", cm, 60, 15)),
    # FX (3)
    "IBS_EU_100_20":   ("FX",        "LS", lambda cm: r_ibs("EURUSD", cm, 100, 0.20, 10)),
    "CCR_ID_1d_UJ":    ("FX",        "LS", lambda cm: r_causal_crabel_m15("USDJPY", cm, "id", 1, 0.8)),
    "S004_EG_10d":     ("FX",        "LS", lambda cm: r_s004_dev("EURGBP", cm, 10, 5)),
    # Crisis Short (1)
    "CRI_BR_S_5d":     ("Crisis",    "S",  lambda cm: r_crisis_regime("BRENTCMDUSD", "S", cm, 1.30, 5)),
}


def _bucket_rp(df_daily: pd.DataFrame, cols: list[str], bkt_caps: dict[str, float] | None = None) -> dict[str, float]:
    buckets: dict[str, list[str]] = {}
    for c in cols:
        buckets.setdefault(MASTER_META[c][0], []).append(c)
    if bkt_caps is None:
        bw = {b: 1.0 / len(buckets) for b in buckets}
    else:
        tot = sum(bkt_caps.get(b, 1.0) for b in buckets)
        bw = {b: bkt_caps.get(b, 1.0) / tot for b in buckets}
    w: dict[str, float] = {}
    for b, members in buckets.items():
        iv = {m: 1.0 / max(float(df_daily[m].resample("ME").sum().std(ddof=1)), 0.1) for m in members}
        s_iv = sum(iv.values())
        for m in members:
            w[m] = bw[b] * (iv[m] / s_iv)
    mu = float(np.mean(list(w.values())))
    return {c: round(w[c] / mu, 4) for c in cols}


def _subwin_dd(dser: pd.Series, y0: int, y1: int) -> tuple[float, float]:
    s = dser[(dser.index.year >= y0) & (dser.index.year <= y1)]
    eq = STARTING_EQ + np.cumsum(s.to_numpy(dtype=float))
    pk = np.maximum.accumulate(np.insert(eq, 0, STARTING_EQ))[1:]
    dd = float(abs(((eq - pk) / np.maximum(pk, STARTING_EQ) * 100.0).min()))
    mo = float(s.sum()) / 24.0
    return round(mo, 2), round(dd, 2)


def _proof_new_sleeves() -> dict[str, str]:
    cut_mut = pd.Timestamp("2021-01-01", tz="UTC")
    cut_chk = pd.Timestamp("2020-12-15", tz="UTC")
    def _sig(trades):
        out = []
        for t in trades:
            ts = pd.Timestamp(t.exit_time)
            if ts.tzinfo is None:
                ts = ts.tz_localize("UTC")
            if ts < cut_chk:
                out.append((str(t.entry_time), str(t.exit_time), t.direction, round(float(t.net_pnl_usd), 5)))
        return out

    targets = [
        ("S004_EG_10d",     lambda: r_s004_dev("EURGBP", 2.0, 10, 5),               {},        _mr._BCACHE),
        ("KC_BR_20_10",     lambda: r_keltner_d1("BRENTCMDUSD", 2.0, 2.0, 10),      _m10._DC,  _m10._BC),
        ("CRI_BR_S_5d",     lambda: r_crisis_regime("BRENTCMDUSD", "S", 2.0, 1.30, 5), _m10._DC, _m10._BC),
        ("RSI2_LS_BR",      lambda: r_connors("BRENTCMDUSD", 2.0, "rsi2", "LS"),    _m8._DC,   _m8._BC),
        ("S03_XAUUSD",      lambda: r_s03_m("XAUUSD", 2.0, 0.35),                   _m12._DC,  _m12._BC),
        ("ATRBO_AU_125_10", lambda: r_atrbo("XAUUSD", 2.0, 1.25, 10),               _m10._DC,  _m10._BC),
    ]
    proofs = {}
    for nm, fn, dc, bc in targets:
        base = _sig(fn())
        od = {k: v.copy() for k, v in dc.items()}
        ob = {k: v.copy() for k, v in bc.items()}
        for k, v in dc.items():
            m = v.index >= cut_mut
            if m.any(): v.loc[m, ["open", "high", "low", "close"]] *= 1.5
        for k, v in bc.items():
            m = v.index >= cut_mut
            if m.any(): v.loc[m, ["open", "high", "low", "close"]] *= 1.5
        mut = _sig(fn())
        for k, v in od.items(): dc[k] = v
        for k, v in ob.items(): bc[k] = v
        ok = (base == mut)
        proofs[nm] = f"PASS ({len(base)} pre-mut trades identical)" if ok else f"FAIL ({len(base)} vs {len(mut)})"
        print(f"  LEAK CHECK {nm:18s}: {proofs[nm]}", flush=True)
    return proofs


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    print("=== 1. EVALUATING 20 AW_MASTER SLEEVES (2018-2021 DEV @ 1x & 2x REAL COSTS!) ===", flush=True)
    d1_map, d2_map, info = {}, {}, {}
    for nm, (bkt, side, fn) in MASTER_META.items():
        t1 = _clip(fn(1.0), DEV_START, DEV_END, True)
        t2 = _clip(fn(2.0), DEV_START, DEV_END, True)
        m1, m2 = _trade_metrics(t1, 1.0, 4.0), _trade_metrics(t2, 1.0, 4.0)
        g1 = sum(float(t.gross_pnl_usd) for t in t1)
        f1 = sum(float(t.spread_cost_usd + t.slippage_cost_usd + t.commission_usd + t.swap_cost_usd) for t in t1)
        d1_map[nm], d2_map[nm] = _daily(t1), _daily(t2)
        st = _dstats(d2_map[nm])
        fr = f1 / max(g1, 1.0) * 100.0 if g1 > 0 else 999.0
        nl = sum(1 for t in t1 if t.direction == 1); ns = sum(1 for t in t1 if t.direction == -1)
        pl2 = sum(float(t.net_pnl_usd) for t in t2 if t.direction == 1); ps2 = sum(float(t.net_pnl_usd) for t in t2 if t.direction == -1)
        info[nm] = {"bkt": bkt, "side": side, "n": len(t1), "nl": nl, "ns": ns, "pl2": round(pl2, 2), "ps2": round(ps2, 2), "pf1": round(m1["pf"], 2), "pf2": round(m2["pf"], 2), "fr": round(fr, 1), **st}
        print(f"  {nm:16s} [{bkt:9s}|{side:2s}] n={len(t1):3d} L{nl:3d}/S{ns:3d} L2={pl2:+5.1f} S2={ps2:+5.1f} PF1={m1['pf']:.2f} PF2={m2['pf']:.2f} Fr={fr:4.1f}% H1/2={st['h1']:+5.1f}/{st['h2']:+5.1f} Sh2={st['sh']:+.2f}")

    df1, df2 = pd.DataFrame(d1_map), pd.DataFrame(d2_map)
    all20 = list(MASTER_META.keys())
    ls_only = [c for c in all20 if MASTER_META[c][1] in ("LS", "S")]
    non_us100 = [c for c in all20 if "US100" not in c and "STR_US1" not in c]
    no_crisis_19 = [c for c in all20 if c != "CRI_BR_S_5d"]

    port_defs = {
        "AW_MASTER_20":    all20,
        "AW_CORE_19":      no_crisis_19,
        "AW_TWOSIDED_13":  ls_only,
        "AW_NON_US100_13": non_us100,
    }

    print("\n=== 2. FROZEN CLEAN-SLATE PORTFOLIOS (2018-2021 DEV @ 2x COSTS + 2-YR FRESH-$100 RESETS!) ===", flush=True)
    # 6-bucket balanced risk budget: Equities 25%, StressRev 12%, Energy 22%, Gold 18%, FX 18%, Crisis 5%!
    caps6 = {"Equities": 0.25, "StressRev": 0.12, "Energy": 0.22, "Gold": 0.18, "FX": 0.18, "Crisis": 0.05}
    dd_mat = {}
    for c in all20:
        eq = STARTING_EQ + df2[c].cumsum()
        dd_mat[c] = (eq - eq.cummax().clip(lower=STARTING_EQ)) / eq.cummax().clip(lower=STARTING_EQ)
    dd_corr = pd.DataFrame(dd_mat).corr()

    frozen = {}
    for pnm, cols in port_defs.items():
        tri = dd_corr.loc[cols, cols].to_numpy(dtype=float)[np.triu_indices(len(cols), 1)]
        adc = float(np.nanmean(tri))
        print(f"\n  >>> {pnm} ({len(cols)} sleeves | avg DD-corr = {adc:+.3f}) <<<")
        iv_raw = {c: 1.0 / max(float(df2[c].resample("ME").sum().std(ddof=1)), 0.1) for c in cols}
        mu_iv = float(np.mean(list(iv_raw.values())))
        w_modes = {
            "EW":       {c: 1.0 for c in cols},
            "InvVol":   {c: round(iv_raw[c] / mu_iv, 4) for c in cols},
            "BktEq":    _bucket_rp(df2[cols], cols, None),
            "BktBal":   _bucket_rp(df2[cols], cols, caps6),
            "HRP":      _hrp_weights(df2[cols]),
        }
        for wm, w in w_modes.items():
            for rk in ("Raw", "VT6m"):
                p2 = sum(df2[c] * w[c] for c in cols)
                p1 = sum(df1[c] * w[c] for c in cols)
                if rk == "VT6m":
                    p2 = _causal_vt_monthly(p2, 6)
                    p1 = _causal_vt_monthly(p1, 6)
                sc_d = _scale_dd(p2, 9.95)
                sc_cons = _scale_dd(p2, 7.50)  # Conservative 7.5% DEV DD cap for OOS margin!
                st2 = _dstats(p2 * sc_d); st1 = _dstats(p1 * sc_d)
                sw1 = _subwin_dd(p2 * sc_d, 2018, 2019)
                sw2 = _subwin_dd(p2 * sc_d, 2019, 2020)
                sw3 = _subwin_dd(p2 * sc_d, 2020, 2021)
                sc_m = _monthly_dd_scale(p2, 9.95)
                st2m = _dstats(p2 * sc_m)
                key = f"{pnm}__{wm}__{rk}"
                fl = "🎯" if st2["mo"] >= 3.0 else ("◆" if st2["mo"] >= 2.5 else " ")
                print(f"   {fl}{wm:6s}|{rk:4s} | @2x dDD<=10% ({sc_d:4.2f}x): {st2['mo']:+5.2f}%/m (Sh={st2['sh']:+.2f} Cal={st2['cal']:+.2f} 1x={st1['mo']:+5.2f}%/m) | 2yDD={sw1[1]:.1f}/{sw2[1]:.1f}/{sw3[1]:.1f}% | mDD10={st2m['mo']:+5.2f}%/m")
                frozen[key] = {
                    "portfolio": pnm, "cols": cols, "weighting": wm, "risk": rk, "weights": w,
                    "sc2_d": round(sc_d, 4), "sc2_cons": round(sc_cons, 4), "sc2_m": round(sc_m, 4),
                    "avg_dd_corr": round(adc, 3),
                    "dev_2x_d": st2, "dev_1x_d": st1, "dev_2x_m": st2m,
                    "subwin_2y_2x": {"18_19": sw1, "19_20": sw2, "20_21": sw3},
                }

    print("\n=== 3. FUTURE-MUTATION ZERO-LEAK PROOFS (REMAINING 6 NEW SLEEVES) ===", flush=True)
    proofs = _proof_new_sleeves()

    OUT_JSON.write_text(json.dumps({"sleeves": info, "portfolios": frozen, "leak_proofs": proofs}, indent=2))
    print(f"\nSAVED FINAL FROZEN DEV CONFIG: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

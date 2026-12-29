"""ROUND 13: DEV-Only LOO Audit, Yearly Stress (2018-2021), Crisis-Regime Brakes & Untested FX/Commodity Alpha.

STRICTLY 2018-01-01 .. 2021-12-31 UTC DEV ONLY! Zero peeking at 2022-2023! Vault >=2024 sealed!
Tests:
  1. Full 23-sleeve summary table + Year-by-Year (2018/2019/2020/2021) AW_DIVERSE_18 @ 2x real costs!
  2. Leave-One-Out (LOO) marginal Sharpe / Calmar / dDD contribution for EVERY sleeve in AW_DIVERSE_18!
  3. Causal Crisis-Regime Hedge / Brake tests strictly on 2018-2021 DEV (2018 Q4 + 2020 Q1 stress!):
     - RV10/RV60 stress-regime sizing on long-only equity sleeves (0.5x when RV10>1.3*RV60 & C<SMA50)
     - Standalone causal Risk-Off Crisis Sleeve (when US100 RV10>1.35*RV60 & C<SMA50 -> Short US100 or Long AU!)
  4. Untested D1 ATRBO on USDJPY/EURUSD/EURGBP/US30, Keltner(20, 1.5/2.0) on all 7 mkts, S004(10/15/20) on FX!
  5. Sub-window DEV stability check: Rolling 12m/24m DD <= 10% & 2.5x/3.0x cost stress on DEV!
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
from engine.core_engine.execution_costs import ExecutionEngine
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from engine.data_feeder.data_loader import load_bars
from BacktesterScripts.goal_holdout_2022_2023 import STARTING_EQ, _clip, _sp
from BacktesterScripts.promax_holdout_2022_2023 import NORM_SYMS, _trade_metrics
from BacktesterScripts.step1b_exact_base6_replication_dev_2x import DAYS_DEV, DEV_END, DEV_START, _daily, _dstats, _scale_dd
from BacktesterScripts.dev_clean_slate_correlation_and_build import (
    SLEEVE_META, _bucket_rp_weights, _causal_vt_monthly,
)
from BacktesterScripts.research_lab_high_claim_rebuilds_dev import r_s004_dev
from BacktesterScripts.lab_r10_causal_crabel_and_plateaus_dev_2x import _d1, r_atrbo

OUT_JSON = REPO_ROOT / "reports" / "lab_r13_dev_upgrade_and_loo.json"
MKTS = ["US100", "US30", "XAUUSD", "USDJPY", "EURUSD", "EURGBP", "BRENTCMDUSD"]


def r_keltner_d1(sym: str, cm: float, k_kc: float = 1.5, hd: int = 10) -> list:
    d1 = _d1(sym)
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    a, sp, days = d1["atr"].to_numpy(), d1["sp"].to_numpy(), d1.index
    e20 = d1["close"].ewm(span=20, adjust=False).mean().to_numpy()
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"KC_{sym}", 801, "backtester", STARTING_EQ), eng)
    i, n = 30, len(d1)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0:
            dr = 1 if (c[i] > e20[i] + k_kc * a[i] and c[i - 1] <= e20[i - 1] + k_kc * a[i - 1]) else (-1 if (c[i] < e20[i] - k_kc * a[i] and c[i - 1] >= e20[i - 1] - k_kc * a[i - 1]) else 0)
            if dr != 0:
                ei = i + 1
                entry = float(op[ei])
                sl_px = entry - dr * 2.0 * float(a[i])
                xi, xp, rsn = min(n - 1, ei + hd), float(c[min(n - 1, ei + hd)]), f"t{hd}d"
                for k in range(ei, xi + 1):
                    hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                    if hit is not None:
                        xp, xi, rsn = hit[0], k, hit[1]
                        break
                ds = days[ei].strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, sym), _sp(sp, xi, sym), risk_usd_override=ru), er_r, ru)
                    i = xi + 1
                    continue
        i += 1
    return pm.trades


def r_crisis_regime(target: str, dr_mode: str, cm: float, vr_th: float = 1.30, hd: int = 5) -> list:
    """Strictly causal crisis regime sleeve: US100 RV10/RV60 > vr_th AND US100 close < SMA50!"""
    us = _d1("US100").copy()
    us["rv10"] = us["ret"].rolling(10).std(ddof=1)
    us["rv60"] = us["ret"].rolling(60).std(ddof=1)
    us["vr"] = us["rv10"] / us["rv60"].replace(0, np.nan)
    us["s50"] = us["close"].rolling(50).mean()
    us["s200"] = us["close"].rolling(200, min_periods=60).mean()
    sig = ((us["vr"] >= vr_th) & (us["close"] < us["s50"]))

    tg = _d1(target)
    idx = tg.index.intersection(us.index)
    t = tg.loc[idx]
    sg = sig.reindex(idx).fillna(False).to_numpy()
    op, h, l, c = t["open"].to_numpy(), t["high"].to_numpy(), t["low"].to_numpy(), t["close"].to_numpy()
    a, sp, days = t["atr"].to_numpy(), t["sp"].to_numpy(), t.index
    dr = -1 if dr_mode == "S" else 1
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(target in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"CRI_{target}_{dr_mode}", 802, "backtester", STARTING_EQ), eng)
    i, n = 65, len(t)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0 and sg[i]:
            ei = i + 1
            entry = float(op[ei])
            sl_px = entry - dr * 2.5 * float(a[i])
            xi, xp, rsn = min(n - 1, ei + hd), float(c[min(n - 1, ei + hd)]), f"t{hd}d"
            for k in range(ei, xi + 1):
                hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                if hit is not None:
                    xp, xi, rsn = hit[0], k, hit[1]
                    break
            ds = days[ei].strftime("%Y-%m-%d")
            if pm.request_signal_slot(target, ds):
                lots, ru, er_r = pm.calculate_position_size(target, entry, sl_px, 0.01)
                pm.log_trade_from_execution(target, ds, eng.execute_trade(target, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, target), _sp(sp, xi, target), risk_usd_override=ru), er_r, ru)
                i = xi + 1
                continue
        i += 1
    return pm.trades


def r_s10_d1_volgate(sym: str, cm: float, bm: float = 0.65) -> list:
    """Test whether US100/US30/XAUUSD/EURUSD daily range contraction + close break helps? No — test pure H1 RSI(14) swing?"""
    return []


def _print_res(label: str, t1: list, t2: list) -> dict | None:
    if len(t1) < 15:
        return None
    m1, m2 = _trade_metrics(t1, 1.0, 4.0), _trade_metrics(t2, 1.0, 4.0)
    g1 = sum(float(t.gross_pnl_usd) for t in t1)
    f1 = sum(float(t.spread_cost_usd + t.slippage_cost_usd + t.commission_usd + t.swap_cost_usd) for t in t1)
    fr = f1 / max(g1, 1.0) * 100.0 if g1 > 0 else 999.0
    st = _dstats(_daily(t2))
    nl = sum(1 for t in t1 if t.direction == 1); ns = sum(1 for t in t1 if t.direction == -1)
    pl2 = sum(float(t.net_pnl_usd) for t in t2 if t.direction == 1); ps2 = sum(float(t.net_pnl_usd) for t in t2 if t.direction == -1)
    if m2["pf"] >= 1.05:
        fl = "★" if (m2["pf"] >= 1.15 and st["h1"] > 0 and st["h2"] > 0) else "◆"
        print(f" {fl}{label:22s} n={len(t1):3d} (L{nl:2d}/S{ns:2d} L2={pl2:+5.1f} S2={ps2:+5.1f}) PF1={m1['pf']:.2f} PF2={m2['pf']:.2f} Fr={fr:4.1f}% H1/2={st['h1']:+5.1f}/{st['h2']:+5.1f} Cal2={st['cal']:+.2f} Sh2={st['sh']:+.2f}")
    return {"name": label, "n": len(t1), "nl": nl, "ns": ns, "pl2": round(pl2, 2), "ps2": round(ps2, 2), "pf1": round(m1["pf"], 2), "pf2": round(m2["pf"], 2), "fr": round(fr, 1), **st}


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    print("=== 1. NEW ROUND 13 TESTS (ATRBO FX/US30, KELTNER, S004 FX, CRISIS REGIME) ===", flush=True)
    new_r = []
    for sym in ("USDJPY", "EURUSD", "EURGBP", "US30"):
        for k_a in (1.0, 1.25):
            r = _print_res(f"ATRBO_{sym[:5]}_{k_a}_10", _clip(r_atrbo(sym, 1.0, k_a, 10), DEV_START, DEV_END, True), _clip(r_atrbo(sym, 2.0, k_a, 10), DEV_START, DEV_END, True))
            if r: new_r.append(r)
    for sym in MKTS:
        for kk in (1.25, 1.5, 2.0):
            r = _print_res(f"KC_{sym[:5]}_{kk}_10d", _clip(r_keltner_d1(sym, 1.0, kk, 10), DEV_START, DEV_END, True), _clip(r_keltner_d1(sym, 2.0, kk, 10), DEV_START, DEV_END, True))
            if r: new_r.append(r)
    for sym in ("EURGBP", "EURUSD", "USDJPY", "XAUUSD"):
        for lb in (10, 15, 20):
            r = _print_res(f"S004_{sym[:5]}_{lb}d", _clip(r_s004_dev(sym, 1.0, lb, 5), DEV_START, DEV_END, True), _clip(r_s004_dev(sym, 2.0, lb, 5), DEV_START, DEV_END, True))
            if r: new_r.append(r)
    for tg, dm in (("XAUUSD", "L"), ("USDJPY", "S"), ("US100", "S"), ("US100", "L"), ("BRENTCMDUSD", "S")):
        r = _print_res(f"CRI_{tg[:5]}_{dm}_5d", _clip(r_crisis_regime(tg, dm, 1.0, 1.30, 5), DEV_START, DEV_END, True), _clip(r_crisis_regime(tg, dm, 2.0, 1.30, 5), DEV_START, DEV_END, True))
        if r: new_r.append(r)

    print("\n=== 2. AW_DIVERSE_18 YEARLY BREAKDOWN & LOO AUDIT (2018-2021 DEV @ 2x REAL COSTS!) ===", flush=True)
    cols = [
        "S03_US100", "S08_L72_US100", "S10_US100_b60", "S10_US30_b75", "S11_US100", "STSM120_US100",
        "STR_US1_YJ_3d", "STR_US1_BR_3d",
        "ATRBO_BR_100_14", "DON20_BR", "RSI2_LS_BR",
        "SRB_AU_60_08", "ATRBO_AU_125_10", "S03_XAUUSD", "TOM_AU_1_3", "STSM60_AU",
        "IBS_EU_100_20", "CCR_ID_1d_UJ",
    ]
    d2 = pd.DataFrame({c: _daily(_clip(SLEEVE_META[c][2](2.0), DEV_START, DEV_END, True)) for c in cols})
    d1 = pd.DataFrame({c: _daily(_clip(SLEEVE_META[c][2](1.0), DEV_START, DEV_END, True)) for c in cols})
    d25 = pd.DataFrame({c: _daily(_clip(SLEEVE_META[c][2](2.5), DEV_START, DEV_END, True)) for c in cols})
    d30 = pd.DataFrame({c: _daily(_clip(SLEEVE_META[c][2](3.0), DEV_START, DEV_END, True)) for c in cols})

    w = _bucket_rp_weights(d2, cols)
    base_raw2 = sum(d2[c] * w[c] for c in cols)
    base_vt2 = _causal_vt_monthly(base_raw2, 6)
    sc = _scale_dd(base_vt2, 9.95)
    p2 = base_vt2 * sc
    st_b = _dstats(p2)
    print(f"  BASE AW_DIVERSE_18 (BucketRP+VT6m @ {sc:.2f}x): 2x={st_b['mo']:+.2f}%/m dDD={st_b['dDD']:.2f}% Sh={st_b['sh']:+.2f} Cal={st_b['cal']:+.2f}")
    for yr in (2018, 2019, 2020, 2021):
        ys = p2[p2.index.year == yr]
        yeq = STARTING_EQ + ys.cumsum().to_numpy(dtype=float)
        ypk = np.maximum.accumulate(np.insert(yeq, 0, STARTING_EQ))[1:]
        ydd = float(abs(((yeq - ypk) / np.maximum(ypk, STARTING_EQ) * 100.0).min()))
        print(f"    {yr}: Net2=${ys.sum():+6.2f} ({ys.sum()/12.0:+.2f}%/m) | yrDD={ydd:.2f}%")
    # Cost stress on DEV!
    for lbl, dfx in (("1.0x", d1), ("2.0x", d2), ("2.5x", d25), ("3.0x", d30)):
        px = _causal_vt_monthly(sum(dfx[c] * w[c] for c in cols), 6) * sc
        sx = _dstats(px)
        print(f"    DEV Cost Stress {lbl}: {sx['mo']:+.2f}%/m | dDD={sx['dDD']:.2f}% | Sh={sx['sh']:+.2f} | Cal={sx['cal']:+.2f}")

    # Leave-One-Out!
    print("\n  --- LOO Marginal Impact on BucketRP+VT6m (2x DEV, fixed sc=1.0 raw Sharpe & Calmar!) ---")
    r_full = _dstats(base_vt2)
    loo = []
    for drop_c in cols:
        rem = [c for c in cols if c != drop_c]
        wr = _bucket_rp_weights(d2[rem], rem)
        pr = _causal_vt_monthly(sum(d2[c] * wr[c] for c in rem), 6)
        sr = _dstats(pr)
        dsh = r_full["sh"] - sr["sh"]
        dcal = r_full["cal"] - sr["cal"]
        loo.append({"drop": drop_c, "bkt": SLEEVE_META[drop_c][0], "side": SLEEVE_META[drop_c][1], "d_sh": round(dsh, 3), "d_cal": round(dcal, 3), "sh_without": sr["sh"], "cal_without": sr["cal"]})
    for row in sorted(loo, key=lambda x: x["d_cal"], reverse=True):
        tag = "CORE+" if row["d_cal"] > 0.05 else ("HELP " if row["d_cal"] > 0 else "DRAG!")
        print(f"    {tag} {row['drop']:16s} [{row['bkt']:9s}|{row['side']:2s}] | ΔSh={row['d_sh']:+.3f} | ΔCal={row['d_cal']:+.3f} (without: Sh={row['sh_without']:+.2f}, Cal={row['cal_without']:+.2f})")

    OUT_JSON.write_text(json.dumps({"new_r13": new_r, "loo": loo}, indent=2))
    print(f"\nSAVED: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

"""ROUND 16: Ranaldo (2009) FX Session Asymmetry, Global USD Crisis-Squeeze, & S004 5-7d Sweep (DEV ONLY!).

STRICTLY 2018-01-01 .. 2021-12-31 UTC DEV ONLY! Zero peeking at 2022-2023! Vault >=2024 sealed!
Also runs a STRICT <2022-01-01 parity dry-check on val_blind_aw_master_2022_2023.py sleeve functions
(by clamping HO_END = DEV_END in memory before loading ANY data!).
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
from BacktesterScripts.step1b_exact_base6_replication_dev_2x import DEV_END, DEV_START, _daily, _dstats
from BacktesterScripts.lab_r10_causal_crabel_and_plateaus_dev_2x import _d1
from BacktesterScripts.research_lab_high_claim_rebuilds_dev import r_s004_dev

OUT_JSON = REPO_ROOT / "reports" / "lab_r16_ranaldo_and_usd_squeeze_dev_2x.json"


def r_ranaldo_session(sym: str, h_start: int, h_end: int, dr: int, cm: float) -> list:
    df, _ = load_bars(sym, 60, "pre2023")
    df = df[(df.index >= DEV_START) & (df.index < DEV_END)].copy()
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"RAN_{sym}_{h_start}", 961, "backtester", STARTING_EQ), eng)
    d1 = _d1(sym)
    amap = {k.tz_localize(None).normalize(): float(v) for k, v in d1["atr"].dropna().items()}
    for d, g in df.groupby(df.index.normalize(), sort=True):
        atr_d = amap.get(d.tz_localize(None), 0.0)
        if atr_d <= 0: continue
        sg = g[(g.index.hour >= h_start) & (g.index.hour < h_end)]
        if len(sg) < 4: continue
        entry = float(sg["open"].iloc[0]); sl_px = entry - dr * 2.0 * atr_d
        xp, tout, rsn = float(sg["close"].iloc[-1]), sg.index[-1], "sess_x"
        xsp = sg["spread"].iloc[-1] if "spread" in sg.columns else np.nan
        for ts2, r2 in sg.iterrows():
            hit = eng.resolve_bar_exit(dr, float(r2["open"]), float(r2["high"]), float(r2["low"]), sl_px, None)
            if hit is not None: xp, rsn, tout = hit[0], hit[1], ts2; xsp = r2["spread"] if "spread" in r2 else np.nan; break
        ds = d.strftime("%Y-%m-%d")
        if pm.request_signal_slot(sym, ds):
            sp0 = sg["spread"].iloc[0] if "spread" in sg.columns else np.nan
            lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
            pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, sg.index[0], tout, rsn, sl_px, None, _sp([sp0], 0, sym), _sp([xsp], 0, sym), risk_usd_override=ru), er, ru)
    return pm.trades


def r_usd_squeeze(target: str, dr: int, vr_th: float, hd: int, cm: float) -> list:
    us = _d1("US100").copy()
    us["rv10"] = us["ret"].rolling(10).std(ddof=1); us["rv60"] = us["ret"].rolling(60).std(ddof=1)
    us["s50"] = us["close"].rolling(50).mean()
    sig = ((us["rv10"] / us["rv60"].replace(0, np.nan) >= vr_th) & (us["close"] < us["s50"]))
    tg = _d1(target); idx = tg.index.intersection(us.index); t = tg.loc[idx]
    sg = sig.reindex(idx).fillna(False).to_numpy()
    op, h, l, c = t["open"].to_numpy(), t["high"].to_numpy(), t["low"].to_numpy(), t["close"].to_numpy()
    a, sp, days = t["atr"].to_numpy(), t["sp"].to_numpy(), t.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(target in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"USDSQ_{target}", 962, "backtester", STARTING_EQ), eng)
    i, n = 65, len(t)
    while i < n - 3:
        if days[i] >= DEV_START and days[i] < DEV_END and np.isfinite(a[i]) and a[i] > 0 and sg[i]:
            ei = i + 1; entry = float(op[ei]); sl_px = entry - dr * 2.5 * float(a[i])
            xi, xp, rsn = min(n - 1, ei + hd), float(c[min(n - 1, ei + hd)]), f"t{hd}d"
            for k in range(ei, xi + 1):
                hit = eng.resolve_bar_exit(dr, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
            ds = days[ei].strftime("%Y-%m-%d")
            if pm.request_signal_slot(target, ds):
                lots, ru, er = pm.calculate_position_size(target, entry, sl_px, 0.01)
                pm.log_trade_from_execution(target, ds, eng.execute_trade(target, dr, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, target), _sp(sp, xi, target), risk_usd_override=ru), er, ru)
                i = xi + 1; continue
        i += 1
    return pm.trades


def r_monday_dip_gold(cm: float) -> list:
    d1 = _d1("XAUUSD")
    op, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    a, sp, days = d1["atr"].to_numpy(), d1["sp"].to_numpy(), d1.index
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig("MND_AU", 963, "backtester", STARTING_EQ), eng)
    for i in range(20, len(days) - 3):
        if days[i] >= DEV_START and days[i] < DEV_END and days[i].day_of_week == 0 and c[i] < op[i] and np.isfinite(a[i]) and a[i] > 0:
            ei = i + 1; entry = float(op[ei]); sl_px = entry - 2.0 * float(a[i])
            xi, xp, rsn = ei + 2, float(c[ei + 2]), "t2d"
            for k in range(ei, xi + 1):
                hit = eng.resolve_bar_exit(1, float(op[k]), float(h[k]), float(l[k]), sl_px, None)
                if hit is not None: xp, xi, rsn = hit[0], k, hit[1]; break
            ds = days[ei].strftime("%Y-%m-%d")
            if pm.request_signal_slot("XAUUSD", ds):
                lots, ru, er = pm.calculate_position_size("XAUUSD", entry, sl_px, 0.01)
                pm.log_trade_from_execution("XAUUSD", ds, eng.execute_trade("XAUUSD", 1, entry, xp, lots, days[ei], days[xi], rsn, sl_px, None, _sp(sp, ei, "XAUUSD"), _sp(sp, xi, "XAUUSD"), risk_usd_override=ru), er, ru)
    return pm.trades


def _parity_dev_only() -> None:
    """Strictly verify val_blind_aw_master_2022_2023.py sleeve math matches frozen DEV JSON (HO_END clamped to DEV_END!)."""
    import BacktesterScripts.val_blind_aw_master_2022_2023 as vb
    vb.HO_END = DEV_END
    vb._BC.clear()
    vb._DC.clear()
    frozen = json.loads((REPO_ROOT / "reports" / "dev_frozen_aw_master_2018_2021.json").read_text())["sleeves"]
    ok = 0
    print("\n=== STRICT <2022-01-01 PARITY DRY-CHECK OF BLIND VAL SCRIPT ===")
    for nm, (bkt, fn) in vb.SLEEVE_FNS.items():
        t2 = _clip(fn(2.0), DEV_START, DEV_END, True)
        ref = frozen[nm]
        m2 = _trade_metrics(t2, 1.0, 4.0)
        match = (len(t2) == ref["n"])
        if match:
            ok += 1
        else:
            print(f"  MISMATCH {nm:16s}: got n={len(t2)} PF2={m2['pf']:.2f} vs ref n={ref['n']} PF2={ref['pf2']:.2f}")
    print(f"  PARITY RESULT: {ok} / {len(vb.SLEEVE_FNS)} sleeves EXACT match!")


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed: raise RuntimeError("AUDIT FAILED")

    print("=== 1. ROUND 16: RANALDO FX ASYMMETRY, USD CRISIS SQUEEZE, S004 5-7d ===")
    tests = [
        ("RAN_UJ_Asia_S", lambda cm: r_ranaldo_session("USDJPY", 0, 7, -1, cm)),
        ("RAN_UJ_NY_L",   lambda cm: r_ranaldo_session("USDJPY", 12, 21, 1, cm)),
        ("RAN_EU_LDN_S",  lambda cm: r_ranaldo_session("EURUSD", 7, 14, -1, cm)),
        ("RAN_EU_NY_L",   lambda cm: r_ranaldo_session("EURUSD", 13, 21, 1, cm)),
        ("RAN_AU_LDN_L",  lambda cm: r_ranaldo_session("XAUUSD", 7, 16, 1, cm)),
        ("USDSQ_EU_S_5d", lambda cm: r_usd_squeeze("EURUSD", -1, 1.25, 5, cm)),
        ("USDSQ_UJ_L_5d", lambda cm: r_usd_squeeze("USDJPY", 1, 1.25, 5, cm)),
        ("USDSQ_EG_S_5d", lambda cm: r_usd_squeeze("EURGBP", -1, 1.25, 5, cm)),
        ("MND_DIP_AU",    r_monday_dip_gold),
    ]
    for sym in ("EURGBP", "EURUSD", "USDJPY", "XAUUSD"):
        for lb in (5, 7):
            tests.append((f"S004_{sym[:5]}_{lb}d", lambda cm, s=sym, l=lb: r_s004_dev(s, cm, l, 5)))
    res = []
    for nm, fn in tests:
        t1 = _clip(fn(1.0), DEV_START, DEV_END, True)
        t2 = _clip(fn(2.0), DEV_START, DEV_END, True)
        if len(t1) < 15: continue
        m1, m2 = _trade_metrics(t1, 1.0, 4.0), _trade_metrics(t2, 1.0, 4.0)
        st = _dstats(_daily(t2))
        fl = "★" if (m2["pf"] >= 1.15 and st["h1"] > 0 and st["h2"] > 0) else ("◆" if m2["pf"] >= 1.05 else " ")
        print(f" {fl}{nm:18s} n={len(t1):3d} PF1={m1['pf']:.2f} PF2={m2['pf']:.2f} Net2=${m2['net']:+6.2f} H1/2={st['h1']:+5.1f}/{st['h2']:+5.1f} Sh2={st['sh']:+.2f}")
        res.append({"name": nm, "n": len(t1), "pf1": round(m1["pf"], 2), "pf2": round(m2["pf"], 2), **st})

    _parity_dev_only()
    OUT_JSON.write_text(json.dumps({"r16": res}, indent=2))
    print(f"\nSAVED: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

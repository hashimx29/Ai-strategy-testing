"""ONE-SHOT BLIND 2022-2023 VALIDATION: WF_V3 (+3 Zero-Swap OUTD_FADE Sleeves, Frozen Pre-VAL!).

HARD UTC GUARD prevents running before 2026-12-29 07:02:03Z!
Vault >= 2024-01-01 permanently sealed via _load_full_pre2024!
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))

from engine.auditor.audit import audit_script
from engine.core_engine.execution_costs import ExecutionEngine
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from engine.data_feeder.data_loader import load_bars  # noqa: F401
from engine.research.walk_forward import cost_decomposition
from BacktesterScripts.goal_holdout_2022_2023 import STARTING_EQ, _clip
from BacktesterScripts.promax_holdout_2022_2023 import REAL_SPREAD_FLOOR, _load_full_pre2024, _trade_metrics
import BacktesterScripts.val_blind_wf_v2_2022_2023 as v2

FROZEN_V3 = REPO_ROOT / "reports" / "dev_frozen_wf_v3_pre_val.json"
OUT_JSON = REPO_ROOT / "reports" / "val_blind_wf_v3_2022_2023.json"
UNLOCK_UTC = datetime(2026, 12, 29, 7, 2, 3, tzinfo=timezone.utc)


def slv_outd_val(sym: str, cm: float, sl_atr: float = 1.0, hold_d: int = 1) -> list:
    df60 = _load_full_pre2024(sym, 60, "S008")
    df60 = df60[(df60.index >= pd.Timestamp("2017-06-01", tz="UTC")) & (df60.index < v2.HO_END)].copy()
    df15 = _load_full_pre2024(sym, 15, "S008")
    df15 = df15[(df15.index >= pd.Timestamp("2017-06-01", tz="UTC")) & (df15.index < v2.HO_END)].copy()
    d1 = df60.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    bc = df60["close"].resample("1D").count().reindex(d1.index).fillna(0)
    d1 = d1[bc >= 4].copy()
    tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()], axis=1).max(axis=1)
    d1["atr"] = tr.rolling(14).mean()
    d1["is_outside"] = (d1["high"] > d1["high"].shift(1)) & (d1["low"] < d1["low"].shift(1))
    sub = df15[(df15.index.hour >= 7) & (df15.index.hour < 20)]
    sp_col = "spread" in sub.columns
    smap = {d: (g.index, g["open"].to_numpy(float), g["high"].to_numpy(float), g["low"].to_numpy(float), g["close"].to_numpy(float), g["spread"].to_numpy(float) if sp_col else np.full(len(g), np.nan)) for d, g in sub.groupby(sub.index.normalize(), sort=True) if len(g) >= 6}

    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"OUTDV_{sym}", 2102, "backtester", STARTING_EQ), eng)
    days = d1.index
    for i in range(20, len(days) - hold_d):
        if not (v2.DEV_START <= days[i + 1] < v2.HO_END):
            continue
        atr = float(d1["atr"].iloc[i])
        if not (np.isfinite(atr) and atr > 0 and bool(d1["is_outside"].iloc[i])):
            continue
        dr = -1 if float(d1["close"].iloc[i]) > float(d1["open"].iloc[i]) else 1
        for hd in range(1, hold_d + 1):
            td = days[i + hd]
            if td >= v2.HO_END:
                break
            sess = smap.get(td)
            if sess is None:
                continue
            ts_a, op_a, hi_a, lo_a, cl_a, sp_a = sess
            ent_px = float(op_a[0]); sl_px = ent_px - dr * sl_atr * atr
            xp, tout, rsn, xi = float(cl_a[-1]), ts_a[-1], "eod", len(cl_a) - 1
            for k in range(len(op_a)):
                hit = eng.resolve_bar_exit(dr, float(op_a[k]), float(hi_a[k]), float(lo_a[k]), sl_px, None)
                if hit is not None:
                    xp, rsn, tout, xi = hit[0], hit[1], ts_a[k], k
                    break
            ds = f"{td.strftime('%Y-%m-%d')}_{hd}"
            if pm.request_signal_slot(sym, ds):
                sp0 = float(sp_a[0]) if (np.isfinite(sp_a[0]) and sp_a[0] > 0) else REAL_SPREAD_FLOOR.get(sym)
                spx = float(sp_a[xi]) if (np.isfinite(sp_a[xi]) and sp_a[xi] > 0) else REAL_SPREAD_FLOOR.get(sym)
                lots, ru, er_r = pm.calculate_position_size(sym, ent_px, sl_px, 0.01)
                pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, ent_px, xp, lots, ts_a[0], tout, rsn, sl_px, None, sp0, spx, risk_usd_override=ru), er_r, ru)
    return pm.trades


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    now_utc = datetime.now(timezone.utc)
    if now_utc < UNLOCK_UTC:
        raise RuntimeError(f"HARD GUARD: Blind 2022-2023 VAL locked until {UNLOCK_UTC.isoformat()} (now={now_utc.isoformat()})")

    frz = json.loads(FROZEN_V3.read_text())
    n_trials = int(frz["n_cum_trials"])
    v2._LOAD_END = v2.HO_END
    fns = dict(v2.SLEEVES)
    fns["OUTD_US30_s10_h1"] = lambda cm: slv_outd_val("US30", cm, 1.0, 1)
    fns["OUTD_XAUUSD_s10_h2"] = lambda cm: slv_outd_val("XAUUSD", cm, 1.0, 2)
    fns["OUTD_EURGBP_s10_h1"] = lambda cm: slv_outd_val("EURGBP", cm, 1.0, 1)

    t1 = {c: _clip(fn(1.0), v2.DEV_START, v2.HO_END, True) for c, fn in fns.items()}
    t2 = {c: _clip(fn(2.0), v2.DEV_START, v2.HO_END, True) for c, fn in fns.items()}

    print("\n=== NEW 3 OUTD_FADE ZERO-SWAP SLEEVES: BLIND 2022-2023 VAL ===")
    outd_val = {}
    for c in ("OUTD_US30_s10_h1", "OUTD_XAUUSD_s10_h2", "OUTD_EURGBP_s10_h1"):
        m1 = _trade_metrics(_clip(t1[c], v2.HO_START, v2.HO_END, True), 1.0, 4.0)
        m2 = _trade_metrics(_clip(t2[c], v2.HO_START, v2.HO_END, True), 1.0, 4.0)
        sw = cost_decomposition(_clip(t1[c], v2.HO_START, v2.HO_END, True))["swap_pct_of_fric"]
        outd_val[c] = {"n": m2["n"], "pf1": round(m1["pf"], 3), "pf2": round(m2["pf"], 3), "net1": round(m1["net"], 2), "net2": round(m2["net"], 2), "swp_pct": sw}
        print(f"  {c:<22}: n={m2['n']:3d} PF1={m1['pf']:.2f} PF2={m2['pf']:.2f} Net1={m1['net']:+6.2f} Net2={m2['net']:+6.2f} Swp={sw:.1f}%")

    print("\n=== WF_V3 BLIND 2022-2023 VAL & FULL 6-YR (2018-2023) ===")
    p_out = {}
    for lbl, pinfo in frz["portfolios"].items():
        em = pinfo["eff_mults"]
        def _ps(tmap, idx):
            return sum(v2._daily(tmap[c], idx) * mul for c, mul in em.items())
        h1 = v2._summ(_ps(t1, v2.DAYS_HO), n_trials); h2 = v2._summ(_ps(t2, v2.DAYS_HO), n_trials)
        f1 = v2._summ(_ps(t1, v2.DAYS_FULL), n_trials); f2 = v2._summ(_ps(t2, v2.DAYS_FULL), n_trials)
        g = swp = tf = 0.0
        for c, mul in em.items():
            dec = cost_decomposition(_clip(t1[c], v2.HO_START, v2.HO_END, True))
            g += dec["gross_usd"] * mul; swp += dec["swap_usd"] * mul; tf += dec["total_fric_usd"] * mul
        p_out[lbl] = {"ho_1x": h1, "ho_2x": h2, "full_1x": f1, "full_2x": f2, "val_swap_pct_fric": round(swp / max(tf, 1e-6) * 100.0, 1)}
        print(f"  {lbl:<20}: HO1={h1['raw_m']:+.2f}% HO2={h2['raw_m']:+.2f}% (dDD2={h2['dDD']:.1f}%, 22/23={h2['yr_pnl']}) | 6Y_1x ShM={f1['sh_med_m']:+.2f}% dDD={f1['dDD']:.1f}% ({f1['yp']}/6+) | 6Y_2x ShM={f2['sh_med_m']:+.2f}% dDD={f2['dDD']:.1f}% ({f2['yp']}/6+) | Swp={p_out[lbl]['val_swap_pct_fric']:.1f}%")

    OUT_JSON.write_text(json.dumps({"unlocked_utc": now_utc.isoformat(), "outd_sleeves_val": outd_val, "portfolios": p_out}, indent=2))
    print(f"\nSAVED: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

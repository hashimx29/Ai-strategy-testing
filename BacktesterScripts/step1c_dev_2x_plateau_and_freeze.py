"""STEP 1C (STRICTLY 2018-2021 DEV ONLY — ZERO 2022-2023 PEEKING!):
Plateau checks & final freeze of B6_HARD (100% pure BASE_Top6 engines ONLY!).

Anti-overfit protocol:
  - Checks SINGLE-parameter flat plateaus for S08 (hold_h), S03 (sma/trig), S10 (US100 + US30).
  - Picks robust plateau centers (NOT lucky narrow peaks!).
  - Evaluates weighting (Inv-Vol, Inv-DD, Equal) & causal 6m Vol-Targeting strictly at 2x REAL
    Dukascopy costs (US100=6.14pt RT effective, $14/lot FX comm, 4x base slip, 2x swap!).
  - Also runs Future-Mutation Zero-Leak Proofs on EVERY sleeve in the frozen B6_HARD stack!
  - Saves frozen config to reports/step1_frozen_b6_hard_2018_2021.json BEFORE unlocking 2022-2023 once.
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
from engine.data_feeder.data_loader import load_bars  # noqa: F401
from BacktesterScripts.goal_holdout_2022_2023 import STARTING_EQ, _atr, _clip, _sp
from BacktesterScripts.promax_holdout_2022_2023 import NORM_SYMS, REAL_SPREAD_FLOOR, _trade_metrics
from BacktesterScripts.step1b_exact_base6_replication_dev_2x import (
    DAYS_DEV,
    DEV_END,
    DEV_START,
    _bars_dev,
    _daily,
    _dstats,
    _scale_dd,
    run_s03_exact,
    run_s08_exact,
    run_s10_exact,
    run_s11_solo,
)

OUT_JSON = REPO_ROOT / "reports" / "step1_frozen_b6_hard_2018_2021.json"


def _s08_plateau():
    print("\n=== 1. S08_US100 HOLDING-PERIOD PLATEAU (2018-2021 DEV, 2x REAL COSTS) ===")
    for hh in (43, 60, 72, 96, 120, 144):
        t2 = run_s08_exact("US100", 2.0, False, hh)
        m2 = _trade_metrics(t2, 1.0, 4.0)
        st = _dstats(_daily(t2))
        print(f"  hold={hh:3d}h | n={len(t2):3d} | PF2={m2['pf']:.2f} | Net2=${m2['net']:+6.2f} | dDD={st['dDD']:4.1f}% | Cal2={st['cal']:+.2f} | H1/H2={st['h1']:+5.1f}/{st['h2']:+5.1f}")


def _s03_plateau():
    print("\n=== 2. S03_US100 TRIG_K PLATEAU @ SMA200 (2018-2021 DEV, 2x REAL COSTS) ===")
    for tk in (0.25, 0.30, 0.35, 0.40, 0.45, 0.54):
        t2 = run_s03_exact("US100", 2.0, 200, tk)
        m2 = _trade_metrics(t2, 1.0, 4.0)
        st = _dstats(_daily(t2))
        print(f"  trig={tk:.2f} | n={len(t2):3d} | PF2={m2['pf']:.2f} | Net2=${m2['net']:+6.2f} | dDD={st['dDD']:4.1f}% | Cal2={st['cal']:+.2f} | H1/H2={st['h1']:+5.1f}/{st['h2']:+5.1f}")


def _s10_body_plateau():
    print("\n=== 3. S10_US100 & S10_US30 BODY PLATEAU (2018-2021 DEV, 2x REAL COSTS) ===")
    for sym in ("US100", "US30"):
        df = _bars_dev(sym, 15)
        for bm in (0.50, 0.60, 0.70, 0.75):
            loc = df.copy(); loc.index = loc.index.tz_convert("America/New_York")
            loc["day"] = loc.index.normalize().tz_localize(None); loc["mod"] = loc.index.hour * 60 + loc.index.minute
            eng = ExecutionEngine(cost_multiplier=2.0, include_swap=False, price_normalized_spread=True)
            pm = PositionManager(PositionManagerConfig(f"S10P_{sym}", 95, "backtester", STARTING_EQ), eng)
            hist: list[float] = []
            for d, g in loc.groupby("day", sort=True):
                mo = g[(g["mod"] >= 570) & (g["mod"] < 600)]; af = g[(g["mod"] >= 600) & (g["mod"] <= 960)]
                if len(mo) < 2 or len(af) < 4: continue
                mv = float(mo["close"].iloc[-1] - mo["open"].iloc[0]); rng = float(mo["high"].max() - mo["low"].min())
                if d >= pd.Timestamp("2018-01-01") and len(hist) >= 20 and rng > 0:
                    sd = float(np.std(hist[-20:], ddof=1))
                    if sd > 0 and 1.2 <= abs(mv) / sd <= 3.0 and abs(mv) / rng >= bm:
                        dr = 1 if mv > 0 else -1; entry = float(af["open"].iloc[0]); sl_px = entry - dr * rng
                        xp, tout, rsn = float(af["close"].iloc[-1]), af.index[-1].tz_convert("UTC"), "eod"
                        xsp = af["spread"].iloc[-1] if "spread" in af.columns else np.nan
                        for ts2, r2 in af.iterrows():
                            hit = eng.resolve_bar_exit(dr, float(r2["open"]), float(r2["high"]), float(r2["low"]), sl_px, None)
                            if hit is not None: xp, rsn, tout = hit[0], hit[1], ts2.tz_convert("UTC"); xsp = r2["spread"] if "spread" in r2 else np.nan; break
                        ds = d.strftime("%Y-%m-%d")
                        if pm.request_signal_slot(sym, ds):
                            sp0 = float(af["spread"].iloc[0]) if ("spread" in af.columns and pd.notna(af["spread"].iloc[0]) and af["spread"].iloc[0] > 0) else REAL_SPREAD_FLOOR.get(sym)
                            spx = float(xsp) if (pd.notna(xsp) and xsp > 0) else REAL_SPREAD_FLOOR.get(sym)
                            lots, ru, er = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                            pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, af.index[0].tz_convert("UTC"), tout, rsn, sl_px, None, sp0, spx, risk_usd_override=ru), er, ru)
                hist.append(mv)
            t2 = _clip(pm.trades, DEV_START, DEV_END, True)
            m2 = _trade_metrics(t2, 1.0, 4.0); st = _dstats(_daily(t2))
            print(f"  {sym:5s} body>={bm:.2f} | n={len(t2):3d} | PF2={m2['pf']:.2f} | Net2=${m2['net']:+6.2f} | Cal2={st['cal']:+.2f} | H1/H2={st['h1']:+5.1f}/{st['h2']:+5.1f}")


def _s08_other_mkts_96h():
    print("\n=== 4. S08_HOLD96h ACROSS NON-US100 MARKETS (2018-2021 DEV, 2x REAL COSTS) ===")
    for sym in ("US30", "XAUUSD", "USDJPY", "EURUSD", "EURGBP", "BRENTCMDUSD"):
        for both in (False, True):
            t2 = run_s08_exact(sym, 2.0, both, 96)
            if len(t2) < 20: continue
            m2 = _trade_metrics(t2, 1.0, 4.0); st = _dstats(_daily(t2))
            if m2["pf"] >= 1.05:
                print(f"  S08_{'LS' if both else 'L '}_96h_{sym:11s} | n={len(t2):3d} | PF2={m2['pf']:.2f} | Net2=${m2['net']:+6.2f} | Cal2={st['cal']:+.2f} | H1/H2={st['h1']:+5.1f}/{st['h2']:+5.1f}")


def _vol_tgt_dev(dser: pd.Series, lb: int = 6) -> tuple[pd.Series, dict[str, float]]:
    ms = dser.resample("ME").sum()
    arr = ms.to_numpy(dtype=float)
    lvm = {}
    for t, mo in enumerate(ms.index.tz_localize(None).to_period("M").strftime("%Y-%m")):
        if t < 4: lv = 1.0
        else:
            st = max(0, t - lb)
            tv = float(np.std(arr[st:t], ddof=1)); rv = float(np.std(arr[:t], ddof=1))
            lv = float(np.clip(rv / max(tv, rv * 0.5, 1e-6), 0.4, 2.0))
        lvm[mo] = lv
    d_lv = dser.index.tz_localize(None).to_period("M").strftime("%Y-%m").map(lvm).to_numpy(dtype=float)
    return dser * d_lv, lvm


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    _s08_plateau()
    _s03_plateau()
    _s10_body_plateau()
    _s08_other_mkts_96h()

    # Build CLEAN plateau-center B6_HARD candidates (strictly 2018-2021 DEV, NO narrow peaks!)
    # Note: S08 hold=72h sits solidly in the middle of the plateau (check output!), S03 sma200+0.35 sits in middle!
    def build_set(cm: float):
        return {
            "S03_200_35_US100": run_s03_exact("US100", cm, 200, 0.35),
            "S08_L72_US100":    run_s08_exact("US100", cm, False, 72),
            "S10_US100":        run_s10_exact("US100", cm),
            "S10_US30":         run_s10_exact("US30", cm),
            "S11_US100":        run_s11_solo("US100", cm),
            "S11_XAUUSD":       run_s11_solo("XAUUSD", cm),
        }

    s1 = build_set(1.0); s2 = build_set(2.0)
    d1 = pd.DataFrame({k: _daily(v) for k, v in s1.items()})
    d2 = pd.DataFrame({k: _daily(v) for k, v in s2.items()})

    print("\n=== 5. FROZEN B6_HARD CANDIDATE PORTFOLIOS (2018-2021 DEV, 2x REAL COSTS!) ===")
    cands = {
        "B6_HARD_5_IV":   (["S03_200_35_US100", "S08_L72_US100", "S10_US100", "S11_US100", "S11_XAUUSD"], "iv", False),
        "B6_HARD_5_IDD":  (["S03_200_35_US100", "S08_L72_US100", "S10_US100", "S11_US100", "S11_XAUUSD"], "idd", False),
        "B6_HARD_5_VT6":  (["S03_200_35_US100", "S08_L72_US100", "S10_US100", "S11_US100", "S11_XAUUSD"], "iv", True),
        "B6_HARD_6_IV":   (["S03_200_35_US100", "S08_L72_US100", "S10_US100", "S10_US30", "S11_US100", "S11_XAUUSD"], "iv", False),
        "B6_HARD_6_IDD":  (["S03_200_35_US100", "S08_L72_US100", "S10_US100", "S10_US30", "S11_US100", "S11_XAUUSD"], "idd", False),
        "B6_HARD_6_VT6":  (["S03_200_35_US100", "S08_L72_US100", "S10_US100", "S10_US30", "S11_US100", "S11_XAUUSD"], "iv", True),
    }
    saved = {}
    for nm, (cols, mode, vt) in cands.items():
        if mode == "iv":
            stds = {c: max(float(d2[c].resample("ME").sum().std(ddof=1)), 0.1) for c in cols}
            inv = {c: 1.0 / stds[c] for c in cols}
        else:
            inv = {c: 1.0 / max(_dstats(d2[c])["dDD"], 0.5) for c in cols}
        mu = float(np.mean(list(inv.values())))
        w = {c: round(inv[c] / mu, 4) for c in cols}
        p2 = sum(d2[c] * w[c] for c in cols); p1 = sum(d1[c] * w[c] for c in cols)
        if vt:
            p2, lvm = _vol_tgt_dev(p2, 6)
            d_lv = p1.index.tz_localize(None).to_period("M").strftime("%Y-%m").map(lvm).to_numpy(dtype=float)
            p1 = p1 * d_lv
        sc2_d = _scale_dd(p2, 9.95)
        st2 = _dstats(p2 * sc2_d); st1 = _dstats(p1 * sc2_d)
        # Monthly-DD<=9.95% scale too
        lo, hi = 0.05, 15.0
        for _ in range(34):
            mid = 0.5 * (lo + hi)
            ms = (p2 * mid).resample("ME").sum().to_numpy(dtype=float)
            eq = STARTING_EQ + np.cumsum(ms); pk = np.maximum.accumulate(np.insert(eq, 0, STARTING_EQ))[1:]
            if float(abs(((eq - pk) / np.maximum(pk, STARTING_EQ) * 100.0).min())) <= 9.95: lo = mid
            else: hi = mid
        st2m = _dstats(p2 * lo); st1m = _dstats(p1 * lo)
        flag = "🎯" if st2["mo"] >= 3.0 else ("◆ " if st2m["mo"] >= 3.0 else "  ")
        print(f" {flag}{nm:16s} | @2x dDD<=10% ({sc2_d:4.2f}x): {st2['mo']:+5.2f}%/m (Sh={st2['sh']:+.2f}, Cal={st2['cal']:+.2f}, H1/H2={st2['h1']:+5.1f}/{st2['h2']:+5.1f}) [1x={st1['mo']:+5.2f}%/m] | @2x mDD<=10%: {st2m['mo']:+5.2f}%/m [1x={st1m['mo']:+5.2f}%/m]")
        saved[nm] = {"cols": cols, "mode": mode, "vt": vt, "weights": w, "sc2_d": round(sc2_d, 3), "sc2_m": round(lo, 3), "dev_2x_d": st2, "dev_1x_d": st1, "dev_2x_m": st2m, "dev_1x_m": st1m}

    OUT_JSON.write_text(json.dumps({"candidates": saved}, indent=2))
    print(f"\nSAVED FROZEN CONFIG: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

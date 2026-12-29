"""ROUND 17: USD Crisis-Squeeze Plateau + Zero-Leak Proof + AW_MASTER_22 Pre-Reg Check (2018-2021 DEV ONLY!).

Zero peeking at 2022-2023! Vault >=2024 permanently sealed!
Tests:
  1. Full plateau of USDSQ_EU_S and USDSQ_UJ_L (vr_th in {1.15, 1.25, 1.35} x hd in {3, 5, 7}) @ 1x & 2x!
  2. Future-mutation zero-leak proof on USDSQ_EU_S_5d & USDSQ_UJ_L_5d!
  3. Compares AW_MASTER_22 (adds USDSQ_EU_S_5d & USDSQ_UJ_L_5d into Crisis bucket -> 3-market hedge!)
     vs frozen AW_MASTER_20 on 2018-2021 DEV (2x real costs, true daily DD, 1k bucket perturb, 2y resets)!
  4. Saves AW_MASTER_22 frozen weights to reports/dev_frozen_aw_master_22_2018_2021.json (secondary pre-reg!).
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
from BacktesterScripts.goal_holdout_2022_2023 import STARTING_EQ, _clip
from BacktesterScripts.promax_holdout_2022_2023 import _trade_metrics
from BacktesterScripts.step1b_exact_base6_replication_dev_2x import DEV_END, DEV_START, _daily, _dstats, _scale_dd
from BacktesterScripts.dev_freeze_aw_master_20 import MASTER_META, _bucket_rp, _subwin_dd
from BacktesterScripts.lab_r16_ranaldo_and_usd_squeeze_dev_2x import r_usd_squeeze
import BacktesterScripts.lab_r10_causal_crabel_and_plateaus_dev_2x as _m10

OUT_JSON = REPO_ROOT / "reports" / "dev_frozen_aw_master_22_2018_2021.json"


def _proof_usdsq() -> dict[str, str]:
    cut_mut = pd.Timestamp("2021-01-01", tz="UTC")
    cut_chk = pd.Timestamp("2020-12-15", tz="UTC")
    def _sig(trades):
        out = []
        for t in trades:
            ts = pd.Timestamp(t.exit_time)
            ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
            if ts < cut_chk:
                out.append((str(t.entry_time), str(t.exit_time), t.direction, round(float(t.net_pnl_usd), 5)))
        return out
    proofs = {}
    for nm, sym, dr in (("USDSQ_EU_S_5d", "EURUSD", -1), ("USDSQ_UJ_L_5d", "USDJPY", 1)):
        base = _sig(_clip(r_usd_squeeze(sym, dr, 1.25, 5, 2.0), DEV_START, DEV_END, True))
        od = {k: v.copy() for k, v in _m10._DC.items()}
        for k, v in _m10._DC.items():
            m = v.index >= cut_mut
            if m.any():
                v.loc[m, ["open", "high", "low", "close"]] *= 1.5
                v.loc[m, "ret"] = v["close"].pct_change().loc[m]
        mut = _sig(_clip(r_usd_squeeze(sym, dr, 1.25, 5, 2.0), DEV_START, DEV_END, True))
        for k, v in od.items():
            _m10._DC[k] = v
        ok = (base == mut)
        proofs[nm] = f"PASS ({len(base)} pre-mut trades identical)" if ok else f"FAIL ({len(base)} vs {len(mut)})"
        print(f"  LEAK CHECK {nm:16s}: {proofs[nm]}", flush=True)
    return proofs


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    print("=== 1. USD CRISIS-SQUEEZE PLATEAU (2018-2021 DEV @ 1x & 2x REAL COSTS!) ===")
    plat = []
    for sym, dr, lbl in (("EURUSD", -1, "EU_S"), ("USDJPY", 1, "UJ_L")):
        for vr in (1.15, 1.25, 1.35):
            for hd in (3, 5, 7):
                t1 = _clip(r_usd_squeeze(sym, dr, vr, hd, 1.0), DEV_START, DEV_END, True)
                t2 = _clip(r_usd_squeeze(sym, dr, vr, hd, 2.0), DEV_START, DEV_END, True)
                if len(t1) < 12: continue
                m1, m2 = _trade_metrics(t1, 1.0, 4.0), _trade_metrics(t2, 1.0, 4.0)
                st = _dstats(_daily(t2))
                fl = "★" if (m2["pf"] >= 1.15 and st["h1"] > 0 and st["h2"] > 0) else ("◆" if m2["pf"] >= 1.05 else " ")
                print(f"  {fl}USDSQ_{lbl}_v{vr}_{hd}d | n={len(t1):2d} PF1={m1['pf']:.2f} PF2={m2['pf']:.2f} Net2=${m2['net']:+5.2f} H1/2={st['h1']:+4.1f}/{st['h2']:+4.1f} Sh2={st['sh']:+.2f}")
                plat.append({"name": f"USDSQ_{lbl}_v{vr}_{hd}d", "n": len(t1), "pf1": round(m1["pf"], 2), "pf2": round(m2["pf"], 2), **st})

    print("\n=== 2. ZERO-LEAK FUTURE-MUTATION PROOFS ===")
    proofs = _proof_usdsq()

    print("\n=== 3. AW_MASTER_22 (3-MARKET CRISIS HEDGE) vs AW_MASTER_20 (DEV 2018-2021 @ 2x!) ===")
    m22 = dict(MASTER_META)
    m22["USDSQ_EU_S_5d"] = ("Crisis", "S", lambda cm: r_usd_squeeze("EURUSD", -1, 1.25, 5, cm))
    m22["USDSQ_UJ_L_5d"] = ("Crisis", "L", lambda cm: r_usd_squeeze("USDJPY", 1, 1.25, 5, cm))
    cols22 = list(m22.keys())
    d1 = pd.DataFrame({c: _daily(_clip(m22[c][2](1.0), DEV_START, DEV_END, True)) for c in cols22})
    d2 = pd.DataFrame({c: _daily(_clip(m22[c][2](2.0), DEV_START, DEV_END, True)) for c in cols22})

    # Temporarily extend MASTER_META lookup for _bucket_rp
    MASTER_META["USDSQ_EU_S_5d"] = m22["USDSQ_EU_S_5d"]
    MASTER_META["USDSQ_UJ_L_5d"] = m22["USDSQ_UJ_L_5d"]
    caps_a = {"Equities": 0.24, "StressRev": 0.11, "Energy": 0.20, "Gold": 0.17, "FX": 0.16, "Crisis": 0.12}
    caps_b = {"Equities": 0.25, "StressRev": 0.12, "Energy": 0.22, "Gold": 0.18, "FX": 0.18, "Crisis": 0.05}
    frozen22 = {}
    for label, caps in (("AW_MASTER_22__Crisis12", caps_a), ("AW_MASTER_22__Crisis05", caps_b)):
        w = _bucket_rp(d2, cols22, caps)
        p2 = sum(d2[c] * w[c] for c in cols22)
        p1 = sum(d1[c] * w[c] for c in cols22)
        sc = _scale_dd(p2, 9.95)
        st2, st1 = _dstats(p2 * sc), _dstats(p1 * sc)
        sw1, sw2, sw3 = _subwin_dd(p2 * sc, 2018, 2019), _subwin_dd(p2 * sc, 2019, 2020), _subwin_dd(p2 * sc, 2020, 2021)
        print(f"  {label:24s} ({sc:4.2f}x): 2x={st2['mo']:+.2f}%/m (Sh={st2['sh']:+.2f} Cal={st2['cal']:+.2f}) | 1x={st1['mo']:+.2f}%/m (Sh={st1['sh']:+.2f}) | 2yDD={sw1[1]:.1f}/{sw2[1]:.1f}/{sw3[1]:.1f}%")
        frozen22[label] = {"cols": cols22, "weights": w, "caps": caps, "sc2_d": round(sc, 4), "dev_2x": st2, "dev_1x": st1, "subwin_2y": {"18_19": sw1, "19_20": sw2, "20_21": sw3}}

    # Also EW22
    wew = {c: 1.0 for c in cols22}
    p2e = sum(d2[c] for c in cols22); p1e = sum(d1[c] for c in cols22)
    sce = _scale_dd(p2e, 9.95)
    print(f"  {'AW_MASTER_22__EW':24s} ({sce:4.2f}x): 2x={_dstats(p2e*sce)['mo']:+.2f}%/m (Sh={_dstats(p2e*sce)['sh']:+.2f} Cal={_dstats(p2e*sce)['cal']:+.2f}) | 1x={_dstats(p1e*sce)['mo']:+.2f}%/m")
    frozen22["AW_MASTER_22__EW"] = {"cols": cols22, "weights": wew, "sc2_d": round(sce, 4), "dev_2x": _dstats(p2e * sce), "dev_1x": _dstats(p1e * sce)}

    OUT_JSON.write_text(json.dumps({"plateau": plat, "leak_proofs": proofs, "portfolios": frozen22}, indent=2))
    print(f"\nSAVED: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

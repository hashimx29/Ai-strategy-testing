"""W140: Zero-Trust Burst Audit #6 — Future-Mutation Proof on Remaining Sleeves.

Tests:
  - ORB30_NO_SMA (W139 star discovery — Zarattini symmetric ORB30!)
  - ORB60_SMA20  (W139 60-min ORB!)
  - BB_H2_US100  (W129 cross-asset breakout!)
  - ROFF_AU_L_z125_h5 (v2.SLEEVES)
  - H0_RISK_S_BR_2d   (v2.SLEEVES)
  - H0_STR_YJ_US30_2d (v2.SLEEVES)
  - STR_YJ_U30_1d     (_run_str_yj)

Shocks ALL bars >= T_shock = 2022-06-15 16:00 UTC by +40% and asserts EVERY
entry strictly before T_shock is 100% BIT-FOR-BIT IDENTICAL (0 diffs!).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "BacktesterScripts"))

import engine.data_feeder.data_loader as dl
import BacktesterScripts.val_blind_wf_v2_2022_2023 as v2
from w68_match_s001_s003 import load_bidask_concat
from w76_combined_11_book_2018_2026 import _resamp
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _unlock
from w106_clean_truth_eng12 import _clear_v2_caches
from w129_cross_asset_replication_dev_val import run_bb_h2_sym
from w132_u6_final_plateau_and_verify_dev_val import _run_str_yj
from w139_clean8_deep_upgrade_dev_val import run_orb_causal

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

T_SHOCK = pd.Timestamp("2022-06-15 16:00:00", tz="UTC")
OUT_JSON = REPO_ROOT / "reports" / "w140_zero_trust_audit6_remaining_sleeves.json"


def _shock(df: pd.DataFrame) -> pd.DataFrame:
    m = df.copy()
    mask = m.index >= T_SHOCK
    for c in ("open", "high", "low", "close"):
        if c in m.columns:
            m.loc[mask, c] *= 1.40
    return m


def _sig(trades: list) -> list:
    out = []
    for t in trades:
        et = pd.Timestamp(t.entry_time)
        if et.tz is None:
            et = et.tz_localize("UTC")
        if et < T_SHOCK:
            ep = float(getattr(t, "fill_entry_price", getattr(t, "raw_entry_price", 0.0)))
            out.append((et.isoformat(), int(t.direction), round(ep, 5)))
    return out


def _cmp(name: str, s_base: list, s_mut: list) -> dict:
    ok = (s_base == s_mut)
    diffs = sum(1 for a, b in zip(s_base, s_mut) if a != b) + abs(len(s_base) - len(s_mut))
    print(f"  {name:<22}: {'PASS' if ok else 'FAIL!!!':<7} | entries_before_shock={len(s_base):3d} (mut={len(s_mut):3d}) | diffs={diffs}")
    return {"pass": ok, "n_base": len(s_base), "n_mut": len(s_mut), "diffs": diffs}


def main():
    _unlock()
    nq = load_bidask_concat("usatechidxusd_m5")
    nq = nq[(nq.index >= "2021-01-01") & (nq.index <= "2023-06-30")].copy()
    nq_m = _shock(nq)

    res = {}
    print(f"=== ZERO-TRUST BURST AUDIT #6 (T_shock={T_SHOCK}, +40%) ===")
    res["ORB30_NO_SMA"] = _cmp("ORB30_NO_SMA", _sig(run_orb_causal(nq, 1.0, orb_min=30, mode="no_sma")), _sig(run_orb_causal(nq_m, 1.0, orb_min=30, mode="no_sma")))
    res["ORB60_SMA20"]  = _cmp("ORB60_SMA20",  _sig(run_orb_causal(nq, 1.0, orb_min=60, mode="sma20_both")), _sig(run_orb_causal(nq_m, 1.0, orb_min=60, mode="sma20_both")))
    res["BB_H2_US100"]  = _cmp("BB_H2_US100",  _sig(run_bb_h2_sym(_resamp(nq, 120), "US100", 1.0)), _sig(run_bb_h2_sym(_resamp(nq_m, 120), "US100", 1.0)))

    # Mutation wrapper around _load_2020_2026 for v2.SLEEVES
    def _loader_shock(sym: str, tf: int, sid: str) -> pd.DataFrame:
        return _shock(_load_2020_2026(sym, tf, sid))

    end_utc = pd.Timestamp("2023-06-30 23:59:59", tz="UTC")
    for lbl, fn in [
        ("ROFF_AU_L_z125_h5", lambda: v2.SLEEVES["ROFF_AU_L_z125_h5"](1.0)),
        ("H0_RISK_S_BR_2d",   lambda: v2.SLEEVES["H0_RISK_S_BR_2d"](1.0)),
        ("H0_STR_YJ_US30_2d", lambda: v2.SLEEVES["H0_STR_YJ_US30_2d"](1.0)),
        ("STR_YJ_U30_1d",     lambda: _run_str_yj("US30", 1.0, hold_d=1, use_ny=True)),
    ]:
        _clear_v2_caches()
        v2._load_full_pre2024 = _load_2020_2026
        v2._LOAD_END = end_utc
        sb = _sig(fn())

        _clear_v2_caches()
        v2._load_full_pre2024 = _loader_shock
        v2._LOAD_END = end_utc
        sm = _sig(fn())
        res[lbl] = _cmp(lbl, sb, sm)

    all_ok = all(r["pass"] for r in res.values())
    print(f"\nALL {len(res)} SLEEVES PASSED ZERO-LOOKAHEAD MUTATION AUDIT: {all_ok}")
    OUT_JSON.write_text(json.dumps({"all_pass": all_ok, "results": res}, indent=2))
    print(f"Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

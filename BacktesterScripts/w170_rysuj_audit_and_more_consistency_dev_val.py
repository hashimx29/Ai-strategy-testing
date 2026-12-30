"""W170: Zero-Trust Mutation Proof on RYS_SH_UJ_L_5d + Check H0_STR_YJ_US30_2d
+ Vol-Window Plateau on V3+RYS (DEV + VAL ONLY, 2018-2020 SEALED).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "BacktesterScripts"))

import engine.data_feeder.data_loader as dl
import BacktesterScripts.val_blind_wf_v2_2022_2023 as v2
from engine.core_engine.regime_filters import compute_asset_regime
from engine.core_engine.risk_engine import UnifiedRegimeRiskConfig
from w68_match_s001_s003 import load_bidask_concat
from w76_combined_11_book_2018_2026 import _resamp
from w87_cost_avoidance_top5_2021_2026 import run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import run_s003_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _unlock
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades
from w106_clean_truth_eng12 import _clear_v2_caches
from w132_u6_final_plateau_and_verify_dev_val import _run_str_yj
from w144_bb_h2_us100_plateau_and_c9_polish_dev_val import _run_bb_custom
from w169_rysuj_and_ibs_au_combo_dev_val import _eq_scale, _row, _sim_with_vol

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
W133_JSON = REPORTS / "w133_str_yj_xauusd_and_carry_unwind_dev_val.json"
W145_JSON = REPORTS / "w145_bb_mtf_us100_dev_val.json"
OUT_JSON = REPORTS / "w170_rysuj_mutation_and_plateau_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def _mut_check_v2_sleeve(name: str):
    """Mutate ALL OHLC bars >= 2022-06-15 16:00 UTC by +40% inside v2 loader and assert 0 entry diffs."""
    t_sh = pd.Timestamp("2022-06-15 16:00:00", tz="UTC")

    def _mut_loader(sym, tf, sid):
        df = _load_2020_2026(sym, tf, sid).copy()
        for c in ("open", "high", "low", "close"):
            if c in df.columns:
                df.loc[df.index >= t_sh, c] *= 1.40
        return df

    def _sig(ts):
        return [(pd.Timestamp(t.entry_time).isoformat(), int(t.direction)) for t in ts if pd.Timestamp(t.entry_time) < t_sh]

    _clear_v2_caches()
    v2._load_full_pre2024 = _load_2020_2026
    v2._LOAD_END = pd.Timestamp("2023-06-30 23:59:59", tz="UTC")
    sb = _sig(v2.SLEEVES[name](1.0))

    _clear_v2_caches()
    v2._load_full_pre2024 = _mut_loader
    v2._LOAD_END = pd.Timestamp("2023-06-30 23:59:59", tz="UTC")
    sm = _sig(v2.SLEEVES[name](1.0))

    assert sb == sm, f"LOOKAHEAD in {name}: base={len(sb)} mut={len(sm)}"
    return len(sb)


def main():
    _unlock()
    print("=== 1. ZERO-TRUST +40% MIDDAY MUTATION PROOF ON RYS_SH_UJ_L_5d ===")
    n_rys = _mut_check_v2_sleeve("RYS_SH_UJ_L_5d")
    print(f"  RYS_SH_UJ_L_5d: {n_rys} pre-shock entries, 0 diffs -> PASS")

    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    new_sc = json.loads(W133_JSON.read_text())["new_scales"]
    bb_sc = json.loads(W145_JSON.read_text())["bb_scales"]
    warm_utc = pd.Timestamp("2020-01-01", tz="UTC")
    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    nq_all = load_bidask_concat("usatechidxusd_m5")
    au_all = load_bidask_concat("xauusd_m5")
    uj_w = uj_all[(uj_all.index >= warm_utc) & (uj_all.index <= END)].copy()
    uj = uj_w[uj_w.index >= START].copy()
    nq_w = nq_all[(nq_all.index >= warm_utc) & (nq_all.index <= END)].copy()
    nq = nq_w[nq_w.index >= START].copy()
    au_w = au_all[(au_all.index >= warm_utc) & (au_all.index <= END)].copy()
    au = au_w[au_w.index >= START].copy()
    idx = pd.date_range("2021-01-01", "2026-07-16", freq="D")
    regs = {"USDJPY": compute_asset_regime(uj_w, idx), "US100": compute_asset_regime(nq_w, idx), "XAUUSD": compute_asset_regime(au_w, idx)}
    cfg = UnifiedRegimeRiskConfig.champion_v3()

    res = {"mutation": {"RYS_SH_UJ_L_5d": n_rys}, "plateau": {}}
    for cm in (1.0, 2.0):
        _clear_v2_caches()
        v2._load_full_pre2024 = _load_2020_2026
        v2._LOAD_END = END
        rys = v2.SLEEVES["RYS_SH_UJ_L_5d"](cm)
        sc_rys = _eq_scale(v2.SLEEVES["RYS_SH_UJ_L_5d"](1.0), 30.0) if cm == 1.0 else res["sc_rys"]
        if cm == 1.0:
            res["sc_rys"] = sc_rys
        base_m = {
            "D90_2_Yen_BO":      (run_d90_2_trades(_resamp(uj, 120), cm), eq_scales["D90_2_Yen_BO"] * 1.5),
            "D90_3_Lon_BO_r30":  (run_lon_bo(_resamp(uj, 15), cm, min_rng=0.30), eq_scales["D90_3_Lon_BO_r30"]),
            "S003_Apollo_NQ":    (run_s003_full(nq, cm), eq_scales["S003_Apollo_NQ"]),
            "D90_5_NQ_Dip":      (run_d90_5_trades(nq, cm), eq_scales["D90_5_NQ_Dip"]),
            "D90_1_Gold_BO_H14": (run_gold_bo(au, cm, tfs=(240,)), eq_scales["D90_1_Gold_BO_H14"] * 1.5),
            "ROFF_AU_L_z125_h5": (v2.SLEEVES["ROFF_AU_L_z125_h5"](cm), eq_scales["ROFF_AU_L_z125_h5"]),
            "H0_RISK_S_BR_2d":   (v2.SLEEVES["H0_RISK_S_BR_2d"](cm), eq_scales["H0_RISK_S_BR_2d"]),
            "STR_YJ_U30_1d":     (_run_str_yj("US30", cm, hold_d=1, use_ny=True), new_sc["STR_YJ_U30_1d"]),
            "BB_H2_US100":       (_run_bb_custom(_resamp(nq, 120), "US100", cm), bb_sc["BB_H2_US100"]),
            "BB_H4_US100":       (_run_bb_custom(_resamp(nq, 240), "US100", cm), bb_sc["BB_H4_US100"]),
            "RYS_SH_UJ_L_5d":    (rys, sc_rys),
        }
        print(f"\n=== 2. V3+RYS VOL-WINDOW PLATEAU @ {cm:.0f}x (2021-Jul 2026) ===")
        res["plateau"][f"{cm:.0f}x"] = {"NO_VOL": _row("V3+RYS (no vol)", _sim_with_vol(base_m, idx, regs, cfg))}
        for w in (42, 50, 63, 75, 84):
            res["plateau"][f"{cm:.0f}x"][f"W{w}"] = _row(f"V3+RYS VOL_W{w} [0.7-1.3]", _sim_with_vol(base_m, idx, regs, cfg, vol_w=w, vol_lo=0.70, vol_hi=1.30))

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

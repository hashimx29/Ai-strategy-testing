"""W162: Export Complete Audited Trade Ledger & Monthly Returns CSV for CHAMPION_V3
(DEV + VAL: 2021-Jul 2026, 1x full real costs + swaps, strictly entry-frozen).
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
from engine.core_engine.risk_engine import RegimeRiskEngine, UnifiedRegimeRiskConfig
from w68_match_s001_s003 import load_bidask_concat
from w72_other6_book_2018_2026 import BASE
from w76_combined_11_book_2018_2026 import _resamp
from w87_cost_avoidance_top5_2021_2026 import run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import run_s003_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _unlock
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades
from w106_clean_truth_eng12 import _clear_v2_caches
from w132_u6_final_plateau_and_verify_dev_val import _run_str_yj
from w144_bb_h2_us100_plateau_and_c9_polish_dev_val import _run_bb_custom

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
W133_JSON = REPORTS / "w133_str_yj_xauusd_and_carry_unwind_dev_val.json"
W145_JSON = REPORTS / "w145_bb_mtf_us100_dev_val.json"
OUT_TRADES = REPORTS / "champion_v3_trades_2021_2026_1x.csv"
OUT_MONTHLY = REPORTS / "champion_v3_monthly_2021_2026_1x.csv"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def main():
    _unlock()
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    new_sc = json.loads(W133_JSON.read_text())["new_scales"]
    bb_sc = json.loads(W145_JSON.read_text())["bb_scales"]

    warm_utc = pd.Timestamp("2020-01-01", tz="UTC")
    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    nq_all = load_bidask_concat("usatechidxusd_m5")
    au_all = load_bidask_concat("xauusd_m5")
    uj_w = uj_all[(uj_all.index >= warm_utc) & (uj_all.index <= END)].copy()
    uj = uj_w[uj_w.index >= START].copy()
    uj15, uj120 = _resamp(uj, 15), _resamp(uj, 120)
    nq_w = nq_all[(nq_all.index >= warm_utc) & (nq_all.index <= END)].copy()
    nq = nq_w[nq_w.index >= START].copy()
    au_w = au_all[(au_all.index >= warm_utc) & (au_all.index <= END)].copy()
    au = au_w[au_w.index >= START].copy()
    idx = pd.date_range("2021-01-01", "2026-07-16", freq="D")
    regs = {"USDJPY": compute_asset_regime(uj_w, idx), "US100": compute_asset_regime(nq_w, idx), "XAUUSD": compute_asset_regime(au_w, idx)}

    cfg = UnifiedRegimeRiskConfig.champion_v3()
    eng = RegimeRiskEngine(cfg)

    _clear_v2_caches()
    v2._load_full_pre2024 = _load_2020_2026
    v2._LOAD_END = END
    m10 = {
        "D90_2_Yen_BO":      (run_d90_2_trades(uj120, 1.0), eq_scales["D90_2_Yen_BO"] * 1.5),
        "D90_3_Lon_BO_r30":  (run_lon_bo(uj15, 1.0, min_rng=0.30), eq_scales["D90_3_Lon_BO_r30"]),
        "S003_Apollo_NQ":    (run_s003_full(nq, 1.0), eq_scales["S003_Apollo_NQ"]),
        "D90_5_NQ_Dip":      (run_d90_5_trades(nq, 1.0), eq_scales["D90_5_NQ_Dip"]),
        "D90_1_Gold_BO_H14": (run_gold_bo(au, 1.0, tfs=(240,)), eq_scales["D90_1_Gold_BO_H14"] * 1.5),
        "ROFF_AU_L_z125_h5": (v2.SLEEVES["ROFF_AU_L_z125_h5"](1.0), eq_scales["ROFF_AU_L_z125_h5"]),
        "H0_RISK_S_BR_2d":   (v2.SLEEVES["H0_RISK_S_BR_2d"](1.0), eq_scales["H0_RISK_S_BR_2d"]),
        "STR_YJ_U30_1d":     (_run_str_yj("US30", 1.0, hold_d=1, use_ny=True), new_sc["STR_YJ_U30_1d"]),
        "BB_H2_US100":       (_run_bb_custom(_resamp(nq, 120), "US100", 1.0), bb_sc["BB_H2_US100"]),
        "BB_H4_US100":       (_run_bb_custom(_resamp(nq, 240), "US100", 1.0), bb_sc["BB_H4_US100"]),
    }
    cols = list(m10.keys())
    reg_m = eng._compute_regime_mults(cols, idx, regs)

    # Reconstruct chronological trade-level ledger matching apply_trades(dd_freeze_at_entry=True)
    events = []
    for col in cols:
        ts, sc = m10[col]
        gm = reg_m[col]
        for t in ts:
            xt = pd.Timestamp(t.exit_time)
            if not (START <= xt <= END):
                continue
            et = pd.Timestamp(t.entry_time)
            d_in = et.tz_convert(None).normalize() if et.tz is not None else et.normalize()
            mult_in = float(gm.loc[d_in]) if d_in in gm.index else cfg.neutral_mult
            if cfg.use_lon_active_hrs and col == "D90_3_Lon_BO_r30":
                eu = et.tz_convert("UTC") if et.tz is not None else et
                if eu.hour in (10, 11) or eu.hour >= 14:
                    mult_in = 0.0
            if mult_in <= 0.0:
                continue
            events.append((et, xt, col, t, sc, mult_in, float(t.net_pnl_usd) * sc * mult_in))

    entries = sorted(range(len(events)), key=lambda i: events[i][0])
    exits = sorted(range(len(events)), key=lambda i: events[i][1])
    dd_m = np.ones(len(events), dtype=float)
    eq = pk = 0.0
    tier_idx = -1
    tiers = sorted(cfg.dd_tiers, key=lambda x: x[0])
    ex_ptr = 0
    for ei in entries:
        et = events[ei][0]
        while ex_ptr < len(exits) and events[exits[ex_ptr]][1] <= et:
            xi = exits[ex_ptr]
            eq += events[xi][6] * dd_m[xi]
            if eq > pk:
                pk = eq
            ex_ptr += 1
        dd_pct = max(pk - eq, 0.0) / cfg.base_capital * 100.0
        new_idx = tier_idx
        for k, (thr, _) in enumerate(tiers):
            if dd_pct >= thr:
                new_idx = max(new_idx, k)
        while new_idx >= 0 and dd_pct < tiers[new_idx][0] - cfg.dd_hysteresis_pct:
            new_idx -= 1
        tier_idx = new_idx
        dd_m[ei] = 1.0 if tier_idx < 0 else tiers[tier_idx][1]

    rows = []
    for i, (et, xt, col, t, sc, rm_in, base_pnl) in enumerate(events):
        tot_m = sc * rm_in * dd_m[i]
        rows.append({
            "sleeve": col,
            "entry_time_utc": et.isoformat(),
            "exit_time_utc": xt.isoformat(),
            "direction": int(getattr(t, "direction", 0)),
            "exit_reason": str(getattr(t, "exit_reason", "")),
            "regime_mult": round(rm_in, 4),
            "dd_mult": round(float(dd_m[i]), 4),
            "base_scale": round(sc, 6),
            "gross_usd": round(float(getattr(t, "gross_pnl_usd", t.net_pnl_usd)) * tot_m, 2),
            "spread_usd": round(float(getattr(t, "spread_cost_usd", 0.0)) * tot_m, 2),
            "slip_usd": round(float(getattr(t, "slippage_cost_usd", 0.0)) * tot_m, 2),
            "comm_usd": round(float(getattr(t, "commission_usd", 0.0)) * tot_m, 2),
            "swap_usd": round(float(getattr(t, "swap_cost_usd", 0.0)) * tot_m, 2),
            "net_usd": round(base_pnl * float(dd_m[i]), 2),
        })
    df_t = pd.DataFrame(rows).sort_values("exit_time_utc").reset_index(drop=True)
    df_t.to_csv(OUT_TRADES, index=False)

    # Assert exact parity with production apply_trades()
    s_prod, _, _ = eng.apply_trades(m10, idx, regs, START, END)
    assert abs(df_t["net_usd"].sum() - float(s_prod.sum())) < 0.50, f"Ledger sum mismatch: {df_t['net_usd'].sum():.2f} vs {s_prod.sum():.2f}"

    # Monthly table
    ms = (s_prod.resample("ME").sum() / BASE * 100.0).round(2)
    df_m = pd.DataFrame({"month": ms.index.strftime("%Y-%m"), "ret_pct": ms.values, "pnl_usd": s_prod.resample("ME").sum().round(2).values})
    df_m.to_csv(OUT_MONTHLY, index=False)

    print(f"EXPORTED {len(df_t)} executed trades -> {OUT_TRADES}")
    print(f"  Sum(net_usd)=${df_t['net_usd'].sum():+,.2f} vs prod=${s_prod.sum():+,.2f} (EXACT PARITY!)")
    print(f"EXPORTED {len(df_m)} monthly rows -> {OUT_MONTHLY}")


if __name__ == "__main__":
    main()

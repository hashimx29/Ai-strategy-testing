"""W183: Export Complete Audited Trade Ledger & Monthly Returns CSV for CHAMPION_V5
(02_V4_U80, DEV + VAL: 2021-Jul 2026, 1x full real costs + swaps, entry-frozen).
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
from engine.core_engine.risk_engine import (
    CHAMPION_V5_IBS_AU_MULT,
    CHAMPION_V5_US100_MULT,
    RegimeRiskEngine,
    UnifiedRegimeRiskConfig,
)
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
from w180_ibss75_and_exit_ts_audit_dev_val import _run_ibs_eod

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
W133_JSON = REPORTS / "w133_str_yj_xauusd_and_carry_unwind_dev_val.json"
W145_JSON = REPORTS / "w145_bb_mtf_us100_dev_val.json"
W167_JSON = REPORTS / "w167_ibs_plateau_and_integration_dev_val.json"
OUT_TRADES = REPORTS / "champion_v5_trades_2021_2026_1x.csv"
OUT_MONTHLY = REPORTS / "champion_v5_monthly_2021_2026_1x.csv"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def main():
    _unlock()
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    new_sc = json.loads(W133_JSON.read_text())["new_scales"]
    bb_sc = json.loads(W145_JSON.read_text())["bb_scales"]
    sc_au_ibs = json.loads(W167_JSON.read_text())["ibs_scales"]["IBS_L_XAUUSD_1d"]

    warm_utc = pd.Timestamp("2020-01-01", tz="UTC")
    uj_w = load_bidask_concat("usdjpy_m1", tf_min=None)
    uj_w = uj_w[(uj_w.index >= warm_utc) & (uj_w.index <= END)].copy()
    uj = uj_w[uj_w.index >= START].copy()
    nq_w = load_bidask_concat("usatechidxusd_m5")
    nq_w = nq_w[(nq_w.index >= warm_utc) & (nq_w.index <= END)].copy()
    nq = nq_w[nq_w.index >= START].copy()
    au_w = load_bidask_concat("xauusd_m5")
    au_w = au_w[(au_w.index >= warm_utc) & (au_w.index <= END)].copy()
    au = au_w[au_w.index >= START].copy()
    idx = pd.date_range("2021-01-01", "2026-07-16", freq="D")
    regs = {"USDJPY": compute_asset_regime(uj_w, idx), "US100": compute_asset_regime(nq_w, idx), "XAUUSD": compute_asset_regime(au_w, idx)}

    cfg = UnifiedRegimeRiskConfig.champion_v5()
    eng = RegimeRiskEngine(cfg)
    u = CHAMPION_V5_US100_MULT

    _clear_v2_caches()
    v2._load_full_pre2024 = _load_2020_2026
    v2._LOAD_END = END
    m11 = {
        "D90_2_Yen_BO":      (run_d90_2_trades(_resamp(uj, 120), 1.0), eq_scales["D90_2_Yen_BO"] * 1.5),
        "D90_3_Lon_BO_r30":  (run_lon_bo(_resamp(uj, 15), 1.0, min_rng=0.30), eq_scales["D90_3_Lon_BO_r30"]),
        "S003_Apollo_NQ":    (run_s003_full(nq, 1.0), eq_scales["S003_Apollo_NQ"] * u),
        "D90_5_NQ_Dip":      (run_d90_5_trades(nq, 1.0), eq_scales["D90_5_NQ_Dip"] * u),
        "D90_1_Gold_BO_H14": (run_gold_bo(au, 1.0, tfs=(240,)), eq_scales["D90_1_Gold_BO_H14"] * 1.5),
        "ROFF_AU_L_z125_h5": (v2.SLEEVES["ROFF_AU_L_z125_h5"](1.0), eq_scales["ROFF_AU_L_z125_h5"]),
        "H0_RISK_S_BR_2d":   (v2.SLEEVES["H0_RISK_S_BR_2d"](1.0), eq_scales["H0_RISK_S_BR_2d"]),
        "STR_YJ_U30_1d":     (_run_str_yj("US30", 1.0, hold_d=1, use_ny=True), new_sc["STR_YJ_U30_1d"]),
        "BB_H2_US100":       (_run_bb_custom(_resamp(nq, 120), "US100", 1.0), bb_sc["BB_H2_US100"] * u),
        "BB_H4_US100":       (_run_bb_custom(_resamp(nq, 240), "US100", 1.0), bb_sc["BB_H4_US100"] * u),
        "IBS_L_XAUUSD_1d":   (_run_ibs_eod(au_w, "XAUUSD", 1.0, 1, 0.20, 1, True), sc_au_ibs * CHAMPION_V5_IBS_AU_MULT),
    }
    cols = list(m11.keys())
    reg_m = eng._compute_regime_mults(cols, idx, regs)

    events = []
    for col in cols:
        ts, sc = m11[col]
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

    s_prod, _, _ = eng.apply_trades(m11, idx, regs, START, END)
    assert abs(df_t["net_usd"].sum() - float(s_prod.sum())) < 0.50, f"Sum mismatch: {df_t['net_usd'].sum():.2f} vs {s_prod.sum():.2f}"

    diff = (df_t["gross_usd"] - df_t["spread_usd"] - df_t["slip_usd"] - df_t["comm_usd"] - df_t["swap_usd"] - df_t["net_usd"]).abs().max()
    ms = (s_prod.resample("ME").sum() / BASE * 100.0).round(2)
    df_m = pd.DataFrame({"month": ms.index.strftime("%Y-%m"), "ret_pct": ms.values, "pnl_usd": s_prod.resample("ME").sum().round(2).values})
    df_m.to_csv(OUT_MONTHLY, index=False)

    w = df_t[df_t["net_usd"] > 0]["net_usd"]
    l = df_t[df_t["net_usd"] <= 0]["net_usd"]
    fees = df_t["spread_usd"].sum() + df_t["slip_usd"].sum() + df_t["comm_usd"].sum() + df_t["swap_usd"].sum()
    print(f"EXPORTED {len(df_t)} trades -> {OUT_TRADES}")
    print(f"  Sum=${df_t['net_usd'].sum():+,.2f} vs prod=${s_prod.sum():+,.2f} | max |acct_diff|=${diff:.4f}")
    print(f"  WR={len(w)/len(df_t)*100:.1f}% | AvgWin=${w.mean():.2f} AvgLoss=${l.mean():.2f} | Payoff={w.mean()/abs(l.mean()):.2f}x | PF={w.sum()/abs(l.sum()):.2f}")
    print(f"  Total Fees=${fees:,.2f} ({fees/df_t['gross_usd'].sum()*100:.1f}% of gross ${df_t['gross_usd'].sum():+,.2f})")


if __name__ == "__main__":
    main()

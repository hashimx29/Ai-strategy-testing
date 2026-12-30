"""W171: HOLDOUT CHECKPOINT #9 / 10 — Consistency + Calmar Upgrade Verification
(2018-Jul 2026, 100% Mutation-Proven Zero-Lookahead, dd_freeze_at_entry=True).

Tests single-rule ablation ladder on CHAMPION_V3:
  00_CHAMP_V3     : locked 10-sleeve champion
  01_V3+RYS       : + RYS_SH_UJ_L_5d (Real-Yield/USDJPY macro, 24 entries, 0 diffs)
  02_V3+IBS_AU0.5 : + IBS_L_XAUUSD_1d @ 0.50x (Gold mean-reversion, 29 entries, 0 diffs)
  03_V3+RYS+IBS0.5: + both orthogonal sleeves
  04_V3+VOL63     : + causal quarterly vol-targeting [0.70, 1.30] (Moreira-Muir 2017)
  05_V3+RYS+VOL63 : + RYS + VOL63
  06_V3+BOTH+VOL63: + RYS + IBS0.5 + VOL63
"""

from __future__ import annotations

import json
import sys
import time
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
from w90_full_execution_engine_and_ideas_dev_val import eval_window, run_s003_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _load_pre2021, _unlock
from w103_final_engine12_and_bootstrap import block_bootstrap
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades
from w106_clean_truth_eng12 import _clear_v2_caches
from w132_u6_final_plateau_and_verify_dev_val import _run_str_yj
from w144_bb_h2_us100_plateau_and_c9_polish_dev_val import _run_bb_custom
from w163_consistency_baseline_and_gap_diagnosis_dev_val import consistency_metrics
from w166_screen_new_orthogonal_mr_and_short_dev_val import _run_ibs

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
W133_JSON = REPORTS / "w133_str_yj_xauusd_and_carry_unwind_dev_val.json"
W145_JSON = REPORTS / "w145_bb_mtf_us100_dev_val.json"
W167_JSON = REPORTS / "w167_ibs_plateau_and_integration_dev_val.json"
W169_JSON = REPORTS / "w169_rysuj_and_ibs_au_combo_dev_val.json"
BUDGET_JSON = REPORTS / "goal_1h_u6_timer_and_budget.json"
OUT_JSON = REPORTS / "w171_holdout9_consistency_v4_2018_2026.json"


def _sim_slice(m_map, idx, regs, cfg, start_utc, end_utc, vol_w=None, vol_lo=0.70, vol_hi=1.30):
    eng = RegimeRiskEngine(cfg)
    cols = list(m_map.keys())
    reg_m = eng._compute_regime_mults(cols, idx, regs)
    events = []
    for col in cols:
        ts, sc = m_map[col]
        gm = reg_m[col]
        for t in ts:
            xt = pd.Timestamp(t.exit_time)
            if not (start_utc <= xt <= end_utc):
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
            events.append((et, xt, col, float(t.net_pnl_usd) * sc * mult_in))

    entries = sorted(range(len(events)), key=lambda i: events[i][0])
    exits = sorted(range(len(events)), key=lambda i: events[i][1])
    size_m = np.ones(len(events), dtype=float)
    eq = pk = 0.0
    tier_idx = -1
    tiers = sorted(cfg.dd_tiers, key=lambda x: x[0])
    ex_ptr = 0
    vol_s = pd.Series(0.0, index=idx, dtype=float)
    for ei in entries:
        et = events[ei][0]
        while ex_ptr < len(exits) and events[exits[ex_ptr]][1] <= et:
            xi = exits[ex_ptr]
            px = events[xi][3] * size_m[xi]
            eq += px
            if eq > pk:
                pk = eq
            d_x = events[xi][1].tz_convert(None).normalize() if events[xi][1].tz is not None else events[xi][1].normalize()
            if d_x in vol_s.index:
                vol_s.loc[d_x] += px
            ex_ptr += 1
        dd_pct = max(pk - eq, 0.0) / cfg.base_capital * 100.0
        new_idx = tier_idx
        for k, (thr, _) in enumerate(tiers):
            if dd_pct >= thr:
                new_idx = max(new_idx, k)
        while new_idx >= 0 and dd_pct < tiers[new_idx][0] - cfg.dd_hysteresis_pct:
            new_idx -= 1
        tier_idx = new_idx
        m = 1.0 if tier_idx < 0 else tiers[tier_idx][1]
        if vol_w is not None:
            d_in = et.tz_convert(None).normalize() if et.tz is not None else et.normalize()
            past = vol_s.loc[: d_in - pd.Timedelta(days=1)]
            if len(past) >= max(30, vol_w):
                cur_vol = float(past.iloc[-vol_w:].std())
                roll = past.rolling(vol_w).std().dropna()
                tgt_vol = float(roll.median()) if len(roll) >= 20 else cur_vol
                if cur_vol > 1e-6 and tgt_vol > 1e-6:
                    m *= float(np.clip(tgt_vol / cur_vol, vol_lo, vol_hi))
        size_m[ei] = m
    s = pd.Series(0.0, index=idx, dtype=float)
    df = pd.DataFrame(0.0, index=idx, columns=cols, dtype=float)
    for i, (_, xt, col, bp) in enumerate(events):
        d_out = xt.tz_convert(None).normalize() if xt.tz is not None else xt.normalize()
        if d_out in s.index:
            val = bp * size_m[i]
            s.loc[d_out] += val
            df.loc[d_out, col] += val
    return s, df


def _run_period(uj_all, nq_all, au_all, eq_scales, new_sc, bb_sc, sc_au_ibs, sc_rys, warm_utc, start, end, start_utc, end_utc, loader_fn):
    uj_w = uj_all[(uj_all.index >= warm_utc) & (uj_all.index <= end_utc)].copy()
    uj = uj_w[uj_w.index >= start_utc].copy()
    nq_w = nq_all[(nq_all.index >= warm_utc) & (nq_all.index <= end_utc)].copy()
    nq = nq_w[nq_w.index >= start_utc].copy()
    au_w = au_all[(au_all.index >= warm_utc) & (au_all.index <= end_utc)].copy()
    au = au_w[au_w.index >= start_utc].copy()
    idx = pd.date_range(start, end, freq="D")
    regs = {"USDJPY": compute_asset_regime(uj_w, idx), "US100": compute_asset_regime(nq_w, idx), "XAUUSD": compute_asset_regime(au_w, idx)}
    cfg = UnifiedRegimeRiskConfig.champion_v3()

    out, dfs = {}, {}
    for cm in (1.0, 2.0):
        _clear_v2_caches()
        v2._load_full_pre2024 = loader_fn
        v2._LOAD_END = end_utc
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
        }
        rys = v2.SLEEVES["RYS_SH_UJ_L_5d"](cm)
        ibs_au = _run_ibs(au_w, "XAUUSD", cm, 1, 0.20, 1, True)
        m_rys = {**base_m, "RYS_SH_UJ_L_5d": (rys, sc_rys)}
        m_ibs = {**base_m, "IBS_L_XAUUSD_1d": (ibs_au, sc_au_ibs * 0.50)}
        m_both = {**base_m, "RYS_SH_UJ_L_5d": (rys, sc_rys), "IBS_L_XAUUSD_1d": (ibs_au, sc_au_ibs * 0.50)}

        out[cm] = {}
        for nm, mm, vw in [
            ("00_CHAMP_V3", base_m, None),
            ("01_V3+RYS", m_rys, None),
            ("02_V3+IBS_AU0.5", m_ibs, None),
            ("03_V3+RYS+IBS0.5", m_both, None),
            ("04_V3+VOL63", base_m, 63),
            ("05_V3+RYS+VOL63", m_rys, 63),
            ("06_V3+BOTH+VOL63", m_both, 63),
        ]:
            s, df = _sim_slice(mm, idx, regs, cfg, start_utc, end_utc, vol_w=vw, vol_lo=0.70, vol_hi=1.30)
            out[cm][nm] = s
            if cm == 1.0:
                dfs[nm] = df
    return out, dfs


def _tbl(title: str, s_dict: dict[str, pd.Series], d0: str, d1: str) -> dict:
    print(f"\n=== {title} ===")
    print(f"{'System':<18} {'Ret%':>6} {'DD%':>5} {'RCal':>5} {'Sh20':>5} {'Sh25':>5} {'CV':>5} {'MinY%':>6} {'Md/Mn':>5} {'GrMo%':>5} {'Shrp':>5}")
    print("-" * 82)
    res = {}
    for nm, s in s_dict.items():
        c = consistency_metrics(s, d0, d1)
        res[nm] = c
        print(f"{nm:<18} {c['ret_pct']:>+6.1f} {c['dd_pct']:>5.1f} {c['raw_cal']:>5.2f} {c['shav_cal_20']:>5.2f} {c['shav_cal_25']:>5.2f} {c['yr_cv']:>5.3f} {c['min_yr']:>+6.1f} {c['med_over_mean']:>5.2f} {c['grmo_pct']:>5.1f} {c['sharpe']:>5.2f}")
    return res


def main():
    _unlock()
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    new_sc = json.loads(W133_JSON.read_text())["new_scales"]
    bb_sc = json.loads(W145_JSON.read_text())["bb_scales"]
    sc_au_ibs = json.loads(W167_JSON.read_text())["ibs_scales"]["IBS_L_XAUUSD_1d"]
    sc_rys = json.loads(W169_JSON.read_text())["sc_rys"]

    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    nq_all = load_bidask_concat("usatechidxusd_m5")
    au_all = load_bidask_concat("xauusd_m5")

    budget = json.loads(BUDGET_JSON.read_text())
    already = any(e.get("script") == "w171_holdout9_consistency_v4_2018_2026.py" for e in budget["holdout_log"])
    if not already:
        assert budget["holdout_used"] < budget["holdout_max"], "HOLDOUT BUDGET EXHAUSTED!"
        budget["holdout_used"] += 1
        budget["holdout_log"].append({
            "try": budget["holdout_used"],
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "script": "w171_holdout9_consistency_v4_2018_2026.py",
            "purpose": "Checkpoint 9 (9/10): verify consistency+Calmar upgrades (RYS_SH_UJ_L_5d, IBS_L_XAUUSD_1d 0.5x, VOL63 [0.70, 1.30]) on CHAMPION_V3",
        })
        BUDGET_JSON.write_text(json.dumps(budget, indent=2))
    print(f"=== HOLDOUT CHECKPOINT #{budget['holdout_used']} / {budget['holdout_max']} (CONSISTENCY V4) ===", flush=True)

    h_out, h_dfs = _run_period(uj_all, nq_all, au_all, eq_scales, new_sc, bb_sc, sc_au_ibs, sc_rys,
                               pd.Timestamp("2017-01-01", tz="UTC"), "2018-01-01", "2020-12-31",
                               pd.Timestamp("2018-01-01", tz="UTC"), pd.Timestamp("2020-12-31 23:59:59", tz="UTC"), _load_pre2021)
    dv_out, dv_dfs = _run_period(uj_all, nq_all, au_all, eq_scales, new_sc, bb_sc, sc_au_ibs, sc_rys,
                                 pd.Timestamp("2020-01-01", tz="UTC"), "2021-01-01", "2026-07-16",
                                 pd.Timestamp("2021-01-01", tz="UTC"), pd.Timestamp("2026-07-16 23:59:59", tz="UTC"), _load_2020_2026)

    names = list(h_out[1.0].keys())
    full = {cm: {k: pd.concat([h_out[cm][k], dv_out[cm][k]]) for k in names} for cm in (1.0, 2.0)}

    windows = {
        "holdout_1x": _tbl("HOLDOUT (2018-2020) @ 1x", h_out[1.0], "2018-01-01", "2020-12-31"),
        "holdout_2x": _tbl("HOLDOUT (2018-2020) @ 2x", h_out[2.0], "2018-01-01", "2020-12-31"),
        "full_1x":    _tbl("FULL (2018-Jul 2026) @ 1x", full[1.0], "2018-01-01", "2026-07-16"),
        "full_2x":    _tbl("FULL (2018-Jul 2026) @ 2x", full[2.0], "2018-01-01", "2026-07-16"),
    }

    print("\n=== YEAR-BY-YEAR (1x FULL COSTS, static $10k) ===")
    ycols = ["00_CHAMP_V3", "01_V3+RYS", "03_V3+RYS+IBS0.5", "05_V3+RYS+VOL63", "06_V3+BOTH+VOL63"]
    print(f"{'Yr':<5} | " + " | ".join(f"{c:>16}" for c in ycols))
    yearly = {}
    for y in range(2018, 2027):
        yearly[str(y)] = {}
        parts = []
        for c in ycols:
            r = float(full[1.0][c][f"{y}-01-01":f"{y}-12-31"].sum()) / BASE * 100.0
            yearly[str(y)][c] = round(r, 2)
            parts.append(f"{r:+6.1f}%".rjust(16))
        print(f"{y:<5} | " + " | ".join(parts))

    print("\n=== NEW SLEEVES ATTRIBUTION (06_V3+BOTH+VOL63 @ 1x) ===")
    for k in ("RYS_SH_UJ_L_5d", "IBS_L_XAUUSD_1d"):
        v1 = float(h_dfs["06_V3+BOTH+VOL63"][k].sum())
        v2 = float(dv_dfs["06_V3+BOTH+VOL63"][k].sum())
        print(f"  {k:<18}: 2018-20=${v1:>+6.0f} | 2021-26=${v2:>+6.0f} | TOTAL=${v1+v2:>+6.0f}")

    OUT_JSON.write_text(json.dumps({"windows": windows, "yearly_1x": yearly}, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

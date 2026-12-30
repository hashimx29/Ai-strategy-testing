"""W169: Test RYS_SH_UJ_L_5d (Real-Yield/USDJPY macro sleeve) + IBS_L_XAUUSD_1d
+ Mild Causal Vol-Stabilization on CHAMPION_V3 (DEV + VAL ONLY, 2018-2020 SEALED).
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
from w76_combined_11_book_2018_2026 import _resamp
from w87_cost_avoidance_top5_2021_2026 import run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import eval_window, run_s003_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _unlock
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
OUT_JSON = REPORTS / "w169_rysuj_and_ibs_au_combo_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def _eq_scale(trades, target_med_loss: float = 30.0) -> float:
    ls = [abs(float(t.net_pnl_usd)) for t in trades if START <= pd.Timestamp(t.exit_time) <= END and float(t.net_pnl_usd) < 0]
    if not ls:
        return 1.0
    return round(target_med_loss / float(np.median(ls)), 6)


def _sim_with_vol(m_map, idx, regs, cfg, vol_w=None, vol_lo=0.70, vol_hi=1.30):
    eng = RegimeRiskEngine(cfg)
    cols = list(m_map.keys())
    reg_m = eng._compute_regime_mults(cols, idx, regs)
    events = []
    for col in cols:
        ts, sc = m_map[col]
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
    for i, (_, xt, _, bp) in enumerate(events):
        d_out = xt.tz_convert(None).normalize() if xt.tz is not None else xt.normalize()
        if d_out in s.index:
            s.loc[d_out] += bp * size_m[i]
    return s


def _row(name: str, s: pd.Series) -> dict:
    c = consistency_metrics(s)
    d = eval_window(s, pd.Timestamp("2021-01-01"), pd.Timestamp("2023-12-31"))
    v = eval_window(s, pd.Timestamp("2024-01-01"), pd.Timestamp("2026-07-16"))
    print(f"  {name:<26} | RCal={c['raw_cal']:4.2f} Sh20={c['shav_cal_20']:4.2f} Sh25={c['shav_cal_25']:4.2f} | DD={c['dd_pct']:3.1f}% CV={c['yr_cv']:.3f} MinY={c['min_yr']:+5.1f}% Md/Mn={c['med_over_mean']:.2f} Gr={c['grmo_pct']:4.1f}% | D:{d['calmar']:4.2f} V:{v['calmar']:4.2f}")
    return {**c, "dev_cal": d["calmar"], "val_cal": v["calmar"]}


def main():
    _unlock()
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    new_sc = json.loads(W133_JSON.read_text())["new_scales"]
    bb_sc = json.loads(W145_JSON.read_text())["bb_scales"]
    sc_au_ibs = json.loads(W167_JSON.read_text())["ibs_scales"]["IBS_L_XAUUSD_1d"]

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

    _clear_v2_caches()
    v2._load_full_pre2024 = _load_2020_2026
    v2._LOAD_END = END
    rys_1x = v2.SLEEVES["RYS_SH_UJ_L_5d"](1.0)
    sc_rys = _eq_scale(rys_1x, 30.0)
    print(f"RYS_SH_UJ_L_5d eq scale ($30 med loss): {sc_rys}")
    by_y = {}
    for t in rys_1x:
        xt = pd.Timestamp(t.exit_time)
        if START <= xt <= END:
            by_y[str(xt.year)] = round(by_y.get(str(xt.year), 0.0) + float(t.net_pnl_usd) * sc_rys, 0)
    print(f"RYS_SH_UJ_L_5d yearly (1x scaled): {by_y}")

    res = {"sc_rys": sc_rys, "rys_yearly": by_y, "combos": {}}
    for cm in (1.0, 2.0):
        _clear_v2_caches()
        v2._load_full_pre2024 = _load_2020_2026
        v2._LOAD_END = END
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
        ibs_au = _run_ibs(au_w, "XAUUSD", cm, 1, 0.20, 1, True)
        rys = v2.SLEEVES["RYS_SH_UJ_L_5d"](cm)

        m_ibs = {**base_m, "IBS_L_XAUUSD_1d": (ibs_au, sc_au_ibs * 0.50)}
        m_rys = {**base_m, "RYS_SH_UJ_L_5d": (rys, sc_rys)}
        m_both = {**base_m, "IBS_L_XAUUSD_1d": (ibs_au, sc_au_ibs * 0.50), "RYS_SH_UJ_L_5d": (rys, sc_rys)}
        m_both_05 = {**base_m, "IBS_L_XAUUSD_1d": (ibs_au, sc_au_ibs * 0.50), "RYS_SH_UJ_L_5d": (rys, sc_rys * 0.50)}

        print(f"\n=== W169 RYS + IBS_AU + VOL-TARGET COMBOS @ {cm:.0f}x (2021-Jul 2026) ===")
        res["combos"][f"{cm:.0f}x"] = {
            "00_CHAMP_V3":          _row("00_CHAMP_V3", _sim_with_vol(base_m, idx, regs, cfg)),
            "01_V3+RYS":            _row("01_V3+RYS", _sim_with_vol(m_rys, idx, regs, cfg)),
            "02_V3+IBS0.5":         _row("02_V3+IBS0.5", _sim_with_vol(m_ibs, idx, regs, cfg)),
            "03_V3+IBS0.5+RYS":     _row("03_V3+IBS0.5+RYS", _sim_with_vol(m_both, idx, regs, cfg)),
            "04_V3+IBS0.5+RYS0.5":  _row("04_V3+IBS0.5+RYS0.5", _sim_with_vol(m_both_05, idx, regs, cfg)),
            "05_V3+IBS0.5+VOL63":   _row("05_V3+IBS0.5+VOL63", _sim_with_vol(m_ibs, idx, regs, cfg, vol_w=63, vol_lo=0.70, vol_hi=1.30)),
            "06_V3+RYS+VOL63":      _row("06_V3+RYS+VOL63", _sim_with_vol(m_rys, idx, regs, cfg, vol_w=63, vol_lo=0.70, vol_hi=1.30)),
            "07_V3+BOTH+VOL63":     _row("07_V3+BOTH+VOL63", _sim_with_vol(m_both, idx, regs, cfg, vol_w=63, vol_lo=0.70, vol_hi=1.30)),
            "08_V3+BOTH0.5+VOL63":  _row("08_V3+BOTH0.5+VOL63", _sim_with_vol(m_both_05, idx, regs, cfg, vol_w=63, vol_lo=0.70, vol_hi=1.30)),
        }

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

"""W164: Test Explainable Anti-Skew & Consistency Risk Rules on CHAMPION_V3
(DEV + VAL ONLY: 2021-Jul 2026; 2018-2020 SEALED).

Tests:
  1) Same-asset concurrency damping (scale k-th simultaneous open trade on same asset)
  2) Strictly causal expanding-median realized-vol targeting (W=42, 63, 126)
  3) Asset-class balance (reduce US100 4-sleeve stack vs USDJPY/XAUUSD 2-sleeve)
  4) Smooth DD throttle tiers
  5) Best-of-each diagnostic combinations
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
from w163_consistency_baseline_and_gap_diagnosis_dev_val import consistency_metrics

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
W133_JSON = REPORTS / "w133_str_yj_xauusd_and_carry_unwind_dev_val.json"
W145_JSON = REPORTS / "w145_bb_mtf_us100_dev_val.json"
OUT_JSON = REPORTS / "w164_consistency_risk_rules_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")

ASSET_OF = {
    "D90_2_Yen_BO": "USDJPY",
    "D90_3_Lon_BO_r30": "USDJPY",
    "S003_Apollo_NQ": "US100",
    "D90_5_NQ_Dip": "US100",
    "BB_H2_US100": "US100",
    "BB_H4_US100": "US100",
    "D90_1_Gold_BO_H14": "XAUUSD",
    "ROFF_AU_L_z125_h5": "XAUUSD",
    "H0_RISK_S_BR_2d": "BRENT",
    "STR_YJ_U30_1d": "US30",
}


def _sim_custom(
    m10: dict,
    idx: pd.DatetimeIndex,
    regs: dict,
    cfg: UnifiedRegimeRiskConfig,
    overlap_mode: str | None = None,  # None | "half" | "sqrt" | "cap2" | "p75"
    vol_w: int | None = None,
    vol_lo: float = 0.65,
    vol_hi: float = 1.40,
    us100_mult: float = 1.0,
    asset_cap_mult: float = 1.0,
) -> pd.Series:
    """Strictly causal chronological trade-level sim with optional anti-skew overlays."""
    eng = RegimeRiskEngine(cfg)
    cols = list(m10.keys())
    reg_m = eng._compute_regime_mults(cols, idx, regs)

    events = []
    for col in cols:
        ts, sc = m10[col]
        if ASSET_OF[col] == "US100":
            sc = sc * us100_mult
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
            events.append((et, xt, col, ASSET_OF[col], float(t.net_pnl_usd) * sc * mult_in))

    # Optional causal daily vol series from realized closed equity (shifted t-1)
    entries = sorted(range(len(events)), key=lambda i: events[i][0])
    exits = sorted(range(len(events)), key=lambda i: events[i][1])
    size_m = np.ones(len(events), dtype=float)
    eq = pk = 0.0
    tier_idx = -1
    tiers = sorted(cfg.dd_tiers, key=lambda x: x[0])
    ex_ptr = 0
    open_by_asset: dict[str, list[pd.Timestamp]] = {}
    daily_realized: dict[pd.Timestamp, float] = {}
    day_list = list(idx)
    vol_series = pd.Series(0.0, index=idx, dtype=float)

    for ei in entries:
        et = events[ei][0]
        asset = events[ei][3]
        while ex_ptr < len(exits) and events[exits[ex_ptr]][1] <= et:
            xi = exits[ex_ptr]
            pnl_x = events[xi][4] * size_m[xi]
            eq += pnl_x
            if eq > pk:
                pk = eq
            d_x = events[xi][1].tz_convert(None).normalize() if events[xi][1].tz is not None else events[xi][1].normalize()
            daily_realized[d_x] = daily_realized.get(d_x, 0.0) + pnl_x
            if d_x in vol_series.index:
                vol_series.loc[d_x] += pnl_x
            ex_ptr += 1

        # DD tier
        dd_pct = max(pk - eq, 0.0) / cfg.base_capital * 100.0
        new_idx = tier_idx
        for k, (thr, _) in enumerate(tiers):
            if dd_pct >= thr:
                new_idx = max(new_idx, k)
        while new_idx >= 0 and dd_pct < tiers[new_idx][0] - cfg.dd_hysteresis_pct:
            new_idx -= 1
        tier_idx = new_idx
        m = 1.0 if tier_idx < 0 else tiers[tier_idx][1]

        # Same-asset concurrency damping
        if overlap_mode is not None:
            lst = [xt_o for xt_o in open_by_asset.get(asset, []) if xt_o > et]
            k_open = len(lst)
            if k_open >= 1:
                if overlap_mode == "half":
                    m *= 0.50 ** k_open
                elif overlap_mode == "p75":
                    m *= 0.75 ** k_open
                elif overlap_mode == "sqrt":
                    m *= 1.0 / np.sqrt(k_open + 1)
                elif overlap_mode == "cap2" and k_open >= 2:
                    m = 0.0
            lst.append(events[ei][1])
            open_by_asset[asset] = lst

        # Causal portfolio vol targeting (strictly realized <= d_in - 1)
        if vol_w is not None:
            d_in = et.tz_convert(None).normalize() if et.tz is not None else et.normalize()
            past = vol_series.loc[: d_in - pd.Timedelta(days=1)]
            if len(past) >= max(30, vol_w):
                cur_vol = float(past.iloc[-vol_w:].std())
                # expanding median of rolling std
                roll = past.rolling(vol_w).std().dropna()
                tgt_vol = float(roll.median()) if len(roll) >= 20 else cur_vol
                if cur_vol > 1e-6 and tgt_vol > 1e-6:
                    vm = float(np.clip(tgt_vol / cur_vol, vol_lo, vol_hi))
                    m *= vm

        size_m[ei] = m

    s = pd.Series(0.0, index=idx, dtype=float)
    for i, (_, xt, _, _, base_pnl) in enumerate(events):
        d_out = xt.tz_convert(None).normalize() if xt.tz is not None else xt.normalize()
        if d_out in s.index:
            s.loc[d_out] += base_pnl * size_m[i]
    return s


def _row(name: str, s: pd.Series) -> dict:
    c = consistency_metrics(s)
    print(f"  {name:<26} | RCal={c['raw_cal']:4.2f} Sh20={c['shav_cal_20']:4.2f} Sh25={c['shav_cal_25']:4.2f} | DD={c['dd_pct']:3.1f}% CV={c['yr_cv']:.3f} MinY={c['min_yr']:+5.1f}% Med/Mn={c['med_over_mean']:.2f} Gr={c['grmo_pct']:4.1f}% | Ret={c['ret_pct']:+5.1f}%")
    return c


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

    res = {}
    for cm in (1.0, 2.0):
        _clear_v2_caches()
        v2._load_full_pre2024 = _load_2020_2026
        v2._LOAD_END = END
        m10 = {
            "D90_2_Yen_BO":      (run_d90_2_trades(uj120, cm), eq_scales["D90_2_Yen_BO"] * 1.5),
            "D90_3_Lon_BO_r30":  (run_lon_bo(uj15, cm, min_rng=0.30), eq_scales["D90_3_Lon_BO_r30"]),
            "S003_Apollo_NQ":    (run_s003_full(nq, cm), eq_scales["S003_Apollo_NQ"]),
            "D90_5_NQ_Dip":      (run_d90_5_trades(nq, cm), eq_scales["D90_5_NQ_Dip"]),
            "D90_1_Gold_BO_H14": (run_gold_bo(au, cm, tfs=(240,)), eq_scales["D90_1_Gold_BO_H14"] * 1.5),
            "ROFF_AU_L_z125_h5": (v2.SLEEVES["ROFF_AU_L_z125_h5"](cm), eq_scales["ROFF_AU_L_z125_h5"]),
            "H0_RISK_S_BR_2d":   (v2.SLEEVES["H0_RISK_S_BR_2d"](cm), eq_scales["H0_RISK_S_BR_2d"]),
            "STR_YJ_U30_1d":     (_run_str_yj("US30", cm, hold_d=1, use_ny=True), new_sc["STR_YJ_U30_1d"]),
            "BB_H2_US100":       (_run_bb_custom(_resamp(nq, 120), "US100", cm), bb_sc["BB_H2_US100"]),
            "BB_H4_US100":       (_run_bb_custom(_resamp(nq, 240), "US100", cm), bb_sc["BB_H4_US100"]),
        }
        print(f"\n=== W164 ANTI-SKEW & CONSISTENCY RULES @ {cm:.0f}x (2021-Jul 2026) ===")
        cfg_t3 = UnifiedRegimeRiskConfig(**{**cfg.__dict__, "dd_tiers": ((3.0, 0.50), (6.0, 0.25))})
        cfg_t35 = UnifiedRegimeRiskConfig(**{**cfg.__dict__, "dd_tiers": ((3.5, 0.50), (7.0, 0.25))})
        res[f"{cm:.0f}x"] = {
            "00_BASE_V3":         _row("00_BASE_V3", _sim_custom(m10, idx, regs, cfg)),
            "01_OVLP_HALF":       _row("01_OVLP_HALF", _sim_custom(m10, idx, regs, cfg, overlap_mode="half")),
            "02_OVLP_SQRT":       _row("02_OVLP_SQRT", _sim_custom(m10, idx, regs, cfg, overlap_mode="sqrt")),
            "03_OVLP_P75":        _row("03_OVLP_P75", _sim_custom(m10, idx, regs, cfg, overlap_mode="p75")),
            "04_OVLP_CAP2":       _row("04_OVLP_CAP2", _sim_custom(m10, idx, regs, cfg, overlap_mode="cap2")),
            "05_VOLT_W42":        _row("05_VOLT_W42", _sim_custom(m10, idx, regs, cfg, vol_w=42)),
            "06_VOLT_W63":        _row("06_VOLT_W63", _sim_custom(m10, idx, regs, cfg, vol_w=63)),
            "07_VOLT_W126":       _row("07_VOLT_W126", _sim_custom(m10, idx, regs, cfg, vol_w=126)),
            "08_VOLT_W63_WIDE":   _row("08_VOLT_W63_WIDE", _sim_custom(m10, idx, regs, cfg, vol_w=63, vol_lo=0.50, vol_hi=1.50)),
            "09_US100_0.75x":     _row("09_US100_0.75x", _sim_custom(m10, idx, regs, cfg, us100_mult=0.75)),
            "10_US100_0.80x":     _row("10_US100_0.80x", _sim_custom(m10, idx, regs, cfg, us100_mult=0.80)),
            "11_DD_3_6":          _row("11_DD_3_6", _sim_custom(m10, idx, regs, cfg_t3)),
            "12_DD_3.5_7":        _row("12_DD_3.5_7", _sim_custom(m10, idx, regs, cfg_t35)),
            "13_VOL63+SQRT":      _row("13_VOL63+SQRT", _sim_custom(m10, idx, regs, cfg, overlap_mode="sqrt", vol_w=63)),
            "14_VOL63+U75":       _row("14_VOL63+U75", _sim_custom(m10, idx, regs, cfg, vol_w=63, us100_mult=0.75)),
        }

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

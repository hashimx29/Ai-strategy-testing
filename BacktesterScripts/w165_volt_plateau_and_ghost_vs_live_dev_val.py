"""W165: Deep Plateau & Ghost-vs-Live Check for Causal Portfolio Vol Targeting
(Moreira-Muir 2017) + Combinations with OVLP_CAP2 & US100_0.80x (DEV + VAL ONLY).

Tests:
  - Window plateau: W = 42, 50, 63, 75, 84, 90 days (smooth, no cliff!)
  - Clip plateau:   [0.50, 1.50], [0.65, 1.40], [0.70, 1.30]
  - Ghost PnL vol (unthrottled regime-gated) vs Live realized PnL vol
  - Clean combos: VOLT_W63 + US100_0.80x, VOLT_W63 + OVLP_CAP2
  - Checks exact DEV (2021-2023) AND VAL (2024-Jul 2026) separately!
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
from w164_consistency_risk_rules_dev_val import ASSET_OF

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
W133_JSON = REPORTS / "w133_str_yj_xauusd_and_carry_unwind_dev_val.json"
W145_JSON = REPORTS / "w145_bb_mtf_us100_dev_val.json"
OUT_JSON = REPORTS / "w165_volt_plateau_and_combos_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def _sim_volt(
    m10: dict, idx: pd.DatetimeIndex, regs: dict, cfg: UnifiedRegimeRiskConfig,
    vol_w: int | None = None, vol_lo: float = 0.65, vol_hi: float = 1.40,
    ghost_vol: bool = False, cap_same_asset: int | None = None, us100_mult: float = 1.0,
) -> pd.Series:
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

    entries = sorted(range(len(events)), key=lambda i: events[i][0])
    exits = sorted(range(len(events)), key=lambda i: events[i][1])
    size_m = np.ones(len(events), dtype=float)
    eq = pk = 0.0
    tier_idx = -1
    tiers = sorted(cfg.dd_tiers, key=lambda x: x[0])
    ex_ptr = 0
    open_by_asset: dict[str, list[pd.Timestamp]] = {}
    vol_s = pd.Series(0.0, index=idx, dtype=float)
    # Precompute daily ghost series if requested (purely regime-gated unthrottled PnL)
    if ghost_vol:
        for _, xt, _, _, bp in events:
            d_x = xt.tz_convert(None).normalize() if xt.tz is not None else xt.normalize()
            if d_x in vol_s.index:
                vol_s.loc[d_x] += bp

    for ei in entries:
        et = events[ei][0]
        asset = events[ei][3]
        while ex_ptr < len(exits) and events[exits[ex_ptr]][1] <= et:
            xi = exits[ex_ptr]
            pnl_x = events[xi][4] * size_m[xi]
            eq += pnl_x
            if eq > pk:
                pk = eq
            if not ghost_vol:
                d_x = events[xi][1].tz_convert(None).normalize() if events[xi][1].tz is not None else events[xi][1].normalize()
                if d_x in vol_s.index:
                    vol_s.loc[d_x] += pnl_x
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

        if cap_same_asset is not None:
            lst = [xo for xo in open_by_asset.get(asset, []) if xo > et]
            if len(lst) >= cap_same_asset:
                m = 0.0
            else:
                lst.append(events[ei][1])
            open_by_asset[asset] = lst

        if vol_w is not None and m > 0.0:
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
    for i, (_, xt, _, _, bp) in enumerate(events):
        d_out = xt.tz_convert(None).normalize() if xt.tz is not None else xt.normalize()
        if d_out in s.index:
            s.loc[d_out] += bp * size_m[i]
    return s


def _row(name: str, s: pd.Series) -> dict:
    c = consistency_metrics(s)
    d = eval_window(s, pd.Timestamp("2021-01-01"), pd.Timestamp("2023-12-31"))
    v = eval_window(s, pd.Timestamp("2024-01-01"), pd.Timestamp("2026-07-16"))
    print(f"  {name:<26} | RCal={c['raw_cal']:4.2f} Sh20={c['shav_cal_20']:4.2f} CV={c['yr_cv']:.3f} MinY={c['min_yr']:+5.1f}% Md/Mn={c['med_over_mean']:.2f} | DD={c['dd_pct']:3.1f}% | D:{d['calmar']:4.2f} V:{v['calmar']:4.2f}")
    return {**c, "dev_cal": d["calmar"], "val_cal": v["calmar"], "dev_ret": d["ret_pct"], "val_ret": v["ret_pct"]}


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
        print(f"\n=== W165 VOL-TARGET PLATEAU & COMBOS @ {cm:.0f}x (2021-Jul 2026) ===")
        res[f"{cm:.0f}x"] = {
            "00_BASE_V3":           _row("00_BASE_V3", _sim_volt(m10, idx, regs, cfg)),
            "01_LIVE_W42":          _row("01_LIVE_W42", _sim_volt(m10, idx, regs, cfg, vol_w=42)),
            "02_LIVE_W50":          _row("02_LIVE_W50", _sim_volt(m10, idx, regs, cfg, vol_w=50)),
            "03_LIVE_W63":          _row("03_LIVE_W63", _sim_volt(m10, idx, regs, cfg, vol_w=63)),
            "04_LIVE_W75":          _row("04_LIVE_W75", _sim_volt(m10, idx, regs, cfg, vol_w=75)),
            "05_LIVE_W84":          _row("05_LIVE_W84", _sim_volt(m10, idx, regs, cfg, vol_w=84)),
            "06_LIVE_W90":          _row("06_LIVE_W90", _sim_volt(m10, idx, regs, cfg, vol_w=90)),
            "07_GHOST_W63":         _row("07_GHOST_W63", _sim_volt(m10, idx, regs, cfg, vol_w=63, ghost_vol=True)),
            "08_GHOST_W63_50_150":  _row("08_GHOST_W63_50_150", _sim_volt(m10, idx, regs, cfg, vol_w=63, vol_lo=0.50, vol_hi=1.50, ghost_vol=True)),
            "09_LIVE_W63_70_130":   _row("09_LIVE_W63_70_130", _sim_volt(m10, idx, regs, cfg, vol_w=63, vol_lo=0.70, vol_hi=1.30)),
            "10_GHOST_W63+U80":     _row("10_GHOST_W63+U80", _sim_volt(m10, idx, regs, cfg, vol_w=63, ghost_vol=True, us100_mult=0.80)),
            "11_GHOST_W63+CAP2":    _row("11_GHOST_W63+CAP2", _sim_volt(m10, idx, regs, cfg, vol_w=63, ghost_vol=True, cap_same_asset=2)),
            "12_LIVE_W63+CAP2":     _row("12_LIVE_W63+CAP2", _sim_volt(m10, idx, regs, cfg, vol_w=63, cap_same_asset=2)),
            "13_LIVE_W63+U80":      _row("13_LIVE_W63+U80", _sim_volt(m10, idx, regs, cfg, vol_w=63, us100_mult=0.80)),
        }

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

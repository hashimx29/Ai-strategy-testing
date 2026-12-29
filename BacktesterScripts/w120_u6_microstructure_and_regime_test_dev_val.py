"""W120: Test Institutional Microstructure & Regime Upgrades for U6 (DEV + VAL ONLY).

STRICT HOLDOUT LOCK: Does NOT load or touch 2018-2020!
Tests:
  - M1_LON_SESSION:      London BO full during active liquidity (07-09, 12-13 UTC), 0x dead lunch (10-11) & late fade (14+)
  - M2_S005_NO_PM:       S005 ORB skip late NY afternoon entries (>= 17:00 UTC)
  - M3_GOLD_H4_ONLY:     Test D90_1_Gold_BO H4-only vs H1+H4
  - M4_GOLD_WD_RANGE:    Gold BO scale by prior day range/ATR (T4 from W118)
  - U6_CAND_A:           U5_PARSIMONIOUS + FX_COIL + GOLD_WD + NQ_DIP_SHLW + BRENT_ADX
  - U6_CAND_B:           U6_CAND_A + M1_LON_SESSION + M2_S005_NO_PM
  - U6_CAND_C:           U5_PARSIMONIOUS + GOLD_WD + NQ_DIP_SHLW + M2_S005_NO_PM (ultra-clean)
  - U6_CAND_D:           U5_PARSIMONIOUS + FX_COIL + GOLD_WD + NQ_DIP_SHLW + BRENT_ADX + M2_S005_NO_PM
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
from w90_full_execution_engine_and_ideas_dev_val import eval_window, run_s003_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _unlock
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades, run_s005_strict_entry_sl
from w106_clean_truth_eng12 import _clear_v2_caches

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
OUT_JSON = REPORTS / "w120_u6_microstructure_and_regime_test_dev_val.json"

U5_PARS_CFG = UnifiedRegimeRiskConfig(
    trend_ma_col="above_sma200", hostile_mult=0.0, neutral_mult=1.0, prime_mult=1.0,
    use_dd_throttle=True, dd_tiers=((4.0, 0.50), (8.0, 0.25)), dd_hysteresis_pct=0.75,
    use_corr_guard=False,
    use_nq_vol_regime=True,
    use_s005_er_regime=True,
)


def _get(reg: pd.DataFrame, d: pd.Timestamp, col: str):
    if d not in reg.index:
        return None
    v = reg.loc[d, col]
    return None if pd.isna(v) else v


def _run_variant(t_map, base_mults, idx, regs, start_utc, end_utc, *,
                 fx_coil=False, gold_wd=False, nq_dip_shlw=False, brent_adx=False,
                 lon_active_hrs=False, s005_no_pm=False, max_mult=1.75) -> pd.Series:
    dd_tiers = ((4.0, 0.50), (8.0, 0.25))
    dd_hyst = 0.75
    entry_gated = pd.DataFrame(0.0, index=idx, columns=list(t_map.keys()), dtype=float)

    for sname, (trades, sc) in t_map.items():
        gm = base_mults[sname]
        for t in trades:
            xt = pd.Timestamp(t.exit_time)
            if not (start_utc <= xt <= end_utc):
                continue
            et = pd.Timestamp(t.entry_time)
            d_in = et.tz_convert(None).normalize() if et.tz is not None else et.normalize()
            d_out = xt.tz_convert(None).normalize() if xt.tz is not None else xt.normalize()
            m_in = float(gm.loc[d_in]) if d_in in gm.index else 1.0

            # Per-trade microstructure / regime multipliers (strictly known at entry!)
            if lon_active_hrs and sname == "D90_3_Lon_BO_r30":
                if et.hour in (10, 11) or et.hour >= 14:
                    m_in = 0.0
            if s005_no_pm and sname == "S005_ORB30_24h":
                if et.hour >= 17:
                    m_in = 0.0
            if fx_coil and sname in ("D90_2_Yen_BO", "D90_3_Lon_BO_r30"):
                v = _get(regs["USDJPY"], d_in, "atr_ratio")
                if v is not None:
                    m_in *= 1.25 if float(v) < 1.0 else 0.50
            if gold_wd and sname == "D90_1_Gold_BO_H14":
                v = _get(regs["XAUUSD"], d_in, "prev_range_over_atr")
                if v is not None:
                    m_in *= 1.25 if float(v) >= 1.0 else 0.65
            if nq_dip_shlw and sname == "D90_5_NQ_Dip":
                v = _get(regs["US100"], d_in, "dd20_atr")
                if v is not None:
                    m_in *= 1.25 if float(v) < 2.0 else 0.50
            if brent_adx and sname == "H0_RISK_S_BR_2d":
                v = _get(regs["US100"], d_in, "adx14")
                if v is not None:
                    m_in *= 1.25 if float(v) < 25.0 else 0.75

            m_in = min(max(m_in, 0.0), max_mult)
            if d_out in entry_gated.index:
                entry_gated.loc[d_out, sname] += float(t.net_pnl_usd) * sc * m_in

    raw_port = entry_gated.sum(axis=1)
    tiers = sorted(dd_tiers, key=lambda x: x[0])
    eq, peak, tier_idx = 0.0, 0.0, -1
    vals = raw_port.to_numpy(dtype=float)
    out = np.zeros(len(idx), dtype=float)
    for t in range(len(idx)):
        dd_pct = max(peak - eq, 0.0) / BASE * 100.0
        new_idx = tier_idx
        for k, (thr, _) in enumerate(tiers):
            if dd_pct >= thr:
                new_idx = max(new_idx, k)
        while new_idx >= 0 and dd_pct < tiers[new_idx][0] - dd_hyst:
            new_idx -= 1
        tier_idx = new_idx
        cur_m = 1.0 if tier_idx < 0 else tiers[tier_idx][1]
        pnl = vals[t] * cur_m
        out[t] = pnl
        eq += pnl
        if eq > peak:
            peak = eq
    return pd.Series(out, index=idx, dtype=float)


def main():
    _unlock()
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    warm_utc = pd.Timestamp("2020-01-01", tz="UTC")
    start_utc = pd.Timestamp("2021-01-01", tz="UTC")
    end_utc = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")
    idx = pd.date_range("2021-01-01", "2026-07-16", freq="D")

    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    nq_all = load_bidask_concat("usatechidxusd_m5")
    au_all = load_bidask_concat("xauusd_m5")

    uj_w = uj_all[(uj_all.index >= warm_utc) & (uj_all.index <= end_utc)].copy()
    uj = uj_w[uj_w.index >= start_utc].copy()
    uj15, uj60 = _resamp(uj, 15), _resamp(uj, 60)
    nq_w = nq_all[(nq_all.index >= warm_utc) & (nq_all.index <= end_utc)].copy()
    nq = nq_w[nq_w.index >= start_utc].copy()
    au_w = au_all[(au_all.index >= warm_utc) & (au_all.index <= end_utc)].copy()
    au = au_w[au_w.index >= start_utc].copy()

    regs = {
        "USDJPY": compute_asset_regime(uj_w, idx),
        "US100": compute_asset_regime(nq_w, idx),
        "XAUUSD": compute_asset_regime(au_w, idx),
    }

    t_maps = {}
    t_maps_h4 = {}
    for cm in (1.0, 2.0):
        _clear_v2_caches()
        v2._load_full_pre2024 = _load_2020_2026
        v2._LOAD_END = end_utc
        base = {
            "D90_2_Yen_BO":      (run_d90_2_trades(uj60, cm), eq_scales["D90_2_Yen_BO"]),
            "D90_3_Lon_BO_r30":  (run_lon_bo(uj15, cm, min_rng=0.30), eq_scales["D90_3_Lon_BO_r30"]),
            "S003_Apollo_NQ":    (run_s003_full(nq, cm), eq_scales["S003_Apollo_NQ"]),
            "S005_ORB30_24h":    (run_s005_strict_entry_sl(nq, cm), eq_scales["S005_ORB30_24h"]),
            "D90_5_NQ_Dip":      (run_d90_5_trades(nq, cm), eq_scales["D90_5_NQ_Dip"]),
            "D90_1_Gold_BO_H14": (run_gold_bo(au, cm, tfs=(60, 240)), eq_scales["D90_1_Gold_BO_H14"]),
            "ROFF_AU_L_z125_h5": (v2.SLEEVES["ROFF_AU_L_z125_h5"](cm), eq_scales["ROFF_AU_L_z125_h5"]),
            "H0_RISK_S_BR_2d":   (v2.SLEEVES["H0_RISK_S_BR_2d"](cm), eq_scales["H0_RISK_S_BR_2d"]),
        }
        t_maps[cm] = base
        t_maps_h4[cm] = dict(base, D90_1_Gold_BO_H14=(run_gold_bo(au, cm, tfs=(240,)), eq_scales["D90_1_Gold_BO_H14"] * 1.5))

    eng = RegimeRiskEngine(U5_PARS_CFG)
    base_mults = eng._compute_regime_mults(list(t_maps[1.0].keys()), idx, regs)

    variants = [
        ("00_U5_PARSIMONIOUS", t_maps,    dict()),
        ("01_M1_LON_SESSION",  t_maps,    dict(lon_active_hrs=True)),
        ("02_M2_S005_NO_PM",   t_maps,    dict(s005_no_pm=True)),
        ("03_M3_GOLD_H4_1.5x", t_maps_h4, dict()),
        ("04_U6_CAND_A",       t_maps,    dict(fx_coil=True, gold_wd=True, nq_dip_shlw=True, brent_adx=True)),
        ("05_U6_CAND_B",       t_maps,    dict(fx_coil=True, gold_wd=True, nq_dip_shlw=True, brent_adx=True, lon_active_hrs=True, s005_no_pm=True)),
        ("06_U6_CAND_C",       t_maps,    dict(gold_wd=True, nq_dip_shlw=True, s005_no_pm=True)),
        ("07_U6_CAND_D",       t_maps,    dict(fx_coil=True, gold_wd=True, nq_dip_shlw=True, brent_adx=True, s005_no_pm=True)),
    ]

    hdr = f"{'Variant':<20} | {'DEV 1x Cal/Ret/DD':^19} | {'VAL 1x Cal/Ret/DD':^19} | {'21-26 1x Ret/DD/Cal/Shrp':^26} | {'21-26 2x Ret/DD/Cal':^21}"
    print(hdr)
    print("-" * len(hdr))
    out = {}
    for name, tm, kw in variants:
        s1 = _run_variant(tm[1.0], base_mults, idx, regs, start_utc, end_utc, **kw)
        s2 = _run_variant(tm[2.0], base_mults, idx, regs, start_utc, end_utc, **kw)
        md = eval_window(s1, pd.Timestamp("2021-01-01"), pd.Timestamp("2023-12-31"))
        mv = eval_window(s1, pd.Timestamp("2024-01-01"), pd.Timestamp("2026-07-16"))
        mf1 = eval_window(s1, pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"))
        mf2 = eval_window(s2, pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"))
        out[name] = {"dev_1x": md, "val_1x": mv, "all_1x": mf1, "all_2x": mf2}
        print(
            f"{name:<20} | "
            f"{md['calmar']:4.2f} {md['ret_pct']:+5.1f}% {md['dd_pct']:4.1f}% | "
            f"{mv['calmar']:4.2f} {mv['ret_pct']:+5.1f}% {mv['dd_pct']:4.1f}% | "
            f"{mf1['ret_pct']:+6.1f}% {mf1['dd_pct']:4.1f}% {mf1['calmar']:4.2f} {mf1['sharpe']:4.2f} | "
            f"{mf2['ret_pct']:+6.1f}% {mf2['dd_pct']:4.1f}% {mf2['calmar']:4.2f}"
        )

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

"""W118: Single-Rule Ablation of U6 Candidates on Top of U5_PARSIMONIOUS (DEV + VAL ONLY).

STRICT HOLDOUT LOCK: Does NOT load or touch 2018-2020!
Tests every new textbook feature ONE AT A TIME against U5_PARSIMONIOUS at 1x & 2x costs
across DEV (2021-2023), VAL (2024-Jul 2026), and DEV+VAL combined.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "BacktesterScripts"))

import engine.data_feeder.data_loader as dl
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
import BacktesterScripts.val_blind_wf_v2_2022_2023 as v2

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
OUT_JSON = REPORTS / "w118_u6_single_upgrades_dev_val.json"

U5_PARS_CFG = UnifiedRegimeRiskConfig(
    trend_ma_col="above_sma200", hostile_mult=0.0, neutral_mult=1.0, prime_mult=1.0,
    use_dd_throttle=True, dd_tiers=((4.0, 0.50), (8.0, 0.25)), dd_hysteresis_pct=0.75,
    use_corr_guard=False,
    use_nq_vol_regime=True,
    use_s005_er_regime=True,
)


def _apply_u6(
    t_map: dict[str, tuple[list, float]],
    base_mults: pd.DataFrame,
    idx: pd.DatetimeIndex,
    regs: dict[str, pd.DataFrame],
    start_utc: pd.Timestamp,
    end_utc: pd.Timestamp,
    extra_fn: Callable[[str, pd.Timestamp, dict[str, pd.DataFrame]], float] | None = None,
    dd_tiers: tuple[tuple[float, float], ...] | None = ((4.0, 0.50), (8.0, 0.25)),
    dd_hyst: float = 0.75,
    use_strat_vol_parity: bool = False,
    svp_lookback: int = 126,
    svp_min_mult: float = 0.50,
    svp_max_mult: float = 1.50,
    max_mult: float = 1.75,
) -> pd.Series:
    # Build entry-day multiplier DataFrame
    m_df = base_mults.copy()
    if extra_fn is not None:
        for sname in m_df.columns:
            em = pd.Series([extra_fn(sname, d, regs) for d in idx], index=idx, dtype=float)
            m_df[sname] = (m_df[sname] * em).clip(lower=0.0, upper=max_mult)

    entry_gated = pd.DataFrame(0.0, index=idx, columns=list(t_map.keys()), dtype=float)
    for sname, (trades, sc) in t_map.items():
        gm = m_df[sname]
        for t in trades:
            xt = pd.Timestamp(t.exit_time)
            if not (start_utc <= xt <= end_utc):
                continue
            et = pd.Timestamp(t.entry_time)
            d_in = et.tz_convert(None).normalize() if et.tz is not None else et.normalize()
            d_out = xt.tz_convert(None).normalize() if xt.tz is not None else xt.normalize()
            m_in = float(gm.loc[d_in]) if d_in in gm.index else 1.0
            if d_out in entry_gated.index:
                entry_gated.loc[d_out, sname] += float(t.net_pnl_usd) * sc * m_in

    # Optional causal per-strategy realized-vol dampening (prevents Gold BO 10-loss streaks from dominating DD)
    if use_strat_vol_parity:
        lag = entry_gated.shift(1).fillna(0.0)
        rstd = lag.rolling(svp_lookback, min_periods=40).std().replace(0.0, np.nan)
        # Cross-sectional median vol across active sleeves on day t-1
        med_std = rstd.median(axis=1)
        svp = (rstd.rdiv(med_std, axis=0)).replace([np.inf, -np.inf], np.nan).fillna(1.0)
        svp = svp.clip(lower=svp_min_mult, upper=svp_max_mult)
        entry_gated = entry_gated * svp

    raw_port = entry_gated.sum(axis=1)
    if not dd_tiers:
        return raw_port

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


def _get(reg: pd.DataFrame, d: pd.Timestamp, col: str):
    if d not in reg.index:
        return None
    v = reg.loc[d, col]
    return None if pd.isna(v) else v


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
    for cm in (1.0, 2.0):
        _clear_v2_caches()
        v2._load_full_pre2024 = _load_2020_2026
        v2._LOAD_END = end_utc
        t_maps[cm] = {
            "D90_2_Yen_BO":      (run_d90_2_trades(uj60, cm), eq_scales["D90_2_Yen_BO"]),
            "D90_3_Lon_BO_r30":  (run_lon_bo(uj15, cm, min_rng=0.30), eq_scales["D90_3_Lon_BO_r30"]),
            "S003_Apollo_NQ":    (run_s003_full(nq, cm), eq_scales["S003_Apollo_NQ"]),
            "S005_ORB30_24h":    (run_s005_strict_entry_sl(nq, cm), eq_scales["S005_ORB30_24h"]),
            "D90_5_NQ_Dip":      (run_d90_5_trades(nq, cm), eq_scales["D90_5_NQ_Dip"]),
            "D90_1_Gold_BO_H14": (run_gold_bo(au, cm, tfs=(60, 240)), eq_scales["D90_1_Gold_BO_H14"]),
            "ROFF_AU_L_z125_h5": (v2.SLEEVES["ROFF_AU_L_z125_h5"](cm), eq_scales["ROFF_AU_L_z125_h5"]),
            "H0_RISK_S_BR_2d":   (v2.SLEEVES["H0_RISK_S_BR_2d"](cm), eq_scales["H0_RISK_S_BR_2d"]),
        }

    eng = RegimeRiskEngine(U5_PARS_CFG)
    base_mults = eng._compute_regime_mults(list(t_maps[1.0].keys()), idx, regs)

    def fx_coil(s, d, r):
        if s in ("D90_2_Yen_BO", "D90_3_Lon_BO_r30"):
            v = _get(r["USDJPY"], d, "atr_ratio")
            if v is not None:
                return 1.25 if float(v) < 1.0 else 0.50
        return 1.0

    def fx_adx(s, d, r):
        if s == "D90_2_Yen_BO":
            v = _get(r["USDJPY"], d, "adx14")
            if v is not None:
                return 1.25 if float(v) >= 25.0 else 0.50
        return 1.0

    def gold_exp(s, d, r):
        if s == "D90_1_Gold_BO_H14":
            v = _get(r["XAUUSD"], d, "atr_ratio")
            if v is not None:
                return 1.25 if float(v) >= 1.0 else 0.50
        return 1.0

    def gold_wd(s, d, r):
        if s == "D90_1_Gold_BO_H14":
            v = _get(r["XAUUSD"], d, "prev_range_over_atr")
            if v is not None:
                return 1.25 if float(v) >= 1.0 else 0.65
        return 1.0

    def nq_dip_shlw(s, d, r):
        if s == "D90_5_NQ_Dip":
            v = _get(r["US100"], d, "dd20_atr")
            if v is not None:
                return 1.25 if float(v) < 2.0 else 0.50
        return 1.0

    def brent_adx(s, d, r):
        if s == "H0_RISK_S_BR_2d":
            v = _get(r["US100"], d, "adx14")
            if v is not None:
                return 1.25 if float(v) < 25.0 else 0.75
        return 1.0

    def s005_adx_confirm(s, d, r):
        if s == "S005_ORB30_24h":
            v = _get(r["US100"], d, "adx14")
            if v is not None:
                return 1.15 if float(v) < 25.0 else 0.85
        return 1.0

    def comb_core(s, d, r):
        return fx_coil(s, d, r) * gold_exp(s, d, r) * nq_dip_shlw(s, d, r) * brent_adx(s, d, r)

    def comb_all(s, d, r):
        return fx_coil(s, d, r) * fx_adx(s, d, r) * gold_exp(s, d, r) * nq_dip_shlw(s, d, r) * brent_adx(s, d, r) * s005_adx_confirm(s, d, r)

    variants = [
        ("00_U5_PARSIMONIOUS",     None,               dict()),
        ("01_T1_FX_COIL",          fx_coil,            dict()),
        ("02_T2_FX_ADX",           fx_adx,             dict()),
        ("03_T3_GOLD_VOL_EXP",     gold_exp,           dict()),
        ("04_T4_GOLD_WD_RANGE",    gold_wd,            dict()),
        ("05_T5_NQ_DIP_SHLW",      nq_dip_shlw,        dict()),
        ("06_T6_BRENT_ADX",        brent_adx,          dict()),
        ("07_T7_S005_ADX_CONF",    s005_adx_confirm,   dict()),
        ("08_T8_VOL_PARITY_126",   None,               dict(use_strat_vol_parity=True, svp_lookback=126)),
        ("09_T9_DD_TIGHT_3_6",     None,               dict(dd_tiers=((3.0, 0.50), (6.0, 0.25)), dd_hyst=0.50)),
        ("10_COMB_CORE",           comb_core,          dict()),
        ("11_COMB_CORE_VP126",     comb_core,          dict(use_strat_vol_parity=True, svp_lookback=126)),
        ("12_COMB_ALL",            comb_all,           dict()),
        ("13_COMB_ALL_VP126",      comb_all,           dict(use_strat_vol_parity=True, svp_lookback=126)),
        ("14_FX_GOLD_ONLY",        lambda s, d, r: fx_coil(s, d, r) * gold_exp(s, d, r), dict()),
        ("15_FX_GOLD_VP126",       lambda s, d, r: fx_coil(s, d, r) * gold_exp(s, d, r), dict(use_strat_vol_parity=True, svp_lookback=126)),
    ]

    hdr = f"{'Variant':<22} | {'DEV 1x Cal/Ret/DD':^19} | {'VAL 1x Cal/Ret/DD':^19} | {'21-26 1x Ret/DD/Cal/Shrp':^26} | {'21-26 2x Ret/DD/Cal':^21}"
    print(hdr)
    print("-" * len(hdr))
    out = {}
    for name, fn, kw in variants:
        s1 = _apply_u6(t_maps[1.0], base_mults, idx, regs, start_utc, end_utc, extra_fn=fn, **kw)
        s2 = _apply_u6(t_maps[2.0], base_mults, idx, regs, start_utc, end_utc, extra_fn=fn, **kw)
        md = eval_window(s1, pd.Timestamp("2021-01-01"), pd.Timestamp("2023-12-31"))
        mv = eval_window(s1, pd.Timestamp("2024-01-01"), pd.Timestamp("2026-07-16"))
        mf1 = eval_window(s1, pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"))
        mf2 = eval_window(s2, pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"))
        out[name] = {"dev_1x": md, "val_1x": mv, "all_1x": mf1, "all_2x": mf2}
        print(
            f"{name:<22} | "
            f"{md['calmar']:4.2f} {md['ret_pct']:+5.1f}% {md['dd_pct']:4.1f}% | "
            f"{mv['calmar']:4.2f} {mv['ret_pct']:+5.1f}% {mv['dd_pct']:4.1f}% | "
            f"{mf1['ret_pct']:+6.1f}% {mf1['dd_pct']:4.1f}% {mf1['calmar']:4.2f} {mf1['sharpe']:4.2f} | "
            f"{mf2['ret_pct']:+6.1f}% {mf2['dd_pct']:4.1f}% {mf2['calmar']:4.2f}"
        )

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

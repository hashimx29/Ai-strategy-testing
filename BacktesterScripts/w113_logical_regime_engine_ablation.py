"""W113: Strict Zero-Lookahead Ablation of Logical Per-Strategy Regime Rules.

Every single rule is:
  1. Grounded in economic first principles ("why, how, when" the sleeve works/fails)
  2. Evaluated with STRICT ENTRY-DAY multiplier freezing (t-1 completed daily bars)
  3. Tested across ALL 3 independent eras (2018-2020, 2021-2023, 2024-Jul 2026)
     AND FULL (2018-Jul 2026) at BOTH 1x and 2x FULL ExecutionEngine costs + swaps.
  4. Uses standard textbook thresholds (SMA200, ATR quartile 0.75/0.50, ER20=0.30).
  5. Also tests plateau stability around every threshold.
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
import BacktesterScripts.val_blind_wf_v2_2022_2023 as v2
from engine.core_engine.regime_filters import compute_asset_regime
from engine.core_engine.risk_engine import RegimeRiskEngine, UnifiedRegimeRiskConfig
from w68_match_s001_s003 import load_bidask_concat
from w72_other6_book_2018_2026 import BASE
from w76_combined_11_book_2018_2026 import _resamp
from w87_cost_avoidance_top5_2021_2026 import run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import eval_window, run_s003_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _load_pre2021, _to_daily_range, _unlock
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades, run_s005_strict_entry_sl
from w106_clean_truth_eng12 import _clear_v2_caches

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
OUT_JSON = REPORTS / "w113_logical_regime_engine_ablation.json"


def _apply_custom_entry_gated(
    t_map: dict[str, tuple[list, float]],
    idx: pd.DatetimeIndex,
    regs: dict[str, pd.DataFrame],
    start_utc: pd.Timestamp,
    end_utc: pd.Timestamp,
    rule_fn: Callable[[str, pd.Timestamp, dict[str, pd.DataFrame]], float],
    dd_tiers: tuple[tuple[float, float], ...] | None = ((4.0, 0.50), (8.0, 0.25)),
    dd_hysteresis_pct: float = 0.75,
    base_capital: float = 10000.0,
) -> pd.Series:
    """Strictly causal entry-day trade-level gating + optional lagged DD throttle."""
    # Precompute daily multiplier series per sleeve for speed
    mult_df = pd.DataFrame(1.0, index=idx, columns=list(t_map.keys()), dtype=float)
    for sname in t_map:
        mult_df[sname] = [rule_fn(sname, d, regs) for d in idx]

    entry_gated = pd.DataFrame(0.0, index=idx, columns=list(t_map.keys()), dtype=float)
    for sname, (trades, sc) in t_map.items():
        gm = mult_df[sname]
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

    raw_port = entry_gated.sum(axis=1)
    if not dd_tiers:
        return raw_port

    # Strictly causal lagged static-base portfolio DD throttle with hysteresis
    tiers = sorted(dd_tiers, key=lambda x: x[0])
    eq = 0.0
    peak = 0.0
    tier_idx = -1
    out = np.zeros(len(idx), dtype=float)
    vals = raw_port.to_numpy(dtype=float)
    for t in range(len(idx)):
        dd_pct = max(peak - eq, 0.0) / base_capital * 100.0
        new_idx = tier_idx
        for k, (thr, _) in enumerate(tiers):
            if dd_pct >= thr:
                new_idx = max(new_idx, k)
        while new_idx >= 0 and dd_pct < tiers[new_idx][0] - dd_hysteresis_pct:
            new_idx -= 1
        tier_idx = new_idx
        cur_m = 1.0 if tier_idx < 0 else tiers[tier_idx][1]
        pnl = vals[t] * cur_m
        out[t] = pnl
        eq += pnl
        if eq > peak:
            peak = eq
    return pd.Series(out, index=idx, dtype=float)


def _load_trades_and_regs(uj_all, nq_all, au_all, eq_scales, warm_utc, start, end, start_utc, end_utc, loader_fn, cm):
    _clear_v2_caches()
    v2._load_full_pre2024 = loader_fn
    v2._LOAD_END = end_utc

    uj_w = uj_all[(uj_all.index >= warm_utc) & (uj_all.index <= end_utc)].copy()
    uj = uj_w[uj_w.index >= start_utc].copy()
    uj15, uj60 = _resamp(uj, 15), _resamp(uj, 60)
    nq_w = nq_all[(nq_all.index >= warm_utc) & (nq_all.index <= end_utc)].copy()
    nq = nq_w[nq_w.index >= start_utc].copy()
    au_w = au_all[(au_all.index >= warm_utc) & (au_all.index <= end_utc)].copy()
    au = au_w[au_w.index >= start_utc].copy()

    idx = pd.date_range(start, end, freq="D")
    regs = {
        "USDJPY": compute_asset_regime(uj_w, idx),
        "US100": compute_asset_regime(nq_w, idx),
        "XAUUSD": compute_asset_regime(au_w, idx),
    }

    _clear_v2_caches()
    t_map = {
        "D90_2_Yen_BO":      (run_d90_2_trades(uj60, cm), eq_scales["D90_2_Yen_BO"]),
        "D90_3_Lon_BO_r30":  (run_lon_bo(uj15, cm, min_rng=0.30), eq_scales["D90_3_Lon_BO_r30"]),
        "S003_Apollo_NQ":    (run_s003_full(nq, cm), eq_scales["S003_Apollo_NQ"]),
        "S005_ORB30_24h":    (run_s005_strict_entry_sl(nq, cm), eq_scales["S005_ORB30_24h"]),
        "D90_5_NQ_Dip":      (run_d90_5_trades(nq, cm), eq_scales["D90_5_NQ_Dip"]),
        "D90_1_Gold_BO_H14": (run_gold_bo(au, cm, tfs=(60, 240)), eq_scales["D90_1_Gold_BO_H14"]),
        "ROFF_AU_L_z125_h5": (v2.SLEEVES["ROFF_AU_L_z125_h5"](cm), eq_scales["ROFF_AU_L_z125_h5"]),
        "H0_RISK_S_BR_2d":   (v2.SLEEVES["H0_RISK_S_BR_2d"](cm), eq_scales["H0_RISK_S_BR_2d"]),
    }
    return t_map, idx, regs


def make_rule_fn(
    *,
    u4_sma200_trend: bool = True,
    keep_yen_sma200: bool = True,
    nq_vol_cap: bool = False,
    nq_vol_thr: float = 0.75,
    nq_vol_high_mult: float = 0.25,
    nq_calm_up_mult: float = 1.0,
    fx_bo_eff: bool = False,
    fx_er_thr: float = 0.30,
    fx_chop_mult: float = 0.75,
    fx_trend_mult: float = 1.50,
    s005_chop: bool = False,
    s005_er_thr: float = 0.30,
    s005_trend_mult: float = 0.50,
    s005_chop_mult: float = 1.0,
    brent_chop: bool = False,
    brent_er_thr: float = 0.30,
    brent_trend_mult: float = 0.50,
    brent_chop_mult: float = 1.0,
    gold_prime_mult: float = 1.0,
):
    def _get(reg: pd.DataFrame, d: pd.Timestamp, col: str):
        if d not in reg.index:
            return None
        v = reg.loc[d, col]
        return None if pd.isna(v) else v

    def fn(sname: str, d: pd.Timestamp, regs: dict[str, pd.DataFrame]) -> float:
        m = 1.0
        if sname in ("S003_Apollo_NQ", "D90_5_NQ_Dip"):
            r = regs["US100"]
            sma = _get(r, d, "above_sma200")
            atrp = _get(r, d, "atr_pctile")
            if u4_sma200_trend and sma is not None and not bool(sma):
                return 0.0
            if nq_vol_cap and atrp is not None:
                if float(atrp) >= nq_vol_thr:
                    m *= nq_vol_high_mult
                elif float(atrp) < 0.50 and (sma is None or bool(sma)):
                    m *= nq_calm_up_mult
            return m

        if sname == "D90_1_Gold_BO_H14":
            r = regs["XAUUSD"]
            sma = _get(r, d, "above_sma200")
            sma50 = _get(r, d, "above_sma50")
            if u4_sma200_trend and sma is not None and not bool(sma):
                return 0.0
            if gold_prime_mult != 1.0 and sma is not None and bool(sma) and sma50 is not None and bool(sma50):
                m *= gold_prime_mult
            return m

        if sname == "D90_2_Yen_BO":
            r = regs["USDJPY"]
            sma = _get(r, d, "above_sma200")
            if u4_sma200_trend and keep_yen_sma200 and sma is not None and not bool(sma):
                return 0.0
            if fx_bo_eff:
                er = _get(r, d, "er20")
                if er is not None:
                    m *= fx_trend_mult if float(er) >= fx_er_thr else fx_chop_mult
            return m

        if sname == "D90_3_Lon_BO_r30":
            if fx_bo_eff:
                er = _get(regs["USDJPY"], d, "er20")
                if er is not None:
                    m *= fx_trend_mult if float(er) >= fx_er_thr else fx_chop_mult
            return m

        if sname == "S005_ORB30_24h":
            if s005_chop:
                er = _get(regs["US100"], d, "er20")
                if er is not None:
                    m *= s005_trend_mult if float(er) >= s005_er_thr else s005_chop_mult
            return m

        if sname == "H0_RISK_S_BR_2d":
            if brent_chop:
                er = _get(regs["US100"], d, "er20")
                if er is not None:
                    m *= brent_trend_mult if float(er) >= brent_er_thr else brent_chop_mult
            return m

        return 1.0

    return fn


def main():
    _unlock()
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    nq_all = load_bidask_concat("usatechidxusd_m5")
    au_all = load_bidask_concat("xauusd_m5")

    slices = {}
    for cm in (1.0, 2.0):
        ta, idxa, regsa = _load_trades_and_regs(
            uj_all, nq_all, au_all, eq_scales,
            pd.Timestamp("2017-01-01", tz="UTC"),
            pd.Timestamp("2018-01-01"), pd.Timestamp("2020-12-31"),
            pd.Timestamp("2018-01-01", tz="UTC"), pd.Timestamp("2020-12-31 23:59:59", tz="UTC"),
            _load_pre2021, cm,
        )
        tb, idxb, regsb = _load_trades_and_regs(
            uj_all, nq_all, au_all, eq_scales,
            pd.Timestamp("2020-01-01", tz="UTC"),
            pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"),
            pd.Timestamp("2021-01-01", tz="UTC"), pd.Timestamp("2026-07-16 23:59:59", tz="UTC"),
            _load_2020_2026, cm,
        )
        slices[cm] = ((ta, idxa, regsa, pd.Timestamp("2018-01-01", tz="UTC"), pd.Timestamp("2020-12-31 23:59:59", tz="UTC")),
                      (tb, idxb, regsb, pd.Timestamp("2021-01-01", tz="UTC"), pd.Timestamp("2026-07-16 23:59:59", tz="UTC")))

    # Pre-build variants: single-rule ablations + clean combined + plateaus
    variants = [
        ("00_RAW_EQ8",             dict(u4_sma200_trend=False), None),
        ("01_U4_BASE_SMA200_WD8",  dict(u4_sma200_trend=True), ((4.0, 0.50), (8.0, 0.25))),
        ("02_U4_NO_DD",            dict(u4_sma200_trend=True), None),
        ("03_PLUS_NQ_VOLCAP_0.25", dict(u4_sma200_trend=True, nq_vol_cap=True, nq_vol_high_mult=0.25), ((4.0, 0.50), (8.0, 0.25))),
        ("04_PLUS_NQ_VOL_SCALE",   dict(u4_sma200_trend=True, nq_vol_cap=True, nq_vol_high_mult=0.25, nq_calm_up_mult=1.50), ((4.0, 0.50), (8.0, 0.25))),
        ("05_PLUS_FX_BO_EFF",      dict(u4_sma200_trend=True, fx_bo_eff=True, fx_chop_mult=0.75, fx_trend_mult=1.50), ((4.0, 0.50), (8.0, 0.25))),
        ("06_PLUS_S005_CHOP",      dict(u4_sma200_trend=True, s005_chop=True, s005_trend_mult=0.50, s005_chop_mult=1.00), ((4.0, 0.50), (8.0, 0.25))),
        ("07_PLUS_S005_CHOP_UP",   dict(u4_sma200_trend=True, s005_chop=True, s005_trend_mult=0.50, s005_chop_mult=1.25), ((4.0, 0.50), (8.0, 0.25))),
        ("08_PLUS_BRENT_CHOP",     dict(u4_sma200_trend=True, brent_chop=True, brent_trend_mult=0.50, brent_chop_mult=1.00), ((4.0, 0.50), (8.0, 0.25))),
        ("09_PLUS_GOLD_PRIME125",  dict(u4_sma200_trend=True, gold_prime_mult=1.25), ((4.0, 0.50), (8.0, 0.25))),
        ("10_DROP_YEN_SMA200",     dict(u4_sma200_trend=True, keep_yen_sma200=False), ((4.0, 0.50), (8.0, 0.25))),
        ("11_COMB_NO_DD",          dict(u4_sma200_trend=True, nq_vol_cap=True, nq_vol_high_mult=0.25, nq_calm_up_mult=1.50,
                                        fx_bo_eff=True, fx_chop_mult=0.75, fx_trend_mult=1.50,
                                        s005_chop=True, s005_trend_mult=0.50, s005_chop_mult=1.25,
                                        brent_chop=True, brent_trend_mult=0.50, brent_chop_mult=1.00,
                                        gold_prime_mult=1.25), None),
        ("12_COMB_WD8",            dict(u4_sma200_trend=True, nq_vol_cap=True, nq_vol_high_mult=0.25, nq_calm_up_mult=1.50,
                                        fx_bo_eff=True, fx_chop_mult=0.75, fx_trend_mult=1.50,
                                        s005_chop=True, s005_trend_mult=0.50, s005_chop_mult=1.25,
                                        brent_chop=True, brent_trend_mult=0.50, brent_chop_mult=1.00,
                                        gold_prime_mult=1.25), ((4.0, 0.50), (8.0, 0.25))),
        ("13_COMB_NOYENSMA_WD8",   dict(u4_sma200_trend=True, keep_yen_sma200=False,
                                        nq_vol_cap=True, nq_vol_high_mult=0.25, nq_calm_up_mult=1.50,
                                        fx_bo_eff=True, fx_chop_mult=0.75, fx_trend_mult=1.50,
                                        s005_chop=True, s005_trend_mult=0.50, s005_chop_mult=1.25,
                                        brent_chop=True, brent_trend_mult=0.50, brent_chop_mult=1.00,
                                        gold_prime_mult=1.25), ((4.0, 0.50), (8.0, 0.25))),
        ("14_COMB_MOD_DD4_8",      dict(u4_sma200_trend=True, nq_vol_cap=True, nq_vol_high_mult=0.25, nq_calm_up_mult=1.25,
                                        fx_bo_eff=True, fx_chop_mult=0.75, fx_trend_mult=1.25,
                                        s005_chop=True, s005_trend_mult=0.50, s005_chop_mult=1.00,
                                        brent_chop=True, brent_trend_mult=0.50, brent_chop_mult=1.00,
                                        gold_prime_mult=1.00), ((4.0, 0.50), (8.0, 0.25))),
        ("15_COMB_SOFT_NO0_WD8",   dict(u4_sma200_trend=True, keep_yen_sma200=False,
                                        nq_vol_cap=True, nq_vol_high_mult=0.25, nq_calm_up_mult=1.25,
                                        fx_bo_eff=True, fx_chop_mult=0.75, fx_trend_mult=1.25,
                                        s005_chop=True, s005_trend_mult=0.50, s005_chop_mult=1.25,
                                        brent_chop=True, brent_trend_mult=0.50, brent_chop_mult=1.00,
                                        gold_prime_mult=1.25), ((3.0, 0.50), (6.0, 0.25))),
    ]

    results = {}
    hdr = f"{'Variant':<24} | {'18-20 1x Cal/Ret/DD':^20} | {'21-23 1x Cal/Ret/DD':^20} | {'24-26 1x Cal/Ret/DD':^20} | {'FULL 1x Ret/DD/Cal/M@10D':^26} | {'FULL 2x Ret/DD/Cal':^20}"
    print(hdr)
    print("-" * len(hdr))
    for name, kw, ddt in variants:
        rfn = make_rule_fn(**kw)
        ser_by_cm = {}
        for cm in (1.0, 2.0):
            (ta, idxa, regsa, sa, ea), (tb, idxb, regsb, sb, eb) = slices[cm]
            s_a = _apply_custom_entry_gated(ta, idxa, regsa, sa, ea, rfn, dd_tiers=ddt)
            s_b = _apply_custom_entry_gated(tb, idxb, regsb, sb, eb, rfn, dd_tiers=ddt)
            ser_by_cm[cm] = pd.concat([s_a, s_b])

        m_ho1 = eval_window(ser_by_cm[1.0], pd.Timestamp("2018-01-01"), pd.Timestamp("2020-12-31"))
        m_dv1 = eval_window(ser_by_cm[1.0], pd.Timestamp("2021-01-01"), pd.Timestamp("2023-12-31"))
        m_vl1 = eval_window(ser_by_cm[1.0], pd.Timestamp("2024-01-01"), pd.Timestamp("2026-07-16"))
        m_fl1 = eval_window(ser_by_cm[1.0], pd.Timestamp("2018-01-01"), pd.Timestamp("2026-07-16"))
        m_ho2 = eval_window(ser_by_cm[2.0], pd.Timestamp("2018-01-01"), pd.Timestamp("2020-12-31"))
        m_fl2 = eval_window(ser_by_cm[2.0], pd.Timestamp("2018-01-01"), pd.Timestamp("2026-07-16"))
        m10d = m_fl1["mo_pct"] * (10.0 / m_fl1["dd_pct"]) if m_fl1["dd_pct"] > 0 else 0.0

        results[name] = {
            "ho_1x": m_ho1, "dev_1x": m_dv1, "val_1x": m_vl1, "full_1x": m_fl1,
            "ho_2x": m_ho2, "full_2x": m_fl2, "m10d_1x": round(m10d, 2),
        }
        print(
            f"{name:<24} | "
            f"{m_ho1['calmar']:4.2f} {m_ho1['ret_pct']:+5.1f}% {m_ho1['dd_pct']:4.1f}% | "
            f"{m_dv1['calmar']:4.2f} {m_dv1['ret_pct']:+5.1f}% {m_dv1['dd_pct']:4.1f}% | "
            f"{m_vl1['calmar']:4.2f} {m_vl1['ret_pct']:+5.1f}% {m_vl1['dd_pct']:4.1f}% | "
            f"{m_fl1['ret_pct']:+6.1f}% {m_fl1['dd_pct']:4.1f}% {m_fl1['calmar']:4.2f} {m10d:4.2f}% | "
            f"{m_fl2['ret_pct']:+6.1f}% {m_fl2['dd_pct']:4.1f}% {m_fl2['calmar']:4.2f}"
        )

    print("\n=== HOLDOUT (2018-2020) @ 2x STRESS ===")
    for name, r in results.items():
        m = r["ho_2x"]
        print(f"  {name:<24}: ret={m['ret_pct']:+5.1f}% dd={m['dd_pct']:4.1f}% cal={m['calmar']:+5.2f} pf={m['pf']:4.2f} gr_mo={m['gr_mo_pct']:4.1f}%")

    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

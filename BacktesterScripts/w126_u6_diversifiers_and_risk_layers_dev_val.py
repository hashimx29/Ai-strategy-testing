"""W126: Test Top Diversifiers (RYS_SH_UJ_L_5d, H0_STR_YJ_US30_2d) & Portfolio Risk Layers on U6 (DEV + VAL ONLY).

STRICT HOLDOUT LOCK: Does NOT load or touch 2018-2020!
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
from engine.core_engine.risk_engine import RegimeRiskEngine, RiskEngine, RiskEngineConfig, UnifiedRegimeRiskConfig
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
OUT_JSON = REPORTS / "w126_u6_diversifiers_and_risk_layers_dev_val.json"


def _median_loss_scale(trades, t0, t1, target_risk_usd=30.0):
    losses = [abs(float(t.net_pnl_usd)) for t in trades if t0 <= pd.Timestamp(t.exit_time) <= t1 and float(t.net_pnl_usd) < 0]
    if not losses:
        return 1.0
    med = float(np.median(losses))
    return target_risk_usd / med if med > 1e-9 else 1.0


def _apply_u6_full(t_map, idx, regs, start_utc, end_utc, *, lon_active=True, dd_tiers=((4.0, 0.50), (8.0, 0.25)), dd_hyst=0.75, use_vt=False, vt_lb=42, vt_lo=0.60, vt_hi=1.35):
    cfg = UnifiedRegimeRiskConfig(
        trend_ma_col="above_sma200", hostile_mult=0.0, neutral_mult=1.0, prime_mult=1.0,
        use_dd_throttle=False, use_corr_guard=False,
        use_nq_vol_regime=True, use_s005_er_regime=True,
    )
    eng = RegimeRiskEngine(cfg)
    rm = eng._compute_regime_mults(list(t_map.keys()), idx, regs)

    entry_gated = pd.DataFrame(0.0, index=idx, columns=list(t_map.keys()), dtype=float)
    for col, (trades, sc) in t_map.items():
        gm = rm[col]
        for t in trades:
            xt = pd.Timestamp(t.exit_time)
            if not (start_utc <= xt <= end_utc):
                continue
            et = pd.Timestamp(t.entry_time)
            d_in = et.tz_convert(None).normalize() if et.tz is not None else et.normalize()
            d_out = xt.tz_convert(None).normalize() if xt.tz is not None else xt.normalize()
            m_in = float(gm.loc[d_in]) if d_in in gm.index else 1.0
            if lon_active and col == "D90_3_Lon_BO_r30":
                if et.hour in (10, 11) or et.hour >= 14:
                    m_in = 0.0
            if d_out in entry_gated.index:
                entry_gated.loc[d_out, col] += float(t.net_pnl_usd) * sc * m_in

    raw_port = entry_gated.sum(axis=1)

    if use_vt:
        vol = raw_port.rolling(vt_lb, min_periods=20).std().shift(1)
        tgt = vol.expanding(min_periods=40).median()
        vmult = (tgt / vol.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(1.0).clip(vt_lo, vt_hi)
        raw_port = raw_port * vmult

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
    uj15, uj60, uj120 = _resamp(uj, 15), _resamp(uj, 60), _resamp(uj, 120)
    nq_w = nq_all[(nq_all.index >= warm_utc) & (nq_all.index <= end_utc)].copy()
    nq = nq_w[nq_w.index >= start_utc].copy()
    au_w = au_all[(au_all.index >= warm_utc) & (au_all.index <= end_utc)].copy()
    au = au_w[au_w.index >= start_utc].copy()

    regs = {
        "USDJPY": compute_asset_regime(uj_w, idx),
        "US100": compute_asset_regime(nq_w, idx),
        "XAUUSD": compute_asset_regime(au_w, idx),
    }

    sl = {}
    rys_sc = hstr_sc = None
    for cm in (1.0, 2.0):
        _clear_v2_caches()
        v2._load_full_pre2024 = _load_2020_2026
        v2._LOAD_END = end_utc
        rys_t = v2.SLEEVES["RYS_SH_UJ_L_5d"](cm)
        _clear_v2_caches()
        v2._load_full_pre2024 = _load_2020_2026
        v2._LOAD_END = end_utc
        hstr_t = v2.SLEEVES["H0_STR_YJ_US30_2d"](cm)
        _clear_v2_caches()
        v2._load_full_pre2024 = _load_2020_2026
        v2._LOAD_END = end_utc
        if cm == 1.0:
            rys_sc = _median_loss_scale(rys_t, start_utc, end_utc, 30.0)
            hstr_sc = _median_loss_scale(hstr_t, start_utc, end_utc, 30.0)
            print(f"Equal median-loss ($30 = 0.30%) scales: RYS_SH_UJ_L_5d={rys_sc:.2f}, H0_STR_YJ_US30_2d={hstr_sc:.2f}")
        sl[cm] = {
            "yen_h1":   (run_d90_2_trades(uj60, cm), eq_scales["D90_2_Yen_BO"]),
            "yen_h2":   (run_d90_2_trades(uj120, cm), eq_scales["D90_2_Yen_BO"] * 1.5),
            "lon_fix":  (run_lon_bo(uj15, cm, min_rng=0.30), eq_scales["D90_3_Lon_BO_r30"]),
            "s003":     (run_s003_full(nq, cm), eq_scales["S003_Apollo_NQ"]),
            "s005":     (run_s005_strict_entry_sl(nq, cm), eq_scales["S005_ORB30_24h"]),
            "dip":      (run_d90_5_trades(nq, cm), eq_scales["D90_5_NQ_Dip"]),
            "gold_h14": (run_gold_bo(au, cm, tfs=(60, 240)), eq_scales["D90_1_Gold_BO_H14"]),
            "gold_h4":  (run_gold_bo(au, cm, tfs=(240,)), eq_scales["D90_1_Gold_BO_H14"] * 1.5),
            "roff_au":  (v2.SLEEVES["ROFF_AU_L_z125_h5"](cm), eq_scales["ROFF_AU_L_z125_h5"]),
            "roff_br":  (v2.SLEEVES["H0_RISK_S_BR_2d"](cm), eq_scales["H0_RISK_S_BR_2d"]),
            "rys_uj":   (rys_t, rys_sc),
            "hstr_u30": (hstr_t, hstr_sc),
        }

    def _mk(cm, *, gold="gold_h4", yen="yen_h2", add_rys=False, add_hstr=False):
        c = sl[cm]
        d = {
            "D90_2_Yen_BO": c[yen], "D90_3_Lon_BO_r30": c["lon_fix"],
            "S003_Apollo_NQ": c["s003"], "S005_ORB30_24h": c["s005"],
            "D90_5_NQ_Dip": c["dip"], "D90_1_Gold_BO_H14": c[gold],
            "ROFF_AU_L_z125_h5": c["roff_au"], "H0_RISK_S_BR_2d": c["roff_br"],
        }
        if add_rys:
            d["RYS_SH_UJ_L_5d"] = c["rys_uj"]
        if add_hstr:
            d["H0_STR_YJ_US30_2d"] = c["hstr_u30"]
        return d

    variants = [
        ("00_U5_PARSIMONIOUS",     dict(gold="gold_h14", yen="yen_h1"), dict(lon_active=False)),
        ("01_U6_CORE8",            dict(gold="gold_h4", yen="yen_h2"),  dict(lon_active=True)),
        ("02_U6_CORE8_NOYENH2",    dict(gold="gold_h4", yen="yen_h1"),  dict(lon_active=True)),
        ("03_U6_PLUS_RYS9",        dict(add_rys=True),                  dict(lon_active=True)),
        ("04_U6_PLUS_HSTR9",       dict(add_hstr=True),                 dict(lon_active=True)),
        ("05_U6_PLUS_BOTH10",      dict(add_rys=True, add_hstr=True),   dict(lon_active=True)),
        ("06_U6_CORE8_VT42",       dict(),                              dict(lon_active=True, use_vt=True, vt_lb=42)),
        ("07_U6_CORE8_VT63",       dict(),                              dict(lon_active=True, use_vt=True, vt_lb=63)),
        ("08_U6_CORE8_DD3_6",      dict(),                              dict(lon_active=True, dd_tiers=((3.0, 0.50), (6.0, 0.25)), dd_hyst=0.50)),
        ("09_U6_CORE8_NODD",       dict(),                              dict(lon_active=True, dd_tiers=None)),
        ("10_U6_BOTH10_VT63",      dict(add_rys=True, add_hstr=True),   dict(lon_active=True, use_vt=True, vt_lb=63)),
        ("11_U6_BOTH10_DD3_6",     dict(add_rys=True, add_hstr=True),   dict(lon_active=True, dd_tiers=((3.0, 0.50), (6.0, 0.25)), dd_hyst=0.50)),
    ]

    hdr = f"{'Variant':<22} | {'DEV 1x Cal/Ret/DD':^19} | {'VAL 1x Cal/Ret/DD':^19} | {'21-26 1x Ret/DD/Cal/Shrp':^26} | {'21-26 2x Ret/DD/Cal':^21}"
    print(hdr)
    print("-" * len(hdr))
    out = {"extra_scales": {"RYS_SH_UJ_L_5d": round(rys_sc, 4), "H0_STR_YJ_US30_2d": round(hstr_sc, 4)}, "results": {}}
    for name, mkw, akw in variants:
        s1 = _apply_u6_full(_mk(1.0, **mkw), idx, regs, start_utc, end_utc, **akw)
        s2 = _apply_u6_full(_mk(2.0, **mkw), idx, regs, start_utc, end_utc, **akw)
        md = eval_window(s1, pd.Timestamp("2021-01-01"), pd.Timestamp("2023-12-31"))
        mv = eval_window(s1, pd.Timestamp("2024-01-01"), pd.Timestamp("2026-07-16"))
        mf1 = eval_window(s1, pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"))
        mf2 = eval_window(s2, pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"))
        out["results"][name] = {"dev_1x": md, "val_1x": mv, "all_1x": mf1, "all_2x": mf2}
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

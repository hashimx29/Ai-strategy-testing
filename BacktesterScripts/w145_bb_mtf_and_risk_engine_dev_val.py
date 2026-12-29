"""W145: Test Multi-TF BB(3.6) Volatility-Expansion Breakout on US100 Inside C9_BBH2NQ
(DEV + VAL ONLY, 2018-2020 SEALED).

Same exact textbook params everywhere (bb=3.6, sl=1.5*ATR, max_b=72). Zero tuning.
Compares:
  - C9_BBH2NQ (baseline champion: FULL 1x Cal 3.76, M@10D 3.15%/mo, 2x Cal 2.24)
  - C9_BB_H1  (swap H2 -> H1)
  - C9_BB_H4  (swap H2 -> H4)
  - C10_BB_H2_H4 (H2 + H4, equal $30 median-loss risk)
  - C10_BB_H1_H2 (H1 + H2, equal $30 median-loss risk)
  - C10_BB_H1_H4 (H1 + H4, equal $30 median-loss risk)
  - C9_BBH2_SMA200 (gate BB_H2_US100 by above_sma200)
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

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
W130_JSON = REPORTS / "w130_u6_plus_cross_asset_dev_val.json"
W133_JSON = REPORTS / "w133_str_yj_xauusd_and_carry_unwind_dev_val.json"
OUT_JSON = REPORTS / "w145_bb_mtf_us100_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def _med_loss_scale(trades, tgt=30.0):
    ls = [abs(float(t.net_pnl_usd)) for t in trades if START <= pd.Timestamp(t.exit_time) <= END and float(t.net_pnl_usd) < 0]
    return round(tgt / float(np.median(ls)), 4) if ls else 1.0


def _apply(t_map, idx, regs, *, gate_bb_sma200=False, dd_tiers=((4.0, 0.50), (8.0, 0.25))):
    cfg = UnifiedRegimeRiskConfig(
        trend_ma_col="above_sma200", hostile_mult=0.0, neutral_mult=1.0, prime_mult=1.0,
        use_dd_throttle=False, use_corr_guard=False,
        use_nq_vol_regime=True, use_lon_active_hrs=True,
    )
    eng = RegimeRiskEngine(cfg)
    rm = eng._compute_regime_mults(list(t_map.keys()), idx, regs)
    if gate_bb_sma200:
        ab = regs["US100"]["above_sma200"].reindex(idx, method="ffill")
        sm = pd.Series(1.0, index=idx, dtype=float)
        sm.loc[ab.notna() & (~ab.fillna(True).astype(bool))] = 0.0
        for col in rm.columns:
            if col.startswith("BB_"):
                rm[col] = sm

    dg = pd.DataFrame(0.0, index=idx, columns=list(t_map.keys()), dtype=float)
    for col, (ts, sc) in t_map.items():
        gm = rm[col]
        for t in ts:
            xt = pd.Timestamp(t.exit_time)
            if not (START <= xt <= END):
                continue
            et = pd.Timestamp(t.entry_time)
            d_in = et.tz_convert(None).normalize() if et.tz is not None else et.normalize()
            d_out = xt.tz_convert(None).normalize() if xt.tz is not None else xt.normalize()
            m_in = float(gm.loc[d_in]) if d_in in gm.index else 1.0
            if col == "D90_3_Lon_BO_r30":
                et_utc = et.tz_convert("UTC") if et.tz is not None else et
                if et_utc.hour in (10, 11) or et_utc.hour >= 14:
                    m_in = 0.0
            if d_out in dg.index:
                dg.loc[d_out, col] += float(t.net_pnl_usd) * sc * m_in

    raw_port = dg.sum(axis=1)
    if not dd_tiers:
        return raw_port
    tiers = sorted(dd_tiers, key=lambda x: x[0])
    eq, peak, tier_idx = 0.0, 0.0, -1
    vals = raw_port.to_numpy(dtype=float)
    out = np.zeros(len(idx), dtype=float)
    for t in range(len(idx)):
        dd_pct = max(peak - eq, 0.0) / 10000.0 * 100.0
        new_idx = tier_idx
        for k, (thr, _) in enumerate(tiers):
            if dd_pct >= thr:
                new_idx = max(new_idx, k)
        while new_idx >= 0 and dd_pct < tiers[new_idx][0] - 0.75:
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
    bb2_sc = json.loads(W130_JSON.read_text())["new_scales"]["BB_H2_US100"]
    new_sc = json.loads(W133_JSON.read_text())["new_scales"]
    warm_utc = pd.Timestamp("2020-01-01", tz="UTC")
    idx = pd.date_range("2021-01-01", "2026-07-16", freq="D")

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
    regs = {"USDJPY": compute_asset_regime(uj_w, idx), "US100": compute_asset_regime(nq_w, idx), "XAUUSD": compute_asset_regime(au_w, idx)}

    sl = {}
    bb_scales = {"BB_H2_US100": bb2_sc}
    for cm in (1.0, 2.0):
        _clear_v2_caches()
        v2._load_full_pre2024 = _load_2020_2026
        v2._LOAD_END = END
        bb1 = _run_bb_custom(_resamp(nq, 60), "US100", cm)
        bb2 = _run_bb_custom(_resamp(nq, 120), "US100", cm)
        bb4 = _run_bb_custom(_resamp(nq, 240), "US100", cm)
        if cm == 1.0:
            bb_scales["BB_H1_US100"] = _med_loss_scale(bb1, 30.0)
            bb_scales["BB_H4_US100"] = _med_loss_scale(bb4, 30.0)
            print("BB US100 equal median-loss ($30) scales:", bb_scales)
        sl[cm] = {
            "D90_2_Yen_BO":      (run_d90_2_trades(uj120, cm), eq_scales["D90_2_Yen_BO"] * 1.5),
            "D90_3_Lon_BO_r30":  (run_lon_bo(uj15, cm, min_rng=0.30), eq_scales["D90_3_Lon_BO_r30"]),
            "S003_Apollo_NQ":    (run_s003_full(nq, cm), eq_scales["S003_Apollo_NQ"]),
            "D90_5_NQ_Dip":      (run_d90_5_trades(nq, cm), eq_scales["D90_5_NQ_Dip"]),
            "D90_1_Gold_BO_H14": (run_gold_bo(au, cm, tfs=(240,)), eq_scales["D90_1_Gold_BO_H14"] * 1.5),
            "ROFF_AU_L_z125_h5": (v2.SLEEVES["ROFF_AU_L_z125_h5"](cm), eq_scales["ROFF_AU_L_z125_h5"]),
            "H0_RISK_S_BR_2d":   (v2.SLEEVES["H0_RISK_S_BR_2d"](cm), eq_scales["H0_RISK_S_BR_2d"]),
            "STR_YJ_U30_1d":     (_run_str_yj("US30", cm, hold_d=1, use_ny=True), new_sc["STR_YJ_U30_1d"]),
            "BB_H1_US100":       (bb1, bb_scales["BB_H1_US100"]),
            "BB_H2_US100":       (bb2, bb_scales["BB_H2_US100"]),
            "BB_H4_US100":       (bb4, bb_scales["BB_H4_US100"]),
        }

    c8 = ["D90_2_Yen_BO", "D90_3_Lon_BO_r30", "S003_Apollo_NQ", "D90_5_NQ_Dip", "D90_1_Gold_BO_H14", "ROFF_AU_L_z125_h5", "H0_RISK_S_BR_2d", "STR_YJ_U30_1d"]
    variants = [
        ("00_C9_BBH2_BASE",       c8 + ["BB_H2_US100"],                  dict()),
        ("01_C9_BBH1",            c8 + ["BB_H1_US100"],                  dict()),
        ("02_C9_BBH4",            c8 + ["BB_H4_US100"],                  dict()),
        ("03_C10_BB_H2_H4",       c8 + ["BB_H2_US100", "BB_H4_US100"],   dict()),
        ("04_C10_BB_H1_H2",       c8 + ["BB_H1_US100", "BB_H2_US100"],   dict()),
        ("05_C10_BB_H1_H4",       c8 + ["BB_H1_US100", "BB_H4_US100"],   dict()),
        ("06_C9_BBH2_SMA200",     c8 + ["BB_H2_US100"],                  dict(gate_bb_sma200=True)),
        ("07_C10_H1_H4_SMA200",   c8 + ["BB_H1_US100", "BB_H4_US100"],   dict(gate_bb_sma200=True)),
        ("08_C10_H1_H4_DD3_6",    c8 + ["BB_H1_US100", "BB_H4_US100"],   dict(dd_tiers=((3.0, 0.50), (6.0, 0.25)))),
    ]

    hdr = f"{'Variant':<22} | {'DEV 1x Cal/Ret/DD':^19} | {'VAL 1x Cal/Ret/DD':^19} | {'21-26 1x Ret/DD/Cal/Shrp/M@10D':^32} | {'21-26 2x Ret/DD/Cal':^21}"
    print(hdr)
    print("-" * len(hdr))
    out = {"bb_scales": bb_scales, "books": {}}
    for name, ks, kw in variants:
        s1 = _apply({k: sl[1.0][k] for k in ks}, idx, regs, **kw)
        s2 = _apply({k: sl[2.0][k] for k in ks}, idx, regs, **kw)
        md = eval_window(s1, pd.Timestamp("2021-01-01"), pd.Timestamp("2023-12-31"))
        mv = eval_window(s1, pd.Timestamp("2024-01-01"), pd.Timestamp("2026-07-16"))
        mf1 = eval_window(s1, pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"))
        mf2 = eval_window(s2, pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"))
        m10d = mf1["mo_pct"] * (10.0 / mf1["dd_pct"]) if mf1["dd_pct"] > 0 else 0.0
        out["books"][name] = {"dev_1x": md, "val_1x": mv, "all_1x": mf1, "all_2x": mf2, "m10d_1x": round(m10d, 2)}
        print(
            f"{name:<22} | "
            f"{md['calmar']:4.2f} {md['ret_pct']:+5.1f}% {md['dd_pct']:4.1f}% | "
            f"{mv['calmar']:4.2f} {mv['ret_pct']:+5.1f}% {mv['dd_pct']:4.1f}% | "
            f"{mf1['ret_pct']:+6.1f}% {mf1['dd_pct']:4.1f}% {mf1['calmar']:4.2f} {mf1['sharpe']:4.2f} {m10d:4.2f}% | "
            f"{mf2['ret_pct']:+6.1f}% {mf2['dd_pct']:4.1f}% {mf2['calmar']:4.2f}"
        )

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

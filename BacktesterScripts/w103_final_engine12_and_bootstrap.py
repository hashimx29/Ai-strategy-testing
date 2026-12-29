"""W103: Final Verification of S003_Apollo_SHORT mirror + 10,000-Sim Block Bootstrap Reliability
+ Uniform Risk-Scaling Table (1.0x, 1.5x, 2.0x) on FULL 2018-Jul 2026 (1x & 2x full costs + swaps).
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
from w76_combined_11_book_2018_2026 import _resamp, build_d90_2_yen_bo, build_d90_5_dip
from w87_cost_avoidance_top5_2021_2026 import run_yen_fr, run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import eval_window, run_s003_full, run_s005_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _load_pre2021, _to_daily_range, _unlock
from w99_offensive_regime_candidates_dev_val import run_gold_bo_short, run_yen_bo_short
from w102_missing_juice_and_plateau_audit import run_s003_short_mirror

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W83_JSON = REPORTS / "w83_final_locked_book_2021_2026.json"
OUT_JSON = REPORTS / "w103_final_engine12_and_bootstrap.json"


def block_bootstrap(daily_usd: pd.Series, n_sim: int = 10000, blk: int = 10) -> dict:
    """10-day moving-block bootstrap preserving short-term autocorrelation."""
    arr = daily_usd.to_numpy(dtype=float)
    n = len(arr)
    rng = np.random.default_rng(42)
    n_blk = int(np.ceil(n / blk))
    n_yr_days = 365

    max_dds = np.empty(n_sim)
    ann_rets = np.empty(n_sim)
    for b in range(n_sim):
        starts = rng.integers(0, n - blk + 1, size=n_blk)
        sim = np.concatenate([arr[s:s + blk] for s in starts])[:n]
        cs = np.cumsum(sim)
        pk = np.maximum.accumulate(np.insert(cs, 0, 0.0))[1:]
        max_dds[b] = float(np.max(pk - cs)) / BASE * 100.0
        ann_rets[b] = float(sim.sum()) / BASE * 100.0 / (n / 365.25)

    # Empirical 1-year rolling return distribution (strictly sequential)
    y_rets = daily_usd.rolling(n_yr_days).sum().dropna() / BASE * 100.0
    p_loss_1y = float((y_rets < 0).mean() * 100.0) if len(y_rets) else 0.0
    return {
        "n_sim": n_sim,
        "block_days": blk,
        "dd_median_pct": round(float(np.median(max_dds)), 2),
        "dd_p95_pct": round(float(np.percentile(max_dds, 95)), 2),
        "dd_p99_pct": round(float(np.percentile(max_dds, 99)), 2),
        "ann_ret_median_pct": round(float(np.median(ann_rets)), 2),
        "ann_ret_p05_pct": round(float(np.percentile(ann_rets, 5)), 2),
        "p_losing_rolling_1y_pct": round(p_loss_1y, 2),
        "worst_rolling_1y_pct": round(float(y_rets.min()), 2) if len(y_rets) else 0.0,
    }


def _run_slice(uj_all, nq_all, au_all, wts, w_c3, warm_utc, start, end, start_utc, end_utc, loader_fn):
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

    def _df(cm: float) -> pd.DataFrame:
        return pd.DataFrame({
            "D90_2_Yen_BO":        build_d90_2_yen_bo(uj60, cm).reindex(idx, fill_value=0.0) * wts["D90_2_Yen_BO"],
            "D90_2_Yen_BO_SHORT":  _to_daily_range(run_yen_bo_short(uj60, cm), idx, start_utc, end_utc, wts["D90_2_Yen_BO"]),
            "D90_3_Lon_BO_r30":    _to_daily_range(run_lon_bo(uj15, cm, min_rng=0.30), idx, start_utc, end_utc, wts["D90_3_Lon_BO"]),
            "D90_7_Yen_FR_nWed":   _to_daily_range(run_yen_fr(uj60, uj15, cm, skip_wed=True), idx, start_utc, end_utc, wts["D90_7_Yen_FR"]),
            "S003_Apollo_NQ":      _to_daily_range(run_s003_full(nq, cm), idx, start_utc, end_utc, wts["S003_Apollo_NQ"]),
            "S003_Apollo_SHORT":   _to_daily_range(run_s003_short_mirror(nq, cm), idx, start_utc, end_utc, wts["S003_Apollo_NQ"]),
            "S005_ORB30_24h":      _to_daily_range(run_s005_full(nq, cm), idx, start_utc, end_utc, wts["S005_ORB30_24h"]),
            "D90_5_NQ_Dip":        build_d90_5_dip(nq, cm).reindex(idx, fill_value=0.0) * wts["D90_5_NQ_Dip"],
            "D90_1_Gold_BO_H14":   _to_daily_range(run_gold_bo(au, cm, tfs=(60, 240)), idx, start_utc, end_utc, wts["D90_1_Gold_BO"]),
            "D90_1_Gold_BO_SHORT": _to_daily_range(run_gold_bo_short(au, cm, (60, 240)), idx, start_utc, end_utc, wts["D90_1_Gold_BO"]),
            "ROFF_AU_L_z125_h5":   _to_daily_range(v2.SLEEVES["ROFF_AU_L_z125_h5"](cm), idx, start_utc, end_utc, 100.0 * w_c3),
            "H0_RISK_S_BR_2d":     _to_daily_range(v2.SLEEVES["H0_RISK_S_BR_2d"](cm), idx, start_utc, end_utc, 100.0 * w_c3),
        })

    df1, df2 = _df(1.0), _df(2.0)
    c11 = [c for c in df1.columns if c != "S003_Apollo_SHORT"]
    eng = RegimeRiskEngine(UnifiedRegimeRiskConfig())

    s11_1, _ = eng.apply(df1[c11], regs)
    s11_2, _ = eng.apply(df2[c11], regs)
    s12_1, m12 = eng.apply(df1, regs)
    s12_2, _ = eng.apply(df2, regs)
    ap_s_pnl = float((df1["S003_Apollo_SHORT"] * m12["S003_Apollo_SHORT"]).sum())
    return s11_1, s11_2, s12_1, s12_2, round(ap_s_pnl, 0)


def main():
    _unlock()
    w83 = json.loads(W83_JSON.read_text())
    wts = w83["locked_spec"]["weights_invdd_11_dev"]
    w_c3 = 0.40

    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    nq_all = load_bidask_concat("usatechidxusd_m5")
    au_all = load_bidask_concat("xauusd_m5")

    h11_1, h11_2, h12_1, h12_2, h_ap = _run_slice(
        uj_all, nq_all, au_all, wts, w_c3,
        pd.Timestamp("2017-01-01", tz="UTC"),
        pd.Timestamp("2018-01-01"), pd.Timestamp("2020-12-31"),
        pd.Timestamp("2018-01-01", tz="UTC"), pd.Timestamp("2020-12-31 23:59:59", tz="UTC"),
        _load_pre2021,
    )
    d11_1, d11_2, d12_1, d12_2, d_ap = _run_slice(
        uj_all, nq_all, au_all, wts, w_c3,
        pd.Timestamp("2020-01-01", tz="UTC"),
        pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"),
        pd.Timestamp("2021-01-01", tz="UTC"), pd.Timestamp("2026-07-16 23:59:59", tz="UTC"),
        _load_2020_2026,
    )

    f11_1 = pd.concat([h11_1, d11_1]); f11_2 = pd.concat([h11_2, d11_2])
    f12_1 = pd.concat([h12_1, d12_1]); f12_2 = pd.concat([h12_2, d12_2])

    print(f"=== S003_Apollo_SHORT (engine-gated 1x) ===\n  2018-2020: ${h_ap:+,.0f} | 2021-2026: ${d_ap:+,.0f} | TOTAL: ${h_ap + d_ap:+,.0f}")

    out = {"apollo_short_1x": {"2018_2020": h_ap, "2021_2026": d_ap}, "windows": {}, "bootstrap": {}, "scaling_full_1x": {}}
    for lbl, d0, d1 in (
        ("HOLDOUT (2018-2020)", pd.Timestamp("2018-01-01"), pd.Timestamp("2020-12-31")),
        ("DEV (2021-2023)",     pd.Timestamp("2021-01-01"), pd.Timestamp("2023-12-31")),
        ("VAL (2024-Jul 2026)", pd.Timestamp("2024-01-01"), pd.Timestamp("2026-07-16")),
        ("FULL (2018-Jul 2026)",pd.Timestamp("2018-01-01"), pd.Timestamp("2026-07-16")),
    ):
        for cm_lbl, (s11, s12) in (("1x", (f11_1, f12_1)), ("2x", (f11_2, f12_2))):
            m11 = eval_window(s11, d0, d1); m12 = eval_window(s12, d0, d1)
            out["windows"].setdefault(lbl, {}).setdefault(cm_lbl, {})["ENG_11"] = m11
            out["windows"].setdefault(lbl, {}).setdefault(cm_lbl, {})["ENG_12"] = m12
            print(f"{lbl:<21} {cm_lbl} | E11: {m11['ret_pct']:+6.1f}% DD={m11['dd_pct']:4.1f}% Cal={m11['calmar']:5.2f} PF={m11['pf']:4.2f} | E12: {m12['ret_pct']:+6.1f}% DD={m12['dd_pct']:4.1f}% Cal={m12['calmar']:5.2f} PF={m12['pf']:4.2f}")

    # Pick whichever has stronger all-around reliability for bootstrap
    bs1 = block_bootstrap(f11_1); bs2 = block_bootstrap(f11_2)
    out["bootstrap"]["ENG_11_1x"] = bs1
    out["bootstrap"]["ENG_11_2x"] = bs2
    bs12_1 = block_bootstrap(f12_1); bs12_2 = block_bootstrap(f12_2)
    out["bootstrap"]["ENG_12_1x"] = bs12_1
    out["bootstrap"]["ENG_12_2x"] = bs12_2

    print("\n=== 10,000-SIM 10-DAY BLOCK BOOTSTRAP (FULL 2018-Jul 2026) ===")
    for nm, b in (("ENG_11 @ 1x", bs1), ("ENG_11 @ 2x", bs2), ("ENG_12 @ 1x", bs12_1), ("ENG_12 @ 2x", bs12_2)):
        print(f"  {nm:<12}: MedAnn={b['ann_ret_median_pct']:+5.1f}% (P05={b['ann_ret_p05_pct']:+5.1f}%) | DD med={b['dd_median_pct']:4.1f}% P95={b['dd_p95_pct']:4.1f}% P99={b['dd_p99_pct']:4.1f}% | P(loss1y)={b['p_losing_rolling_1y_pct']:4.1f}% Wrst1y={b['worst_rolling_1y_pct']:+5.1f}%")

    print("\n=== UNIFORM RISK-SCALING TABLE (ENG_12 @ 1x FULL 2018-Jul 2026, static $10k) ===")
    for lev in (1.0, 1.5, 2.0):
        m = eval_window(f12_1 * lev, pd.Timestamp("2018-01-01"), pd.Timestamp("2026-07-16"))
        out["scaling_full_1x"][f"{lev:.1f}x"] = m
        print(f"  {lev:.1f}x risk: Ret={m['ret_pct']:+6.1f}% ({m['mo_pct']:+4.2f}%/m) | MaxDD={m['dd_pct']:4.1f}% | Cal={m['calmar']:4.2f} | WrstM={m['worst_mo_pct']:+5.2f}%")

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

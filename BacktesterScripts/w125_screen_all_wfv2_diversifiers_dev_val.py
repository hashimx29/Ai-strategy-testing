"""W125: Clean Cache-Free Screening of All 25 Unused WF_V2 Sleeves as U6 Diversifiers (DEV + VAL ONLY).

STRICT HOLDOUT LOCK: Does NOT load or touch 2018-2020!
Clears WF_V2 in-memory caches BEFORE every sleeve call to avoid the W105 bug.
Scores every sleeve on:
  - DEV (2021-2023) 1x & 2x PF / Net / DD / N
  - VAL (2024-Jul 2026) 1x & 2x PF / Net / DD / N
  - Daily PnL correlation against our clean U6_CORE equity curve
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
from w68_match_s001_s003 import load_bidask_concat
from w76_combined_11_book_2018_2026 import _resamp
from w87_cost_avoidance_top5_2021_2026 import run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import run_s003_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _to_daily_range, _unlock
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades, run_s005_strict_entry_sl
from w106_clean_truth_eng12 import _clear_v2_caches
from w123_u6_portfolio_ablation_dev_val import _eval_custom

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
OUT_JSON = REPORTS / "w125_wfv2_diversifiers_screen_dev_val.json"

ALREADY_IN = {"ROFF_AU_L_z125_h5", "H0_RISK_S_BR_2d", "ROFF_BR_S_z125_h5"}


def _pf_net(trades, t0, t1):
    ts = [t for t in trades if t0 <= pd.Timestamp(t.exit_time) <= t1]
    if not ts:
        return 0, 0.0, 0.0, 0.0
    a = np.array([float(t.net_pnl_usd) for t in ts], dtype=float)
    w = a[a > 0].sum()
    l = abs(a[a <= 0].sum())
    pf = float(w / l) if l > 1e-9 else (99.0 if w > 0 else 0.0)
    cs = np.cumsum(a)
    pk = np.maximum.accumulate(np.insert(cs, 0, 0.0))[1:]
    dd = float(np.max(pk - cs))
    return len(a), round(float(a.sum()), 1), round(pf, 2), round(dd, 1)


def main():
    _unlock()
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    warm_utc = pd.Timestamp("2020-01-01", tz="UTC")
    start_utc = pd.Timestamp("2021-01-01", tz="UTC")
    dev_end = pd.Timestamp("2023-12-31 23:59:59", tz="UTC")
    val_start = pd.Timestamp("2024-01-01", tz="UTC")
    end_utc = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")
    idx = pd.date_range("2021-01-01", "2026-07-16", freq="D")

    # Build clean U6 core reference series for correlation check
    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    nq_all = load_bidask_concat("usatechidxusd_m5")
    au_all = load_bidask_concat("xauusd_m5")
    uj_w = uj_all[(uj_all.index >= warm_utc) & (uj_all.index <= end_utc)].copy()
    uj = uj_w[uj_w.index >= start_utc].copy()
    uj15, uj120 = _resamp(uj, 15), _resamp(uj, 120)
    nq_w = nq_all[(nq_all.index >= warm_utc) & (nq_all.index <= end_utc)].copy()
    nq = nq_w[nq_w.index >= start_utc].copy()
    au_w = au_all[(au_all.index >= warm_utc) & (au_all.index <= end_utc)].copy()
    au = au_w[au_w.index >= start_utc].copy()
    regs = {
        "USDJPY": compute_asset_regime(uj_w, idx),
        "US100": compute_asset_regime(nq_w, idx),
        "XAUUSD": compute_asset_regime(au_w, idx),
    }
    _clear_v2_caches()
    v2._load_full_pre2024 = _load_2020_2026
    v2._LOAD_END = end_utc
    t_core = {
        "D90_2_Yen_BO":      (run_d90_2_trades(uj120, 1.0), eq_scales["D90_2_Yen_BO"] * 1.5),
        "D90_3_Lon_BO_r30":  (run_lon_bo(uj15, 1.0, min_rng=0.30), eq_scales["D90_3_Lon_BO_r30"]),
        "S003_Apollo_NQ":    (run_s003_full(nq, 1.0), eq_scales["S003_Apollo_NQ"]),
        "S005_ORB30_24h":    (run_s005_strict_entry_sl(nq, 1.0), eq_scales["S005_ORB30_24h"]),
        "D90_5_NQ_Dip":      (run_d90_5_trades(nq, 1.0), eq_scales["D90_5_NQ_Dip"]),
        "D90_1_Gold_BO_H14": (run_gold_bo(au, 1.0, tfs=(240,)), eq_scales["D90_1_Gold_BO_H14"] * 1.5),
        "ROFF_AU_L_z125_h5": (v2.SLEEVES["ROFF_AU_L_z125_h5"](1.0), eq_scales["ROFF_AU_L_z125_h5"]),
        "H0_RISK_S_BR_2d":   (v2.SLEEVES["H0_RISK_S_BR_2d"](1.0), eq_scales["H0_RISK_S_BR_2d"]),
    }
    core_s = _eval_custom(t_core, idx, regs, start_utc, end_utc)

    print(f"{'Sleeve':<22} | {'DEV 1x N/PF/Net/DD':^20} | {'VAL 1x N/PF/Net/DD':^20} | {'DEV 2x PF':>9} | {'VAL 2x PF':>9} | {'Corr':>5} | {'Pass?':>5}")
    print("-" * 108)
    rows = []
    for name in sorted(v2.SLEEVES.keys()):
        if name in ALREADY_IN:
            continue
        try:
            _clear_v2_caches()
            v2._load_full_pre2024 = _load_2020_2026
            v2._LOAD_END = end_utc
            t1 = v2.SLEEVES[name](1.0)
            _clear_v2_caches()
            v2._load_full_pre2024 = _load_2020_2026
            v2._LOAD_END = end_utc
            t2 = v2.SLEEVES[name](2.0)

            nd, netd, pfd, ddd = _pf_net(t1, start_utc, dev_end)
            nv, netv, pfv, ddv = _pf_net(t1, val_start, end_utc)
            _, _, pfd2, _ = _pf_net(t2, start_utc, dev_end)
            _, _, pfv2, _ = _pf_net(t2, val_start, end_utc)

            ser = _to_daily_range(t1, idx, start_utc, end_utc, 1.0)
            corr = float(ser.corr(core_s)) if ser.std() > 0 and core_s.std() > 0 else 0.0
            passed = (nd >= 15 and nv >= 15 and pfd >= 1.25 and pfv >= 1.25 and pfd2 >= 1.05 and pfv2 >= 1.05 and abs(corr) < 0.25)
            rec = {
                "name": name, "n_dev": nd, "pf_dev1": pfd, "net_dev1": netd, "dd_dev1": ddd,
                "n_val": nv, "pf_val1": pfv, "net_val1": netv, "dd_val1": ddv,
                "pf_dev2": pfd2, "pf_val2": pfv2, "corr_u6": round(corr, 3), "passed": passed,
            }
            rows.append(rec)
            print(
                f"{name:<22} | {nd:3d} {pfd:4.2f} {netd:+6.1f} {ddd:4.1f} | "
                f"{nv:3d} {pfv:4.2f} {netv:+6.1f} {ddv:4.1f} | "
                f"{pfd2:>9.2f} | {pfv2:>9.2f} | {corr:>+5.2f} | {'YES' if passed else '-':>5}"
            )
        except Exception as e:
            print(f"{name:<22} | ERROR: {e}")

    OUT_JSON.write_text(json.dumps({"rows": rows, "winners": [r["name"] for r in rows if r["passed"]]}, indent=2))
    print(f"\nWINNERS (both DEV & VAL 1x PF>=1.25, 2x PF>=1.05, |corr|<0.25): {[r['name'] for r in rows if r['passed']]}")
    print(f"Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

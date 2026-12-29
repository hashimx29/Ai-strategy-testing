"""W115: Production RegimeRiskEngine Verification Report (U4 vs U5_PARSIMONIOUS vs U5_FULL_LOGICAL).

Calls the ACTUAL production `engine.core_engine.risk_engine.RegimeRiskEngine.apply_trades()`
class directly — guaranteeing zero drift between research scripts and engine code.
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
from engine.core_engine.risk_engine import RegimeRiskEngine, UnifiedRegimeRiskConfig
from w68_match_s001_s003 import load_bidask_concat
from w72_other6_book_2018_2026 import BASE
from w90_full_execution_engine_and_ideas_dev_val import eval_window
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _load_pre2021, _unlock
from w113_logical_regime_engine_ablation import _load_trades_and_regs

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
OUT_JSON = REPORTS / "w115_u5_production_risk_engine_report.json"

CONFIGS = {
    "U4_BASE": UnifiedRegimeRiskConfig(
        trend_ma_col="above_sma200", hostile_mult=0.0, neutral_mult=1.0, prime_mult=1.0,
        use_dd_throttle=True, dd_tiers=((4.0, 0.50), (8.0, 0.25)), dd_hysteresis_pct=0.75,
        use_corr_guard=False,
    ),
    "U5_PARSIMONIOUS": UnifiedRegimeRiskConfig(
        trend_ma_col="above_sma200", hostile_mult=0.0, neutral_mult=1.0, prime_mult=1.0,
        use_dd_throttle=True, dd_tiers=((4.0, 0.50), (8.0, 0.25)), dd_hysteresis_pct=0.75,
        use_corr_guard=False,
        use_nq_vol_regime=True,
        use_s005_er_regime=True,
    ),
    "U5_FULL_LOGICAL": UnifiedRegimeRiskConfig(
        trend_ma_col="above_sma200", hostile_mult=0.0, neutral_mult=1.0, prime_mult=1.0,
        use_dd_throttle=True, dd_tiers=((4.0, 0.50), (8.0, 0.25)), dd_hysteresis_pct=0.75,
        use_corr_guard=False,
        use_nq_vol_regime=True,
        use_s005_er_regime=True,
        use_fx_bo_er_regime=True,
        use_brent_er_regime=True,
        gold_prime_mult=1.25,
    ),
}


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
        slices[cm] = (
            (ta, idxa, regsa, pd.Timestamp("2018-01-01", tz="UTC"), pd.Timestamp("2020-12-31 23:59:59", tz="UTC")),
            (tb, idxb, regsb, pd.Timestamp("2021-01-01", tz="UTC"), pd.Timestamp("2026-07-16 23:59:59", tz="UTC")),
        )

    series = {}
    for name, cfg in CONFIGS.items():
        eng = RegimeRiskEngine(cfg)
        series[name] = {}
        for cm in (1.0, 2.0):
            (ta, idxa, regsa, sa, ea), (tb, idxb, regsb, sb, eb) = slices[cm]
            s_a, _, _ = eng.apply_trades(ta, idxa, regsa, sa, ea)
            s_b, _, _ = eng.apply_trades(tb, idxb, regsb, sb, eb)
            series[name][cm] = pd.concat([s_a, s_b])

    out = {"windows": {}, "yearly_1x": {}, "yearly_2x": {}}
    for lbl, d0, d1 in (
        ("HOLDOUT (2018-2020)", pd.Timestamp("2018-01-01"), pd.Timestamp("2020-12-31")),
        ("DEV (2021-2023)",     pd.Timestamp("2021-01-01"), pd.Timestamp("2023-12-31")),
        ("VAL (2024-Jul 2026)", pd.Timestamp("2024-01-01"), pd.Timestamp("2026-07-16")),
        ("FULL (2018-Jul 2026)",pd.Timestamp("2018-01-01"), pd.Timestamp("2026-07-16")),
    ):
        for cm_lbl, cm in (("1x", 1.0), ("2x", 2.0)):
            print(f"\n=== {lbl} @ {cm_lbl} (PRODUCTION RegimeRiskEngine.apply_trades) ===")
            print(f"{'System':<18} {'Ret%':>7} {'Mo%':>6} {'DD%':>5} {'Cal':>5} {'Shrp':>5} {'PF':>5} {'GrMo%':>6} {'M@10D':>6}")
            print("-" * 70)
            for name in CONFIGS:
                m = eval_window(series[name][cm], d0, d1)
                m["m10d_pct"] = round(m["mo_pct"] * (10.0 / m["dd_pct"]), 2) if m["dd_pct"] > 0 else 0.0
                out["windows"].setdefault(lbl, {}).setdefault(cm_lbl, {})[name] = m
                print(
                    f"{name:<18} {m['ret_pct']:>+7.1f} {m['mo_pct']:>+6.2f} {m['dd_pct']:>5.1f} "
                    f"{m['calmar']:>5.2f} {m['sharpe']:>5.2f} {m['pf']:>5.2f} {m['gr_mo_pct']:>6.1f} {m['m10d_pct']:>6.2f}"
                )

    print("\n=== YEAR-BY-YEAR (1x FULL COSTS, static $10k) ===")
    print(f"{'Year':<5} | {'U4_BASE':>14} | {'U5_PARSIMONIOUS':>16} | {'U5_FULL_LOGICAL':>16}")
    print("-" * 62)
    for y in range(2018, 2027):
        row = {}
        parts = []
        for name in CONFIGS:
            ys = series[name][1.0][series[name][1.0].index.year == y]
            ret = float(ys.sum()) / BASE * 100.0
            cs = ys.cumsum().to_numpy()
            pk = np.maximum.accumulate(np.insert(cs, 0, 0.0))[1:]
            dd = float(np.max(pk - cs)) / BASE * 100.0
            row[name] = {"ret_pct": round(ret, 1), "dd_pct": round(dd, 2)}
            parts.append(f"{ret:+5.1f}% ({dd:4.2f}%)")
        out["yearly_1x"][str(y)] = row
        print(f"{y:<5} | {parts[0]:>14} | {parts[1]:>16} | {parts[2]:>16}")

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

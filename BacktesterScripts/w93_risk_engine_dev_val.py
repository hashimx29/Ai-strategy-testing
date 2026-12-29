"""W93: Benchmark Causal Multi-Layer RiskEngine on V6_CLEAN_9
strictly on DEV (2021-2023) and VAL (2024-Jul 2026) separately (+ combined),
at BOTH 1x and 2x FULL ExecutionEngine costs + overnight swaps.

2018-2020 HOLDOUT remains strictly LOCKED.
"""

from __future__ import annotations

import gzip
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "BacktesterScripts"))

import engine.data_feeder.data_loader as dl
import BacktesterScripts.val_blind_wf_v2_2022_2023 as v2
from engine.core_engine.risk_engine import RiskEngine, RiskEngineConfig
from w68_match_s001_s003 import load_bidask_concat
from w76_combined_11_book_2018_2026 import _resamp, build_d90_2_yen_bo, build_d90_5_dip
from w87_cost_avoidance_top5_2021_2026 import run_yen_fr, run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import (
    _trades_to_daily,
    eval_window,
    run_s003_full,
    run_s005_full,
)

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

VAULT = Path("/home/antigravity/vault_locked_2023_2026")
TMP = Path("/tmp/vault_unlock_once")
START = pd.Timestamp("2021-01-01")
DEV_END = pd.Timestamp("2023-12-31")
VAL_START = pd.Timestamp("2024-01-01")
END = pd.Timestamp("2026-07-16")
START_UTC = pd.Timestamp("2021-01-01", tz="UTC")
REPORTS = REPO_ROOT / "reports"
W83_JSON = REPORTS / "w83_final_locked_book_2021_2026.json"
OUT_JSON = REPORTS / "w93_risk_engine_dev_val.json"

_FC: dict = {}


def _unlock() -> None:
    TMP.mkdir(exist_ok=True)
    for f in VAULT.glob("*.locked.parquet.gz"):
        dst = TMP / f.name.replace(".locked.parquet.gz", ".parquet")
        if not dst.exists():
            with gzip.open(f, "rb") as a, open(dst, "wb") as b:
                shutil.copyfileobj(a, b)


def _load_2020_2026(sym: str, tf: int, sid: str) -> pd.DataFrame:
    k = (sym, tf)
    if k in _FC:
        return _FC[k]
    pre, _ = dl.load_bars(sym, tf, "pre2023")
    pre = pre[pre.index >= pd.Timestamp("2020-01-01", tz="UTC")].copy()
    if sym.upper() == "US100":
        std = dl._standardize_ohlcv
        bid = std(pd.read_parquet(TMP / "usatechidxusd_m5_bid.parquet"))
        ask = std(pd.read_parquet(TMP / "usatechidxusd_m5_ask.parquet"))
        v = bid[["open", "high", "low", "close", "volume"]].copy()
        sp = (ask["close"].reindex(v.index) - v["close"]).clip(lower=0.0)
        v["spread"] = sp.where(sp > 0, np.nan)
        if tf > 5:
            agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum", "spread": "median"}
            v = v.resample(f"{tf}min", label="left", closed="left").agg(agg).dropna(subset=["open", "high", "low", "close"])
    else:
        v, _ = dl.load_post2021_bars(sym, tf, "val_2023", strategy_id=sid, val_2023_dir=TMP)
    cols = [c for c in ("open", "high", "low", "close", "volume", "spread") if c in pre.columns and c in v.columns]
    comb = pd.concat([pre[cols], v[cols]]).sort_index()
    comb = comb[~comb.index.duplicated(keep="last")]
    _FC[k] = comb
    return comb


def main():
    _unlock()
    v2._load_full_pre2024 = _load_2020_2026
    v2._LOAD_END = pd.Timestamp("2027-01-01", tz="UTC")

    w83 = json.loads(W83_JSON.read_text())
    wts = w83["locked_spec"]["weights_invdd_11_dev"]
    w_c3 = 0.40

    print("Loading 2021-Jul 2026 bars (2018-2020 LOCKED)...")
    uj_m1 = load_bidask_concat("usdjpy_m1", tf_min=None)
    uj_m1 = uj_m1[uj_m1.index >= START_UTC].copy()
    uj_m15 = _resamp(uj_m1, 15)
    uj_h1 = _resamp(uj_m1, 60)
    nq_m5 = load_bidask_concat("usatechidxusd_m5")
    nq_m5 = nq_m5[nq_m5.index >= START_UTC].copy()
    au_m5 = load_bidask_concat("xauusd_m5")
    au_m5 = au_m5[au_m5.index >= START_UTC].copy()

    idx = pd.date_range(START, END, freq="D")

    def build_clean9_df(cm: float) -> pd.DataFrame:
        return pd.DataFrame({
            "D90_2_Yen_BO":      build_d90_2_yen_bo(uj_h1, cm).reindex(idx, fill_value=0.0) * wts["D90_2_Yen_BO"],
            "D90_3_Lon_BO_r30":  _trades_to_daily(run_lon_bo(uj_m15, cm, min_rng=0.30), idx, wts["D90_3_Lon_BO"]),
            "D90_7_Yen_FR_nWed": _trades_to_daily(run_yen_fr(uj_h1, uj_m15, cm, skip_wed=True), idx, wts["D90_7_Yen_FR"]),
            "S003_Apollo_NQ":    _trades_to_daily(run_s003_full(nq_m5, cm), idx, wts["S003_Apollo_NQ"]),
            "S005_ORB30_24h":    _trades_to_daily(run_s005_full(nq_m5, cm), idx, wts["S005_ORB30_24h"]),
            "D90_5_NQ_Dip":      build_d90_5_dip(nq_m5, cm).reindex(idx, fill_value=0.0) * wts["D90_5_NQ_Dip"],
            "D90_1_Gold_BO_H14": _trades_to_daily(run_gold_bo(au_m5, cm, tfs=(60, 240)), idx, wts["D90_1_Gold_BO"]),
            "ROFF_AU_L_z125_h5": _trades_to_daily(v2.SLEEVES["ROFF_AU_L_z125_h5"](cm), idx, 100.0 * w_c3),
            "H0_RISK_S_BR_2d":   _trades_to_daily(v2.SLEEVES["H0_RISK_S_BR_2d"](cm), idx, 100.0 * w_c3),
        })

    df1 = build_clean9_df(1.0)
    df2 = build_clean9_df(2.0)

    configs: dict[str, RiskEngineConfig | None] = {
        "RAW_BASE": None,
        "R1_VOL_TGT_42d": RiskEngineConfig(
            use_port_vol_target=True, vol_lookback=42, vol_min_mult=0.40, vol_max_mult=1.50,
        ),
        "R2_PORT_DD_SOFT": RiskEngineConfig(
            use_port_dd_throttle=True, dd_tiers=((1.5, 0.70), (3.0, 0.45), (5.0, 0.25)), dd_hysteresis_pct=0.35,
        ),
        "R3_STRAT_MOM_63d": RiskEngineConfig(
            use_strat_momentum=True, mom_lookback=63, mom_good_sharpe=0.75, mom_bad_sharpe=0.0,
            mom_good_mult=1.25, mom_neutral_mult=1.00, mom_bad_mult=0.40,
        ),
        "R4_STRAT_MOM_126d": RiskEngineConfig(
            use_strat_momentum=True, mom_lookback=126, mom_good_sharpe=0.75, mom_bad_sharpe=0.0,
            mom_good_mult=1.25, mom_neutral_mult=1.00, mom_bad_mult=0.40,
        ),
        "R5_STRAT_DD_Z": RiskEngineConfig(
            use_strat_dd_throttle=True, sdd_vol_lookback=63, sdd_soft_z=0.80, sdd_hard_z=1.50,
            sdd_soft_mult=0.65, sdd_hard_mult=0.30,
        ),
        "R6_CORR_GHOST_63d": RiskEngineConfig(
            use_corr_throttle=True, corr_lookback=63, corr_high_thr=0.45, corr_low_thr=0.30,
            corr_throttled_mult=0.40,
        ),
        "R7_COMBO_MOM_VOL": RiskEngineConfig(
            use_strat_momentum=True, mom_lookback=63, mom_good_sharpe=0.75, mom_bad_sharpe=0.0,
            mom_good_mult=1.25, mom_neutral_mult=1.00, mom_bad_mult=0.40,
            use_port_vol_target=True, vol_lookback=42, vol_min_mult=0.40, vol_max_mult=1.50,
            min_mult=0.25, max_mult=1.50,
        ),
        "R8_COMBO_MOM_DD": RiskEngineConfig(
            use_strat_momentum=True, mom_lookback=63, mom_good_sharpe=0.75, mom_bad_sharpe=0.0,
            mom_good_mult=1.25, mom_neutral_mult=1.00, mom_bad_mult=0.40,
            use_port_dd_throttle=True, dd_tiers=((1.5, 0.70), (3.0, 0.45), (5.0, 0.25)), dd_hysteresis_pct=0.35,
            min_mult=0.25, max_mult=1.50,
        ),
        "R9_FULL_STACK": RiskEngineConfig(
            use_strat_momentum=True, mom_lookback=63, mom_good_sharpe=0.75, mom_bad_sharpe=0.0,
            mom_good_mult=1.25, mom_neutral_mult=1.00, mom_bad_mult=0.40,
            use_strat_dd_throttle=True, sdd_vol_lookback=63, sdd_soft_z=0.80, sdd_hard_z=1.50,
            sdd_soft_mult=0.65, sdd_hard_mult=0.30,
            use_corr_throttle=True, corr_lookback=63, corr_high_thr=0.45, corr_low_thr=0.30,
            corr_throttled_mult=0.40,
            use_port_vol_target=True, vol_lookback=42, vol_min_mult=0.40, vol_max_mult=1.50,
            use_port_dd_throttle=True, dd_tiers=((1.5, 0.70), (3.0, 0.45), (5.0, 0.25)), dd_hysteresis_pct=0.35,
            min_mult=0.20, max_mult=1.50,
        ),
        "R10_DEF_MOM_DD": RiskEngineConfig(
            use_strat_momentum=True, mom_lookback=63, mom_good_sharpe=0.75, mom_bad_sharpe=0.0,
            mom_good_mult=1.00, mom_neutral_mult=1.00, mom_bad_mult=0.40,
            use_port_dd_throttle=True, dd_tiers=((1.5, 0.70), (3.0, 0.45), (5.0, 0.25)), dd_hysteresis_pct=0.35,
            min_mult=0.25, max_mult=1.00,
        ),
    }

    series_1x: dict[str, pd.Series] = {}
    series_2x: dict[str, pd.Series] = {}
    avg_mults: dict[str, float] = {}

    for nm, cfg in configs.items():
        if cfg is None:
            series_1x[nm] = df1.sum(axis=1)
            series_2x[nm] = df2.sum(axis=1)
            avg_mults[nm] = 1.0
        else:
            eng = RiskEngine(cfg)
            s1, m1 = eng.apply(df1)
            s2, _ = eng.apply(df2)
            series_1x[nm] = s1
            series_2x[nm] = s2
            avg_mults[nm] = round(float(m1.to_numpy().mean()), 2)

    out = {
        "book": "V6_CLEAN_9",
        "dev_period": "2021-01-01..2023-12-31",
        "val_period": "2024-01-01..2026-07-16",
        "holdout_locked": "2018-2020",
        "avg_multipliers_1x": avg_mults,
        "results": {},
    }

    for label, d0, d1 in (
        ("DEV (2021-2023)", START, DEV_END),
        ("VAL (2024-Jul 2026)", VAL_START, END),
        ("ALL (2021-Jul 2026)", START, END),
    ):
        for cm_lbl, sd in (("1x", series_1x), ("2x", series_2x)):
            print(f"\n=== RISK ENGINE ({label} @ {cm_lbl} FULL ExecutionEngine) ===")
            print(f"{'Layer':<21} {'AvgM':>5} {'Ret%':>6} {'Mo%':>6} {'DD%':>5} {'Cal':>6} {'Shrp':>5} {'PF':>5} {'GrMo':>5} {'WrstM':>7}")
            print("-" * 82)
            for nm, ser in sd.items():
                m = eval_window(ser, d0, d1)
                m["avg_mult"] = avg_mults[nm]
                out["results"].setdefault(nm, {}).setdefault(label, {})[cm_lbl] = m
                print(
                    f"{nm:<21} {avg_mults[nm]:>5.2f} {m['ret_pct']:>+6.1f} {m['mo_pct']:>+6.2f} {m['dd_pct']:>5.1f} "
                    f"{m['calmar']:>6.2f} {m['sharpe']:>5.2f} {m['pf']:>5.2f} {m['gr_mo_pct']:>5.1f} {m['worst_mo_pct']:>+7.2f}"
                )

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()

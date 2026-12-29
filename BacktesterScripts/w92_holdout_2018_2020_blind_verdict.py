"""W92: Blind single-shot 2018-2020 HOLDOUT verdict ONLY (NO numeric values printed or saved).
Runs frozen V6_CLEAN_9 (plus V6_CLEAN_10 S01 w>=0.20 and V1_FULLCOST_13 for reference)
at 1x FULL ExecutionEngine costs + overnight swaps on 2018-01-01 .. 2020-12-31.

Strictly honors user's anti-overfitting request: outputs ONLY qualitative verdict
(GOOD / DECENT / BAD / WORSE) — zero numbers, zero per-sleeve breakdown, zero yearly stats.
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

import BacktesterScripts.val_blind_wf_v2_2022_2023 as v2
from engine.data_feeder.data_loader import load_bars
from w68_match_s001_s003 import load_bidask_concat
from w71_s001_exact_events_and_s005_sma20 import load_usd_events
from w72_other6_book_2018_2026 import BASE
from w76_combined_11_book_2018_2026 import _resamp, build_d90_2_yen_bo, build_d90_5_dip
from w87_cost_avoidance_top5_2021_2026 import run_gotobi, run_yen_fr, run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import (
    run_s003_full,
    run_s004_full,
    run_s005_full,
)
from w91_audit_fix_s001_tokyo_coil_dev_val import run_s001_param

START = pd.Timestamp("2018-01-01")
END = pd.Timestamp("2020-12-31")
START_UTC = pd.Timestamp("2018-01-01", tz="UTC")
END_UTC = pd.Timestamp("2020-12-31 23:59:59", tz="UTC")
REPORTS = REPO_ROOT / "reports"
W83_JSON = REPORTS / "w83_final_locked_book_2021_2026.json"
OUT_JSON = REPORTS / "w92_holdout_2018_2020_blind_verdict.json"

_PC: dict = {}


def _load_pre2021(sym: str, tf: int, sid: str) -> pd.DataFrame:
    k = (sym, tf)
    if k in _PC:
        return _PC[k]
    df, _ = load_bars(sym, tf, "pre2023")
    df = df[(df.index >= pd.Timestamp("2017-01-01", tz="UTC")) & (df.index <= END_UTC)].copy()
    _PC[k] = df
    return df


def _to_daily(trades, idx: pd.DatetimeIndex, scale: float = 1.0) -> pd.Series:
    ts = [t for t in trades if START_UTC <= pd.Timestamp(t.exit_time) <= END_UTC]
    if not ts:
        return pd.Series(0.0, index=idx)
    d_idx = pd.to_datetime([t.exit_time for t in ts], utc=True).tz_convert(None).normalize()
    pnls = [float(t.net_pnl_usd) * scale for t in ts]
    s = pd.Series(pnls, index=d_idx).groupby(level=0).sum()
    return s.reindex(idx).fillna(0.0)


def _verdict(s: pd.Series) -> str:
    sub = s.loc[(s.index >= START) & (s.index <= END)].fillna(0.0)
    yrs = (END - START).days / 365.25
    ret = float(sub.sum()) / BASE * 100.0
    cum = sub.cumsum().to_numpy()
    pk = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    dd = float(np.max(pk - cum)) / BASE * 100.0
    cal = (ret / yrs) / dd if dd > 0 else 0.0
    if ret > 20.0 and cal > 1.5 and dd < 15.0:
        return "GOOD"
    if ret > 5.0 and cal > 0.5 and dd < 20.0:
        return "DECENT"
    if ret >= -15.0 and dd <= 25.0:
        return "BAD"
    return "WORSE"


def _rel_verdict(cand: pd.Series, ref: pd.Series) -> str:
    def _cal(s):
        sub = s.loc[(s.index >= START) & (s.index <= END)].fillna(0.0)
        yrs = (END - START).days / 365.25
        ret = float(sub.sum()) / BASE * 100.0
        cum = sub.cumsum().to_numpy()
        pk = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
        dd = float(np.max(pk - cum)) / BASE * 100.0
        return (ret / yrs) / dd if dd > 0 else 0.0
    dc = _cal(cand) - _cal(ref)
    if dc > 0.15:
        return "BETTER"
    if dc < -0.15:
        return "WORSE_THAN_REF"
    return "SIMILAR"


def main():
    v2._load_full_pre2024 = _load_pre2021
    v2._LOAD_END = END_UTC

    w83 = json.loads(W83_JSON.read_text())
    wts = w83["locked_spec"]["weights_invdd_11_dev"]
    w_c3 = 0.40
    cm = 1.0  # 1x FULL ExecutionEngine costs + overnight swaps

    uj_m1 = load_bidask_concat("usdjpy_m1", tf_min=None)
    uj_m1 = uj_m1[(uj_m1.index >= START_UTC) & (uj_m1.index <= END_UTC)].copy()
    uj_m5 = _resamp(uj_m1, 5)
    uj_m15 = _resamp(uj_m1, 15)
    uj_h1 = _resamp(uj_m1, 60)
    nq_m5 = load_bidask_concat("usatechidxusd_m5")
    nq_m5 = nq_m5[(nq_m5.index >= START_UTC) & (nq_m5.index <= END_UTC)].copy()
    au_m5 = load_bidask_concat("xauusd_m5")
    au_m5 = au_m5[(au_m5.index >= START_UTC) & (au_m5.index <= END_UTC)].copy()
    ev_high = load_usd_events(("HIGH",))

    idx = pd.date_range(START, END, freq="D")

    # Core 9 sleeves (V6_CLEAN_9)
    base9 = (
        build_d90_2_yen_bo(uj_h1, cm).reindex(idx, fill_value=0.0) * wts["D90_2_Yen_BO"]
        + _to_daily(run_lon_bo(uj_m15, cm, min_rng=0.30), idx, wts["D90_3_Lon_BO"])
        + _to_daily(run_yen_fr(uj_h1, uj_m15, cm, skip_wed=True), idx, wts["D90_7_Yen_FR"])
        + _to_daily(run_s003_full(nq_m5, cm), idx, wts["S003_Apollo_NQ"])
        + _to_daily(run_s005_full(nq_m5, cm), idx, wts["S005_ORB30_24h"])
        + build_d90_5_dip(nq_m5, cm).reindex(idx, fill_value=0.0) * wts["D90_5_NQ_Dip"]
        + _to_daily(run_gold_bo(au_m5, cm, tfs=(60, 240)), idx, wts["D90_1_Gold_BO"])
        + _to_daily(v2.SLEEVES["ROFF_AU_L_z125_h5"](cm), idx, 100.0 * w_c3)
        + _to_daily(v2.SLEEVES["H0_RISK_S_BR_2d"](cm), idx, 100.0 * w_c3)
    )

    s01_base = _to_daily(run_s001_param(uj_m5, ev_high, cm, min_w=0.02), idx, wts["S001_TokyoCoil"])
    s01_w20 = _to_daily(run_s001_param(uj_m5, ev_high, cm, min_w=0.20), idx, wts["S001_TokyoCoil"])
    s02_s = _to_daily(run_gotobi(uj_m1, cm, "short_only", None), idx, wts["S002_Gotobi_UJ"])
    s04 = _to_daily(run_s004_full(nq_m5, cm), idx, wts["S004_Turtle_3R"])
    roff_br = _to_daily(v2.SLEEVES["ROFF_BR_S_z125_h5"](cm), idx, 100.0 * w_c3)

    v_clean9 = base9
    v_clean10_w20 = base9 + s01_w20
    v_full13 = base9 + s01_base + s02_s + s04 + roff_br

    res = {
        "period": "2018-2020_HOLDOUT_BLIND",
        "cost_model": "1x_FULL_ExecutionEngine_plus_swaps",
        "numeric_values_suppressed": True,
        "verdicts": {
            "V6_CLEAN_9": _verdict(v_clean9),
            "V6_CLEAN_10_S01_w20": _verdict(v_clean10_w20),
            "V1_FULLCOST_13": _verdict(v_full13),
        },
        "relative_to_V1_FULLCOST_13": {
            "V6_CLEAN_9": _rel_verdict(v_clean9, v_full13),
            "V6_CLEAN_10_S01_w20": _rel_verdict(v_clean10_w20, v_full13),
        },
    }

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

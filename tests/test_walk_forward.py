"""Unit tests for engine.research.walk_forward."""

import numpy as np
import pandas as pd

from engine.research.walk_forward import (
    compute_normalized_return,
    deflated_sharpe_ratio,
    make_walk_forward_folds,
    true_daily_drawdown_pct,
)


def test_normalized_return_shaves_70pct_excess():
    idx = pd.to_datetime(["2018-06-01", "2019-06-01", "2020-06-01", "2021-06-01"], utc=True)
    s = pd.Series([20.0, 40.0, 100.0, 20.0], index=idx)
    rep = compute_normalized_return(s, goal_monthly_pct=3.0, starting_eq=100.0, shave_frac=0.70)
    assert rep.median_annual_pnl == 30.0
    # 20, 30+0.3*10=33, 30+0.3*70=51, 20 -> mean=31/yr -> 2.583%/m
    assert abs(rep.shaved_above_median_mo_pct - (124.0 / 48.0)) < 1e-2
    # >36: 20, 36+0.3*4=37.2, 36+0.3*64=55.2, 20 -> sum=132.4 -> 2.758%/m
    assert abs(rep.shaved_above_goal_mo_pct - (132.4 / 48.0)) < 1e-2
    assert rep.years_positive == 4


def test_walk_forward_folds_strictly_causal():
    folds = make_walk_forward_folds("2018-01-01", "2024-01-01", train_months=24, test_months=6, expanding=True)
    assert len(folds) == 8
    for tr_s, tr_e, te_s, te_e in folds:
        assert tr_s < tr_e == te_s < te_e
        assert te_e <= pd.Timestamp("2024-01-01", tz="UTC")


def test_dsr_penalizes_multiple_trials():
    rng = np.random.default_rng(0)
    rets = rng.normal(2.0, 3.0, size=48)
    _, p1 = deflated_sharpe_ratio(rets, n_trials=1)
    _, p500 = deflated_sharpe_ratio(rets, n_trials=500)
    assert p1 > p500


def test_true_daily_dd():
    idx = pd.date_range("2020-01-01", periods=4, freq="D", tz="UTC")
    s = pd.Series([10.0, -22.0, 15.0, 0.0], index=idx)
    # eq = [110, 88, 103, 103], pk = [110, 110, 110, 110] -> max dd = 22/110 = 20%
    assert true_daily_drawdown_pct(s, 100.0) == 20.0

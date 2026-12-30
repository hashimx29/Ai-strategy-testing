"""Unit tests for RegimeRiskEngine v3 upgrades (dd_freeze_at_entry, BB coiled ER20,
Gold panic-vol guard, London active hours, and champion_v3() preset).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from engine.core_engine.risk_engine import (
    CHAMPION_V5_IBS_AU_MULT,
    CHAMPION_V5_US100_MULT,
    RegimeRiskEngine,
    UnifiedRegimeRiskConfig,
)


@dataclass
class _FakeTrade:
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    net_pnl_usd: float


def _make_regime_df(idx: pd.DatetimeIndex, above_sma200=True, atr_pctile=0.40, er20=0.15) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "above_sma200": [above_sma200] * len(idx),
            "above_sma100": [above_sma200] * len(idx),
            "above_sma50": [above_sma200] * len(idx),
            "atr_pctile": [atr_pctile] * len(idx),
            "er20": [er20] * len(idx),
        },
        index=idx,
    )


def test_champion_v3_preset_values():
    cfg = UnifiedRegimeRiskConfig.champion_v3()
    assert cfg.dd_freeze_at_entry is True
    assert cfg.use_bb_coiled_er_regime is True
    assert cfg.bb_coiled_er_thr == 0.20
    assert cfg.bb_coiled_mult == 1.50
    assert cfg.bb_overext_er_thr == 0.50
    assert cfg.bb_overext_mult == 0.50
    assert cfg.use_gold_panic_vol_guard is True
    assert cfg.gold_vol_high_pctile == 0.75
    assert cfg.gold_vol_high_mult == 0.25
    assert cfg.use_lon_active_hrs is True
    assert cfg.use_nq_vol_regime is True


def test_champion_v5_preset_values():
    cfg = UnifiedRegimeRiskConfig.champion_v5()
    assert cfg == UnifiedRegimeRiskConfig.champion_v3()
    assert np.isclose(CHAMPION_V5_US100_MULT, 0.80)
    assert np.isclose(CHAMPION_V5_IBS_AU_MULT, 0.50)


def test_dd_freeze_at_entry_does_not_resize_already_open_trade():
    idx = pd.date_range("2024-01-01", "2024-01-10", freq="D")
    regs = {"US100": _make_regime_df(idx), "USDJPY": _make_regime_df(idx), "XAUUSD": _make_regime_df(idx)}
    # Trade A opens day 1, closes day 2 with -$500 (-5% DD -> triggers 0.50x tier!).
    # Trade B opens day 1 (BEFORE loss realized!), closes day 5 with +$200.
    # Under entry-frozen DD, Trade B MUST stay 1.0x (+$200), NOT 0.50x (+$100)!
    t_a = _FakeTrade(pd.Timestamp("2024-01-01 10:00", tz="UTC"), pd.Timestamp("2024-01-02 10:00", tz="UTC"), -500.0)
    t_b = _FakeTrade(pd.Timestamp("2024-01-01 11:00", tz="UTC"), pd.Timestamp("2024-01-05 10:00", tz="UTC"), 200.0)
    # Trade C opens day 3 (AFTER loss realized!), closes day 6 with +$200 -> MUST be 0.50x (+$100)!
    t_c = _FakeTrade(pd.Timestamp("2024-01-03 10:00", tz="UTC"), pd.Timestamp("2024-01-06 10:00", tz="UTC"), 200.0)

    cfg = UnifiedRegimeRiskConfig(
        base_capital=10000.0,
        use_dd_throttle=True,
        dd_tiers=((4.0, 0.50), (8.0, 0.25)),
        dd_hysteresis_pct=0.75,
        dd_freeze_at_entry=True,
        use_corr_guard=False,
    )
    s, _, _ = RegimeRiskEngine(cfg).apply_trades(
        {"ROFF_AU_L_z125_h5": ([t_a, t_b, t_c], 1.0)},
        idx,
        regs,
        pd.Timestamp("2024-01-01", tz="UTC"),
        pd.Timestamp("2024-01-10 23:59:59", tz="UTC"),
    )
    assert np.isclose(s.loc["2024-01-02"], -500.0)
    assert np.isclose(s.loc["2024-01-05"], 200.0)
    assert np.isclose(s.loc["2024-01-06"], 100.0)


def test_bb_coiled_and_overext_scaling():
    idx = pd.date_range("2024-01-01", "2024-01-05", freq="D")
    reg_nq = _make_regime_df(idx, er20=0.15)
    reg_nq.loc["2024-01-03", "er20"] = 0.35
    reg_nq.loc["2024-01-04", "er20"] = 0.60
    regs = {"US100": reg_nq, "USDJPY": _make_regime_df(idx, er20=0.10), "XAUUSD": _make_regime_df(idx, atr_pctile=0.80)}

    cfg = UnifiedRegimeRiskConfig(
        prime_mult=1.00,
        use_bb_coiled_er_regime=True,
        bb_coiled_er_thr=0.20,
        bb_coiled_mult=1.50,
        bb_overext_er_thr=0.50,
        bb_overext_mult=0.50,
        use_gold_panic_vol_guard=True,
        gold_vol_high_pctile=0.75,
        gold_vol_high_mult=0.25,
    )
    rm = RegimeRiskEngine(cfg)._compute_regime_mults(
        ["BB_H2_US100", "D90_2_Yen_BO", "D90_1_Gold_BO_H14"], idx, regs
    )
    assert np.isclose(rm.loc["2024-01-02", "BB_H2_US100"], 1.50)
    assert np.isclose(rm.loc["2024-01-03", "BB_H2_US100"], 1.00)
    assert np.isclose(rm.loc["2024-01-04", "BB_H2_US100"], 0.50)
    assert np.isclose(rm.loc["2024-01-02", "D90_2_Yen_BO"], 1.50)
    assert np.isclose(rm.loc["2024-01-02", "D90_1_Gold_BO_H14"], 0.25)


def test_lon_active_hrs_filter():
    idx = pd.date_range("2024-01-01", "2024-01-03", freq="D")
    regs = {"USDJPY": _make_regime_df(idx)}
    t_ok = _FakeTrade(pd.Timestamp("2024-01-02 08:00", tz="UTC"), pd.Timestamp("2024-01-02 10:00", tz="UTC"), 100.0)
    t_lunch = _FakeTrade(pd.Timestamp("2024-01-02 11:00", tz="UTC"), pd.Timestamp("2024-01-02 13:00", tz="UTC"), 100.0)
    t_late = _FakeTrade(pd.Timestamp("2024-01-02 15:00", tz="UTC"), pd.Timestamp("2024-01-02 17:00", tz="UTC"), 100.0)
    cfg = UnifiedRegimeRiskConfig(use_lon_active_hrs=True, use_dd_throttle=False, dd_freeze_at_entry=True)
    s, _, _ = RegimeRiskEngine(cfg).apply_trades(
        {"D90_3_Lon_BO_r30": ([t_ok, t_lunch, t_late], 1.0)},
        idx,
        regs,
        pd.Timestamp("2024-01-01", tz="UTC"),
        pd.Timestamp("2024-01-03 23:59:59", tz="UTC"),
    )
    assert np.isclose(s.loc["2024-01-02"], 100.0)

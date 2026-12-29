from pathlib import Path
import pandas as pd
import pytest
import yaml

from engine.core_engine.execution_costs import ExecutionEngine, count_ny_rollovers
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig, HARD_MAX_RISK_PCT


def test_negative_or_zero_cost_rejected(tmp_path: Path):
    with pytest.raises(ValueError):
        ExecutionEngine(cost_multiplier=0.0)
    with pytest.raises(ValueError):
        ExecutionEngine(cost_multiplier=-1.0)

    bad_cfg = tmp_path / "bad_costs.yaml"
    bad_cfg.write_text(yaml.dump({
        "global_friction": {"slippage_mult_standard": 2.0, "slippage_mult_news": 5.0},
        "instruments": {
            "EURUSD": {
                "asset_class": "fx", "point": 1e-5, "pip": 1e-4, "contract_size": 100000,
                "spread_price": -0.0001, "commission_per_lot_side_usd": 3.5, "slippage_price_base": 1e-5,
            }
        }
    }))
    with pytest.raises(ValueError):
        ExecutionEngine(cost_config_path=bad_cfg)


def test_sl_first_and_gap_through_stop():
    eng = ExecutionEngine()
    # Both SL and TP touched in same bar -> SL MUST win
    hit = eng.resolve_bar_exit(1, bar_open=100.0, bar_high=110.0, bar_low=90.0, stop_price=95.0, tp_price=105.0)
    assert hit == (95.0, "stop_ambiguous")

    # Gap below stop -> fill at worse bar open
    gap = eng.resolve_bar_exit(1, bar_open=92.0, bar_high=96.0, bar_low=91.0, stop_price=95.0, tp_price=105.0)
    assert gap == (92.0, "stop_gap")


def test_dual_commission_and_triple_swap():
    eng = ExecutionEngine(include_swap=True)
    # Tue 2019-06-04 12:00 NY -> Thu 2019-06-06 12:00 NY crosses Tue(1) + Wed(3) = 4 nights
    t_in = pd.Timestamp("2019-06-04 16:00:00", tz="UTC")
    t_out = pd.Timestamp("2019-06-06 16:00:00", tz="UTC")
    assert count_ny_rollovers(t_in, t_out, triple_weekday=2) == 4
    res = eng.execute_trade("EURUSD", 1, 1.1200, 1.1200, 1.0, t_in, t_out, stop_price=1.1150)
    assert res.commission_usd == pytest.approx(7.0)
    assert res.spread_cost_usd > 0
    assert res.slippage_cost_usd > 0
    assert res.swap_cost_usd > 0
    assert res.net_pnl_usd < 0


def test_position_manager_hard_caps():
    eng = ExecutionEngine()
    pm = PositionManager(PositionManagerConfig("test", 1, "prescreener", use_equity_brake=True, brake_n=2, brake_floor_r=-1.5), eng)
    assert pm.request_signal_slot("EURUSD", "2019-01-02") is True
    assert pm.request_signal_slot("EURUSD", "2019-01-02") is False
    assert pm.request_signal_slot("USDJPY", "2019-01-02") is True

    _, risk_usd, eff_r = pm.calculate_position_size("EURUSD", 1.1200, 1.1100, requested_risk_pct=0.05)
    assert eff_r == HARD_MAX_RISK_PCT
    assert risk_usd == pytest.approx(1.0)

    # Trigger equity brake (-2R over last 2 closed)
    pm._closed_rs = [-1.0, -1.0]
    assert pm.effective_risk_pct(0.01) == pytest.approx(0.005)

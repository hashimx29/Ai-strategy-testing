"""Unit tests for the standalone CHAMPION_V5 book specification."""

from engine.core_engine.champion_v5_book import SLEEVE_NAMES, ChampionV5Scales
from engine.core_engine.risk_engine import (
    CHAMPION_V5_IBS_AU_MULT,
    CHAMPION_V5_US100_MULT,
    UnifiedRegimeRiskConfig,
)


def test_champion_v5_scales_load_and_keys():
    sc = ChampionV5Scales.load_locked()
    eff = sc.effective_scales()
    assert set(eff.keys()) == set(SLEEVE_NAMES)
    assert len(SLEEVE_NAMES) == 11
    for name, val in eff.items():
        assert val > 0.0, f"{name} scale must be positive, got {val}"


def test_champion_v5_asset_balance_multipliers():
    sc = ChampionV5Scales.load_locked()
    eff = sc.effective_scales()
    assert sc.us100_mult == CHAMPION_V5_US100_MULT == 0.80
    assert sc.ibs_au_mult == CHAMPION_V5_IBS_AU_MULT == 0.50
    assert abs(eff["S003_Apollo_NQ"] - sc.eq_scales["S003_Apollo_NQ"] * 0.80) < 1e-12
    assert abs(eff["D90_5_NQ_Dip"] - sc.eq_scales["D90_5_NQ_Dip"] * 0.80) < 1e-12
    assert abs(eff["BB_H2_US100"] - sc.bb_scales["BB_H2_US100"] * 0.80) < 1e-12
    assert abs(eff["BB_H4_US100"] - sc.bb_scales["BB_H4_US100"] * 0.80) < 1e-12
    assert abs(eff["IBS_L_XAUUSD_1d"] - sc.ibs_au_scale * 0.50) < 1e-12


def test_champion_v5_config_matches_v3_engine():
    c3 = UnifiedRegimeRiskConfig.champion_v3()
    c5 = UnifiedRegimeRiskConfig.champion_v5()
    assert c3 == c5
    assert c5.dd_freeze_at_entry is True
    assert c5.use_bb_coiled_er_regime is True
    assert c5.use_gold_panic_vol_guard is True
    assert c5.use_lon_active_hrs is True

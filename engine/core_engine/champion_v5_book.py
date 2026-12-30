"""Standalone production loader & runner for the locked CHAMPION_V5 (02_V4_U80) book.

Consolidates the 11 zero-lookahead sleeves, locked calibration scales, and
`UnifiedRegimeRiskConfig.champion_v5()` into a single clean interface so downstream
audits, live-parity checks, and tests do not duplicate sleeve-assembly boilerplate.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from engine.core_engine.regime_filters import compute_asset_regime
from engine.core_engine.risk_engine import (
    CHAMPION_V5_IBS_AU_MULT,
    CHAMPION_V5_US100_MULT,
    RegimeRiskEngine,
    UnifiedRegimeRiskConfig,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = REPO_ROOT / "reports"

DEFAULT_W108_JSON = REPORTS_DIR / "w108_universal_anti_overfit_dev_val.json"
DEFAULT_W133_JSON = REPORTS_DIR / "w133_str_yj_xauusd_and_carry_unwind_dev_val.json"
DEFAULT_W145_JSON = REPORTS_DIR / "w145_bb_mtf_us100_dev_val.json"
DEFAULT_W167_JSON = REPORTS_DIR / "w167_ibs_plateau_and_integration_dev_val.json"

SLEEVE_NAMES: tuple[str, ...] = (
    "D90_2_Yen_BO",
    "D90_3_Lon_BO_r30",
    "S003_Apollo_NQ",
    "D90_5_NQ_Dip",
    "D90_1_Gold_BO_H14",
    "ROFF_AU_L_z125_h5",
    "H0_RISK_S_BR_2d",
    "STR_YJ_U30_1d",
    "BB_H2_US100",
    "BB_H4_US100",
    "IBS_L_XAUUSD_1d",
)


@dataclass(frozen=True)
class ChampionV5Scales:
    """Locked base per-sleeve risk-parity scales loaded from audit artifacts."""

    eq_scales: dict[str, float]
    str_scales: dict[str, float]
    bb_scales: dict[str, float]
    ibs_au_scale: float
    us100_mult: float = CHAMPION_V5_US100_MULT
    ibs_au_mult: float = CHAMPION_V5_IBS_AU_MULT

    @classmethod
    def load_locked(
        cls,
        w108_path: Path = DEFAULT_W108_JSON,
        w133_path: Path = DEFAULT_W133_JSON,
        w145_path: Path = DEFAULT_W145_JSON,
        w167_path: Path = DEFAULT_W167_JSON,
    ) -> "ChampionV5Scales":
        return cls(
            eq_scales=json.loads(w108_path.read_text())["eq_scales_0.30pct"],
            str_scales=json.loads(w133_path.read_text())["new_scales"],
            bb_scales=json.loads(w145_path.read_text())["bb_scales"],
            ibs_au_scale=float(json.loads(w167_path.read_text())["ibs_scales"]["IBS_L_XAUUSD_1d"]),
        )

    def effective_scales(self) -> dict[str, float]:
        """Return the exact final static scale applied to each of the 11 sleeves."""
        u = self.us100_mult
        return {
            "D90_2_Yen_BO": float(self.eq_scales["D90_2_Yen_BO"]) * 1.5,
            "D90_3_Lon_BO_r30": float(self.eq_scales["D90_3_Lon_BO_r30"]),
            "S003_Apollo_NQ": float(self.eq_scales["S003_Apollo_NQ"]) * u,
            "D90_5_NQ_Dip": float(self.eq_scales["D90_5_NQ_Dip"]) * u,
            "D90_1_Gold_BO_H14": float(self.eq_scales["D90_1_Gold_BO_H14"]) * 1.5,
            "ROFF_AU_L_z125_h5": float(self.eq_scales["ROFF_AU_L_z125_h5"]),
            "H0_RISK_S_BR_2d": float(self.eq_scales["H0_RISK_S_BR_2d"]),
            "STR_YJ_U30_1d": float(self.str_scales["STR_YJ_U30_1d"]),
            "BB_H2_US100": float(self.bb_scales["BB_H2_US100"]) * u,
            "BB_H4_US100": float(self.bb_scales["BB_H4_US100"]) * u,
            "IBS_L_XAUUSD_1d": float(self.ibs_au_scale) * self.ibs_au_mult,
        }


def build_champion_v5_trades(
    uj: pd.DataFrame,
    nq: pd.DataFrame,
    au: pd.DataFrame,
    au_warm: pd.DataFrame,
    end: pd.Timestamp,
    cost_multiplier: float = 1.0,
    scales: ChampionV5Scales | None = None,
) -> dict[str, tuple[list[Any], float]]:
    """Build raw trade lists + effective static scales for all 11 CHAMPION_V5 sleeves."""
    import sys

    bs_dir = str(REPO_ROOT / "BacktesterScripts")
    if bs_dir not in sys.path:
        sys.path.insert(0, bs_dir)

    import BacktesterScripts.val_blind_wf_v2_2022_2023 as v2
    from w76_combined_11_book_2018_2026 import _resamp
    from w87_cost_avoidance_top5_2021_2026 import run_gold_bo, run_lon_bo
    from w90_full_execution_engine_and_ideas_dev_val import run_s003_full
    from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026
    from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades
    from w106_clean_truth_eng12 import _clear_v2_caches
    from w132_u6_final_plateau_and_verify_dev_val import _run_str_yj
    from w144_bb_h2_us100_plateau_and_c9_polish_dev_val import _run_bb_custom
    from w180_ibss75_and_exit_ts_audit_dev_val import _run_ibs_eod

    sc = (scales or ChampionV5Scales.load_locked()).effective_scales()
    cm = float(cost_multiplier)

    _clear_v2_caches()
    v2._load_full_pre2024 = _load_2020_2026
    v2._LOAD_END = end

    return {
        "D90_2_Yen_BO": (run_d90_2_trades(_resamp(uj, 120), cm), sc["D90_2_Yen_BO"]),
        "D90_3_Lon_BO_r30": (run_lon_bo(_resamp(uj, 15), cm, min_rng=0.30), sc["D90_3_Lon_BO_r30"]),
        "S003_Apollo_NQ": (run_s003_full(nq, cm), sc["S003_Apollo_NQ"]),
        "D90_5_NQ_Dip": (run_d90_5_trades(nq, cm), sc["D90_5_NQ_Dip"]),
        "D90_1_Gold_BO_H14": (run_gold_bo(au, cm, tfs=(240,)), sc["D90_1_Gold_BO_H14"]),
        "ROFF_AU_L_z125_h5": (v2.SLEEVES["ROFF_AU_L_z125_h5"](cm), sc["ROFF_AU_L_z125_h5"]),
        "H0_RISK_S_BR_2d": (v2.SLEEVES["H0_RISK_S_BR_2d"](cm), sc["H0_RISK_S_BR_2d"]),
        "STR_YJ_U30_1d": (_run_str_yj("US30", cm, hold_d=1, use_ny=True), sc["STR_YJ_U30_1d"]),
        "BB_H2_US100": (_run_bb_custom(_resamp(nq, 120), "US100", cm), sc["BB_H2_US100"]),
        "BB_H4_US100": (_run_bb_custom(_resamp(nq, 240), "US100", cm), sc["BB_H4_US100"]),
        "IBS_L_XAUUSD_1d": (_run_ibs_eod(au_warm, "XAUUSD", cm, 1, 0.20, 1, True), sc["IBS_L_XAUUSD_1d"]),
    }


def apply_champion_v5_engine(
    m_map: dict[str, tuple[list[Any], float]],
    uj_warm: pd.DataFrame,
    nq_warm: pd.DataFrame,
    au_warm: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    base_capital: float = 10000.0,
) -> tuple[pd.Series, pd.DataFrame, dict[str, Any]]:
    """Run the strictly causal CHAMPION_V5 RegimeRiskEngine over a trade map."""
    idx = pd.date_range(start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"), freq="D")
    regs = {
        "USDJPY": compute_asset_regime(uj_warm, idx),
        "US100": compute_asset_regime(nq_warm, idx),
        "XAUUSD": compute_asset_regime(au_warm, idx),
    }
    eng = RegimeRiskEngine(UnifiedRegimeRiskConfig.champion_v5(base_capital=base_capital))
    return eng.apply_trades(m_map, idx, regs, start, end)

"""Pydantic v2 strict configuration schema for CHAMPION_V6 Live MT5 Bot."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal, Union

import yaml
from pydantic import BaseModel, Field, field_validator


class BotSection(BaseModel):
    mode: Literal["dry_run", "demo", "live"] = "dry_run"
    poll_interval_sec: float = Field(default=2.0, ge=0.5, le=30.0)
    mt5_terminal_path: str = ""
    magic_base: int = Field(default=6100, ge=100, le=900000)
    comment_prefix: str = Field(default="CV6", min_length=1, max_length=10)
    account_mode: Literal["auto", "hedging", "netting"] = "auto"
    display_timezone: str = "Asia/Karachi"


class SizingSection(BaseModel):
    balance_mode: Literal["static", "compounding"] = "static"
    static_base_balance: float | None = Field(default=None, gt=0)
    risk_pct: float = Field(default=1.0, gt=0.0, le=50.0)
    book_default_risk_pct: float = Field(default=1.0, gt=0.0)
    round_up_to_min_lot_if_dd_ok: bool = True


class LossStepdownSection(BaseModel):
    enabled: bool = True
    cut_per_loss: float = Field(default=0.10, ge=0.0, le=0.50)
    floor_mult: float = Field(default=0.40, ge=0.05, le=1.0)
    reset_on_new_equity_hwm: bool = True


class DrawdownWindowRule(BaseModel):
    enabled: bool = True
    max_dd_pct: float = Field(default=5.0, ge=0.0, le=100.0)
    on_breach_action: Literal["block_new", "flatten_all"] = "block_new"
    lock_type: Literal["soft", "hard"] = "soft"


class DrawdownLimitsSection(BaseModel):
    overnight_gap_buffer_mult: float = Field(default=0.50, ge=0.0, le=3.0)
    manual_no_sl_fallback_pct: float = Field(default=2.0, ge=0.0, le=25.0)
    daily: DrawdownWindowRule = Field(
        default_factory=lambda: DrawdownWindowRule(max_dd_pct=3.0, on_breach_action="block_new", lock_type="soft")
    )
    weekly: DrawdownWindowRule = Field(
        default_factory=lambda: DrawdownWindowRule(max_dd_pct=5.0, on_breach_action="block_new", lock_type="soft")
    )
    monthly: DrawdownWindowRule = Field(
        default_factory=lambda: DrawdownWindowRule(max_dd_pct=8.0, on_breach_action="flatten_all", lock_type="soft")
    )
    all_time: DrawdownWindowRule = Field(
        default_factory=lambda: DrawdownWindowRule(max_dd_pct=12.0, on_breach_action="flatten_all", lock_type="hard")
    )


class PositionRulesSection(BaseModel):
    symbol_cooldown: Union[int, float, Literal["never_while_open"]] = 0
    allow_same_direction: bool = True
    opposite_direction_mode: Literal["allow", "calmar_priority", "block"] = "calmar_priority"
    opposite_direction_cooldown_min: Union[int, float, Literal["never_while_open"]] = 0

    @field_validator("symbol_cooldown")
    @classmethod
    def _val_sym_cd(cls, v):
        if isinstance(v, (int, float)) and v < 0:
            raise ValueError("symbol_cooldown hours must be >= 0 or 'never_while_open'")
        return v

    @field_validator("opposite_direction_cooldown_min")
    @classmethod
    def _val_opp_cd(cls, v):
        if isinstance(v, (int, float)) and v < 0:
            raise ValueError("opposite_direction_cooldown_min must be >= 0 or 'never_while_open'")
        return v


class NewsFilterSection(BaseModel):
    enabled: bool = False
    impact_levels: list[str] = Field(default_factory=lambda: ["HIGH"])
    currencies: list[str] = Field(default_factory=lambda: ["USD"])
    window_minutes: int = Field(default=15, ge=0, le=240)


class SignalGuardsSection(BaseModel):
    max_age_sec_intraday: int = Field(default=180, ge=10, le=900)
    max_age_sec_swing: int = Field(default=300, ge=10, le=1800)
    max_age_sec_daily: int = Field(default=420, ge=10, le=3600)
    max_entry_drift_sl_pct: float = Field(default=25.0, ge=1.0, le=200.0)
    rollover_blackout_enabled: bool = True
    rollover_start_utc: str = "21:50"
    rollover_end_utc: str = "22:15"
    max_spread_to_sl_pct: float = Field(default=15.0, ge=0.0, le=100.0)
    max_spread_median_mult: float | None = Field(default=None, gt=0.0)
    stale_tick_sec: float = Field(default=30.0, ge=5.0, le=300.0)
    news_filter: NewsFilterSection = Field(default_factory=NewsFilterSection)


class ExecutionSection(BaseModel):
    retry_delays_sec: list[float] = Field(default_factory=lambda: [0.5, 1.5, 3.0, 6.0])
    max_slippage_points: int = Field(default=30, ge=0, le=500)
    verify_dukascopy_price_sanity: bool = True


class SymbolsSection(BaseModel):
    overrides: dict[str, str] = Field(
        default_factory=lambda: {
            "USDJPY": "",
            "US100": "",
            "XAUUSD": "",
            "US30": "",
            "BRENT": "",
        }
    )


class StorageSection(BaseModel):
    backup_daily_utc_hour: int = Field(default=0, ge=0, le=23)
    backup_keep_count: int = Field(default=30, ge=1, le=365)
    max_log_mb: int = Field(default=5, ge=1, le=100)
    max_log_files: int = Field(default=5, ge=1, le=50)
    memory_warning_mb: int = Field(default=200, ge=50, le=2048)


class BotConfig(BaseModel):
    bot: BotSection = Field(default_factory=BotSection)
    sizing: SizingSection = Field(default_factory=SizingSection)
    loss_stepdown: LossStepdownSection = Field(default_factory=LossStepdownSection)
    drawdown_limits: DrawdownLimitsSection = Field(default_factory=DrawdownLimitsSection)
    position_rules: PositionRulesSection = Field(default_factory=PositionRulesSection)
    signal_guards: SignalGuardsSection = Field(default_factory=SignalGuardsSection)
    execution: ExecutionSection = Field(default_factory=ExecutionSection)
    symbols: SymbolsSection = Field(default_factory=SymbolsSection)
    storage: StorageSection = Field(default_factory=StorageSection)


def load_config(path: Path) -> tuple[BotConfig, str]:
    """Load and validate YAML config; return (BotConfig, sha256_hex)."""
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    data = yaml.safe_load(raw.decode("utf-8")) or {}
    return BotConfig.model_validate(data), digest

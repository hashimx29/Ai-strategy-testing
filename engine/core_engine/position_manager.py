"""Position manager enforcing GUIDE.md hard risk caps and daily trade limits."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal, Optional

import numpy as np
import pandas as pd

from engine.core_engine.execution_costs import ExecutionEngine, ExecutionResult

HARD_MAX_RISK_PCT = 0.01  # Immutable 1.0% ceiling per GUIDE.md


@dataclass
class PositionManagerConfig:
    strategy_name: str
    strategy_number: int
    mode: Literal["prescreener", "backtester"] = "prescreener"
    starting_equity: float = 100.0
    max_trades_per_day_per_pair: int = 1
    compounding: bool = False          # Fixed base sizing matches prop-firm & Turtle Soup R accounting
    use_equity_brake: bool = False     # Tokyo Coil option: halve risk if last brake_n R sum < brake_floor_r
    brake_n: int = 20
    brake_floor_r: float = -4.0


@dataclass
class TradeRecord:
    pair_id: str
    date: str
    direction: int
    entry_time: str
    exit_time: str
    raw_entry: float
    raw_exit: float
    fill_entry: float
    fill_exit: float
    stop_price: Optional[float]
    tp_price: Optional[float]
    lots: float
    risk_pct_used: float
    risk_usd: float
    gross_pnl_usd: float
    spread_cost_usd: float
    slippage_cost_usd: float
    commission_usd: float
    swap_cost_usd: float
    net_pnl_usd: float
    r_multiple: float
    overnight_nights: int
    pips: float
    exit_reason: str
    equity_after: float


@dataclass
class PerformanceSummary:
    strategy_name: str
    strategy_number: int
    mode: str
    starting_equity: float
    ending_equity: float
    total_trades: int
    win_rate_pct: float
    profit_factor: float
    total_net_pnl_usd: float
    total_gross_pnl_usd: float
    total_costs_usd: float
    total_swap_usd: float
    total_return_pct: float
    average_monthly_return_pct: float
    total_r: float
    avg_r: float
    avg_win_r: float
    avg_loss_r: float
    max_drawdown_pct: float
    max_drawdown_r: float
    recovery_factor: float
    sharpe_annual: float
    longest_losing_streak: int
    avg_hold_hours: float
    pct_overnight: float
    months_covered: float
    trades_per_year: float
    monthly_returns: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class DailyTradeLimiter:
    def __init__(self, max_per_day: int = 1):
        self.max_per_day = max_per_day
        self._counts: dict[tuple[str, str], int] = {}

    def try_reserve(self, key: tuple[str, str]) -> bool:
        cnt = self._counts.get(key, 0)
        if cnt >= self.max_per_day:
            return False
        self._counts[key] = cnt + 1
        return True


def compute_summary(
    config: PositionManagerConfig,
    trades: list[TradeRecord],
) -> PerformanceSummary:
    start = config.starting_equity
    n = len(trades)
    if n == 0:
        return PerformanceSummary(
            strategy_name=config.strategy_name,
            strategy_number=config.strategy_number,
            mode=config.mode,
            starting_equity=start,
            ending_equity=start,
            total_trades=0,
            win_rate_pct=0.0,
            profit_factor=0.0,
            total_net_pnl_usd=0.0,
            total_gross_pnl_usd=0.0,
            total_costs_usd=0.0,
            total_swap_usd=0.0,
            total_return_pct=0.0,
            average_monthly_return_pct=0.0,
            total_r=0.0,
            avg_r=0.0,
            avg_win_r=0.0,
            avg_loss_r=0.0,
            max_drawdown_pct=0.0,
            max_drawdown_r=0.0,
            recovery_factor=0.0,
            sharpe_annual=0.0,
            longest_losing_streak=0,
            avg_hold_hours=0.0,
            pct_overnight=0.0,
            months_covered=0.0,
            trades_per_year=0.0,
            monthly_returns={},
        )

    pnls = np.array([t.net_pnl_usd for t in trades], dtype=float)
    rs = np.array([t.r_multiple for t in trades], dtype=float)
    gross = float(sum(t.gross_pnl_usd for t in trades))
    swaps = float(sum(t.swap_cost_usd for t in trades))
    costs = float(sum(t.spread_cost_usd + t.slippage_cost_usd + t.commission_usd + t.swap_cost_usd for t in trades))

    wins = pnls[pnls > 0]
    losses = pnls[pnls < 0]
    win_rate = float(len(wins) / n * 100.0)
    gross_win = float(wins.sum()) if len(wins) else 0.0
    gross_loss = float(abs(losses.sum())) if len(losses) else 0.0
    pf = float(gross_win / gross_loss) if gross_loss > 0 else (99.9 if gross_win > 0 else 0.0)

    win_rs = rs[rs > 0]
    loss_rs = rs[rs < 0]
    avg_win_r = float(win_rs.mean()) if len(win_rs) else 0.0
    avg_loss_r = float(loss_rs.mean()) if len(loss_rs) else 0.0

    # Equity curve & drawdown
    eq = np.concatenate([[start], start + np.cumsum(pnls)]) if not config.compounding else np.array(
        [start] + [t.equity_after for t in trades], dtype=float
    )
    peak = np.maximum.accumulate(eq)
    dd_pct = np.where(peak > 0, (peak - eq) / peak * 100.0, 0.0)
    max_dd_pct = float(dd_pct.max())

    cum_r = np.concatenate([[0.0], np.cumsum(rs)])
    peak_r = np.maximum.accumulate(cum_r)
    max_dd_r = float((peak_r - cum_r).max())
    total_r = float(rs.sum())
    recovery = float(total_r / max_dd_r) if max_dd_r > 0 else (99.9 if total_r > 0 else 0.0)

    # Longest losing streak
    longest = cur = 0
    for p in pnls:
        if p <= 0:
            cur += 1
            longest = max(longest, cur)
        else:
            cur = 0

    # Holding time & calendar span
    entry_ts = pd.to_datetime([t.entry_time for t in trades], utc=True)
    exit_ts = pd.to_datetime([t.exit_time for t in trades], utc=True)
    hold_hrs = (exit_ts - entry_ts).total_seconds().to_numpy() / 3600.0
    avg_hold_h = float(np.nanmean(hold_hrs))
    pct_on = float(np.mean([t.overnight_nights > 0 for t in trades]) * 100.0)

    span_days = max(30.0, (exit_ts.max() - entry_ts.min()).total_seconds() / 86400.0)
    months = span_days / 30.4375
    years = span_days / 365.25
    total_net = float(pnls.sum())
    total_ret_pct = float((eq[-1] - start) / start * 100.0)
    avg_monthly_pct = float(total_ret_pct / months) if months > 0 else 0.0

    # Monthly return series (sorted YYYY-MM)
    m_df = pd.DataFrame({"exit": exit_ts, "pnl": pnls})
    m_df["ym"] = m_df["exit"].dt.tz_convert(None).dt.to_period("M").astype(str)
    m_sum = m_df.groupby("ym")["pnl"].sum() / start * 100.0
    monthly_dict = {k: round(float(v), 4) for k, v in m_sum.items()}

    # Annualized Sharpe from monthly returns (fill 0 for quiet months in span)
    all_periods = pd.period_range(entry_ts.min().tz_convert(None), exit_ts.max().tz_convert(None), freq="M").astype(str)
    m_series = pd.Series(0.0, index=all_periods)
    for k, v in monthly_dict.items():
        if k in m_series.index:
            m_series[k] = v
    sharpe = float((m_series.mean() / m_series.std(ddof=1)) * np.sqrt(12)) if len(m_series) > 1 and m_series.std(ddof=1) > 0 else 0.0

    return PerformanceSummary(
        strategy_name=config.strategy_name,
        strategy_number=config.strategy_number,
        mode=config.mode,
        starting_equity=start,
        ending_equity=float(eq[-1]),
        total_trades=n,
        win_rate_pct=round(win_rate, 3),
        profit_factor=round(pf, 4),
        total_net_pnl_usd=round(total_net, 2),
        total_gross_pnl_usd=round(gross, 2),
        total_costs_usd=round(costs, 2),
        total_swap_usd=round(swaps, 2),
        total_return_pct=round(total_ret_pct, 3),
        average_monthly_return_pct=round(avg_monthly_pct, 4),
        total_r=round(total_r, 3),
        avg_r=round(float(rs.mean()), 4),
        avg_win_r=round(avg_win_r, 4),
        avg_loss_r=round(avg_loss_r, 4),
        max_drawdown_pct=round(max_dd_pct, 3),
        max_drawdown_r=round(max_dd_r, 3),
        recovery_factor=round(recovery, 3),
        sharpe_annual=round(sharpe, 3),
        longest_losing_streak=longest,
        avg_hold_hours=round(avg_hold_h, 2),
        pct_overnight=round(pct_on, 2),
        months_covered=round(months, 2),
        trades_per_year=round(n / years, 2) if years > 0 else 0.0,
        monthly_returns=monthly_dict,
    )


class PositionManager:
    def __init__(self, config: PositionManagerConfig, exec_engine: ExecutionEngine):
        self.config = config
        self.exec_engine = exec_engine
        self.limiter = DailyTradeLimiter(config.max_trades_per_day_per_pair)
        self.equity = float(config.starting_equity)
        self._trades: list[TradeRecord] = []
        self._closed_rs: list[float] = []

    def derive_pair_id(self, symbol_or_filename: str) -> str:
        s = symbol_or_filename.upper().replace(".PARQUET", "").replace(".CSV", "")
        for suffix in ("_M1", "_M5", "_M15", "_M30", "_H1", "_H4", "_D1"):
            if suffix in s:
                s = s.split(suffix)[0]
        return s

    def request_signal_slot(self, pair_id: str, date_str: str) -> bool:
        return self.limiter.try_reserve((pair_id.upper(), str(date_str)[:10]))

    def effective_risk_pct(self, requested_risk_pct: float = 0.01) -> float:
        r = min(max(float(requested_risk_pct), 0.0), HARD_MAX_RISK_PCT)
        if self.config.use_equity_brake and len(self._closed_rs) >= self.config.brake_n:
            if sum(self._closed_rs[-self.config.brake_n:]) < self.config.brake_floor_r:
                r *= 0.5
        return r

    def calculate_position_size(
        self,
        symbol: str,
        entry_price: float,
        stop_price: float,
        requested_risk_pct: float = 0.01,
        quote_to_usd: Optional[float] = None,
        fixed_lots: Optional[float] = None,
    ) -> tuple[float, float, float]:
        """Return (lots, risk_usd, effective_risk_pct)."""
        spec = self.exec_engine.get_spec(symbol)
        base_equity = self.equity if self.config.compounding else self.config.starting_equity
        if fixed_lots is not None:
            return float(fixed_lots), base_equity * HARD_MAX_RISK_PCT, 0.0
        eff_r = self.effective_risk_pct(requested_risk_pct)
        risk_usd = base_equity * eff_r
        dist = abs(entry_price - stop_price)
        if dist <= 0:
            return 0.0, 0.0, eff_r
        usd_per_unit = self.exec_engine.price_to_usd_per_unit(spec, entry_price, quote_to_usd)
        per_lot = dist * spec.contract_size * usd_per_unit
        if per_lot <= 0:
            return 0.0, 0.0, eff_r
        lots = max(0.0001, round(risk_usd / per_lot, 6))
        actual_risk_usd = lots * per_lot
        return lots, actual_risk_usd, eff_r

    def log_trade_from_execution(
        self,
        pair_id: str,
        date_str: str,
        exec_res: ExecutionResult,
        risk_pct_used: float,
        risk_usd: float,
    ) -> TradeRecord:
        self.equity += exec_res.net_pnl_usd
        self._closed_rs.append(exec_res.r_multiple)
        rec = TradeRecord(
            pair_id=pair_id.upper(),
            date=str(date_str)[:10],
            direction=exec_res.direction,
            entry_time=exec_res.entry_time.isoformat(),
            exit_time=exec_res.exit_time.isoformat(),
            raw_entry=exec_res.raw_entry,
            raw_exit=exec_res.raw_exit,
            fill_entry=exec_res.fill_entry,
            fill_exit=exec_res.fill_exit,
            stop_price=exec_res.stop_price,
            tp_price=exec_res.tp_price,
            lots=exec_res.lots,
            risk_pct_used=risk_pct_used,
            risk_usd=risk_usd,
            gross_pnl_usd=exec_res.gross_pnl_usd,
            spread_cost_usd=exec_res.spread_cost_usd,
            slippage_cost_usd=exec_res.slippage_cost_usd,
            commission_usd=exec_res.commission_usd,
            swap_cost_usd=exec_res.swap_cost_usd,
            net_pnl_usd=exec_res.net_pnl_usd,
            r_multiple=exec_res.r_multiple,
            overnight_nights=exec_res.overnight_nights,
            pips=exec_res.pips,
            exit_reason=exec_res.exit_reason,
            equity_after=self.equity,
        )
        self._trades.append(rec)
        return rec

    @property
    def trades(self) -> list[TradeRecord]:
        return list(self._trades)

    def finalize(self) -> PerformanceSummary:
        return compute_summary(self.config, self._trades)

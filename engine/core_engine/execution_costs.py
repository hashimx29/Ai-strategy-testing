"""Conservative, anti-cheat execution cost & fill engine.

Enforces:
- Hard ValueError if spread <= 0, commission < 0, slippage_mult < 1.0, or cost_multiplier <= 0.
- Dual entry + exit commissions.
- 2x standard adverse slippage (5x during news windows).
- Real bar spread when available, floored at configured spread_price.
- Gap-through-stop fills at adverse bar open.
- SL-first resolution whenever SL and TP both touch inside one bar.
- Overnight swap/financing drag (with triple-swap weekday) for every rollover crossed.
- Optional price-normalized spread mode for long-history index comparisons (Turtle Soup Ch. 5).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
import yaml

DEFAULT_COST_CONFIG = Path("/home/antigravity/hashimx29/Ai-strategy-testing/config/cost_models.yaml")

SYMBOL_ALIASES = {
    "US100": "USATECHIDXUSD",
    "USTEC": "USATECHIDXUSD",
    "NQ": "USATECHIDXUSD",
    "MNQ": "USATECHIDXUSD",
    "US30": "USA30IDXUSD",
    "YM": "USA30IDXUSD",
    "DJ30": "USA30IDXUSD",
    "DAX": "DEUIDXEUR",
    "GER40": "DEUIDXEUR",
    "DE40": "DEUIDXEUR",
    "GOLD": "XAUUSD",
    "GC": "XAUUSD",
    "SILVER": "XAGUSD",
    "BRENT": "BRENTCMDUSD",
}


@dataclass(frozen=True)
class InstrumentSpec:
    symbol: str
    asset_class: str
    point: float
    pip: float
    contract_size: float
    spread_price: float
    commission_per_lot_side_usd: float
    slippage_price_base: float
    swap_long_usd_per_lot_night: float
    swap_short_usd_per_lot_night: float
    triple_swap_weekday: int
    quote_ccy: str
    swap_annual_pct_long: float = 0.0
    swap_annual_pct_short: float = 0.0
    anchor_price_for_norm: Optional[float] = None


@dataclass(frozen=True)
class ExecutionResult:
    symbol: str
    direction: int                   # +1 long, -1 short
    raw_entry: float
    raw_exit: float
    fill_entry: float
    fill_exit: float
    stop_price: Optional[float]
    tp_price: Optional[float]
    lots: float
    units: float
    exit_reason: str
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    gross_pnl_usd: float
    spread_cost_usd: float
    slippage_cost_usd: float
    commission_usd: float
    swap_cost_usd: float
    fixed_fee_usd: float
    net_pnl_usd: float
    r_multiple: float
    overnight_nights: int
    pips: float


def load_cost_config(path: Path = DEFAULT_COST_CONFIG) -> dict:
    with path.open("r") as f:
        return yaml.safe_load(f)


def resolve_symbol(symbol: str) -> str:
    s = symbol.upper().strip()
    return SYMBOL_ALIASES.get(s, s)


def count_ny_rollovers(entry_time: pd.Timestamp, exit_time: pd.Timestamp, triple_weekday: int = 2) -> int:
    """Count 17:00 America/New_York rollover boundaries crossed between entry and exit."""
    if exit_time <= entry_time:
        return 0
    e_ny = (entry_time.tz_convert("America/New_York") if entry_time.tz is not None else entry_time.tz_localize("UTC").tz_convert("America/New_York"))
    x_ny = (exit_time.tz_convert("America/New_York") if exit_time.tz is not None else exit_time.tz_localize("UTC").tz_convert("America/New_York"))
    # Shift by +7h so 17:00 NY == 00:00 rollover day
    e_day = (e_ny + pd.Timedelta(hours=7)).normalize()
    x_day = (x_ny + pd.Timedelta(hours=7)).normalize()
    if x_day <= e_day:
        return 0
    nights = 0
    cur = e_day
    while cur < x_day:
        wd = cur.weekday()
        if wd < 5:  # Mon-Fri rollover
            nights += 3 if wd == triple_weekday else 1
        cur += pd.Timedelta(days=1)
    return nights


class ExecutionEngine:
    """Mandatory realistic execution engine with strict anti-cheat assertions."""

    def __init__(
        self,
        cost_config_path: Path = DEFAULT_COST_CONFIG,
        cost_multiplier: float = 1.0,
        price_normalized_spread: bool = False,
        include_swap: bool = True,
        allow_zero_cost_for_diagnostic: bool = False,
    ):
        cfg = load_cost_config(cost_config_path)
        gf = cfg["global_friction"]
        self.slippage_mult_standard = float(gf["slippage_mult_standard"])
        self.slippage_mult_news = float(gf["slippage_mult_news"])
        self.fixed_fee_per_trade_usd = float(gf.get("fixed_fee_per_trade_usd", 0.0))
        self.cost_multiplier = float(cost_multiplier)
        self.price_normalized_spread = price_normalized_spread
        self.include_swap = include_swap

        # Hard anti-cheat validation
        if not allow_zero_cost_for_diagnostic:
            if self.cost_multiplier <= 0.0:
                raise ValueError(f"ANTI-CHEAT: cost_multiplier must be > 0, got {self.cost_multiplier}")
            if self.slippage_mult_standard < 1.0:
                raise ValueError(f"ANTI-CHEAT: slippage_mult_standard must be >= 1.0, got {self.slippage_mult_standard}")
            if self.slippage_mult_news < self.slippage_mult_standard:
                raise ValueError("ANTI-CHEAT: slippage_mult_news must be >= slippage_mult_standard")
            if self.fixed_fee_per_trade_usd < 0.0:
                raise ValueError("ANTI-CHEAT: negative fixed fee forbidden")

        self.specs: dict[str, InstrumentSpec] = {}
        for sym, d in cfg["instruments"].items():
            spread = float(d["spread_price"])
            comm = float(d["commission_per_lot_side_usd"])
            slip = float(d["slippage_price_base"])
            if not allow_zero_cost_for_diagnostic:
                if spread <= 0.0:
                    raise ValueError(f"ANTI-CHEAT: spread_price must be > 0 for {sym}, got {spread}")
                if comm < 0.0:
                    raise ValueError(f"ANTI-CHEAT: negative commission forbidden for {sym}, got {comm}")
                if slip <= 0.0:
                    raise ValueError(f"ANTI-CHEAT: slippage_price_base must be > 0 for {sym}, got {slip}")
                if float(d.get("swap_long_usd_per_lot_night", 0.0)) > 0 or float(d.get("swap_short_usd_per_lot_night", 0.0)) > 0:
                    raise ValueError(f"ANTI-CHEAT: positive swap rebate forbidden in baseline for {sym}")
            self.specs[sym.upper()] = InstrumentSpec(
                symbol=sym.upper(),
                asset_class=d["asset_class"],
                point=float(d["point"]),
                pip=float(d["pip"]),
                contract_size=float(d["contract_size"]),
                spread_price=spread,
                commission_per_lot_side_usd=comm,
                slippage_price_base=slip,
                swap_long_usd_per_lot_night=float(d.get("swap_long_usd_per_lot_night", 0.0)),
                swap_short_usd_per_lot_night=float(d.get("swap_short_usd_per_lot_night", 0.0)),
                triple_swap_weekday=int(d.get("triple_swap_weekday", 2)),
                quote_ccy=d.get("quote_ccy", "USD"),
                swap_annual_pct_long=float(d.get("swap_annual_pct_long", 0.0)),
                swap_annual_pct_short=float(d.get("swap_annual_pct_short", 0.0)),
                anchor_price_for_norm=float(d["anchor_price_for_norm"]) if "anchor_price_for_norm" in d else None,
            )

    def get_spec(self, symbol: str) -> InstrumentSpec:
        s = resolve_symbol(symbol)
        if s not in self.specs:
            raise KeyError(f"No cost spec configured for symbol '{symbol}' (resolved='{s}')")
        return self.specs[s]

    def price_to_usd_per_unit(self, spec: InstrumentSpec, exit_price: float, quote_to_usd: Optional[float] = None) -> float:
        if quote_to_usd is not None:
            return quote_to_usd
        q = spec.quote_ccy.upper()
        if q == "USD":
            return 1.0
        if q == "JPY":
            # For USDJPY, 1 JPY = 1 / USDJPY USD; approximate crosses safely if quote_to_usd omitted
            if spec.symbol == "USDJPY" and exit_price > 0:
                return 1.0 / exit_price
            return 1.0 / 115.0  # conservative pre-2023 avg JPY rate fallback if cross rate not supplied
        if q == "CAD":
            return 1.0 / 1.30
        if q == "CHF":
            return 1.0 / 0.95
        if q == "EUR":
            return 1.12
        if q == "GBP":
            return 1.30
        return 1.0

    def effective_spread_price(
        self, spec: InstrumentSpec, ref_price: float, observed_spread: Optional[float] = None
    ) -> float:
        base = spec.spread_price
        if self.price_normalized_spread and spec.anchor_price_for_norm:
            base = spec.spread_price * (ref_price / spec.anchor_price_for_norm)
        if observed_spread is not None and observed_spread > 0:
            base = max(base, float(observed_spread))
        return base * self.cost_multiplier

    def effective_slippage_per_side(
        self, spec: InstrumentSpec, ref_price: float, is_news: bool = False
    ) -> float:
        mult = self.slippage_mult_news if is_news else self.slippage_mult_standard
        base = spec.slippage_price_base
        if self.price_normalized_spread and spec.anchor_price_for_norm:
            base = spec.slippage_price_base * (ref_price / spec.anchor_price_for_norm)
        return base * mult * self.cost_multiplier

    def resolve_bar_exit(
        self,
        direction: int,
        bar_open: float,
        bar_high: float,
        bar_low: float,
        stop_price: Optional[float],
        tp_price: Optional[float],
    ) -> Optional[tuple[float, str]]:
        """Check SL/TP inside one bar with gap-through-stop and strict SL-first priority."""
        if direction == 1:
            if stop_price is not None:
                if bar_open <= stop_price:
                    return bar_open, "stop_gap"
                sl_hit = bar_low <= stop_price
            else:
                sl_hit = False
            tp_hit = (tp_price is not None) and (bar_high >= tp_price)
            if sl_hit:
                # SL ALWAYS takes priority if both SL and TP touched in same bar
                return stop_price, "stop_ambiguous" if tp_hit else "stop"
            if tp_hit:
                return (max(bar_open, tp_price) if bar_open >= tp_price else tp_price), "tp"
        else:
            if stop_price is not None:
                if bar_open >= stop_price:
                    return bar_open, "stop_gap"
                sl_hit = bar_high >= stop_price
            else:
                sl_hit = False
            tp_hit = (tp_price is not None) and (bar_low <= tp_price)
            if sl_hit:
                return stop_price, "stop_ambiguous" if tp_hit else "stop"
            if tp_hit:
                return (min(bar_open, tp_price) if bar_open <= tp_price else tp_price), "tp"
        return None

    def execute_trade(
        self,
        symbol: str,
        direction: int,
        raw_entry: float,
        raw_exit: float,
        lots: float,
        entry_time: pd.Timestamp,
        exit_time: pd.Timestamp,
        exit_reason: str = "time",
        stop_price: Optional[float] = None,
        tp_price: Optional[float] = None,
        observed_entry_spread: Optional[float] = None,
        observed_exit_spread: Optional[float] = None,
        is_news_entry: bool = False,
        is_news_exit: bool = False,
        quote_to_usd: Optional[float] = None,
        risk_usd_override: Optional[float] = None,
    ) -> ExecutionResult:
        """Simulate full adverse costs on one completed trade."""
        if direction not in (1, -1):
            raise ValueError(f"direction must be +1 or -1, got {direction}")
        if lots <= 0:
            raise ValueError(f"lots must be > 0, got {lots}")

        spec = self.get_spec(symbol)
        units = lots * spec.contract_size
        usd_per_quote = self.price_to_usd_per_unit(spec, raw_exit, quote_to_usd)

        # Half-spread charged on entry and exit (equivalent to full spread RT)
        sp_in = self.effective_spread_price(spec, raw_entry, observed_entry_spread) * 0.5
        sp_out = self.effective_spread_price(spec, raw_exit, observed_exit_spread) * 0.5
        sl_in = self.effective_slippage_per_side(spec, raw_entry, is_news_entry)
        sl_out = self.effective_slippage_per_side(spec, raw_exit, is_news_exit)

        if direction == 1:
            fill_entry = raw_entry + sp_in + sl_in
            fill_exit = raw_exit - sp_out - sl_out
        else:
            fill_entry = raw_entry - sp_in - sl_in
            fill_exit = raw_exit + sp_out + sl_out

        gross_pnl_usd = direction * (raw_exit - raw_entry) * units * usd_per_quote
        spread_cost_usd = (sp_in + sp_out) * units * usd_per_quote
        slippage_cost_usd = (sl_in + sl_out) * units * usd_per_quote

        # Dual commission (entry AND exit independently)
        commission_usd = 2.0 * spec.commission_per_lot_side_usd * lots * self.cost_multiplier
        fixed_fee_usd = self.fixed_fee_per_trade_usd * self.cost_multiplier

        nights = count_ny_rollovers(entry_time, exit_time, spec.triple_swap_weekday)
        swap_cost_usd = 0.0
        if self.include_swap and nights > 0:
            if spec.asset_class == "index" and (spec.swap_annual_pct_long > 0 or spec.swap_annual_pct_short > 0):
                ann = spec.swap_annual_pct_long if direction == 1 else spec.swap_annual_pct_short
                swap_cost_usd = (raw_entry * units * usd_per_quote) * (ann / 365.0) * nights * self.cost_multiplier
            else:
                per_night = abs(spec.swap_long_usd_per_lot_night if direction == 1 else spec.swap_short_usd_per_lot_night)
                swap_cost_usd = per_night * lots * nights * self.cost_multiplier

        # Double-check friction sign: costs MUST NEVER be negative
        assert spread_cost_usd >= 0 and slippage_cost_usd >= 0 and commission_usd >= 0 and swap_cost_usd >= 0, (
            "ANTI-CHEAT: negative cost detected!"
        )

        net_pnl_usd = gross_pnl_usd - spread_cost_usd - slippage_cost_usd - commission_usd - swap_cost_usd - fixed_fee_usd

        if risk_usd_override is not None and risk_usd_override > 0:
            r_mult = net_pnl_usd / risk_usd_override
        elif stop_price is not None and abs(raw_entry - stop_price) > 0:
            risk_usd = abs(raw_entry - stop_price) * units * usd_per_quote
            r_mult = net_pnl_usd / risk_usd if risk_usd > 0 else 0.0
        else:
            r_mult = 0.0

        pips = direction * (fill_exit - fill_entry) / spec.pip if spec.pip > 0 else 0.0

        return ExecutionResult(
            symbol=spec.symbol,
            direction=direction,
            raw_entry=float(raw_entry),
            raw_exit=float(raw_exit),
            fill_entry=float(fill_entry),
            fill_exit=float(fill_exit),
            stop_price=float(stop_price) if stop_price is not None else None,
            tp_price=float(tp_price) if tp_price is not None else None,
            lots=float(lots),
            units=float(units),
            exit_reason=exit_reason,
            entry_time=entry_time,
            exit_time=exit_time,
            gross_pnl_usd=float(gross_pnl_usd),
            spread_cost_usd=float(spread_cost_usd),
            slippage_cost_usd=float(slippage_cost_usd),
            commission_usd=float(commission_usd),
            swap_cost_usd=float(swap_cost_usd),
            fixed_fee_usd=float(fixed_fee_usd),
            net_pnl_usd=float(net_pnl_usd),
            r_multiple=float(r_mult),
            overnight_nights=int(nights),
            pips=float(pips),
        )

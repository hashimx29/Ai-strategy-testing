"""Backtest-to-Live Regime Parity Test, End-to-End Bot Cycle Test, Dashboard & Memory Budget Test."""

from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
BOT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(BOT_ROOT))

from engine.core_engine.regime_filters import compute_asset_regime
from engine.core_engine.risk_engine import RegimeRiskEngine, UnifiedRegimeRiskConfig
from src.bot_main import ChampionV6Bot, HARD_LOCK_EXIT_CODE
from src.mt5_gateway import (
    ACCOUNT_MARGIN_MODE_RETAIL_HEDGING,
    ACCOUNT_TRADE_MODE_DEMO,
    AccountSnapshot,
    OrderResult,
    SYMBOL_TRADE_MODE_FULL,
    SymbolSpec,
    TickSnapshot,
)
from src.regime_engine import LiveRegimeRiskEngine, compute_live_asset_regime
from src.sleeves import SLEEVE_REGISTRY
from src.terminal_ui import current_rss_mb, render_dashboard


def _synthetic_ohlc(n_days: int = 320, base_px: float = 150.0, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-01", periods=n_days, tz="UTC")
    rets = rng.normal(0.0004, 0.008, size=n_days)
    close = base_px * np.exp(np.cumsum(rets))
    op = np.roll(close, 1); op[0] = base_px
    hi = np.maximum(op, close) * (1.0 + rng.uniform(0.001, 0.008, size=n_days))
    lo = np.minimum(op, close) * (1.0 - rng.uniform(0.001, 0.008, size=n_days))
    return pd.DataFrame({"open": op, "high": hi, "low": lo, "close": close, "volume": 1000.0, "spread": 0.01}, index=dates)


def test_exact_regime_engine_parity_with_backtest():
    """Assert LiveRegimeRiskEngine matches engine/core_engine/risk_engine.py bit-for-bit."""
    uj = _synthetic_ohlc(320, 150.0, 1)
    nq = _synthetic_ohlc(320, 20000.0, 2)
    au = _synthetic_ohlc(320, 2500.0, 3)

    # In backtest, day t sees completed bars up to t-1 via shift(1).
    # In live, on day t we pass only completed bars up to t-1 (iloc[:-1]).
    target_day = uj.index[-1].tz_convert(None).normalize()
    idx = pd.DatetimeIndex([target_day])

    bt_regs = {
        "USDJPY": compute_asset_regime(uj, idx),
        "US100": compute_asset_regime(nq, idx),
        "XAUUSD": compute_asset_regime(au, idx),
    }
    bt_eng = RegimeRiskEngine(UnifiedRegimeRiskConfig.champion_v6())
    bt_mults = bt_eng._compute_regime_mults(list(SLEEVE_REGISTRY.keys()), idx, bt_regs)

    live_regs = {}
    for sym, df in (("USDJPY", uj), ("US100", nq), ("XAUUSD", au)):
        d = df.iloc[:-1].copy()
        d.index = d.index.tz_convert(None).normalize()
        live_regs[sym] = compute_live_asset_regime(d, sym)

    live_eng = LiveRegimeRiskEngine()
    for sleeve in SLEEVE_REGISTRY:
        bt_v = float(bt_mults.loc[target_day, sleeve])
        live_v = live_eng.sleeve_market_multiplier(sleeve, live_regs)
        assert abs(bt_v - live_v) < 1e-12, f"Parity mismatch on {sleeve}: backtest={bt_v}, live={live_v}"


class _FullMockGW:
    def __init__(self):
        self._dfs = {
            "USDJPY": _synthetic_ohlc(300, 150.0, 10),
            "US100": _synthetic_ohlc(300, 20000.0, 20),
            "XAUUSD": _synthetic_ohlc(300, 2500.0, 30),
            "US30": _synthetic_ohlc(300, 42000.0, 40),
            "BRENT": _synthetic_ohlc(300, 75.0, 50),
        }
        self._specs = [
            SymbolSpec(s, s, 2, 0.01, 1.0, 0.01, 0.01, 0.01, 100.0, 0.01, 10, 5, 3, SYMBOL_TRADE_MODE_FULL, "USD", "USD")
            for s in self._dfs
        ]
        self.last_latency_ms = 2.5

    def connect(self): return True
    def shutdown(self): pass
    def is_connected(self): return True
    def server_utc_offset_sec(self): return 7200
    def account_info(self):
        return AccountSnapshot(1, "Mock", "USD", 10000.0, 10000.0, 0.0, 10000.0, ACCOUNT_TRADE_MODE_DEMO, ACCOUNT_MARGIN_MODE_RETAIL_HEDGING, 100, False)
    def list_symbols(self): return self._specs
    def symbol_info(self, s): return next((x for x in self._specs if x.broker_symbol == s), None)
    def ensure_symbol_selected(self, s): return True
    def get_tick(self, s):
        px = float(self._dfs[s]["close"].iloc[-1])
        return TickSnapshot(s, pd.Timestamp.now(tz="UTC"), px, px + 0.02)
    def copy_rates_from_pos(self, s, tf_min, count):
        df = self._dfs[s]
        return df.iloc[-min(count, len(df)):].copy()
    def positions_get(self, symbol=None): return []
    def history_deals_get(self, s, e): return []
    def order_check(self, req): return OrderResult(0, "OK")
    def order_send(self, req): return OrderResult(10009, "Done", order=1001, deal=2001, volume=req["volume"], price=req["price"])


def test_end_to_end_cycles_dashboard_hard_lock_and_memory(tmp_path: Path):
    # Copy symbol_aliases.yaml and config.example.yaml into isolated temp bot root
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "symbol_aliases.yaml").write_text((BOT_ROOT / "config" / "symbol_aliases.yaml").read_text())
    cfg_path = tmp_path / "config" / "config.yaml"
    cfg_path.write_text((BOT_ROOT / "config" / "config.example.yaml").read_text())

    bot = ChampionV6Bot(base_dir=tmp_path, config_path=cfg_path, gw=_FullMockGW())
    assert bot.startup() is None

    # Run 50 cycles and verify zero memory leak & clean Rich dashboard render
    gc.collect()
    rss_start = current_rss_mb()
    for _ in range(50):
        assert bot.run_single_cycle() is None
    layout = render_dashboard(bot.ui)
    assert layout is not None
    gc.collect()
    rss_end = current_rss_mb()
    assert (rss_end - rss_start) < 25.0, f"Unexpected RSS growth: {rss_end - rss_start:.1f} MB"
    bot.storage.close()

    # Verify Hard Lock blocks restart immediately with exit code 42
    bot.lock_mgr.engage_hard_lock("all_time", 12.5, 12.0, 8750.0, 8750.0, "flatten_all")
    bot2 = ChampionV6Bot(base_dir=tmp_path, config_path=cfg_path, gw=_FullMockGW())
    assert bot2.startup() == HARD_LOCK_EXIT_CODE
    bot2.storage.close()


def test_initial_deposit_cashflows_and_account_switching(tmp_path: Path):
    """Regression test: initial demo deposit must NOT double-count into 50% fake DD;
    subsequent deposits/withdrawals adjust base without affecting P&L; account switch isolates state."""
    from src.mt5_gateway import DEAL_TYPE_BALANCE, DealSnapshot

    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "symbol_aliases.yaml").write_text((BOT_ROOT / "config" / "symbol_aliases.yaml").read_text())
    cfg_path = tmp_path / "config" / "config.yaml"
    cfg_path.write_text((BOT_ROOT / "config" / "config.example.yaml").read_text())

    gw = _FullMockGW()
    t0 = pd.Timestamp.now(tz="UTC")
    cur_acc = [AccountSnapshot(1001, "Exness-Demo", "USD", 10000.0, 10000.0, 0.0, 10000.0, ACCOUNT_TRADE_MODE_DEMO, ACCOUNT_MARGIN_MODE_RETAIL_HEDGING, 100, False)]
    # Historical initial deposit 10 minutes BEFORE startup
    deals = [DealSnapshot(5001, 0, 0, "", 0, 0, 1, 0.0, 0.0, 10000.0, 0.0, 0.0, t0 - pd.Timedelta(minutes=10), "Initial Demo Deposit", deal_type=DEAL_TYPE_BALANCE)]
    gw.account_info = lambda: cur_acc[0]
    gw.history_deals_get = lambda s, e: list(deals)

    bot = ChampionV6Bot(base_dir=tmp_path, config_path=cfg_path, gw=gw)
    assert bot.startup() is None
    assert bot.run_single_cycle(t0 + pd.Timedelta(seconds=5)) is None
    assert bot.risk_mgr.static_base_balance == 10000.0
    assert bot.ui.dd_windows["all_time"].worst_case_dd_pct == 0.0
    assert not bot.lock_mgr.is_locked()

    # Mid-run deposit +$2,000 AFTER startup -> base becomes $12,000, DD stays 0%
    cur_acc[0] = AccountSnapshot(1001, "Exness-Demo", "USD", 12000.0, 12000.0, 0.0, 12000.0, ACCOUNT_TRADE_MODE_DEMO, ACCOUNT_MARGIN_MODE_RETAIL_HEDGING, 100, False)
    deals.append(DealSnapshot(5002, 0, 0, "", 0, 0, 1, 0.0, 0.0, 2000.0, 0.0, 0.0, t0 + pd.Timedelta(minutes=2), "Topup", deal_type=DEAL_TYPE_BALANCE))
    assert bot.run_single_cycle(t0 + pd.Timedelta(minutes=3)) is None
    assert bot.risk_mgr.static_base_balance == 12000.0
    assert bot.ui.dd_windows["all_time"].worst_case_dd_pct == 0.0

    # Mid-run withdrawal -$1,000 -> base becomes $11,000, DD stays 0%
    cur_acc[0] = AccountSnapshot(1001, "Exness-Demo", "USD", 11000.0, 11000.0, 0.0, 11000.0, ACCOUNT_TRADE_MODE_DEMO, ACCOUNT_MARGIN_MODE_RETAIL_HEDGING, 100, False)
    deals.append(DealSnapshot(5003, 0, 0, "", 0, 0, 1, 0.0, 0.0, -1000.0, 0.0, 0.0, t0 + pd.Timedelta(minutes=4), "Withdraw", deal_type=DEAL_TYPE_BALANCE))
    assert bot.run_single_cycle(t0 + pd.Timedelta(minutes=5)) is None
    assert bot.risk_mgr.static_base_balance == 11000.0
    assert bot.ui.dd_windows["all_time"].worst_case_dd_pct == 0.0
    assert (tmp_path / "data" / "cashflows.csv").exists()

    # Switch to a brand-new $40 cent account (4,000 USC) -> isolated state, 0% DD, NO lock!
    cur_acc[0] = AccountSnapshot(2002, "Exness-Cent", "USC", 4000.0, 4000.0, 0.0, 4000.0, ACCOUNT_TRADE_MODE_DEMO, ACCOUNT_MARGIN_MODE_RETAIL_HEDGING, 100, True)
    deals.clear()
    deals.append(DealSnapshot(6001, 0, 0, "", 0, 0, 1, 0.0, 0.0, 4000.0, 0.0, 0.0, t0 + pd.Timedelta(minutes=5), "Cent Init", deal_type=DEAL_TYPE_BALANCE))
    assert bot.run_single_cycle(t0 + pd.Timedelta(minutes=6)) is None
    assert bot.risk_mgr.static_base_balance == 4000.0
    assert bot.ui.dd_windows["all_time"].worst_case_dd_pct == 0.0
    assert not bot.lock_mgr.is_locked()
    bot.storage.close()


def test_pkt_timezone_dst_and_trading_bar_calendar():
    from src.market_data import BAR_LIMITS
    from src.time_utils import add_trading_bars_utc, format_local_ts, format_offset_str, resolve_display_tz

    # PKT is always UTC+05:00
    tz, lbl = resolve_display_tz("Asia/Karachi")
    assert lbl == "PKT"
    utc_t = pd.Timestamp("2026-12-30 12:00:00", tz="UTC")
    assert format_local_ts(utc_t, tz) == "2026-12-30 17:00:00"
    assert format_offset_str(7200) == "UTC+02:00"
    assert format_offset_str(10800) == "UTC+03:00"

    # Weekend-aware trading bars: Friday 20:00 UTC + 4h (2 H2 bars) must skip Sat/Sun -> Monday 00:00 UTC
    fri_20 = pd.Timestamp("2026-12-25 20:00:00", tz="UTC")  # Friday
    ex = add_trading_bars_utc(fri_20, 120, 2)
    assert ex == pd.Timestamp("2026-12-28 00:00:00", tz="UTC")

    # Warmup bar limits must exceed every sleeve's minimum lookback
    assert BAR_LIMITS[240] >= 250   # D90_1_Gold_BO_H14 EMA(200)
    assert BAR_LIMITS[1440] >= 350  # 252d weekday ATR percentile
    assert BAR_LIMITS[5] >= 4000    # S003_Apollo_NQ NY RTH EMA(10) TR

    # Friday D1 bar must map its next tradable open to Monday 00:00 UTC (never Saturday)
    from src.time_utils import next_session_open_after_bar_utc, next_trading_day_open_utc
    fri_d1 = pd.Timestamp("2026-12-25 00:00:00", tz="UTC")
    assert next_trading_day_open_utc(fri_d1) == pd.Timestamp("2026-12-28 00:00:00", tz="UTC")
    # Friday 22:00 UTC H2/H4 close must reopen Sunday 22:00 UTC
    fri_22 = pd.Timestamp("2026-12-25 22:00:00", tz="UTC")
    assert next_session_open_after_bar_utc(fri_22) == pd.Timestamp("2026-12-27 22:00:00", tz="UTC")

    # UTC+2/UTC+3 broker Monday D1 bar (opens Sunday 21:00/22:00 UTC) must NOT be dropped as Sunday!
    from src.market_data import MarketDataCache
    from src.symbol_resolver import ResolvedSymbol
    gw_d1 = _FullMockGW()
    mon_utc2 = pd.DataFrame(
        {"open": [150.0], "high": [151.0], "low": [149.0], "close": [150.5], "volume": [100.0], "spread": [0.01]},
        index=pd.DatetimeIndex([pd.Timestamp("2026-12-27 22:00:00", tz="UTC")]),
    )
    cache = MarketDataCache(gw_d1, {"USDJPY": ResolvedSymbol("USDJPY", "USDJPY", gw_d1._specs[0], "exact")})
    cache._cache[("USDJPY", 1440)] = mon_utc2
    wd = cache.get_weekday_daily("USDJPY")
    assert len(wd) == 1 and wd.index[0] == pd.Timestamp("2026-12-28")




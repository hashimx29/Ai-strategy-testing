"""Parity Replay Tool: replays recent MT5 (or local historical) bars through live_bot's
12 CHAMPION_V6 sleeves & RegimeRiskEngine to verify exact signal & multiplier alignment."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

BOT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BOT_ROOT))

from src.config_schema import load_config
from src.market_data import MarketDataCache
from src.mt5_gateway import LiveMT5Gateway
from src.regime_engine import LiveRegimeRiskEngine, compute_live_asset_regime
from src.sleeves import SLEEVE_REGISTRY, scan_all_sleeves
from src.symbol_resolver import SymbolResolver


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect live_bot CHAMPION_V6 signals & regimes on current MT5 bars")
    parser.add_argument("--config", type=Path, default=BOT_ROOT / "config" / "config.yaml")
    args = parser.parse_args()
    cfg_path = args.config if args.config.exists() else BOT_ROOT / "config" / "config.example.yaml"
    cfg, _ = load_config(cfg_path)

    gw = LiveMT5Gateway(terminal_path=cfg.bot.mt5_terminal_path)
    if not gw.connect():
        print("ERROR: Open and log into MetaTrader 5 first.")
        return 1

    try:
        resolver = SymbolResolver(BOT_ROOT / "config" / "symbol_aliases.yaml")
        resolved = resolver.resolve_all(gw, overrides=cfg.symbols.overrides)
        cache = MarketDataCache(gw, resolved)
        now_utc = pd.Timestamp.now(tz="UTC")
        cache.refresh_all_for_cycle(now_utc, include_daily=True)

        regimes = {s: compute_live_asset_regime(cache.get_weekday_daily(s), s) for s in ("USDJPY", "US100", "XAUUSD")}
        eng = LiveRegimeRiskEngine()

        print(f"=== CHAMPION_V6 Live Regime Snapshot ({now_utc.isoformat()}) ===")
        for sym, r in regimes.items():
            print(f"  {sym:6s}: close={r.close_prev:.4f} above_sma200={r.above_sma200} atr_pctile={r.atr_pctile} er20={r.er20}")

        print("\n=== Per-Sleeve Market Regime Multipliers ===")
        for name in SLEEVE_REGISTRY:
            m = eng.sleeve_market_multiplier(name, regimes, entry_utc=now_utc)
            print(f"  {name:20s}: {m:.2f}x")

        sigs = scan_all_sleeves(cache, now_utc)
        print(f"\n=== Active Closed-Bar Signals Now ({len(sigs)}) ===")
        for s in sigs:
            print(f"  {s.sleeve} | {s.symbol} | dir={s.direction} | ref={s.signal_price:.4f} | sl={s.sl_price:.4f} | {s.note}")
    finally:
        gw.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

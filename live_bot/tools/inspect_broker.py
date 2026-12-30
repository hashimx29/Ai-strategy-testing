"""Broker Diagnostic Tool: resolves all 5 CHAMPION_V6 symbols on your open MT5 terminal
and prints exact contract specs, tick values, filling modes, and account mode."""

from __future__ import annotations

import sys
from pathlib import Path

BOT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BOT_ROOT))

from rich.console import Console
from rich.table import Table

from src.config_schema import load_config
from src.mt5_gateway import LiveMT5Gateway
from src.symbol_resolver import SymbolResolver


def main() -> int:
    console = Console()
    cfg_path = BOT_ROOT / "config" / "config.yaml"
    if not cfg_path.exists():
        cfg_path = BOT_ROOT / "config" / "config.example.yaml"
    cfg, _ = load_config(cfg_path)

    gw = LiveMT5Gateway(terminal_path=cfg.bot.mt5_terminal_path)
    if not gw.connect():
        console.print("[bold red]ERROR:[/bold red] Could not attach to MT5. Open MetaTrader 5 and log in first.")
        return 1

    try:
        acc = gw.account_info()
        console.print(
            f"[bold green]Connected:[/bold green] {acc.server} | Login: {acc.login} | "
            f"Currency: {acc.currency} ({'CENT' if acc.is_cent else 'STD'}) | "
            f"Mode: {'DEMO' if acc.is_demo else 'REAL'} | "
            f"Margin: {'HEDGING' if acc.is_hedging else 'NETTING'} | "
            f"UTC Offset: {gw.server_utc_offset_sec() // 3600:+d}h"
        )

        resolver = SymbolResolver(BOT_ROOT / "config" / "symbol_aliases.yaml")
        resolved = resolver.resolve_all(gw, overrides=cfg.symbols.overrides, verify_price_bounds=True)

        tbl = Table(title="CHAMPION_V6 Broker Symbol Resolution")
        for col in ("Canonical", "Broker Symbol", "Stage", "Bid", "Min/Step Lot", "TickVal/Size", "Fill Modes", "Sanity"):
            tbl.add_column(col)

        for canon, r in resolved.items():
            s = r.spec
            tbl.add_row(
                canon, r.broker_symbol, r.match_stage,
                f"{r.live_bid:.5g}" if r.live_bid else "—",
                f"{s.volume_min} / {s.volume_step}",
                f"{s.trade_tick_value:.4g} / {s.trade_tick_size:.4g}",
                str(s.supported_filling_modes()),
                "[green]OK[/green]" if r.sanity_ok else f"[red]{r.sanity_note}[/red]",
            )
        console.print(tbl)
    finally:
        gw.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

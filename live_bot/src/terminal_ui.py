"""Low-RAM, Zero-Spam Rich Live Terminal Dashboard for Windows CMD / PowerShell."""

from __future__ import annotations

import os
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import psutil
from rich.console import Group
from rich.layout import Layout
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .mt5_gateway import AccountSnapshot, PositionSnapshot
from .regime_engine import AssetRegimeState
from .risk_manager import WindowDDStatus


@dataclass
class DashboardState:
    mode: str = "dry_run"
    account_mode: str = "hedging"
    balance_mode: str = "static"
    connected: bool = False
    latency_ms: float = 0.0
    lock_status: str = "UNLOCKED"
    display_tz: Any = timezone.utc
    display_tz_label: str = "PKT"
    broker_offset_str: str = "UTC+00:00"
    last_scan_utc: datetime | None = None
    scan_stage: str = "Initializing..."
    scan_count: int = 0
    loss_streak: int = 0
    loss_cut_mult: float = 1.0
    account: AccountSnapshot | None = None
    regimes: dict[str, AssetRegimeState] = field(default_factory=dict)
    dd_windows: dict[str, WindowDDStatus] = field(default_factory=dict)
    open_positions: list[PositionSnapshot] = field(default_factory=list)
    open_meta_by_ticket: dict[int, dict[str, Any]] = field(default_factory=dict)
    recent_closed: list[dict[str, Any]] = field(default_factory=list)
    events: deque[tuple[str, str, str]] = field(default_factory=lambda: deque(maxlen=6))
    _last_event_msg: str = ""

    def push_event(self, level: str, msg: str) -> None:
        """Deduplicate consecutive identical messages; timestamp in user's local display timezone (PKT)."""
        if msg == self._last_event_msg:
            return
        self._last_event_msg = msg
        ts = datetime.now(self.display_tz).strftime("%H:%M:%S")
        self.events.append((ts, level, msg))


def current_rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)


def render_dashboard(st: DashboardState, mem_warn_mb: int = 200) -> Layout:
    """Build a crisp 6-panel Rich Layout refreshed in-place at ~1 Hz."""
    rss = current_rss_mb()
    mem_style = "bold red" if rss > mem_warn_mb else "green"
    mode_style = {"dry_run": "bold yellow", "demo": "bold cyan", "live": "bold green"}.get(st.mode, "white")
    conn_txt = "[green]ONLINE[/green]" if st.connected else "[bold red]OFFLINE[/bold red]"
    lock_txt = "[green]UNLOCKED[/green]" if st.lock_status == "UNLOCKED" else f"[bold red]{st.lock_status}[/bold red]"

    acc = st.account
    bal_str = f"{acc.balance:,.2f} {acc.currency}" if acc else "—"
    eq_str = f"{acc.equity:,.2f} {acc.currency}" if acc else "—"
    flt_str = f"{acc.profit:+,.2f}" if acc else "—"

    hdr = Text.from_markup(
        f"[bold white]CHAMPION_V6[/bold white] | "
        f"[{mode_style}]{st.mode.upper()}[/{mode_style}] | "
        f"{st.account_mode.upper()}({st.balance_mode}) | "
        f"MT5:{conn_txt}({st.latency_ms:.0f}ms) | "
        f"Bal:[bold]{bal_str}[/bold] Eq:[bold]{eq_str}[/bold]({flt_str}) | "
        f"RAM:[{mem_style}]{rss:.0f}MB[/{mem_style}] | "
        f"Lock:{lock_txt}"
    )

    # Panel 2: Scanner, Clocks & Regime Status
    now_utc = datetime.now(timezone.utc)
    now_local = now_utc.astimezone(st.display_tz).strftime("%Y-%m-%d %H:%M:%S")
    ago = f"{(now_utc - st.last_scan_utc).total_seconds():.1f}s ago" if st.last_scan_utc else "never"
    reg_parts = []
    for sym in ("USDJPY", "US100", "XAUUSD"):
        r = st.regimes.get(sym)
        if r and r.above_sma200 is not None:
            tr = "[green]BULL[/green]" if r.above_sma200 else "[red]BEAR[/red]"
            atrp = f"{r.atr_pctile:.2f}" if r.atr_pctile is not None else "-"
            er = f"{r.er20:.2f}" if r.er20 is not None else "-"
            reg_parts.append(f"{sym}: {tr} ATRp={atrp} ER={er}")
        else:
            reg_parts.append(f"{sym}: warmup")

    scan_txt = Text.from_markup(
        f"Local({st.display_tz_label}): [bold]{now_local}[/bold] | Broker: [bold]{st.broker_offset_str}[/bold] | "
        f"Scan: [bold]{ago}[/bold] (#{st.scan_count}) | Stage: [cyan]{st.scan_stage}[/cyan] | "
        f"LossStreak: [bold]{st.loss_streak}[/bold] ({st.loss_cut_mult:.2f}x)\n"
        f"Regimes:  " + "   |   ".join(reg_parts)
    )

    # Panel 3: Drawdown Gauges
    dd_tbl = Table(expand=True, box=None, padding=(0, 1))
    dd_tbl.add_column("Window", style="bold")
    dd_tbl.add_column("Period")
    dd_tbl.add_column("Closed P&L", justify="right")
    dd_tbl.add_column("Curr DD%", justify="right")
    dd_tbl.add_column("Worst-Case DD%", justify="right")
    dd_tbl.add_column("Limit%", justify="right")
    dd_tbl.add_column("Status", justify="center")
    for w in ("daily", "weekly", "monthly", "all_time"):
        ws = st.dd_windows.get(w)
        if not ws:
            continue
        wc_style = "bold red" if ws.breached else ("yellow" if ws.worst_case_dd_pct >= 0.7 * ws.limit_pct else "green")
        status_str = "[bold red]BREACH[/bold red]" if ws.breached else ("[yellow]SOFT-BLK[/yellow]" if ws.soft_blocked else "[green]OK[/green]")
        dd_tbl.add_row(
            w.upper(), ws.period_key, f"{ws.closed_pnl:+,.2f}",
            f"{ws.current_dd_pct:.2f}%",
            f"[{wc_style}]{ws.worst_case_dd_pct:.2f}%[/{wc_style}]",
            f"{ws.limit_pct:.2f}% ({ws.lock_type})",
            status_str,
        )

    # Panel 4: Open Positions
    open_tbl = Table(expand=True, box=None, padding=(0, 1))
    open_tbl.add_column("Ticket", justify="right")
    open_tbl.add_column("Pair")
    open_tbl.add_column("Sleeve")
    open_tbl.add_column("Dir")
    open_tbl.add_column("Lots", justify="right")
    open_tbl.add_column("Risk%", justify="right")
    open_tbl.add_column("Entry", justify="right")
    open_tbl.add_column("SL", justify="right")
    open_tbl.add_column("Float P&L", justify="right")
    for p in st.open_positions[:10]:
        meta = st.open_meta_by_ticket.get(p.ticket, {})
        slv = meta.get("sleeve", "MANUAL" if p.magic == 0 else f"M:{p.magic}")
        rpct = f"{meta['risk_pct']:.2f}%" if "risk_pct" in meta else "-"
        p_style = "green" if p.profit >= 0 else "red"
        open_tbl.add_row(
            str(p.ticket), p.symbol, slv,
            "[green]BUY[/green]" if p.direction == 1 else "[red]SELL[/red]",
            f"{p.volume:.2f}", rpct, f"{p.price_open:.5g}", f"{p.sl:.5g}",
            f"[{p_style}]{p.profit:+,.2f}[/{p_style}]",
        )
    if not st.open_positions:
        open_tbl.add_row("-", "-", "No open positions", "-", "-", "-", "-", "-", "-")

    # Panel 5: Recent Closed Trades
    cls_tbl = Table(expand=True, box=None, padding=(0, 1))
    cls_tbl.add_column("Ticket", justify="right")
    cls_tbl.add_column("Pair")
    cls_tbl.add_column("Sleeve")
    cls_tbl.add_column("Lots", justify="right")
    cls_tbl.add_column("Risk%", justify="right")
    cls_tbl.add_column("Net P&L", justify="right")
    cls_tbl.add_column("Reason")
    for r in st.recent_closed[:6]:
        pnl = float(r.get("net_pnl_usd") or 0.0)
        c_style = "green" if pnl >= 0 else "red"
        cls_tbl.add_row(
            str(r.get("mt5_ticket", 0)),
            str(r.get("symbol_canonical", "")),
            str(r.get("sleeve", "")),
            f"{float(r.get('lot_size') or 0.0):.2f}",
            f"{float(r.get('risk_pct') or 0.0):.2f}%",
            f"[{c_style}]{pnl:+,.2f}[/{c_style}]",
            str(r.get("exit_reason", "")),
        )
    if not st.recent_closed:
        cls_tbl.add_row("-", "-", "No closed trades yet", "-", "-", "-", "-")

    # Panel 6: Event Log Tail
    ev_lines = []
    for ts, lvl, msg in st.events:
        col = {"ERROR": "bold red", "WARN": "yellow", "TRADE": "bold green"}.get(lvl, "dim white")
        ev_lines.append(Text.from_markup(f"[dim]{ts}[/dim] [{col}][{lvl}][/{col}] {msg}"))
    if not ev_lines:
        ev_lines.append(Text("Waiting for first scan...", style="dim"))

    layout = Layout()
    layout.split_column(
        Layout(Panel(hdr, border_style="blue"), size=3),
        Layout(Panel(scan_txt, title="Scanner & Causal Regimes", border_style="cyan"), size=4),
        Layout(Panel(dd_tbl, title="Drawdown & Worst-Case Exposure Limits", border_style="magenta"), size=8),
        Layout(name="mid", ratio=1),
        Layout(Panel(Group(*ev_lines), title="Recent Events (Deduplicated)", border_style="white"), size=8),
    )
    layout["mid"].split_row(
        Layout(Panel(open_tbl, title="Open Positions (MT5 + Bot)", border_style="green")),
        Layout(Panel(cls_tbl, title="Recent Closed Trades (SQLite Ledger)", border_style="yellow")),
    )
    return layout

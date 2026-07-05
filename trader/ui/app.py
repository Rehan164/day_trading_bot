"""Textual TUI: activity/rationale stream, portfolio + account pane, and
performance tracker, all driven purely by EventBus events.
"""
from __future__ import annotations

from datetime import timezone

from rich.text import Text
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import DataTable, Footer, Header, RichLog, Static

from ..engine.core import Engine
from ..events import (
    AccountEvent,
    ConnectionEvent,
    HaltEvent,
    LogEvent,
    MetricsEvent,
    PositionsEvent,
)

_LEVEL_STYLE = {
    "info": "white",
    "scan": "dim cyan",
    "signal": "yellow",
    "trade": "bold bright_green",
    "warn": "orange3",
    "error": "bold red",
}


def _money(x: float) -> str:
    return f"${x:,.2f}"


def _pnl_markup(x: float, suffix: str = "") -> str:
    color = "green" if x > 0 else "red" if x < 0 else "white"
    return f"[{color}]{x:+,.2f}{suffix}[/{color}]"


class AccountPane(Static):
    last_event: AccountEvent | None = None

    def update_account(self, ev: AccountEvent) -> None:
        self.last_event = ev
        day_pl = ev.equity - ev.day_start_equity
        day_pct = (day_pl / ev.day_start_equity * 100) if ev.day_start_equity else 0.0
        market = "[green]OPEN[/green]" if ev.market_open else "[red]CLOSED[/red]"
        self.update(
            f"[b]NAV[/b] {_money(ev.equity)}   "
            f"[b]Day P&L[/b] {_pnl_markup(day_pl)} ({_pnl_markup(day_pct, '%')})\n"
            f"[b]Buying Power[/b] {_money(ev.buying_power)}   "
            f"[b]Cash[/b] {_money(ev.cash)}   [b]Market[/b] {market}"
        )


class MetricsPane(Static):
    def update_metrics(self, m: MetricsEvent) -> None:
        pf = f"{m.profit_factor:.2f}" if m.profit_factor else "—"
        self.update(
            f"[b]Trades[/b] {m.total_trades}   "
            f"[b]W/L[/b] [green]{m.wins}[/green]/[red]{m.losses}[/red]   "
            f"[b]Win Rate[/b] {m.win_rate:.1f}%\n"
            f"[b]Profit Factor[/b] {pf}   "
            f"[b]Gross[/b] [green]+{m.gross_profit:,.0f}[/green] / "
            f"[red]-{m.gross_loss:,.0f}[/red]\n"
            f"[b]Accuracy (last 20)[/b] {m.recent_win_rate:.1f}%   "
            f"[b]Model[/b] {m.learner_updates} trades learned"
        )


class TraderApp(App):
    TITLE = "AI Day Trader"

    CSS = """
    #feed {
        width: 3fr;
        border: round $primary;
        border-title-align: left;
    }
    #right {
        width: 2fr;
    }
    #account {
        height: 4;
        border: round $secondary;
        padding: 0 1;
    }
    #positions {
        border: round $secondary;
    }
    #metrics {
        height: 5;
        border: round $secondary;
        padding: 0 1;
    }
    """

    BINDINGS = [
        ("q", "quit", "Quit"),
        ("p", "toggle_pause", "Pause/Resume trading"),
        ("l", "liquidate", "Liquidate all"),
    ]

    def __init__(self, engine: Engine) -> None:
        super().__init__()
        self._engine = engine
        self._queue = engine.bus.subscribe()
        self._conn: dict[str, str] = {}
        self._halted = False

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Horizontal():
            feed = RichLog(id="feed", highlight=False, markup=False, wrap=True,
                           max_lines=2000, auto_scroll=True)
            feed.border_title = "Activity & Rationale"
            yield feed
            with Vertical(id="right"):
                account = AccountPane(id="account")
                account.border_title = "Account"
                yield account
                table = DataTable(id="positions", zebra_stripes=True,
                                  cursor_type="none")
                table.border_title = "Open Positions"
                yield table
                metrics = MetricsPane(id="metrics")
                metrics.border_title = "Performance"
                yield metrics
        yield Footer()

    async def on_mount(self) -> None:
        table = self.query_one("#positions", DataTable)
        table.add_columns("Sym", "Qty", "Entry", "Last", "uP&L $", "uP&L %")
        self._refresh_subtitle()
        self.run_worker(self._pump_events(), exclusive=False)
        await self._engine.start()

    async def on_unmount(self) -> None:
        await self._engine.stop()

    # ------------------------------------------------------------ events

    async def _pump_events(self) -> None:
        feed = self.query_one("#feed", RichLog)
        while True:
            ev = await self._queue.get()
            if isinstance(ev, LogEvent):
                stamp = ev.ts.astimezone().strftime("%H:%M:%S")
                line = Text(f"{stamp}  ", style="dim")
                line.append(ev.message, style=_LEVEL_STYLE.get(ev.level, "white"))
                feed.write(line)
            elif isinstance(ev, AccountEvent):
                self.query_one(AccountPane).update_account(ev)
            elif isinstance(ev, PositionsEvent):
                self._render_positions(ev)
            elif isinstance(ev, MetricsEvent):
                self.query_one(MetricsPane).update_metrics(ev)
            elif isinstance(ev, ConnectionEvent):
                self._conn[ev.channel] = ev.status
                self._refresh_subtitle()
            elif isinstance(ev, HaltEvent):
                self._halted = True
                self._refresh_subtitle()

    def _render_positions(self, ev: PositionsEvent) -> None:
        table = self.query_one("#positions", DataTable)
        table.clear()
        for p in sorted(ev.positions, key=lambda r: r.symbol):
            color = "green" if p.unrealized_pl >= 0 else "red"
            table.add_row(
                p.symbol,
                f"{p.qty:g}",
                f"{p.avg_entry:,.2f}",
                f"{p.current:,.2f}",
                Text(f"{p.unrealized_pl:+,.2f}", style=color),
                Text(f"{p.unrealized_plpc:+.2f}%", style=color),
            )

    def _refresh_subtitle(self) -> None:
        bits = [self._engine.settings.mode_label]
        if self._halted:
            bits.append("!! HALTED !!")
        elif self._engine.paused:
            bits.append("PAUSED")
        for channel, status in sorted(self._conn.items()):
            glyph = "OK" if status == "connected" else status.upper()
            bits.append(f"{channel}: {glyph}")
        self.sub_title = "  |  ".join(bits)

    # ------------------------------------------------------------ actions

    def action_toggle_pause(self) -> None:
        self._engine.toggle_pause()
        self._refresh_subtitle()

    async def action_liquidate(self) -> None:
        await self._engine.liquidate("manual liquidation requested from TUI")

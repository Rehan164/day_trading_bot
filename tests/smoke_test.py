"""Headless smoke test: boots the full app in demo mode, lets the engine
run long enough for indicator warmup, and asserts events reached every pane.

    .venv\\Scripts\\python.exe tests\\smoke_test.py
"""
from __future__ import annotations

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from textual.widgets import DataTable, RichLog

from trader.config import Settings
from trader.engine.core import Engine
from trader.events import EventBus, LogEvent
from trader.ui.app import AccountPane, TraderApp


async def main() -> None:
    os.environ["DB_PATH"] = ":memory:"
    settings = Settings.load(demo=True)
    bus = EventBus()
    engine = Engine(settings, bus)
    log_queue = bus.subscribe()
    app = TraderApp(engine)

    async with app.run_test(size=(140, 40)) as pilot:
        await asyncio.sleep(45)  # indicator warmup is ~30s of demo bars
        logs: list[LogEvent] = []
        while not log_queue.empty():
            ev = log_queue.get_nowait()
            if isinstance(ev, LogEvent):
                logs.append(ev)
        scans = [l for l in logs if "[SCAN]" in l.message]
        errors = [l for l in logs if l.level == "error"]
        assert scans, "no [SCAN] lines were emitted"
        assert not errors, f"error logs: {[l.message for l in errors]}"
        feed = app.query_one("#feed", RichLog)
        assert len(feed.lines) > 10, f"feed only has {len(feed.lines)} lines"
        account = app.query_one(AccountPane)
        assert account.last_event is not None and account.last_event.equity > 0
        table = app.query_one("#positions", DataTable)
        assert len(table.columns) == 6
        assert "DEMO" in app.sub_title and "market-data: OK" in app.sub_title, app.sub_title
        signals = [l for l in logs if "[SIGNAL]" in l.message or l.level == "trade"]
        # exercise pause + quit bindings
        await pilot.press("p")
        assert engine.paused
        await pilot.press("q")

    print(
        f"SMOKE OK - feed lines: {len(feed.lines)}, scans: {len(scans)}, "
        f"signals/trades: {len(signals)}, subtitle: {app.sub_title!r}"
    )


if __name__ == "__main__":
    asyncio.run(main())

"""Day-trading mode test: inside the end-of-day window new entries are
blocked, and positions are flattened before the close. Uses a stub broker
whose clock we control.

    .venv\\Scripts\\python.exe tests\\eod_test.py
"""
from __future__ import annotations

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trader.config import Settings
from trader.data.broker import AccountSnapshot, BracketParams
from trader.engine.core import Engine
from trader.events import EventBus, LogEvent, PositionRow


class ClockStubBroker:
    """Fixed account with one open position and a controllable clock."""

    def __init__(self) -> None:
        self.seconds_to_close: float = 20_000
        self.liquidated = False

    async def account(self) -> AccountSnapshot:
        return AccountSnapshot(
            equity=100_000, buying_power=200_000, cash=50_000,
            day_start_equity=100_000, market_open=True,
            seconds_to_close=self.seconds_to_close,
        )

    async def positions(self) -> list[PositionRow]:
        if self.liquidated:
            return []
        return [PositionRow(symbol="AAPL", qty=100, avg_entry=230.0, current=231.0,
                            market_value=23_100, unrealized_pl=100.0,
                            unrealized_plpc=0.43)]

    async def submit_bracket(self, params: BracketParams) -> str:
        return "stub-1"

    async def liquidate_all(self) -> None:
        self.liquidated = True

    async def close(self) -> None:
        return None


async def main() -> None:
    os.environ["DB_PATH"] = ":memory:"
    os.environ["ACCOUNT_POLL_SECONDS"] = "0.1"
    settings = Settings.load(demo=True)
    assert settings.day_trading_mode, "DAY_TRADING_MODE should default on"

    bus = EventBus()
    engine = Engine(settings, bus)
    stub = ClockStubBroker()
    engine.broker = stub
    engine._streams = []  # only the poller matters here
    log_queue = bus.subscribe()
    await engine.ledger.open()
    poller = asyncio.create_task(engine._poll_account())

    async def logs() -> list[str]:
        out = []
        while not log_queue.empty():
            ev = log_queue.get_nowait()
            if isinstance(ev, LogEvent):
                out.append(ev.message)
        return out

    # Mid-session: entries allowed, nothing flattened.
    await asyncio.sleep(0.5)
    assert engine._blocked_reason() is None
    assert not stub.liquidated
    await logs()

    # 8 minutes to close: inside the entry cutoff, before the flatten.
    stub.seconds_to_close = 480
    await asyncio.sleep(0.5)
    blocked = engine._blocked_reason()
    assert blocked and "end-of-day" in blocked, blocked
    assert not stub.liquidated, "must not flatten before the flatten window"
    msgs = await logs()
    assert any("[EOD]" in m for m in msgs), f"expected EOD announcement, got {msgs}"

    # 4 minutes to close: flatten fires.
    stub.seconds_to_close = 240
    await asyncio.sleep(0.5)
    assert stub.liquidated, "positions must be flattened before the close"
    msgs = await logs()
    assert any("flatten" in m for m in msgs), msgs

    # With day_trading_mode off, the same clock does nothing.
    stub2 = ClockStubBroker()
    stub2.seconds_to_close = 240
    settings_off = Settings.load(demo=True)
    object.__setattr__(settings_off, "day_trading_mode", False)
    engine2 = Engine(settings_off, bus)
    engine2.broker = stub2
    await engine2.ledger.open()
    poller2 = asyncio.create_task(engine2._poll_account())
    await asyncio.sleep(0.5)
    assert not stub2.liquidated, "flatten must not fire when the mode is off"
    assert engine2._blocked_reason() is None

    poller.cancel()
    poller2.cancel()
    await engine.ledger.close()
    await engine2.ledger.close()
    print("EOD OK - entries blocked at T-10min, flattened at T-5min, off-switch works")


asyncio.run(main())

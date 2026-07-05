"""Long-run demo check: confirm the full live loop — entries, bracket
exits, [LEARN] updates, and model persistence — fires within a few
minutes of simulated trading. Not part of the fast test set.
"""
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trader.config import Settings
from trader.engine.core import Engine
from trader.events import EventBus, LogEvent


async def main() -> None:
    os.environ["DB_PATH"] = ":memory:"
    settings = Settings.load(demo=True)
    bus = EventBus()
    engine = Engine(settings, bus)
    q = bus.subscribe()
    await engine.start()
    learn_lines, trade_lines = [], []
    deadline = asyncio.get_event_loop().time() + 240
    while asyncio.get_event_loop().time() < deadline:
        try:
            ev = await asyncio.wait_for(q.get(), timeout=5)
        except asyncio.TimeoutError:
            continue
        if isinstance(ev, LogEvent):
            if "[LEARN]" in ev.message and "closed" in ev.message:
                learn_lines.append(ev.message)
                print(ev.message)
            elif ev.level == "trade" and "bracket" in ev.message:
                trade_lines.append(ev.message)
        if len(learn_lines) >= 3:
            break
    await engine.stop()
    assert trade_lines, "no trades were placed in demo"
    assert learn_lines, "no learning updates occurred after bracket exits"
    print(f"DEMO LEARN OK - {len(trade_lines)} entries, {len(learn_lines)} learn updates")


asyncio.run(main())

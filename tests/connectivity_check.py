"""Pre-flight check against the real Alpaca paper API: REST account
access, market clock, and auth on both WebSocket streams. Safe to run
any time — it submits no orders.

    .venv\\Scripts\\python.exe tests\\connectivity_check.py
"""
from __future__ import annotations

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trader.config import Settings
from trader.data.broker import AlpacaBroker
from trader.data.stream import MarketDataStreamer, TradeUpdateStreamer
from trader.events import ConnectionEvent, EventBus


async def main() -> None:
    settings = Settings.load(demo=False)
    print(f"mode: {settings.mode_label} | feed: {settings.data_feed} | "
          f"trading_enabled: {settings.trading_enabled}")

    broker = AlpacaBroker(settings.api_key, settings.secret_key, settings.paper)
    snap = await broker.account()
    positions = await broker.positions()
    print(f"REST OK - equity ${snap.equity:,.2f}, buying power "
          f"${snap.buying_power:,.2f}, {len(positions)} open positions, "
          f"market {'OPEN' if snap.market_open else 'CLOSED'}")

    bus = EventBus()
    q = bus.subscribe()
    streams = [MarketDataStreamer(settings, bus), TradeUpdateStreamer(settings, bus)]
    tasks = [asyncio.create_task(s.run()) for s in streams]

    ok: dict[str, str] = {}
    deadline = asyncio.get_event_loop().time() + 20
    while len(ok) < 2 and asyncio.get_event_loop().time() < deadline:
        try:
            ev = await asyncio.wait_for(q.get(), timeout=5)
        except asyncio.TimeoutError:
            continue
        if isinstance(ev, ConnectionEvent) and ev.channel != "rest":
            if ev.status == "connected":
                ok[ev.channel] = "connected"
            elif ev.status in ("reconnecting", "down"):
                print(f"  {ev.channel}: {ev.status} ({ev.detail})")

    for s in streams:
        await s.stop()
    await asyncio.gather(*tasks, return_exceptions=True)

    for channel in ("market-data", "trade-updates"):
        status = ok.get(channel, "NOT CONNECTED")
        print(f"{channel}: {status}")
    if len(ok) == 2:
        print("CONNECTIVITY OK")
    else:
        sys.exit(1)


asyncio.run(main())

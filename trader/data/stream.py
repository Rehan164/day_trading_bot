"""WebSocket streaming with supervised reconnection.

alpaca-py's stream classes manage the raw websocket, but their built-in
retry gives up after a fixed number of attempts. Each stream here is run
under a supervisor loop that rebuilds the client from scratch on any
failure and reconnects with exponential backoff — the process never stays
silently disconnected.
"""
from __future__ import annotations

import asyncio
from typing import Awaitable, Callable

from ..config import Settings
from ..events import (
    BarEvent,
    ConnectionEvent,
    EventBus,
    QuoteEvent,
    TradeUpdateEvent,
)

BACKOFF_INITIAL = 1.0
BACKOFF_MAX = 30.0


class _Supervisor:
    """Runs `factory() -> coroutine` forever, backing off on failure."""

    def __init__(self, name: str, bus: EventBus,
                 factory: Callable[[], tuple[object, Awaitable[None]]]) -> None:
        self._name = name
        self._bus = bus
        self._factory = factory
        self._stopped = asyncio.Event()
        self._current: object | None = None

    async def run(self) -> None:
        backoff = BACKOFF_INITIAL
        while not self._stopped.is_set():
            stream, coro = self._factory()
            self._current = stream
            self._bus.publish(ConnectionEvent(channel=self._name, status="connecting"))
            started = asyncio.get_event_loop().time()
            try:
                self._bus.publish(ConnectionEvent(channel=self._name, status="connected"))
                await coro
                if self._stopped.is_set():
                    break
                detail = "stream ended unexpectedly"
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 — any transport error triggers reconnect
                if self._stopped.is_set():
                    break
                detail = f"{type(exc).__name__}: {exc}"
            # A connection that survived a while earns a fresh backoff window.
            if asyncio.get_event_loop().time() - started > 60:
                backoff = BACKOFF_INITIAL
            self._bus.publish(
                ConnectionEvent(channel=self._name, status="reconnecting", detail=detail)
            )
            self._bus.log(
                f"{self._name} stream dropped ({detail}) — reconnecting in {backoff:.0f}s",
                level="warn",
            )
            try:
                await asyncio.wait_for(self._stopped.wait(), timeout=backoff)
                break  # stop requested during backoff
            except asyncio.TimeoutError:
                pass
            backoff = min(backoff * 2, BACKOFF_MAX)
        self._bus.publish(ConnectionEvent(channel=self._name, status="down", detail="stopped"))

    async def stop(self) -> None:
        self._stopped.set()
        stream = self._current
        if stream is not None:
            stop = getattr(stream, "stop_ws", None) or getattr(stream, "stop", None)
            if stop is not None:
                try:
                    result = stop()
                    if asyncio.iscoroutine(result):
                        await result
                except Exception:  # noqa: BLE001 — best-effort shutdown
                    pass


class MarketDataStreamer:
    """Live bars + quotes for the watchlist via the Alpaca data websocket."""

    def __init__(self, settings: Settings, bus: EventBus) -> None:
        self._settings = settings
        self._bus = bus
        self._supervisor = _Supervisor("market-data", bus, self._build)

    def _build(self) -> tuple[object, Awaitable[None]]:
        from alpaca.data.enums import DataFeed
        from alpaca.data.live import StockDataStream

        feed = DataFeed.SIP if self._settings.data_feed == "sip" else DataFeed.IEX
        stream = StockDataStream(
            self._settings.api_key, self._settings.secret_key, feed=feed
        )

        async def on_bar(bar) -> None:
            self._bus.publish(
                BarEvent(
                    symbol=bar.symbol,
                    open=float(bar.open),
                    high=float(bar.high),
                    low=float(bar.low),
                    close=float(bar.close),
                    volume=float(bar.volume),
                    bar_ts=bar.timestamp,
                )
            )

        async def on_quote(quote) -> None:
            self._bus.publish(
                QuoteEvent(
                    symbol=quote.symbol,
                    bid=float(quote.bid_price or 0),
                    ask=float(quote.ask_price or 0),
                )
            )

        symbols = self._settings.watchlist
        stream.subscribe_bars(on_bar, *symbols)
        stream.subscribe_quotes(on_quote, *symbols)
        # _run_forever is the coroutine behind stream.run(); awaiting it
        # directly keeps everything on our own event loop.
        return stream, stream._run_forever()

    async def run(self) -> None:
        await self._supervisor.run()

    async def stop(self) -> None:
        await self._supervisor.stop()


class TradeUpdateStreamer:
    """Order lifecycle events (fills, cancels, rejects) from the trading API."""

    def __init__(self, settings: Settings, bus: EventBus) -> None:
        self._settings = settings
        self._bus = bus
        self._supervisor = _Supervisor("trade-updates", bus, self._build)

    def _build(self) -> tuple[object, Awaitable[None]]:
        from alpaca.trading.stream import TradingStream

        stream = TradingStream(
            self._settings.api_key,
            self._settings.secret_key,
            paper=self._settings.paper,
        )

        async def on_update(data) -> None:
            order = data.order
            self._bus.publish(
                TradeUpdateEvent(
                    event=str(getattr(data.event, "value", data.event)),
                    symbol=order.symbol,
                    side=str(getattr(order.side, "value", order.side)),
                    qty=float(order.filled_qty or order.qty or 0),
                    price=float(order.filled_avg_price) if order.filled_avg_price else None,
                    order_id=str(order.id),
                )
            )

        stream.subscribe_trade_updates(on_update)
        return stream, stream._run_forever()

    async def run(self) -> None:
        await self._supervisor.run()

    async def stop(self) -> None:
        await self._supervisor.stop()

"""Internal pub/sub event bus and the event types that flow between
the engine, data layers, and the TUI.

Everything the user sees in the dashboard arrives as one of these events;
the engine never touches widgets directly.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------- events


@dataclass(slots=True)
class Event:
    ts: datetime = field(default_factory=utcnow, init=False)


@dataclass(slots=True)
class LogEvent(Event):
    """A line for the activity/rationale stream."""

    message: str
    level: str = "info"  # info | scan | signal | trade | warn | error


@dataclass(slots=True)
class ConnectionEvent(Event):
    channel: str  # "market-data" | "trade-updates" | "rest"
    status: str  # "connecting" | "connected" | "reconnecting" | "down"
    detail: str = ""


@dataclass(slots=True)
class QuoteEvent(Event):
    symbol: str
    bid: float
    ask: float


@dataclass(slots=True)
class BarEvent(Event):
    symbol: str
    open: float
    high: float
    low: float
    close: float
    volume: float
    bar_ts: datetime | None = None


@dataclass(slots=True)
class PositionRow:
    symbol: str
    qty: float
    avg_entry: float
    current: float
    market_value: float
    unrealized_pl: float
    unrealized_plpc: float


@dataclass(slots=True)
class AccountEvent(Event):
    equity: float
    buying_power: float
    cash: float
    day_start_equity: float
    market_open: bool


@dataclass(slots=True)
class PositionsEvent(Event):
    positions: list[PositionRow] = field(default_factory=list)


@dataclass(slots=True)
class TradeUpdateEvent(Event):
    event: str  # new | fill | partial_fill | canceled | rejected ...
    symbol: str
    side: str
    qty: float
    price: float | None
    order_id: str


@dataclass(slots=True)
class MetricsEvent(Event):
    total_trades: int = 0
    wins: int = 0
    losses: int = 0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    gross_profit: float = 0.0
    gross_loss: float = 0.0
    recent_win_rate: float = 0.0  # accuracy over the last 20 trades
    learner_updates: int = 0  # closed trades the model has trained on


@dataclass(slots=True)
class HaltEvent(Event):
    reason: str


# ---------------------------------------------------------------- bus


class EventBus:
    """Fan-out bus: every subscriber gets its own queue and every published
    event is delivered to all of them. Non-blocking on the publisher side.
    """

    def __init__(self, maxsize: int = 2048) -> None:
        self._maxsize = maxsize
        self._queues: list[asyncio.Queue[Any]] = []

    def subscribe(self) -> asyncio.Queue[Any]:
        q: asyncio.Queue[Any] = asyncio.Queue(maxsize=self._maxsize)
        self._queues.append(q)
        return q

    def publish(self, event: Any) -> None:
        for q in self._queues:
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                # Drop the oldest event rather than stall the producers.
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
                q.put_nowait(event)

    def log(self, message: str, level: str = "info") -> None:
        self.publish(LogEvent(message=message, level=level))

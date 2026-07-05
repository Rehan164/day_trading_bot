"""Async broker layer over the Alpaca Trade API SDK (alpaca-py).

alpaca-py's TradingClient is synchronous (requests-based), so every call is
pushed onto a worker thread via asyncio.to_thread to keep the event loop
responsive. The engine only ever talks to the AsyncBroker interface, which
also lets the demo simulator drop in as a substitute.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Protocol

from ..events import PositionRow


@dataclass(slots=True)
class AccountSnapshot:
    equity: float
    buying_power: float
    cash: float
    day_start_equity: float  # last_equity: equity at previous close
    market_open: bool
    seconds_to_close: float | None = None  # None when the market is closed


@dataclass(slots=True)
class BracketParams:
    symbol: str
    qty: int
    side: str  # "buy" | "sell"
    stop_loss: float
    take_profit: float


class Broker(Protocol):
    async def account(self) -> AccountSnapshot: ...
    async def positions(self) -> list[PositionRow]: ...
    async def submit_bracket(self, params: BracketParams) -> str: ...
    async def liquidate_all(self) -> None: ...
    async def close(self) -> None: ...


class AlpacaBroker:
    """REST access to the Alpaca trading API, async-wrapped."""

    def __init__(self, api_key: str, secret_key: str, paper: bool) -> None:
        from alpaca.trading.client import TradingClient

        self._client = TradingClient(api_key, secret_key, paper=paper)

    async def account(self) -> AccountSnapshot:
        acct, clock = await asyncio.gather(
            asyncio.to_thread(self._client.get_account),
            asyncio.to_thread(self._client.get_clock),
        )
        seconds_to_close = (
            (clock.next_close - clock.timestamp).total_seconds()
            if clock.is_open
            else None
        )
        return AccountSnapshot(
            equity=float(acct.equity),
            buying_power=float(acct.buying_power),
            cash=float(acct.cash),
            day_start_equity=float(acct.last_equity),
            market_open=bool(clock.is_open),
            seconds_to_close=seconds_to_close,
        )

    async def positions(self) -> list[PositionRow]:
        raw = await asyncio.to_thread(self._client.get_all_positions)
        rows: list[PositionRow] = []
        for p in raw:
            rows.append(
                PositionRow(
                    symbol=p.symbol,
                    qty=float(p.qty),
                    avg_entry=float(p.avg_entry_price),
                    current=float(p.current_price or 0),
                    market_value=float(p.market_value or 0),
                    unrealized_pl=float(p.unrealized_pl or 0),
                    unrealized_plpc=float(p.unrealized_plpc or 0) * 100.0,
                )
            )
        return rows

    async def submit_bracket(self, params: BracketParams) -> str:
        """Every entry is a bracket order: hard stop-loss and take-profit
        are attached atomically at submission — no naked positions.
        """
        from alpaca.trading.enums import OrderClass, OrderSide, TimeInForce
        from alpaca.trading.requests import (
            MarketOrderRequest,
            StopLossRequest,
            TakeProfitRequest,
        )

        request = MarketOrderRequest(
            symbol=params.symbol,
            qty=params.qty,
            side=OrderSide.BUY if params.side == "buy" else OrderSide.SELL,
            time_in_force=TimeInForce.DAY,
            order_class=OrderClass.BRACKET,
            stop_loss=StopLossRequest(stop_price=round(params.stop_loss, 2)),
            take_profit=TakeProfitRequest(limit_price=round(params.take_profit, 2)),
        )
        order = await asyncio.to_thread(self._client.submit_order, request)
        return str(order.id)

    async def liquidate_all(self) -> None:
        await asyncio.to_thread(self._client.close_all_positions, True)

    async def close(self) -> None:  # nothing persistent to release
        return None

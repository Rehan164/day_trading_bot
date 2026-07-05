"""Demo mode: a synthetic market and broker so the TUI, engine loop, and
event plumbing can be verified end-to-end with no API keys and the market
closed. Prices follow a lightly-trending random walk per symbol, and the
broker honors bracket legs so the full entry→exit→ledger→metrics loop runs.
"""
from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass

from ..config import Settings
from ..data.broker import AccountSnapshot, BracketParams
from ..events import (
    BarEvent,
    ConnectionEvent,
    EventBus,
    PositionRow,
    QuoteEvent,
    TradeUpdateEvent,
)

_START_PRICES = {
    "AAPL": 232.0, "MSFT": 448.0, "NVDA": 128.0, "TSLA": 265.0,
    "AMD": 162.0, "SPY": 560.0, "QQQ": 485.0, "META": 512.0,
}

TICK_SECONDS = 0.25
TICKS_PER_BAR = 8  # a bar closes every ~2s so indicators warm up fast


class SimulatedMarket:
    """Emits quotes (~4/s) and fast bars for every watchlist symbol."""

    def __init__(self, settings: Settings, bus: EventBus) -> None:
        self._bus = bus
        self._symbols = settings.watchlist
        self._rng = random.Random(0xA1FA)
        self._prices = {
            s: _START_PRICES.get(s, self._rng.uniform(50, 500)) for s in self._symbols
        }
        self._drift = {s: self._rng.uniform(-0.02, 0.03) for s in self._symbols}
        self._stopped = asyncio.Event()

    def price(self, symbol: str) -> float:
        return self._prices.get(symbol, 100.0)

    async def run(self) -> None:
        self._bus.publish(ConnectionEvent(channel="market-data", status="connected",
                                          detail="simulator"))
        bar_open = dict(self._prices)
        bar_high = dict(self._prices)
        bar_low = dict(self._prices)
        ticks = 0
        while not self._stopped.is_set():
            for sym in self._symbols:
                p = self._prices[sym]
                p *= 1 + self._rng.gauss(self._drift[sym] / 1000, 0.0008)
                self._prices[sym] = p
                bar_high[sym] = max(bar_high[sym], p)
                bar_low[sym] = min(bar_low[sym], p)
                spread = p * 0.0002
                self._bus.publish(QuoteEvent(symbol=sym, bid=p - spread, ask=p + spread))
            ticks += 1
            if ticks % TICKS_PER_BAR == 0:
                for sym in self._symbols:
                    self._bus.publish(
                        BarEvent(
                            symbol=sym,
                            open=bar_open[sym],
                            high=bar_high[sym],
                            low=bar_low[sym],
                            close=self._prices[sym],
                            volume=self._rng.uniform(5_000, 80_000),
                        )
                    )
                bar_open = dict(self._prices)
                bar_high = dict(self._prices)
                bar_low = dict(self._prices)
                # Occasionally flip a symbol's regime so the feed stays interesting.
                flip = self._rng.choice(list(self._symbols))
                self._drift[flip] = self._rng.uniform(-0.04, 0.04)
            await asyncio.sleep(TICK_SECONDS)

    async def stop(self) -> None:
        self._stopped.set()


@dataclass(slots=True)
class _OpenBracket:
    order_id: str
    symbol: str
    side: str
    qty: int
    stop_loss: float
    take_profit: float


class SimulatedBroker:
    """In-memory account marked to the simulated market. Bracket legs are
    checked on every account poll; a stop/target cross closes the position
    and publishes a fill TradeUpdateEvent so the engine realizes PnL in the
    ledger exactly as it would from Alpaca's trade-updates stream.
    """

    def __init__(self, market: SimulatedMarket, bus: EventBus,
                 starting_cash: float = 100_000.0) -> None:
        self._market = market
        self._bus = bus
        self._cash = starting_cash
        self._day_start = starting_cash
        self._positions: dict[str, tuple[float, float]] = {}  # symbol -> (qty, avg_entry)
        self._brackets: list[_OpenBracket] = []
        self._order_seq = 0

    async def account(self) -> AccountSnapshot:
        self._check_brackets()
        equity = self._cash + sum(
            qty * self._market.price(sym) for sym, (qty, _) in self._positions.items()
        )
        return AccountSnapshot(
            equity=equity,
            buying_power=max(self._cash, 0) * 2,
            cash=self._cash,
            day_start_equity=self._day_start,
            market_open=True,
            seconds_to_close=23_400,  # the simulated session never nears the close
        )

    async def positions(self) -> list[PositionRow]:
        rows = []
        for sym, (qty, entry) in self._positions.items():
            price = self._market.price(sym)
            upl = (price - entry) * qty
            rows.append(
                PositionRow(
                    symbol=sym, qty=qty, avg_entry=entry, current=price,
                    market_value=qty * price, unrealized_pl=upl,
                    unrealized_plpc=(upl / abs(entry * qty)) * 100 if entry and qty else 0.0,
                )
            )
        return rows

    async def submit_bracket(self, params: BracketParams) -> str:
        price = self._market.price(params.symbol)
        self._apply_fill(params.symbol, params.side, params.qty, price)
        self._order_seq += 1
        order_id = f"sim-{self._order_seq}"
        self._brackets.append(
            _OpenBracket(
                order_id=order_id, symbol=params.symbol, side=params.side,
                qty=params.qty, stop_loss=params.stop_loss,
                take_profit=params.take_profit,
            )
        )
        return order_id

    def _apply_fill(self, symbol: str, side: str, qty: int, price: float) -> None:
        held_qty, entry = self._positions.get(symbol, (0.0, 0.0))
        signed = qty if side == "buy" else -qty
        new_qty = held_qty + signed
        # Opening from flat or adding in the same direction re-averages the
        # entry; reducing/closing keeps the original entry for PnL.
        if new_qty and (held_qty == 0 or (held_qty > 0) == (signed > 0)):
            entry = (entry * held_qty + price * signed) / new_qty
        if new_qty:
            self._positions[symbol] = (new_qty, entry)
        else:
            self._positions.pop(symbol, None)
        self._cash -= price * signed

    def _check_brackets(self) -> None:
        still_open: list[_OpenBracket] = []
        for b in self._brackets:
            price = self._market.price(b.symbol)
            if b.side == "buy":
                hit = price <= b.stop_loss or price >= b.take_profit
                exit_side = "sell"
            else:
                hit = price >= b.stop_loss or price <= b.take_profit
                exit_side = "buy"
            if not hit:
                still_open.append(b)
                continue
            self._apply_fill(b.symbol, exit_side, b.qty, price)
            self._bus.publish(
                TradeUpdateEvent(
                    event="fill", symbol=b.symbol, side=exit_side,
                    qty=b.qty, price=price, order_id=b.order_id,
                )
            )
        self._brackets = still_open

    async def liquidate_all(self) -> None:
        self._brackets.clear()
        for sym, (qty, _) in list(self._positions.items()):
            self._cash += qty * self._market.price(sym)
        self._positions.clear()

    async def close(self) -> None:
        return None

"""Diagnose the size-to-zero skips: pull the real account + a live NVDA
quote, then run the exact sizing path the engine uses.
"""
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trader.config import Settings
from trader.data.broker import AlpacaBroker
from trader.engine.risk import build_bracket


async def main() -> None:
    settings = Settings.load(demo=False)
    broker = AlpacaBroker(settings.api_key, settings.secret_key, settings.paper)
    snap = await broker.account()
    print(f"account: equity=${snap.equity:,.2f} buying_power=${snap.buying_power:,.2f} "
          f"cash=${snap.cash:,.2f} market_open={snap.market_open}")

    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockLatestTradeRequest

    data = StockHistoricalDataClient(settings.api_key, settings.secret_key)
    trade = data.get_stock_latest_trade(StockLatestTradeRequest(symbol_or_symbols="NVDA"))
    price = float(trade["NVDA"].price)
    print(f"NVDA last trade: ${price:,.2f}")

    params = build_bracket(settings, "NVDA", "buy", price, snap.equity)
    if params is None:
        print("build_bracket -> None (size rounds to zero) with REAL equity")
    else:
        print(f"build_bracket -> qty={params.qty} SL=${params.stop_loss:,.2f} "
              f"TP=${params.take_profit:,.2f}")
    params0 = build_bracket(settings, "NVDA", "buy", price, 0.0)
    print(f"with equity=0 -> {params0!r}  (what a dead account poll would produce)")


asyncio.run(main())

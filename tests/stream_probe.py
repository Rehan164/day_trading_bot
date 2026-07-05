"""80-second live probe: are bars and quotes actually flowing from IEX?

Note: Alpaca allows one data-websocket connection per account — if the
trading app is running, this probe is rejected with a connection-limit
error, which itself proves the app's stream is alive.
"""
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv

load_dotenv()

from alpaca.data.enums import DataFeed
from alpaca.data.live import StockDataStream

counts = {"bars": 0, "quotes": 0}


async def on_bar(b):
    counts["bars"] += 1
    print(f"bar: {b.symbol} {b.timestamp} close={b.close}")


async def on_quote(q):
    counts["quotes"] += 1


async def main():
    s = StockDataStream(os.getenv("ALPACA_API_KEY"),
                        os.getenv("ALPACA_SECRET_KEY"), feed=DataFeed.IEX)
    s.subscribe_bars(on_bar, "AAPL", "MSFT", "SPY")
    s.subscribe_quotes(on_quote, "AAPL", "MSFT", "SPY")
    task = asyncio.create_task(s._run_forever())
    for i in range(8):
        await asyncio.sleep(10)
        if task.done():
            exc = task.exception()
            print(f"stream task ended early: {exc!r}")
            return
        print(f"t+{(i + 1) * 10}s quotes={counts['quotes']} bars={counts['bars']}")
    print(f"RESULT bars={counts['bars']} quotes={counts['quotes']}")
    task.cancel()


asyncio.run(main())

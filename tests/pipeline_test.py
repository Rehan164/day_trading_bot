"""Deterministic pipeline test: feeds crafted bars through the engine to
force a MACD bullish cross, then verifies the whole chain — decision
journaled with features, bracket order submitted to the (simulated)
broker, exit fill realizing PnL in the ledger, and metrics reflecting it.

    .venv\\Scripts\\python.exe tests\\pipeline_test.py
"""
from __future__ import annotations

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trader.config import Settings
from trader.engine.core import Engine
from trader.events import BarEvent, EventBus, TradeUpdateEvent


async def main() -> None:
    os.environ["DB_PATH"] = ":memory:"
    settings = Settings.load(demo=True)
    bus = EventBus()
    engine = Engine(settings, bus)
    await engine.ledger.open()
    engine._equity = 100_000.0
    evaluator = asyncio.create_task(engine._evaluate_bars())

    def bar(close: float, volume: float = 50_000) -> BarEvent:
        return BarEvent(symbol="TEST", open=close, high=close * 1.001,
                        low=close * 0.999, close=close, volume=volume)

    # Decline to push MACD histogram negative, then a sharp volume-backed
    # rally to force the bullish cross.
    price = 100.0
    for _ in range(25):
        price *= 0.998
        bus.publish(bar(price))
    for _ in range(6):
        price *= 1.008
        bus.publish(bar(price, volume=120_000))
    await asyncio.sleep(1.0)

    db = engine.ledger._db
    async with db.execute(
        "SELECT action, confidence, rationale, features, taken FROM decisions"
        " WHERE taken = 1"
    ) as cur:
        decisions = await cur.fetchall()
    assert decisions, "no executed buy decision was journaled"
    action, confidence, rationale, features, taken = decisions[0]
    assert action == "buy" and 0 < confidence <= 1 and "MACD" in rationale
    assert '"rsi14"' in features, "feature vector missing from decision row"

    async with db.execute(
        "SELECT symbol, side, qty, entry_price, status FROM trades"
    ) as cur:
        trades = await cur.fetchall()
    assert trades and trades[0][4] == "open", f"expected an open trade, got {trades}"
    qty, entry_price = trades[0][2], trades[0][3]

    # Simulate the take-profit bracket leg filling.
    exit_price = entry_price * 1.02
    bus.publish(TradeUpdateEvent(event="fill", symbol="TEST", side="sell",
                                 qty=qty, price=exit_price, order_id="leg-1"))
    await asyncio.sleep(0.5)

    metrics = await engine.ledger.metrics()
    assert metrics.total_trades == 1 and metrics.wins == 1, metrics
    expected_pnl = (exit_price - entry_price) * qty
    assert abs(metrics.gross_profit - expected_pnl) < 1e-6

    evaluator.cancel()
    await engine.ledger.close()
    print(
        f"PIPELINE OK - buy {qty} @ {entry_price:.2f}, exited @ {exit_price:.2f}, "
        f"realized {expected_pnl:+.2f}, win rate {metrics.win_rate:.0f}%"
    )


if __name__ == "__main__":
    asyncio.run(main())

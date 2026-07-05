"""Learner tests: (1) the model separates winning from losing setups,
(2) state survives serialization, (3) the engine vetoes a setup it has
learned loses, and re-permits after wins retrain it.

    .venv\\Scripts\\python.exe tests\\learner_test.py
"""
from __future__ import annotations

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trader.config import Settings
from trader.engine.core import Engine
from trader.engine.learner import OnlineTradeModel
from trader.events import BarEvent, EventBus, LogEvent, TradeUpdateEvent

# A high-RSI chasing setup vs. a fresh low-RSI breakout.
BAD_SETUP = {"rsi14": 75.0, "macd_hist": 0.02, "macd_bull_cross": 1.0,
             "macd_bear_cross": 0.0, "sma20_dist_pct": 3.0, "volume_ratio": 0.8,
             "atr_pct": 2.5, "ret3_pct": 2.0, "close": 100.0}
GOOD_SETUP = {"rsi14": 45.0, "macd_hist": 0.05, "macd_bull_cross": 1.0,
              "macd_bear_cross": 0.0, "sma20_dist_pct": 0.5, "volume_ratio": 1.8,
              "atr_pct": 1.0, "ret3_pct": 0.5, "close": 100.0}


def jitter(setup: dict, i: int) -> dict:
    return {k: v * (1 + 0.01 * ((i * 7 + hash(k)) % 5 - 2)) for k, v in setup.items()}


def test_model_learns_separation() -> None:
    model = OnlineTradeModel()
    for i in range(40):
        model.learn(jitter(BAD_SETUP, i), "buy", won=False)
        model.learn(jitter(GOOD_SETUP, i), "buy", won=True)
    p_bad = model.predict(BAD_SETUP, "buy")
    p_good = model.predict(GOOD_SETUP, "buy")
    assert p_bad < 0.35, f"bad setup should be penalized, got P(win)={p_bad:.2f}"
    assert p_good > 0.65, f"good setup should be reinforced, got P(win)={p_good:.2f}"

    restored = OnlineTradeModel.from_json(model.to_json())
    assert abs(restored.predict(BAD_SETUP, "buy") - p_bad) < 1e-9
    assert restored.n_updates == model.n_updates
    print(f"model OK - P(win) bad={p_bad:.2f} good={p_good:.2f}, persistence exact")


async def test_engine_veto_and_relearn() -> None:
    os.environ["DB_PATH"] = ":memory:"
    settings = Settings.load(demo=True)
    bus = EventBus()
    engine = Engine(settings, bus)
    log_queue = bus.subscribe()
    await engine.ledger.open()
    engine._equity = 100_000.0
    evaluator = asyncio.create_task(engine._evaluate_bars())

    def bull_cross_bars(symbol: str, base: float = 100.0) -> list[BarEvent]:
        # A fresh symbol per round gives a clean indicator state, but the
        # identical price path yields identical features — and the learner
        # scores features, not symbols.
        bars, price = [], base
        for _ in range(25):
            price *= 0.998
            bars.append(BarEvent(symbol=symbol, open=price, high=price * 1.001,
                                 low=price * 0.999, close=price, volume=50_000))
        for _ in range(6):
            price *= 1.008
            bars.append(BarEvent(symbol=symbol, open=price, high=price * 1.001,
                                 low=price * 0.999, close=price, volume=120_000))
        return bars

    async def drain_logs() -> list[str]:
        msgs = []
        while not log_queue.empty():
            ev = log_queue.get_nowait()
            if isinstance(ev, LogEvent):
                msgs.append(ev.message)
        return msgs

    # Round 1: signal fires, trade opens, then loses via the stop leg.
    for bar in bull_cross_bars("TESTA"):
        bus.publish(bar)
    await asyncio.sleep(0.8)
    db = engine.ledger._db
    async with db.execute("SELECT entry_price FROM trades WHERE status='open'") as cur:
        (entry_price,) = (await cur.fetchone() or (None,))
    assert entry_price is not None, "round 1 should open a trade"

    # Teach the model this setup loses, enough times to arm the gate.
    async with db.execute("SELECT features, action FROM decisions WHERE taken=1") as cur:
        features_json, action = (await cur.fetchall())[0]
    import json
    features = json.loads(features_json)
    bus.publish(TradeUpdateEvent(event="fill", symbol="TESTA", side="sell",
                                 qty=1, price=entry_price * 0.99, order_id="leg-1"))
    await asyncio.sleep(0.5)
    for i in range(settings.learner_min_samples + 5):
        engine.learner.learn(jitter(features, i), action, won=False)
    assert engine.learner.n_updates > settings.learner_min_samples
    p = engine.learner.predict(features, action)
    assert p < settings.min_win_prob, f"setup should now score below gate, got {p:.2f}"
    await drain_logs()

    # Round 2: identical setup on a fresh symbol must now be vetoed.
    for bar in bull_cross_bars("TESTB"):
        bus.publish(bar)
    await asyncio.sleep(0.8)
    logs = await drain_logs()
    assert any("[VETO]" in m for m in logs), f"expected a veto, logs: {logs[-5:]}"
    async with db.execute(
        "SELECT COUNT(*) FROM trades WHERE symbol='TESTB'"
    ) as cur:
        (open_count,) = await cur.fetchone()
    assert open_count == 0, "vetoed setup must not open a trade"
    async with db.execute(
        "SELECT COUNT(*) FROM decisions WHERE taken=0 AND rationale LIKE '%AI veto%'"
    ) as cur:
        (veto_rows,) = await cur.fetchone()
    assert veto_rows >= 1, "veto must be journaled"

    # Retrain with wins: the same setup must trade again (self-correction
    # cuts both ways).
    for i in range(40):
        engine.learner.learn(jitter(features, i), action, won=True)
    assert engine.learner.predict(features, action) > settings.min_win_prob
    for bar in bull_cross_bars("TESTC"):
        bus.publish(bar)
    await asyncio.sleep(0.8)
    async with db.execute(
        "SELECT COUNT(*) FROM trades WHERE symbol='TESTC' AND status='open'"
    ) as cur:
        (open_count,) = await cur.fetchone()
    assert open_count == 1, "re-learned setup should trade again"

    # Model state must have been persisted when the trade closed.
    assert await engine.ledger.load_model() is not None

    evaluator.cancel()
    await engine.ledger.close()
    print("engine OK - loss->veto->journal, wins->re-permit, state persisted")


if __name__ == "__main__":
    test_model_learns_separation()
    asyncio.run(test_engine_veto_and_relearn())
    print("LEARNER OK")

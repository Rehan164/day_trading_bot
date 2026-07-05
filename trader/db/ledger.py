"""SQLite trade ledger — the memory the self-correction loop learns from.

Every decision (including passes) is recorded with the full feature vector
present at evaluation time; every trade is linked back to its decision.
Phase 2's online learner trains on exactly these rows, so the schema is
the contract: features are stored as JSON keyed by indicator name.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import aiosqlite

from ..events import MetricsEvent

_SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          TEXT NOT NULL,
    symbol      TEXT NOT NULL,
    action      TEXT NOT NULL,          -- buy | sell | pass
    confidence  REAL NOT NULL,
    rationale   TEXT NOT NULL,
    features    TEXT NOT NULL,          -- JSON feature vector at decision time
    taken       INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS trades (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    decision_id INTEGER REFERENCES decisions(id),
    order_id    TEXT,
    symbol      TEXT NOT NULL,
    side        TEXT NOT NULL,
    qty         REAL NOT NULL,
    entry_price REAL,
    exit_price  REAL,
    entry_ts    TEXT,
    exit_ts     TEXT,
    pnl         REAL,
    status      TEXT NOT NULL DEFAULT 'open'   -- open | closed | canceled
);
CREATE INDEX IF NOT EXISTS idx_trades_status ON trades(status);
CREATE INDEX IF NOT EXISTS idx_decisions_symbol ON decisions(symbol, ts);
CREATE TABLE IF NOT EXISTS model_state (
    id          INTEGER PRIMARY KEY CHECK (id = 1),
    state       TEXT NOT NULL,          -- serialized OnlineTradeModel
    updated_ts  TEXT NOT NULL
);
"""


@dataclass(slots=True)
class ClosedTradeContext:
    """What the learner needs when a trade closes: the exact features and
    action journaled at entry, and the realized outcome.
    """

    trade_id: int
    symbol: str
    action: str
    features: dict[str, Any]
    pnl: float


class Ledger:
    def __init__(self, db_path: str) -> None:
        self._path = db_path
        self._db: aiosqlite.Connection | None = None

    async def open(self) -> None:
        self._db = await aiosqlite.connect(self._path)
        await self._db.executescript(_SCHEMA)
        await self._db.commit()

    async def close(self) -> None:
        if self._db:
            await self._db.close()
            self._db = None

    async def record_decision(
        self,
        ts: str,
        symbol: str,
        action: str,
        confidence: float,
        rationale: str,
        features: dict[str, Any],
        taken: bool,
    ) -> int:
        assert self._db is not None
        cur = await self._db.execute(
            "INSERT INTO decisions (ts, symbol, action, confidence, rationale, features, taken)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (ts, symbol, action, confidence, rationale, json.dumps(features), int(taken)),
        )
        await self._db.commit()
        return cur.lastrowid or 0

    async def record_entry(
        self, decision_id: int, order_id: str, symbol: str, side: str,
        qty: float, entry_price: float, entry_ts: str,
    ) -> int:
        assert self._db is not None
        cur = await self._db.execute(
            "INSERT INTO trades (decision_id, order_id, symbol, side, qty,"
            " entry_price, entry_ts) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (decision_id, order_id, symbol, side, qty, entry_price, entry_ts),
        )
        await self._db.commit()
        return cur.lastrowid or 0

    async def apply_fill(
        self, symbol: str, fill_side: str, price: float, ts: str
    ) -> list[ClosedTradeContext]:
        """Reconcile a fill against the open trade for a symbol.

        A fill on the same side as the open trade is the entry executing —
        refine the recorded entry price to the actual fill. A fill on the
        opposite side is a bracket leg (stop or target) closing the round
        trip — realize the PnL and return the closed trades' decision
        context so the learner can train on the outcome.
        """
        assert self._db is not None
        await self._db.execute(
            "UPDATE trades SET entry_price = ? WHERE symbol = ? AND side = ?"
            " AND status = 'open'",
            (price, symbol, fill_side),
        )
        async with self._db.execute(
            """
            SELECT t.id, t.side, t.qty, t.entry_price, d.features
            FROM trades t LEFT JOIN decisions d ON t.decision_id = d.id
            WHERE t.symbol = ? AND t.side != ? AND t.status = 'open'
            """,
            (symbol, fill_side),
        ) as cur:
            closing = await cur.fetchall()
        await self._db.execute(
            """
            UPDATE trades SET
                exit_price = ?,
                exit_ts = ?,
                status = 'closed',
                pnl = CASE WHEN side = 'buy'
                           THEN (? - entry_price) * qty
                           ELSE (entry_price - ?) * qty END
            WHERE symbol = ? AND side != ? AND status = 'open'
            """,
            (price, ts, price, price, symbol, fill_side),
        )
        await self._db.commit()
        contexts: list[ClosedTradeContext] = []
        for trade_id, side, qty, entry_price, features_json in closing:
            if entry_price is None or not features_json:
                continue
            pnl = (price - entry_price) * qty if side == "buy" else (entry_price - price) * qty
            contexts.append(
                ClosedTradeContext(
                    trade_id=trade_id, symbol=symbol, action=side,
                    features=json.loads(features_json), pnl=pnl,
                )
            )
        return contexts

    # ---------------------------------------------------------- model state

    async def save_model(self, state_json: str, ts: str) -> None:
        assert self._db is not None
        await self._db.execute(
            "INSERT INTO model_state (id, state, updated_ts) VALUES (1, ?, ?)"
            " ON CONFLICT(id) DO UPDATE SET state = excluded.state,"
            " updated_ts = excluded.updated_ts",
            (state_json, ts),
        )
        await self._db.commit()

    async def load_model(self) -> str | None:
        assert self._db is not None
        async with self._db.execute("SELECT state FROM model_state WHERE id = 1") as cur:
            row = await cur.fetchone()
        return row[0] if row else None

    async def closed_trades_for_training(self) -> list[ClosedTradeContext]:
        """Chronological (features, action, outcome) history for warm-starting
        the model when no persisted state exists.
        """
        assert self._db is not None
        async with self._db.execute(
            """
            SELECT t.id, t.symbol, t.side, d.features, t.pnl
            FROM trades t JOIN decisions d ON t.decision_id = d.id
            WHERE t.status = 'closed' AND t.pnl IS NOT NULL
            ORDER BY t.exit_ts
            """
        ) as cur:
            rows = await cur.fetchall()
        return [
            ClosedTradeContext(
                trade_id=r[0], symbol=r[1], action=r[2],
                features=json.loads(r[3]), pnl=r[4],
            )
            for r in rows
        ]

    async def metrics(self) -> MetricsEvent:
        assert self._db is not None
        async with self._db.execute(
            "SELECT pnl FROM trades WHERE status = 'closed' AND pnl IS NOT NULL"
            " ORDER BY exit_ts"
        ) as cur:
            pnls = [row[0] for row in await cur.fetchall()]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]
        gross_profit = sum(wins)
        gross_loss = abs(sum(losses))
        recent = pnls[-20:]
        return MetricsEvent(
            total_trades=len(pnls),
            wins=len(wins),
            losses=len(losses),
            win_rate=(len(wins) / len(pnls) * 100) if pnls else 0.0,
            profit_factor=(gross_profit / gross_loss) if gross_loss else 0.0,
            gross_profit=gross_profit,
            gross_loss=gross_loss,
            recent_win_rate=(
                sum(1 for p in recent if p > 0) / len(recent) * 100 if recent else 0.0
            ),
        )

"""Risk management: position sizing, bracket construction, and the daily
drawdown circuit breaker. These rules run before and independently of any
strategy signal — the strategy proposes, risk disposes.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..config import Settings
from ..data.broker import BracketParams


@dataclass(slots=True)
class CircuitBreakerResult:
    tripped: bool
    drawdown_pct: float


class CircuitBreaker:
    """Trips when equity falls more than max_daily_drawdown_pct below the
    day's starting equity. Once tripped it stays tripped for the session —
    the engine liquidates everything and halts entries.
    """

    def __init__(self, max_daily_drawdown_pct: float) -> None:
        self._limit = max_daily_drawdown_pct
        self.tripped = False

    def check(self, equity: float, day_start_equity: float) -> CircuitBreakerResult:
        if day_start_equity <= 0:
            return CircuitBreakerResult(self.tripped, 0.0)
        drawdown_pct = max(0.0, (day_start_equity - equity) / day_start_equity * 100)
        if drawdown_pct >= self._limit:
            self.tripped = True
        return CircuitBreakerResult(self.tripped, drawdown_pct)


def build_bracket(
    settings: Settings, symbol: str, side: str, price: float, equity: float
) -> BracketParams | None:
    """Size the position so a stop-out loses ~risk_per_trade_pct of equity,
    then attach the hard stop and target. Returns None if the sized
    quantity rounds to zero.
    """
    stop_frac = settings.stop_loss_pct / 100
    target_frac = settings.take_profit_pct / 100
    risk_dollars = equity * settings.risk_per_trade_pct / 100
    stop_distance = price * stop_frac
    qty = int(risk_dollars / stop_distance) if stop_distance > 0 else 0
    if qty < 1:
        return None
    if side == "buy":
        stop_loss = price * (1 - stop_frac)
        take_profit = price * (1 + target_frac)
    else:
        stop_loss = price * (1 + stop_frac)
        take_profit = price * (1 - target_frac)
    return BracketParams(
        symbol=symbol, qty=qty, side=side,
        stop_loss=stop_loss, take_profit=take_profit,
    )

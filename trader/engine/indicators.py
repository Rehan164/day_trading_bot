"""Streaming technical indicators, updated incrementally per bar.

Each symbol gets an IndicatorState; snapshot() returns the feature vector
that feeds both the strategy and the ledger (so what the model learned
from is exactly what it saw).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


class Ema:
    def __init__(self, period: int) -> None:
        self._alpha = 2 / (period + 1)
        self.value: float | None = None

    def update(self, x: float) -> float:
        self.value = x if self.value is None else x * self._alpha + self.value * (1 - self._alpha)
        return self.value


@dataclass
class IndicatorState:
    closes: deque[float] = field(default_factory=lambda: deque(maxlen=50))
    volumes: deque[float] = field(default_factory=lambda: deque(maxlen=50))
    ema_fast: Ema = field(default_factory=lambda: Ema(12))
    ema_slow: Ema = field(default_factory=lambda: Ema(26))
    macd_signal: Ema = field(default_factory=lambda: Ema(9))
    prev_macd_hist: float | None = None
    macd_hist: float | None = None
    _gain_ema: Ema = field(default_factory=lambda: Ema(14))
    _loss_ema: Ema = field(default_factory=lambda: Ema(14))
    _atr_ema: Ema = field(default_factory=lambda: Ema(14))

    def update(self, close: float, volume: float,
               high: float | None = None, low: float | None = None) -> None:
        if self.closes:
            prev = self.closes[-1]
            change = close - prev
            self._gain_ema.update(max(change, 0.0))
            self._loss_ema.update(max(-change, 0.0))
            if high is not None and low is not None:
                true_range = max(high - low, abs(high - prev), abs(low - prev))
                self._atr_ema.update(true_range)
        self.closes.append(close)
        self.volumes.append(volume)
        fast = self.ema_fast.update(close)
        slow = self.ema_slow.update(close)
        macd = fast - slow
        signal = self.macd_signal.update(macd)
        self.prev_macd_hist = self.macd_hist
        self.macd_hist = macd - signal

    @property
    def ready(self) -> bool:
        return len(self.closes) >= 15

    @property
    def rsi(self) -> float:
        loss = self._loss_ema.value
        gain = self._gain_ema.value or 0.0
        if not loss:
            return 100.0 if gain else 50.0
        rs = gain / loss
        return 100 - 100 / (1 + rs)

    @property
    def sma20(self) -> float:
        window = list(self.closes)[-20:]
        return sum(window) / len(window) if window else 0.0

    @property
    def volume_ratio(self) -> float:
        """Last bar's volume relative to the rolling average."""
        if len(self.volumes) < 2:
            return 1.0
        avg = sum(self.volumes) / len(self.volumes)
        return self.volumes[-1] / avg if avg else 1.0

    @property
    def macd_bull_cross(self) -> bool:
        return (
            self.prev_macd_hist is not None
            and self.macd_hist is not None
            and self.prev_macd_hist <= 0 < self.macd_hist
        )

    @property
    def macd_bear_cross(self) -> bool:
        return (
            self.prev_macd_hist is not None
            and self.macd_hist is not None
            and self.prev_macd_hist >= 0 > self.macd_hist
        )

    @property
    def atr_pct(self) -> float:
        """Average true range as a % of price — the volatility regime."""
        atr = self._atr_ema.value
        close = self.closes[-1] if self.closes else 0.0
        return (atr / close * 100) if atr and close else 0.0

    @property
    def ret3_pct(self) -> float:
        """3-bar return — short-term momentum context for the entry."""
        if len(self.closes) < 4:
            return 0.0
        return (self.closes[-1] / self.closes[-4] - 1) * 100

    def snapshot(self, close: float) -> dict[str, float]:
        return {
            "close": round(close, 4),
            "rsi14": round(self.rsi, 2),
            "macd_hist": round(self.macd_hist or 0.0, 5),
            "macd_bull_cross": float(self.macd_bull_cross),
            "macd_bear_cross": float(self.macd_bear_cross),
            "sma20_dist_pct": round((close / self.sma20 - 1) * 100, 3) if self.sma20 else 0.0,
            "volume_ratio": round(self.volume_ratio, 3),
            "atr_pct": round(self.atr_pct, 4),
            "ret3_pct": round(self.ret3_pct, 4),
        }


class IndicatorEngine:
    def __init__(self) -> None:
        self._states: dict[str, IndicatorState] = {}

    def update(self, symbol: str, close: float, volume: float,
               high: float | None = None, low: float | None = None) -> IndicatorState:
        state = self._states.setdefault(symbol, IndicatorState())
        state.update(close, volume, high, low)
        return state

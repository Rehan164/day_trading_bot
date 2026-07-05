"""Strategy interface and the phase-1 baseline.

The engine calls `Strategy.evaluate(symbol, features)` on every closed bar
and gets back a Decision (or None to pass). Phase 2 replaces the baseline
with the adaptive learner: an online model trained on the ledger's
decision/trade history that shifts these thresholds per-regime, penalizing
state-action pairs that lost and reinforcing ones that won. The interface
stays identical, which is why features arrive as a flat dict — the same
vector is logged to the ledger and consumed by the learner.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(slots=True)
class Decision:
    action: str  # "buy" | "sell"
    confidence: float  # 0..1
    rationale: str


class Strategy(Protocol):
    def evaluate(self, symbol: str, features: dict[str, float]) -> Decision | None: ...


class BaselineMomentumStrategy:
    """MACD-cross momentum with RSI and volume confirmation. Deliberately
    simple: it exists to exercise the full evaluate→size→bracket→ledger
    pipeline while the learning loop is built.
    """

    def evaluate(self, symbol: str, features: dict[str, float]) -> Decision | None:
        rsi = features["rsi14"]
        vol_ratio = features["volume_ratio"]

        if features["macd_bull_cross"] and rsi < 68:
            confidence = 0.55
            reasons = ["MACD bullish cross"]
            if rsi < 55:
                confidence += 0.10
                reasons.append(f"RSI {rsi:.0f} not overbought")
            if vol_ratio > 1.3:
                confidence += 0.15
                reasons.append(f"volume {vol_ratio:.1f}x average")
            if features["sma20_dist_pct"] > 0:
                confidence += 0.05
                reasons.append("price above SMA20")
            return Decision("buy", min(confidence, 0.95), " + ".join(reasons))

        if features["macd_bear_cross"] and rsi > 32:
            confidence = 0.55
            reasons = ["MACD bearish cross"]
            if rsi > 45:
                confidence += 0.10
                reasons.append(f"RSI {rsi:.0f} rolling over")
            if vol_ratio > 1.3:
                confidence += 0.15
                reasons.append(f"volume {vol_ratio:.1f}x average")
            return Decision("sell", min(confidence, 0.95), " + ".join(reasons))

        return None

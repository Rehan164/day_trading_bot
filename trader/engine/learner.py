"""The self-correction loop: an online (incremental SGD) logistic-regression
model that estimates P(win) for a proposed state-action pair.

Data flow, end to end:
  bars → IndicatorEngine.snapshot() → feature vector (dict)
       → BaselineMomentumStrategy proposes an entry (candidate generation)
       → this model scores the (features, action) pair; low P(win) → veto
       → the exact vector is journaled with the decision in the ledger
  trade closes (bracket leg fills) → its journaled features are fetched
       → learn(features, action, won): SGD step that penalizes losing
         state-action pairs and reinforces winning ones
       → weights persist to SQLite, so the model resumes where it left off.

Features are standardized online (Welford running mean/variance) so SGD
stays stable as market scale shifts — this is also what lets the model
adapt to regime change: recent gradients continuously move the weights.
"""
from __future__ import annotations

import json
import math


class _RunningStats:
    """Welford's online mean/variance for one feature."""

    __slots__ = ("n", "mean", "m2")

    def __init__(self, n: int = 0, mean: float = 0.0, m2: float = 0.0) -> None:
        self.n = n
        self.mean = mean
        self.m2 = m2

    def update(self, x: float) -> None:
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (x - self.mean)

    def norm(self, x: float) -> float:
        if self.n < 2:
            return 0.0
        std = math.sqrt(self.m2 / (self.n - 1))
        return (x - self.mean) / std if std > 1e-9 else 0.0


def _sigmoid(z: float) -> float:
    if z < -35:
        return 0.0
    if z > 35:
        return 1.0
    return 1.0 / (1.0 + math.exp(-z))


class OnlineTradeModel:
    """Incremental logistic regression over the decision feature vector,
    plus the action as a feature — so a setup can be learned as good for
    longs but bad for shorts (state-action, not just state).
    """

    def __init__(self, lr: float = 0.08, l2: float = 1e-3) -> None:
        self._lr = lr
        self._l2 = l2
        self.weights: dict[str, float] = {}
        self.bias = 0.0
        self.stats: dict[str, _RunningStats] = {}
        self.n_updates = 0

    # ------------------------------------------------------------ scoring

    @staticmethod
    def _vector(features: dict[str, float], action: str) -> dict[str, float]:
        x = {k: float(v) for k, v in features.items()}
        x["action_buy"] = 1.0 if action == "buy" else 0.0
        return x

    def _z(self, x: dict[str, float]) -> float:
        z = self.bias
        for k, v in x.items():
            stats = self.stats.get(k)
            if stats is not None:
                z += self.weights.get(k, 0.0) * stats.norm(v)
        return z

    def predict(self, features: dict[str, float], action: str) -> float:
        """P(win) for taking `action` in the current market state."""
        return _sigmoid(self._z(self._vector(features, action)))

    # ------------------------------------------------------------ learning

    def learn(self, features: dict[str, float], action: str, won: bool) -> None:
        """One SGD step. A loss (won=False) pushes P(win) for this
        state-action pair down; a win pushes it up.
        """
        x = self._vector(features, action)
        for k, v in x.items():
            self.stats.setdefault(k, _RunningStats()).update(v)
        gradient = _sigmoid(self._z(x)) - (1.0 if won else 0.0)
        for k, v in x.items():
            xn = self.stats[k].norm(v)
            w = self.weights.get(k, 0.0)
            self.weights[k] = w - self._lr * (gradient * xn + self._l2 * w)
        self.bias -= self._lr * gradient
        self.n_updates += 1

    # ------------------------------------------------------------ persistence

    def to_json(self) -> str:
        return json.dumps(
            {
                "weights": self.weights,
                "bias": self.bias,
                "n_updates": self.n_updates,
                "stats": {
                    k: [s.n, s.mean, s.m2] for k, s in self.stats.items()
                },
            }
        )

    @classmethod
    def from_json(cls, raw: str) -> "OnlineTradeModel":
        data = json.loads(raw)
        model = cls()
        model.weights = {k: float(v) for k, v in data["weights"].items()}
        model.bias = float(data["bias"])
        model.n_updates = int(data["n_updates"])
        model.stats = {
            k: _RunningStats(int(n), float(mean), float(m2))
            for k, (n, mean, m2) in data["stats"].items()
        }
        return model

    def top_drivers(self, features: dict[str, float], action: str, k: int = 2) -> str:
        """Human-readable strongest weight contributions, for the feed."""
        x = self._vector(features, action)
        contributions = []
        for name, v in x.items():
            stats = self.stats.get(name)
            if stats is None:
                continue
            c = self.weights.get(name, 0.0) * stats.norm(v)
            if abs(c) > 1e-6:
                contributions.append((abs(c), name, c))
        contributions.sort(reverse=True)
        parts = [f"{name} {'+' if c > 0 else '-'}" for _, name, c in contributions[:k]]
        return ", ".join(parts) if parts else "no dominant driver yet"

"""A budgeted black-box prediction API."""
from __future__ import annotations

import numpy as np

from .models import Classifier

__all__ = ["QueryBudgetExceeded", "PredictionAPI"]


class QueryBudgetExceeded(RuntimeError):
    """Raised when a client asks for more predictions than it is allowed."""


class PredictionAPI:
    """Serve labels and probabilities from a victim through an optional defense."""

    def __init__(self, victim: Classifier, defense=None, *, budget: int = 500) -> None:
        if budget < 0:
            raise ValueError("budget must be non-negative")
        self._victim = victim
        self._defense = defense
        self.budget = int(budget)
        self._queries: list[np.ndarray] = []

    @property
    def used(self) -> int:
        return sum(len(batch) for batch in self._queries)

    @property
    def remaining(self) -> int:
        return self.budget - self.used

    def query(self, images: np.ndarray) -> dict:
        images = np.asarray(images, dtype=np.float32)
        if images.ndim != 3:
            raise ValueError("query images must have shape (N, H, W)")
        if len(images) > self.remaining:
            raise QueryBudgetExceeded(f"requested {len(images)} predictions, {self.remaining} left of {self.budget}")
        self._queries.append(images.copy())
        clean = np.asarray(self._victim.predict_proba(images), dtype=np.float64)
        served = clean if self._defense is None else self._defense.apply(clean, images)
        served = np.asarray(served, dtype=np.float64)
        return {"labels": served.argmax(1).astype(np.int64), "probabilities": served.astype(np.float32)}

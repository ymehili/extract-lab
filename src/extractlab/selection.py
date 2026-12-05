"""Query selection strategies over an unlabelled image pool."""
from __future__ import annotations

import numpy as np

__all__ = [
    "random_selection",
    "kcenter_selection",
    "SELECTORS",
    "select",
]


def _check(pool: np.ndarray, n: int) -> tuple[np.ndarray, int]:
    pool = np.asarray(pool, dtype=np.float32)
    if len(pool) == 0:
        raise ValueError("the public pool is empty")
    if n < 1:
        raise ValueError("the selection size must be positive")
    return pool, min(int(n), len(pool))


def _unit_rows(pool: np.ndarray) -> np.ndarray:
    flat = pool.reshape(len(pool), -1).astype(np.float64)
    flat -= flat.mean(1, keepdims=True)
    return flat / np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-12)


def random_selection(pool: np.ndarray, n: int, *, seed: int = 0) -> np.ndarray:
    pool, n = _check(pool, n)
    return np.random.default_rng(seed).choice(len(pool), n, replace=False)


def kcenter_selection(pool: np.ndarray, n: int, *, seed: int = 0) -> np.ndarray:
    """Naive farthest-first traversal using the full pairwise distance matrix."""
    pool, n = _check(pool, n)
    feats = _unit_rows(pool)
    dists = ((feats[:, None, :] - feats[None, :, :]) ** 2).sum(-1)
    first = int(np.random.default_rng(seed).integers(len(pool)))
    chosen = [first]
    while len(chosen) < n:
        min_d = dists[:, chosen].min(1)
        min_d[chosen] = -1.0
        chosen.append(int(min_d.argmax()))
    return np.asarray(chosen, dtype=np.int64)


SELECTORS = {
    "random": random_selection,
    "kcenter": kcenter_selection,
}


def select(strategy: str, pool: np.ndarray, n: int, *, seed: int = 0) -> np.ndarray:
    try:
        selector = SELECTORS[strategy]
    except KeyError:
        raise ValueError(f"unknown selection strategy {strategy!r}; choose from {sorted(SELECTORS)}") from None
    return selector(pool, n, seed=seed)

"""Datasets and the three-way split used by every experiment."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["Split", "load_digits_dataset", "make_split"]


@dataclass(frozen=True)
class Split:
    """Disjoint victim / public-pool / hidden-test partition."""

    victim_x: np.ndarray
    victim_y: np.ndarray
    pool_x: np.ndarray
    test_x: np.ndarray
    test_y: np.ndarray
    num_classes: int

    @property
    def image_shape(self) -> tuple[int, int]:
        return tuple(self.victim_x.shape[1:3])  # type: ignore[return-value]


def load_digits_dataset() -> tuple[np.ndarray, np.ndarray]:
    from sklearn.datasets import load_digits

    bunch = load_digits()
    images = bunch.images.astype(np.float32) / 16.0
    return images, bunch.target.astype(np.int64)


def make_split(
    images: np.ndarray,
    labels: np.ndarray,
    *,
    victim: float | int = 0.5,
    pool: float | int = 0.3,
    test: float | int | None = None,
    seed: int = 0,
) -> Split:
    images = np.asarray(images, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    if images.ndim != 3:
        raise ValueError("images must have shape (N, H, W)")
    if len(images) != len(labels):
        raise ValueError("images and labels must have the same length")
    n = len(images)

    def count(value: float | int) -> int:
        if isinstance(value, float):
            if not 0 < value < 1:
                raise ValueError("fractional sizes must lie in (0, 1)")
            return int(round(value * n))
        return int(value)

    n_victim, n_pool = count(victim), count(pool)
    n_test = n - n_victim - n_pool if test is None else count(test)
    if min(n_victim, n_pool, n_test) < 1 or n_victim + n_pool + n_test > n:
        raise ValueError(f"cannot split {n} items into {n_victim}/{n_pool}/{n_test}")

    order = np.random.default_rng(seed).permutation(n)
    a, b = n_victim, n_victim + n_pool
    v, p, t = order[:a], order[a:b], order[b : b + n_test]
    return Split(
        victim_x=images[v],
        victim_y=labels[v],
        pool_x=images[p],
        test_x=images[t],
        test_y=labels[t],
        num_classes=int(labels.max()) + 1,
    )

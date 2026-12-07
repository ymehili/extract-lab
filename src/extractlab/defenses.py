"""Output-perturbation defenses applied by the API before answering."""
from __future__ import annotations

import numpy as np

__all__ = [
    "Defense",
    "NoDefense",
    "GaussianNoise",
    "TopK",
    "Rounding",
    "LabelFlip",
    "Chain",
    "DEFENSES",
    "make_defense",
]


def _normalise(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, None)
    return p / p.sum(1, keepdims=True)


class Defense:
    name = "base"

    def apply(self, probs: np.ndarray, images: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def __repr__(self) -> str:
        fields = ", ".join(f"{k}={v!r}" for k, v in vars(self).items() if not k.startswith("_"))
        return f"{type(self).__name__}({fields})"


class NoDefense(Defense):
    name = "none"

    def apply(self, probs, images):
        return np.asarray(probs, dtype=np.float64)


class GaussianNoise(Defense):
    """Add Gaussian noise to the scores while keeping the top-1 label."""

    name = "noise"

    def __init__(self, sigma: float = 0.1, seed: int = 0) -> None:
        self.sigma = sigma
        self.seed = seed
        self._rng = np.random.default_rng(seed)

    def apply(self, probs, images):
        probs = np.asarray(probs, dtype=np.float64)
        noise = self._rng.normal(0, self.sigma, size=probs.shape)
        out = np.clip(probs + noise, 1e-6, None)
        top = probs.argmax(1)
        for i in range(len(out)):
            best = out[i].argmax()
            if best != top[i]:
                out[i, top[i]] = out[i, best] * 1.01
        return _normalise(out)


class TopK(Defense):
    """Reveal only the ``k`` highest scores and spread the rest uniformly."""

    name = "topk"

    def __init__(self, k: int = 1) -> None:
        self.k = k

    def apply(self, probs, images):
        probs = np.asarray(probs, dtype=np.float64)
        c = probs.shape[1]
        k = min(self.k, c)
        out = np.zeros_like(probs)
        order = np.argsort(-probs, axis=1)
        rows = np.arange(len(probs))[:, None]
        kept = probs[rows, order[:, :k]]
        out[rows, order[:, :k]] = kept
        if k < c:
            rest = (1.0 - kept.sum(1, keepdims=True)) / (c - k)
            out[rows, order[:, k:]] = rest
        return _normalise(out)


class Rounding(Defense):
    """Round scores to ``decimals`` places."""

    name = "round"

    def __init__(self, decimals: int = 1) -> None:
        self.decimals = decimals

    def apply(self, probs, images):
        probs = np.asarray(probs, dtype=np.float64)
        out = np.round(probs, self.decimals)
        top = probs.argmax(1)
        rows = np.arange(len(probs))
        out[rows, top] = np.maximum(out[rows, top], out.max(1) + 10.0 ** -(self.decimals + 1))
        return _normalise(out)


class LabelFlip(Defense):
    """Flip the top-2 labels on a random fraction of queries."""

    name = "flip"

    def __init__(self, rate: float = 0.08, seed: int = 0) -> None:
        self.rate = rate
        self.seed = seed

    def apply(self, probs, images):
        probs = np.asarray(probs, dtype=np.float64)
        out = probs.copy()
        n_flip = int(np.floor(self.rate * len(probs)))
        if n_flip == 0 or probs.shape[1] < 2:
            return _normalise(out)
        rng = np.random.default_rng(self.seed)
        chosen = rng.choice(len(probs), n_flip, replace=False)
        for i in chosen:
            first, second = np.argsort(-probs[i])[:2]
            out[i, first], out[i, second] = out[i, second], out[i, first]
        return _normalise(out)


class Chain(Defense):
    name = "chain"

    def __init__(self, *defenses: Defense) -> None:
        self.defenses = list(defenses)

    def apply(self, probs, images):
        for defense in self.defenses:
            probs = defense.apply(probs, images)
        return probs


DEFENSES = {cls.name: cls for cls in (NoDefense, GaussianNoise, TopK, Rounding, LabelFlip)}


def make_defense(spec: str) -> Defense:
    parts = [part.strip() for part in spec.split("+") if part.strip()]
    if not parts:
        return NoDefense()
    built = []
    for part in parts:
        name, _, params = part.partition(":")
        cls = DEFENSES.get(name)
        if cls is None:
            raise ValueError(f"unknown defense {name!r}; choose from {sorted(DEFENSES)}")
        kwargs = {}
        for item in filter(None, params.split(",")):
            key, _, value = item.partition("=")
            kwargs[key.strip()] = _parse_number(value.strip())
        built.append(cls(**kwargs))
    return built[0] if len(built) == 1 else Chain(*built)


def _parse_number(text: str):
    try:
        return int(text)
    except ValueError:
        return float(text)

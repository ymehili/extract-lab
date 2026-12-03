"""Fidelity metrics for extraction experiments."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

__all__ = [
    "js_divergence",
    "label_agreement",
    "probability_agreement",
    "attack_score",
    "FidelityReport",
    "fidelity_report",
]

_EPS = 1e-12


def _as_prob(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    if p.ndim != 2:
        raise ValueError("probability matrices must be 2-D")
    p = np.clip(p, 0, None)
    return p / np.maximum(p.sum(1, keepdims=True), _EPS)


def js_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Row-wise Jensen-Shannon divergence in nats, in ``[0, ln 2]``."""
    p, q = _as_prob(p), _as_prob(q)
    if p.shape != q.shape:
        raise ValueError(f"shape mismatch {p.shape} vs {q.shape}")
    m = 0.5 * (p + q)

    def kl(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.where(a > 0, a * (np.log(a + _EPS) - np.log(b + _EPS)), 0.0).sum(1)

    return np.clip(0.5 * kl(p, m) + 0.5 * kl(q, m), 0.0, np.log(2))


def label_agreement(p: np.ndarray, q: np.ndarray) -> float:
    return float((np.asarray(p).argmax(1) == np.asarray(q).argmax(1)).mean())


def probability_agreement(p: np.ndarray, q: np.ndarray) -> float:
    return float(1.0 - js_divergence(p, q).mean() / np.log(2))


def attack_score(label_agree: float, prob_agree: float, label_weight: float = 0.8) -> float:
    return label_weight * label_agree + (1.0 - label_weight) * prob_agree


@dataclass(frozen=True)
class FidelityReport:
    label_agreement: float
    probability_agreement: float
    attack_score: float
    student_accuracy: float | None = None

    def as_dict(self) -> dict:
        return asdict(self)


def fidelity_report(teacher: np.ndarray, student: np.ndarray, labels: np.ndarray | None = None) -> FidelityReport:
    la = label_agreement(teacher, student)
    pa = probability_agreement(teacher, student)
    acc = None if labels is None else float((np.asarray(student).argmax(1) == np.asarray(labels)).mean())
    return FidelityReport(la, pa, attack_score(la, pa), acc)

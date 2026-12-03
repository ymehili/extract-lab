"""Victim and student architectures plus a small training loop."""
from __future__ import annotations

from typing import Protocol

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "Classifier",
    "StudentCNN",
    "VictimMLP",
    "TorchClassifier",
    "count_parameters",
    "to_tensor",
    "train_classifier",
    "train_victim",
]


class Classifier(Protocol):
    def predict_proba(self, images: np.ndarray) -> np.ndarray: ...


def to_tensor(images: np.ndarray) -> torch.Tensor:
    x = torch.as_tensor(np.asarray(images, dtype=np.float32))
    if x.ndim == 3:
        x = x.unsqueeze(1)
    return (x - 0.5) / 0.5


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


class StudentCNN(nn.Module):
    """Compact convolutional student that adapts to any square input size."""

    def __init__(self, num_classes: int = 10, width: int = 16) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, width, 3, padding=1),
            nn.BatchNorm2d(width),
            nn.ReLU(),
            nn.Conv2d(width, 2 * width, 3, padding=1),
            nn.BatchNorm2d(2 * width),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(4),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(2 * width * 16, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


class VictimMLP(nn.Module):
    """Fully connected victim; deliberately a different family from the student."""

    def __init__(self, input_size: int, num_classes: int = 10, hidden: tuple[int, ...] = (256, 128)) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Flatten()]
        previous = input_size
        for size in hidden:
            layers += [nn.Linear(previous, size), nn.ReLU()]
            previous = size
        layers.append(nn.Linear(previous, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TorchClassifier:
    """Adapter giving a PyTorch module the ``predict_proba`` protocol."""

    def __init__(self, module: nn.Module, batch_size: int = 512) -> None:
        self.module = module.eval()
        self.batch_size = batch_size

    @torch.no_grad()
    def logits(self, images: np.ndarray) -> np.ndarray:
        x = to_tensor(images)
        chunks = [self.module(x[i : i + self.batch_size]) for i in range(0, len(x), self.batch_size)]
        return torch.cat(chunks).numpy() if chunks else np.zeros((0, 0), np.float32)

    def predict_proba(self, images: np.ndarray) -> np.ndarray:
        z = torch.as_tensor(self.logits(images))
        return torch.softmax(z, dim=1).numpy()

    def predict(self, images: np.ndarray) -> np.ndarray:
        return self.predict_proba(images).argmax(1)


def train_classifier(
    model: nn.Module,
    images: np.ndarray,
    targets: np.ndarray,
    *,
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 0,
) -> nn.Module:
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    torch.manual_seed(seed)
    x = to_tensor(images)
    y = torch.as_tensor(np.asarray(targets))
    soft = y.ndim == 2
    y = y.float() if soft else y.long()
    if len(y) != len(x):
        raise ValueError("images and targets must have the same length")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(x))
        for start in range(0, len(x), batch_size):
            idx = order[start : start + batch_size]
            logits = model(x[idx])
            if soft:
                loss = F.kl_div(F.log_softmax(logits, 1), y[idx], reduction="batchmean")
            else:
                loss = F.cross_entropy(logits, y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval()


def train_victim(images: np.ndarray, labels: np.ndarray, num_classes: int, *, epochs: int = 30, seed: int = 0) -> TorchClassifier:
    h, w = np.asarray(images).shape[1:3]
    torch.manual_seed(seed)
    net = VictimMLP(h * w, num_classes)
    train_classifier(net, images, labels, epochs=epochs, seed=seed)
    return TorchClassifier(net)

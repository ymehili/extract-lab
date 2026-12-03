import numpy as np
import pytest

from extractlab.data import load_digits_dataset, make_split
from extractlab.models import train_victim


@pytest.fixture(scope="session")
def split():
    x, y = load_digits_dataset()
    return make_split(x, y, seed=0)


@pytest.fixture(scope="session")
def victim(split):
    return train_victim(split.victim_x, split.victim_y, split.num_classes, epochs=15, seed=0)


@pytest.fixture
def probs():
    rng = np.random.default_rng(0)
    return rng.dirichlet(np.ones(10) * 0.5, size=200)


@pytest.fixture
def images():
    return np.random.default_rng(1).random((200, 8, 8)).astype(np.float32)

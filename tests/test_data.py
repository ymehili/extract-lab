import numpy as np
import pytest

from extractlab.data import make_split


def test_split_is_disjoint_and_sized():
    x = np.arange(100 * 4, dtype=np.float32).reshape(100, 2, 2)
    y = np.arange(100) % 5
    split = make_split(x, y, victim=50, pool=30, seed=1)
    seen = np.concatenate([split.victim_x, split.pool_x, split.test_x]).reshape(100, -1)[:, 0]
    assert len(np.unique(seen)) == 100
    assert (len(split.victim_x), len(split.pool_x), len(split.test_x)) == (50, 30, 20)
    assert split.num_classes == 5


def test_split_rejects_oversized_requests():
    x = np.zeros((10, 2, 2), np.float32)
    with pytest.raises(ValueError):
        make_split(x, np.zeros(10), victim=8, pool=5)

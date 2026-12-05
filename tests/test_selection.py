import numpy as np
import pytest

from extractlab import selection as s


@pytest.mark.parametrize("strategy", sorted(s.SELECTORS))
def test_selectors_return_unique_in_range_indices(strategy, images):
    idx = s.select(strategy, images, 50, seed=0)
    assert len(idx) == 50
    assert len(np.unique(idx)) == 50
    assert idx.min() >= 0 and idx.max() < len(images)


def test_kcenter_covers_better_than_random(images):
    def coverage(idx):
        flat = images.reshape(len(images), -1)
        d = ((flat[:, None, :] - flat[None, idx, :]) ** 2).sum(-1)
        return d.min(1).max()

    assert coverage(s.kcenter_selection(images, 20)) < coverage(s.random_selection(images, 20))

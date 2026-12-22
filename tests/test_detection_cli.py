import numpy as np
import pytest

from extractlab.api import PredictionAPI
from extractlab.detection import DiversityMonitor, ExtractionAlarm, PradaDetector
from extractlab.selection import kcenter_selection, random_selection


def test_prada_needs_enough_samples(victim, split):
    detector = PradaDetector(victim, min_samples=1000)
    detector.observe(split.pool_x[:50])
    assert not detector.report().flagged
    assert detector.report().n_observed == 50


def test_prada_flags_duplicate_traffic(victim, split):
    detector = PradaDetector(victim, min_samples=10)
    repeated = np.repeat(split.pool_x[:2], 30, axis=0)
    detector.observe(repeated)
    assert detector.report().flagged


def test_prada_blocking_mode_refuses_service(victim, split):
    detector = PradaDetector(victim, min_samples=10, block=True)
    api = PredictionAPI(victim, budget=100, monitor=detector)
    with pytest.raises(ExtractionAlarm):
        api.query(np.repeat(split.pool_x[:2], 30, axis=0))


def test_diversity_monitor_separates_kcenter_from_random(split):
    pool = split.pool_x
    benign = DiversityMonitor(split.test_x)
    benign.observe(pool[random_selection(pool, 150, seed=0)])
    attacker = DiversityMonitor(split.test_x)
    attacker.observe(pool[kcenter_selection(pool, 150, seed=0)])
    assert attacker.statistic() > benign.statistic()

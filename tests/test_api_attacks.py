import numpy as np
import pytest

from extractlab.api import PredictionAPI, QueryBudgetExceeded
from extractlab.attacks import make_attack
from extractlab.defenses import LabelFlip
from extractlab.metrics import label_agreement


def test_api_enforces_budget(victim, split):
    api = PredictionAPI(victim, budget=10)
    api.query(split.pool_x[:6])
    assert api.remaining == 4
    with pytest.raises(QueryBudgetExceeded):
        api.query(split.pool_x[:5])
    assert api.used == 6


def test_api_labels_match_served_probabilities(victim, split):
    reply = PredictionAPI(victim, LabelFlip(0.2), budget=100).query(split.pool_x[:100])
    assert np.array_equal(reply["labels"], reply["probabilities"].argmax(1))


@pytest.mark.parametrize("name", ["hard", "soft"])
def test_attacks_respect_budget_and_learn(name, victim, split):
    api = PredictionAPI(victim, budget=150)
    result = make_attack(name, epochs=40, seed=0).run(api, split.pool_x, 150, split.num_classes)
    assert result.n_queries == 150 == api.used
    agreement = label_agreement(victim.predict_proba(split.test_x), result.student.predict_proba(split.test_x))
    assert agreement > 0.7, f"{name} only reached {agreement:.2f}"


def test_unknown_attack():
    with pytest.raises(ValueError):
        make_attack("telepathy")

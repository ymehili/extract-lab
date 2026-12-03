import numpy as np
import pytest

from extractlab import metrics as m


def test_identical_outputs_agree_perfectly(probs):
    assert m.label_agreement(probs, probs) == 1.0
    assert m.probability_agreement(probs, probs) == pytest.approx(1.0)
    assert np.allclose(m.js_divergence(probs, probs), 0.0, atol=1e-9)


def test_disjoint_outputs_have_zero_probability_agreement():
    p = np.eye(4)
    q = np.roll(np.eye(4), 1, axis=1)
    assert m.label_agreement(p, q) == 0.0
    assert m.probability_agreement(p, q) == pytest.approx(0.0, abs=1e-6)


def test_js_divergence_is_symmetric_and_bounded(probs):
    q = probs[::-1]
    a, b = m.js_divergence(probs, q), m.js_divergence(q, probs)
    assert np.allclose(a, b)
    assert (a >= 0).all() and (a <= np.log(2) + 1e-12).all()


def test_js_divergence_rejects_shape_mismatch(probs):
    with pytest.raises(ValueError):
        m.js_divergence(probs, probs[:, :5])


def test_fidelity_report_accuracy(probs):
    labels = probs.argmax(1)
    report = m.fidelity_report(probs, probs, labels)
    assert report.student_accuracy == 1.0
    assert report.attack_score == pytest.approx(1.0)

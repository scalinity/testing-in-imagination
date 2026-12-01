"""The five-parameter output calibration of R1 (tiicee/experiments/e4/calibration.py)."""
import numpy as np
import pytest

from tiicee.experiments.e4 import calibration


def sample(n, offsets, temperature, seed=0):
    """Readings whose true calibration is known: labels drawn from softmax((s + offsets) / temperature)."""
    rng = np.random.default_rng(seed)
    scores = rng.normal(size=(n, 4)) * 3
    true = calibration.Calibration(np.asarray(offsets, dtype=float), temperature)
    belief = true.apply(scores)
    labels = np.array([rng.choice(4, p=row) for row in belief])
    return scores, labels, true


def loss(found, scores, labels):
    return float(-np.log(found.apply(scores)[np.arange(len(labels)), labels]).mean())


def test_the_fit_recovers_offsets_and_temperature():
    scores, labels, true = sample(40_000, [1.0, -0.5, 0.25, -0.75], 2.5)
    found = calibration.fit(scores, labels)
    assert found.converged and found.temperature == pytest.approx(2.5, rel=0.05)
    assert found.offsets == pytest.approx(true.offsets, abs=0.1) and found.offsets.sum() == pytest.approx(0.0, abs=1e-9)


def test_the_fit_is_the_minimum_of_the_initial_beliefs_log_loss():
    scores, labels, true = sample(2_000, [0.4, 0.0, -0.4, 0.0], 0.7, seed=3)
    found = calibration.fit(scores, labels)
    best = loss(found, scores, labels)
    assert best <= loss(true, scores, labels) + 1e-12  # no worse than the truth on its own sample
    rng = np.random.default_rng(1)
    for _ in range(50):  # and no nearby parameters do better
        near = calibration.Calibration(found.offsets + rng.normal(scale=0.05, size=4), found.temperature * np.exp(rng.normal(scale=0.05)))
        assert loss(near, scores, labels) >= best - 1e-12


def test_a_common_shift_of_the_readings_or_offsets_changes_nothing():
    scores, labels, _ = sample(500, [0.3, -0.3, 0.0, 0.0], 1.5, seed=5)
    a, b = calibration.fit(scores, labels), calibration.fit(scores + 7.0, labels)  # a length effect common to all four
    assert a.offsets == pytest.approx(b.offsets, abs=1e-6) and a.temperature == pytest.approx(b.temperature, rel=1e-6)
    shifted = calibration.Calibration(a.offsets + 2.0, a.temperature)
    assert shifted.apply(scores) == pytest.approx(a.apply(scores))
    assert a.apply(scores[0]).shape == (4,) and a.apply(scores[0]).sum() == pytest.approx(1.0)
    assert a.apply(scores).sum(1) == pytest.approx(np.ones(500))


def test_identity_is_recovered_when_the_readings_are_already_calibrated():
    scores, labels, _ = sample(60_000, [0.0, 0.0, 0.0, 0.0], 1.0, seed=9)
    found = calibration.fit(scores, labels)
    assert found.temperature == pytest.approx(1.0, rel=0.03) and np.abs(found.offsets).max() < 0.06


def test_readings_that_rank_the_diagnoses_backwards_are_an_error():
    scores, labels, _ = sample(2_000, [0.0, 0.0, 0.0, 0.0], 1.0, seed=2)
    with pytest.raises(ValueError, match="not positive"):
        calibration.fit(-scores, labels)


def test_each_fold_is_calibrated_without_its_own_admissions():
    scores, labels, _ = sample(600, [0.5, -0.5, 0.0, 0.0], 2.0, seed=4)
    folds = np.arange(600) % 5
    found = calibration.crossfit(scores, labels, folds)
    assert set(found) == {0, 1, 2, 3, 4}
    for f, fitted in found.items():
        alone = calibration.fit(scores[folds != f], labels[folds != f])
        assert fitted.temperature == alone.temperature and np.array_equal(fitted.offsets, alone.offsets)
    changed = labels.copy()
    changed[folds == 2] = (changed[folds == 2] + 1) % 4  # the labels of fold 2 cannot move fold 2's calibration
    again = calibration.crossfit(scores, changed, folds)
    assert again[2].temperature == found[2].temperature and np.array_equal(again[2].offsets, found[2].offsets)
    assert again[0].temperature != found[0].temperature


def test_readings_that_do_not_vary_leave_the_temperature_at_one():
    """Then only the offsets are identified, and the calibrated initial belief is the class frequencies."""
    scores = np.tile([-3.0, -3.2, -3.4, -3.1], (40, 1))
    labels = np.array([0] * 20 + [1] * 10 + [2] * 6 + [3] * 4)
    found = calibration.fit(scores, labels)
    assert found.temperature == pytest.approx(1.0, abs=1e-6)
    assert found.apply(scores[0]) == pytest.approx([0.5, 0.25, 0.15, 0.1], abs=1e-6)

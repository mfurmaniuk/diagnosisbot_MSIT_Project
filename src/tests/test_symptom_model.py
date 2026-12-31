"""Tests for partial-list sampling, ranking, and the evaluation helpers."""

import numpy as np
import pytest

from evaluate_symptom_model import expected_calibration_error, split
from symptom_model import keep_random_symptoms, make_partial_samples, rank_diseases


class FixedModel:
    def predict(self, x, verbose=0):
        return np.array([[0.1, 0.6, 0.3]])


def test_keep_random_symptoms_is_a_subset_of_the_right_size():
    row = np.array([1, 0, 1, 1, 0], dtype=np.float32)
    rng = np.random.default_rng(0)
    for count in (1, 2, 3, 99):
        partial = keep_random_symptoms(row, count, rng)
        assert partial.sum() == min(count, 3)
        assert np.all(partial <= row)


def test_partial_samples_are_balanced_and_never_empty(symptom_training):
    X, y, _, labels = symptom_training
    samples, targets = make_partial_samples(X, y, 20, np.random.default_rng(0))
    assert np.all(np.bincount(targets) == 20) and len(set(targets)) == len(labels)
    assert samples.sum(axis=1).min() >= 1


def test_rank_diseases_sorts_by_confidence():
    ranked = rank_diseases(FixedModel(), np.zeros((1, 3)), ["a", "b", "c"], top=2)
    assert ranked == [("b", 0.6), ("c", 0.3)]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_splits_do_not_share_rows_and_cover_every_disease(symptom_training, seed):
    X, y, _, labels = symptom_training
    parts = split(X, y, seed)
    rows = [set(map(bytes, part_X)) for part_X, _ in parts]
    assert not (rows[0] & rows[1] or rows[0] & rows[2] or rows[1] & rows[2])
    assert sum(map(len, rows)) == len(X)
    for _, part_y in parts:
        assert set(part_y) == set(range(len(labels)))


def test_calibration_error():
    right = np.array([True, True, True, False])
    assert expected_calibration_error(np.full(4, 0.75), right) == pytest.approx(0)
    assert expected_calibration_error(np.full(4, 0.95), right) == pytest.approx(0.2)

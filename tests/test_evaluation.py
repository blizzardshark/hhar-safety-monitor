"""Tests for the metrics and rotation stress utilities."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.evaluation import _rotation_matrix, evaluate_predictions


def test_evaluate_predictions_reports_confusion_and_class_recalls() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 0])
    y_score = np.array([0.1, 0.4, 0.8, 0.3])

    metrics = evaluate_predictions(y_true, y_pred, y_score)

    assert metrics["n"] == 4
    assert metrics["tn"] == 1
    assert metrics["fp"] == 1
    assert metrics["fn"] == 1
    assert metrics["tp"] == 1
    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["balanced_accuracy"] == pytest.approx(0.5)
    assert metrics["precision_active"] == pytest.approx(0.5)
    assert metrics["recall_active"] == pytest.approx(0.5)
    assert metrics["recall_sedentary"] == pytest.approx(0.5)
    assert metrics["specificity"] == pytest.approx(0.5)
    assert metrics["false_negative_rate_active"] == pytest.approx(0.5)
    assert metrics["roc_auc"] == pytest.approx(0.75)
    assert metrics["pr_auc"] == pytest.approx(5.0 / 6.0)
    assert metrics["brier"] == pytest.approx(0.175)


def test_evaluate_predictions_handles_one_class_auc() -> None:
    with pytest.warns(UserWarning, match="single label"):
        metrics = evaluate_predictions(
            np.zeros(4, dtype=int),
            np.zeros(4, dtype=int),
            np.array([0.1, 0.2, 0.3, 0.4]),
        )

    assert math.isnan(metrics["roc_auc"])
    assert math.isnan(metrics["pr_auc"])
    assert math.isnan(metrics["brier"])


def test_rotation_matrix_is_orthonormal() -> None:
    rng = np.random.default_rng(42)
    for _ in range(10):
        rotation = _rotation_matrix(rng)
        np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(rotation) == pytest.approx(1.0)

"""Tests for threshold, smoothing, calibration, and session-join helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.reliability import (
    DEFAULT_THRESHOLDS,
    attach_session_number,
    calibration_metrics,
    calibration_table,
    evaluate_smoothing,
    smooth_predictions,
    threshold_sweep,
)


def _demo_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user": ["a", "a", "a", "a", "b"],
            "device": ["phone"] * 5,
            "activity": ["walking"] * 5,
            "session_number": [0, 0, 0, 0, 0],
            "window_start_ns": [1, 2, 3, 4, 1],
            "label_int": [0, 0, 1, 1, 1],
            "prediction": [0, 0, 1, 1, 1],
            "proba_active": [0.0, 0.0, 1.0, 1.0, 1.0],
        }
    )


def test_threshold_sweep_reports_the_tradeoff() -> None:
    table = threshold_sweep(
        [0, 0, 1, 1],
        [0.05, 0.45, 0.55, 0.95],
        thresholds=[0.1, 0.5],
    ).set_index("threshold")

    assert table.loc[0.5, "balanced_accuracy"] == pytest.approx(1.0)
    assert table.loc[0.5, "fn"] == 0
    assert table.loc[0.5, "fp"] == 0
    assert table.loc[0.1, "recall_active"] == pytest.approx(1.0)
    assert table.loc[0.1, "recall_sedentary"] == pytest.approx(0.5)
    assert table.loc[0.1, "balanced_accuracy"] == pytest.approx(0.75)


def test_default_threshold_grid_covers_the_requested_range() -> None:
    assert DEFAULT_THRESHOLDS[0] == pytest.approx(0.05)
    assert DEFAULT_THRESHOLDS[-1] == pytest.approx(0.95)
    assert len(DEFAULT_THRESHOLDS) == 19
    np.testing.assert_allclose(np.diff(DEFAULT_THRESHOLDS), 0.05)


def test_smoothing_uses_only_past_windows_and_keeps_groups_separate() -> None:
    smoothed = smooth_predictions(_demo_frame(), window=3, method="mean")

    np.testing.assert_allclose(
        smoothed["smoothed_score"],
        [0.0, 0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0],
    )
    assert smoothed["smoothed_prediction"].tolist() == [0, 0, 0, 1, 1]


def test_vote_smoothing_uses_saved_binary_predictions() -> None:
    frame = pd.DataFrame(
        {
            "user": ["a", "a", "a"],
            "device": ["phone"] * 3,
            "activity": ["walking"] * 3,
            "session_number": [0, 0, 0],
            "window_start_ns": [1, 2, 3],
            "label_int": [1, 1, 0],
            "prediction": [1, 0, 0],
            "proba_active": [0.9, 0.1, 0.1],
        }
    )
    smoothed = smooth_predictions(frame, window=3, method="vote")

    np.testing.assert_allclose(
        smoothed["smoothed_score"],
        [1.0, 0.5, 1.0 / 3.0],
    )
    assert smoothed["smoothed_prediction"].tolist() == [1, 1, 0]


def test_smoothing_rejects_missing_group_values() -> None:
    frame = _demo_frame()
    frame.loc[0, "session_number"] = np.nan

    with pytest.raises(ValueError, match="grouping columns"):
        smooth_predictions(frame)


def test_evaluate_smoothing_includes_single_window_baseline() -> None:
    table = evaluate_smoothing(_demo_frame(), windows=(3,), methods=("mean", "vote"))

    assert table["method"].tolist() == ["single_window", "mean", "vote"]
    assert table.loc[0, "errors"] == 0
    assert table.loc[1, "window"] == 3


def test_calibration_metrics_and_bins() -> None:
    table = calibration_table([0, 1], [0.2, 0.8], n_bins=2)
    metrics = calibration_metrics([0, 1], [0.2, 0.8], n_bins=2)

    assert table["n"].tolist() == [1, 1]
    assert table["gap"].tolist() == pytest.approx([-0.2, 0.2])
    assert metrics["brier_score"] == pytest.approx(0.04)
    assert metrics["expected_calibration_error"] == pytest.approx(0.2)


def test_attach_session_number_joins_on_window_keys() -> None:
    predictions = pd.DataFrame(
        {
            "user": ["a", "a"],
            "device": ["phone", "phone"],
            "window_start_ns": [1, 2],
            "label_int": [0, 1],
            "prediction": [0, 1],
            "proba_active": [0.1, 0.9],
        }
    )
    features = pd.DataFrame(
        {
            "user": ["a", "a"],
            "device": ["phone", "phone"],
            "window_start_ns": [1, 2],
            "session_number": [0, 1],
        }
    )

    merged = attach_session_number(predictions, features)

    assert merged["session_number"].tolist() == [0, 1]
    assert len(merged) == 2

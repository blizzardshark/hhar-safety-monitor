"""Tests for the portfolio demo helpers."""

from __future__ import annotations

import numpy as np
import pytest

from src.demo import (
    DemoArtifactsMissing,
    DemoBundle,
    _select_class_one,
    contributions_to_frame,
    humanize_feature,
    make_signal_frame,
)


def test_make_signal_frame_calculates_seconds_and_magnitude() -> None:
    timestamps = np.array([1_000_000_000, 1_500_000_000, 2_000_000_000], dtype=np.int64)
    frame = make_signal_frame(
        np.array([3.0, 0.0, 0.0]),
        np.array([4.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 12.0]),
        timestamps,
    )

    np.testing.assert_allclose(frame["seconds"], [0.0, 0.5, 1.0])
    np.testing.assert_allclose(frame["magnitude"], [5.0, 0.0, 12.0])


def test_make_signal_frame_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="same length"):
        make_signal_frame(np.zeros(3), np.zeros(2), np.zeros(3), np.arange(3, dtype=np.int64))


def test_contributions_are_sorted_and_limited() -> None:
    frame = contributions_to_frame(
        values=np.array([0.2, -0.5, 0.1]),
        feature_names=["a", "b", "c"],
        feature_values=np.array([1.0, 2.0, 3.0]),
        top_n=2,
    )

    assert frame["feature"].tolist() == ["b", "a"]
    assert frame["direction"].tolist() == ["toward sedentary", "toward active"]
    assert len(frame) == 2


def test_select_class_one_handles_classifier_output_shape() -> None:
    values = np.array([[[-0.2, 0.2], [0.3, -0.3]]])
    selected, base = _select_class_one(values, np.array([0.5, 0.5]))

    np.testing.assert_allclose(selected, [[0.2, -0.3]])
    assert base == pytest.approx(0.5)


def test_humanize_feature_marks_missingness_indicators() -> None:
    assert humanize_feature("missingindicator_acc_x_mean") == "missing: acc x mean"
    assert humanize_feature("acc_mag_iqr") == "acc mag iqr"


def test_missing_artifacts_raise_actionable_error(tmp_path) -> None:
    with pytest.raises(DemoArtifactsMissing, match="local demo artifacts"):
        DemoBundle.load(tmp_path)

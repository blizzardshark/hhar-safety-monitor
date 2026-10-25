"""Fast unit tests for windowing and feature extraction."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config
from src.features import _causal_rolling_mean, extract_window_features, iter_session_windows
from src.preprocessing import activity_label, split_sessions


def _sensor_frame(n: int = 600, fs: float = 100.0, start_ns: int = 1_700_000_000_000_000_000) -> pd.DataFrame:
    t = start_ns + (np.arange(n) * (1e9 / fs)).astype(np.int64)
    phase = np.arange(n) / fs
    return pd.DataFrame(
        {
            "creation_time": t,
            "x": np.sin(2 * np.pi * 1.5 * phase),
            "y": np.cos(2 * np.pi * 0.7 * phase),
            "z": np.sin(2 * np.pi * 0.2 * phase) + 9.8,
        }
    )


def test_causal_rolling_mean_matches_pandas() -> None:
    x = np.arange(20, dtype=float)
    ours = _causal_rolling_mean(x, 5)
    expected = pd.Series(x).rolling(5, min_periods=1).mean().to_numpy()
    np.testing.assert_allclose(ours, expected)


def test_session_split_respects_gap() -> None:
    frame = _sensor_frame(300)
    gap = int(10 * 1e9)
    frame.loc[150:, "creation_time"] += gap
    sessions = split_sessions(frame, gap_seconds=2.0)
    assert len(sessions) == 2


def test_window_count_and_no_gap_crossing() -> None:
    frame = _sensor_frame(600, fs=100.0)
    windows = list(iter_session_windows(frame))
    assert len(windows) > 0
    for _, window in windows:
        assert len(window) >= config.MIN_SAMPLES_PER_WINDOW
        assert (window["creation_time"].iloc[-1] - window["creation_time"].iloc[0]) / 1e9 <= 5.01


def test_feature_extraction_shapes_and_values() -> None:
    frame = _sensor_frame(500, fs=100.0)
    features = extract_window_features(frame, sensor_prefix="acc")
    assert abs(features["acc_x_mean"]) < 0.05
    assert features["acc_mag_mean"] > 9.0
    assert features["acc_x_dom_freq"] == features["acc_x_dom_freq"]  # not NaN
    assert features["n_samples_acc"] == 500
    assert 0.0 <= features["missing_ratio_acc"] < 0.1


@pytest.mark.parametrize(
    ("activity", "expected"),
    [
        ("sitting", 0),
        ("standing", 0),
        ("walking", 1),
        ("stairsup", 1),
        ("stairsdown", 1),
        ("biking", 1),
    ],
)
def test_activity_mapping(activity: str, expected: int) -> None:
    assert activity_label(activity) == expected

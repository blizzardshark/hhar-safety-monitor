"""Reliability analysis helpers for the saved HHAR predictions.

This module deliberately works on already-generated predictions. It does not
load or retrain the model, so the reliability report cannot change the primary
results.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

from src.evaluation import evaluate_predictions

GROUP_COLUMNS = ["user", "device", "activity", "session_number"]
DEFAULT_THRESHOLDS = np.round(np.arange(5, 96, 5) / 100, 2)
DEFAULT_WINDOWS = (3, 5, 7)
DEFAULT_METHODS = ("mean", "vote")

SMOOTHING_METRICS = (
    "accuracy",
    "balanced_accuracy",
    "recall_active",
    "recall_sedentary",
    "f1_active",
    "fn",
    "fp",
)


def _validate_binary_inputs(y_true, y_score) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    if len(y_true) != len(y_score):
        raise ValueError("y_true and y_score must have the same length")
    if len(y_true) == 0:
        raise ValueError("y_true and y_score must not be empty")
    if not np.isfinite(y_score).all():
        raise ValueError("y_score contains non-finite values")
    if ((y_score < 0) | (y_score > 1)).any():
        raise ValueError("y_score must be between 0 and 1")
    return y_true, y_score


def threshold_sweep(
    y_true,
    y_score,
    thresholds=DEFAULT_THRESHOLDS,
) -> pd.DataFrame:
    """Evaluate the saved probabilities at a range of decision thresholds.

    Positive class = active. The default threshold of 0.5 is a convention, not
    a product decision; this table makes the false-positive/false-negative
    trade-off explicit.
    """
    y_true, y_score = _validate_binary_inputs(y_true, y_score)
    thresholds = np.asarray(thresholds, dtype=float)
    if thresholds.ndim != 1 or len(thresholds) == 0:
        raise ValueError("thresholds must be a non-empty one-dimensional sequence")
    if ((thresholds < 0) | (thresholds > 1)).any():
        raise ValueError("thresholds must be between 0 and 1")

    rows = []
    for threshold in thresholds:
        prediction = (y_score >= threshold).astype(int)
        metrics = evaluate_predictions(y_true, prediction, y_score)
        rows.append({"threshold": float(threshold), **metrics})
    return pd.DataFrame(rows)


def _validate_frame(frame: pd.DataFrame) -> None:
    required = set(GROUP_COLUMNS + ["window_start_ns", "label_int", "prediction", "proba_active"])
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"frame is missing required columns: {missing}")
    if frame[GROUP_COLUMNS].isna().any().any():
        raise ValueError("grouping columns must not contain missing values")


def smooth_predictions(
    frame: pd.DataFrame,
    window: int = 3,
    method: str = "mean",
) -> pd.DataFrame:
    """Apply past-only trailing smoothing within each activity session.

    ``window`` counts consecutive windows, not seconds. With a 2.5-second step,
    a 7-window trailing window spans roughly 15 seconds of window starts (about
    20 seconds including the 5-second window itself).

    This is an offline diagnostic: grouping uses the known activity and session
    labels. A deployed system would need to infer session boundaries.

    ``method="mean"`` averages the saved active probabilities. ``method="vote"``
    averages the saved binary predictions and then uses a 0.5 cutoff. Both
    methods use only the current window and windows that came before it.
    """
    _validate_frame(frame)
    if int(window) < 1:
        raise ValueError("window must be at least 1")
    if method not in {"mean", "vote"}:
        raise ValueError("method must be 'mean' or 'vote'")

    value_column = "proba_active" if method == "mean" else "prediction"
    ordered = frame.copy()
    ordered["_row_order"] = np.arange(len(ordered))
    ordered = ordered.sort_values(
        GROUP_COLUMNS + ["window_start_ns"],
        kind="mergesort",
    )
    ordered["smoothed_score"] = ordered.groupby(
        GROUP_COLUMNS,
        sort=False,
        dropna=False,
    )[value_column].transform(
        lambda values: values.rolling(int(window), min_periods=1).mean()
    )
    ordered["smoothed_prediction"] = (ordered["smoothed_score"] >= 0.5).astype(int)
    return (
        ordered.sort_values("_row_order")
        .drop(columns="_row_order")
        .reset_index(drop=True)
    )


def evaluate_smoothing(
    frame: pd.DataFrame,
    windows=DEFAULT_WINDOWS,
    methods=DEFAULT_METHODS,
) -> pd.DataFrame:
    """Compare single-window predictions with trailing smoothing and voting."""
    _validate_frame(frame)
    n_groups = int(frame.groupby(GROUP_COLUMNS, dropna=False).ngroups)
    rows = []

    base = evaluate_predictions(
        frame["label_int"].to_numpy(),
        frame["prediction"].to_numpy(),
        frame["proba_active"].to_numpy(),
    )
    rows.append(_smoothing_row("single_window", 1, n_groups, base))

    for method in methods:
        for window in windows:
            smoothed = smooth_predictions(frame, window=window, method=method)
            metrics = evaluate_predictions(
                smoothed["label_int"].to_numpy(),
                smoothed["smoothed_prediction"].to_numpy(),
                smoothed["smoothed_score"].to_numpy(),
            )
            rows.append(_smoothing_row(method, int(window), n_groups, metrics))

    return pd.DataFrame(rows)


def _smoothing_row(method: str, window: int, n_groups: int, metrics: dict) -> dict:
    row = {
        "method": method,
        "window": window,
        "n": metrics["n"],
        "n_sessions": n_groups,
        "errors": metrics["fn"] + metrics["fp"],
    }
    row.update({name: metrics[name] for name in SMOOTHING_METRICS})
    return row


def calibration_table(
    y_true,
    y_score,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Summarise observed active rates in equal-width probability bins."""
    y_true, y_score = _validate_binary_inputs(y_true, y_score)
    if int(n_bins) < 2:
        raise ValueError("n_bins must be at least 2")

    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    bin_index = np.clip(
        np.digitize(y_score, edges[1:-1], right=False),
        0,
        int(n_bins) - 1,
    )
    rows = []
    for index in range(int(n_bins)):
        mask = bin_index == index
        count = int(mask.sum())
        row = {
            "bin": index + 1,
            "bin_lower": round(float(edges[index]), 6),
            "bin_upper": round(float(edges[index + 1]), 6),
            "n": count,
            "fraction": float(count / len(y_true)),
            "mean_probability": float(y_score[mask].mean()) if count else float("nan"),
            "observed_rate": float(y_true[mask].mean()) if count else float("nan"),
        }
        row["gap"] = row["observed_rate"] - row["mean_probability"]
        rows.append(row)
    return pd.DataFrame(rows)


def calibration_metrics(
    y_true,
    y_score,
    n_bins: int = 10,
) -> dict:
    """Return Brier score, log loss, and expected calibration error."""
    y_true, y_score = _validate_binary_inputs(y_true, y_score)
    table = calibration_table(y_true, y_score, n_bins=n_bins)
    non_empty = table[table["n"] > 0]
    ece = float((non_empty["fraction"] * non_empty["gap"].abs()).sum())
    return {
        "n": int(len(y_true)),
        "n_bins": int(n_bins),
        "brier_score": float(brier_score_loss(y_true, y_score)),
        "log_loss": float(log_loss(y_true, y_score, labels=[0, 1])),
        "expected_calibration_error": ece,
        "mean_probability": float(y_score.mean()),
        "observed_active_rate": float(y_true.mean()),
    }


def attach_session_number(
    predictions: pd.DataFrame,
    features: pd.DataFrame,
) -> pd.DataFrame:
    """Join the session identifier needed for temporal smoothing.

    Predictions and features are saved separately. The join is one-to-one on the
    window key, so a silent row-order mismatch cannot create fake sessions.
    """
    key_columns = ["user", "device", "window_start_ns"]
    prediction_missing = [column for column in key_columns if column not in predictions.columns]
    if prediction_missing:
        raise ValueError(f"predictions is missing required columns: {prediction_missing}")
    feature_missing = [
        column for column in key_columns + ["session_number"] if column not in features.columns
    ]
    if feature_missing:
        raise ValueError(f"features is missing required columns: {feature_missing}")
    for name, frame in (("predictions", predictions), ("features", features)):
        if frame.duplicated(key_columns).any():
            raise ValueError(f"{name} contains duplicate window keys")

    merged = predictions.merge(
        features[key_columns + ["session_number"]],
        on=key_columns,
        how="left",
        validate="one_to_one",
    )
    if merged["session_number"].isna().any():
        raise ValueError("some predictions could not be matched to a session")
    return merged

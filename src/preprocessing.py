"""Cleaning and session utilities shared by the feature pipeline and EDA."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import config


def split_sessions(
    frame: pd.DataFrame,
    gap_seconds: float = config.SESSION_GAP_SECONDS,
    time_column: str = "creation_time",
) -> list[pd.DataFrame]:
    """Split one user/device/activity block wherever the sensor pauses.

    HHAR recordings are not one continuous stream. A gap of more than a couple
    of seconds usually means the participant stopped the recording, changed
    activity, or the device dropped samples. Windows must never span such a
    gap, otherwise we create fake transitions.
    """
    if frame.empty:
        return []
    ordered = frame.sort_values(time_column, kind="mergesort").reset_index(drop=True)
    gaps = ordered[time_column].diff().fillna(0).to_numpy(dtype=np.int64)
    session_ids = np.cumsum(gaps > int(gap_seconds * 1e9))
    return [group.reset_index(drop=True) for _, group in ordered.groupby(session_ids, sort=False)]


def iter_group_sessions(frame: pd.DataFrame) -> list[tuple[tuple, int, pd.DataFrame]]:
    """Yield (group_key, session_number, session_frame) for one user's data."""
    if frame.empty:
        return []
    groups = frame.groupby(
        ["user", "model", "device", "device_family", "scope", "activity", "label"],
        sort=False,
        dropna=False,
    )
    out = []
    for key, group in groups:
        for session_number, session in enumerate(split_sessions(group)):
            out.append((key, session_number, session))
    return out


def sampling_quality(frame: pd.DataFrame, time_column: str = "creation_time") -> dict[str, float]:
    """Summarise sampling regularity for one window or session."""
    t = frame[time_column].to_numpy(dtype=np.int64)
    if len(t) < 2:
        return {
            "n_samples": int(len(t)),
            "duration": 0.0,
            "median_dt": np.nan,
            "max_gap": np.nan,
            "missing_ratio": np.nan,
        }
    dt = np.diff(np.sort(t)) / 1e9
    positive = dt[dt > 0]
    if len(positive) == 0:
        median_dt = np.nan
    else:
        median_dt = float(np.median(positive))
    duration = float((t.max() - t.min()) / 1e9)
    max_gap = float(dt.max()) if len(dt) else np.nan
    if not np.isfinite(median_dt) or median_dt <= 0:
        missing_ratio = np.nan
    else:
        expected = duration / median_dt + 1
        missing_ratio = float(max(0.0, 1.0 - len(t) / expected))
    return {
        "n_samples": int(len(t)),
        "duration": duration,
        "median_dt": median_dt,
        "max_gap": max_gap,
        "missing_ratio": missing_ratio,
    }


def add_quality_columns(frame: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Attach window-quality metadata for one sensor stream."""
    q = sampling_quality(frame)
    return pd.DataFrame(
        {
            f"n_samples_{prefix}": [q["n_samples"]],
            f"duration_{prefix}": [q["duration"]],
            f"median_dt_{prefix}": [q["median_dt"]],
            f"max_gap_{prefix}": [q["max_gap"]],
            f"missing_ratio_{prefix}": [q["missing_ratio"]],
        }
    )


def activity_label(activity: str) -> int:
    return config.STATE_TO_INT[config.ACTIVITY_TO_STATE[activity]]

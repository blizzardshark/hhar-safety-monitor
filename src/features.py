"""Window-level feature extraction for HHAR.

Design choices:
* Windows are defined in seconds, not rows, because phones and watches sample
  at different rates.
* Every window is anchored on an absolute nanosecond grid. That lets the
  accelerometer and gyroscope streams from the same device be joined even when
  their sampling rates differ.
* Rolling statistics are causal (past-only). A real monitor cannot look into
  the future, so we do not use centered windows.
"""

from __future__ import annotations

import gc
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.data_loader import read_user_sensor_data
from src.preprocessing import iter_group_sessions, sampling_quality, split_sessions


def _finite(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return values[np.isfinite(values)]


def _basic_stats(values: np.ndarray, prefix: str) -> dict[str, float]:
    x = _finite(values)
    keys = [
        "mean", "std", "min", "max", "median", "iqr", "rms", "zcr"
    ]
    if len(x) < 2:
        return {f"{prefix}_{k}": np.nan for k in keys}
    q25, q75 = np.percentile(x, [25, 75])
    signs = np.signbit(x)
    zcr = float(np.mean(signs[1:] != signs[:-1])) if len(x) > 1 else np.nan
    return {
        f"{prefix}_mean": float(np.mean(x)),
        f"{prefix}_std": float(np.std(x)),
        f"{prefix}_min": float(np.min(x)),
        f"{prefix}_max": float(np.max(x)),
        f"{prefix}_median": float(np.median(x)),
        f"{prefix}_iqr": float(q75 - q25),
        f"{prefix}_rms": float(np.sqrt(np.mean(x**2))),
        f"{prefix}_zcr": zcr,
    }


def _causal_rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Causal rolling mean without pandas overhead.

    For each position i, average the last ``window`` samples (or fewer at the
    start). This is the real-time-safe version of a rolling mean.
    """
    x = np.asarray(values, dtype=np.float64)
    n = len(x)
    if n == 0:
        return x
    window = max(2, min(int(window), n))
    csum = np.cumsum(x)
    idx = np.arange(n)
    start = np.maximum(0, idx - window + 1)
    sums = csum - np.where(start > 0, csum[start - 1], 0.0)
    counts = idx - start + 1
    return sums / counts


def _rolling_features(values: np.ndarray, prefix: str, median_dt: float) -> dict[str, float]:
    keys = ["rollmean_mean", "rollmean_std", "rollmean_max", "rollstd_mean"]
    if not np.isfinite(median_dt) or median_dt <= 0 or len(values) < 3:
        return {f"{prefix}_{k}": np.nan for k in keys}
    window = max(2, int(round(1.0 / median_dt)))
    x = np.asarray(values, dtype=np.float64)
    roll = _causal_rolling_mean(x, window)
    roll_sq = _causal_rolling_mean(x**2, window)
    roll_std = np.sqrt(np.maximum(roll_sq - roll**2, 0.0))
    return {
        f"{prefix}_rollmean_mean": float(np.mean(roll)),
        f"{prefix}_rollmean_std": float(np.std(roll)),
        f"{prefix}_rollmean_max": float(np.max(roll)),
        f"{prefix}_rollstd_mean": float(np.mean(roll_std)),
    }


def _spectral_features(
    values: np.ndarray,
    prefix: str,
    median_dt: float,
    resample_hz: float = config.SPECTRAL_RESAMPLE_HZ,
) -> dict[str, float]:
    keys = ["dom_freq", "spec_energy", "spec_entropy"]
    x = _finite(values)
    if len(x) < 8 or not np.isfinite(median_dt) or median_dt <= 0:
        return {f"{prefix}_{k}": np.nan for k in keys}

    duration = (len(x) - 1) * median_dt
    if duration <= 0:
        return {f"{prefix}_{k}": np.nan for k in keys}

    n_uniform = max(8, int(round(duration * resample_hz)) + 1)
    source_t = np.arange(len(x)) * median_dt
    uniform_t = np.linspace(0.0, duration, n_uniform)
    uniform = np.interp(uniform_t, source_t, x)
    uniform = uniform - np.mean(uniform)
    if np.allclose(uniform, 0.0):
        return {f"{prefix}_dom_freq": 0.0, f"{prefix}_spec_energy": 0.0, f"{prefix}_spec_entropy": 0.0}

    window = np.hanning(len(uniform))
    spectrum = np.fft.rfft(uniform * window)
    freqs = np.fft.rfftfreq(len(uniform), d=1.0 / resample_hz)
    power = np.abs(spectrum) ** 2
    if len(power) <= 1:
        return {f"{prefix}_dom_freq": np.nan, f"{prefix}_spec_energy": np.nan, f"{prefix}_spec_entropy": np.nan}

    power = power[1:]
    freqs = freqs[1:]
    total = float(np.sum(power))
    if total <= 0:
        return {f"{prefix}_dom_freq": 0.0, f"{prefix}_spec_energy": 0.0, f"{prefix}_spec_entropy": 0.0}
    p = power / total
    entropy = float(-np.sum(p * np.log(p + 1e-12)) / np.log(len(p))) if len(p) > 1 else 0.0
    return {
        f"{prefix}_dom_freq": float(freqs[int(np.argmax(power))]),
        f"{prefix}_spec_energy": float(np.log10(total + 1e-12)),
        f"{prefix}_spec_entropy": entropy,
    }


def extract_window_features(
    window: pd.DataFrame,
    sensor_prefix: str,
    resample_hz: float = config.SPECTRAL_RESAMPLE_HZ,
) -> dict[str, float]:
    """Extract all features for one time window of one sensor stream."""
    t = window["creation_time"].to_numpy(dtype=np.int64)
    dt = np.diff(np.sort(t)) / 1e9 if len(t) > 1 else np.array([])
    positive = dt[dt > 0]
    median_dt = float(np.median(positive)) if len(positive) else np.nan

    x = _finite(window["x"].to_numpy())
    y = _finite(window["y"].to_numpy())
    z = _finite(window["z"].to_numpy())
    # A row with a missing axis is rare; drop it rather than mixing lengths.
    valid = (
        np.isfinite(window["x"].to_numpy(dtype=float))
        & np.isfinite(window["y"].to_numpy(dtype=float))
        & np.isfinite(window["z"].to_numpy(dtype=float))
    )
    xyz = window.loc[valid, ["x", "y", "z"]].to_numpy(dtype=np.float64)
    if len(xyz) == 0:
        x = y = z = np.array([], dtype=float)
        magnitude = np.array([], dtype=float)
    else:
        x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        magnitude = np.sqrt(x**2 + y**2 + z**2)

    features: dict[str, float] = {}
    for values, name in ((x, "x"), (y, "y"), (z, "z")):
        features.update(_basic_stats(values, f"{sensor_prefix}_{name}"))
        features.update(_rolling_features(values, f"{sensor_prefix}_{name}", median_dt))
        features.update(_spectral_features(values, f"{sensor_prefix}_{name}", median_dt, resample_hz))

    features.update(_basic_stats(magnitude, f"{sensor_prefix}_mag"))
    features.update(_rolling_features(magnitude, f"{sensor_prefix}_mag", median_dt))
    features.update(_spectral_features(magnitude, f"{sensor_prefix}_mag", median_dt, resample_hz))

    if len(xyz) >= 3 and np.std(xyz, axis=0).min() > 1e-12:
        corr = np.corrcoef(xyz, rowvar=False)
        features.update(
            {
                f"{sensor_prefix}_corr_xy": float(corr[0, 1]),
                f"{sensor_prefix}_corr_xz": float(corr[0, 2]),
                f"{sensor_prefix}_corr_yz": float(corr[1, 2]),
            }
        )
    else:
        features.update(
            {
                f"{sensor_prefix}_corr_xy": np.nan,
                f"{sensor_prefix}_corr_xz": np.nan,
                f"{sensor_prefix}_corr_yz": np.nan,
            }
        )

    sma = float(np.mean(np.abs(x) + np.abs(y) + np.abs(z))) if len(xyz) else np.nan
    features[f"{sensor_prefix}_sma"] = sma

    q = sampling_quality(window)
    features[f"n_samples_{sensor_prefix}"] = q["n_samples"]
    features[f"duration_{sensor_prefix}"] = q["duration"]
    features[f"median_dt_{sensor_prefix}"] = q["median_dt"]
    features[f"max_gap_{sensor_prefix}"] = q["max_gap"]
    features[f"missing_ratio_{sensor_prefix}"] = q["missing_ratio"]
    return features


def iter_session_windows(
    session: pd.DataFrame,
    window_seconds: float = config.WINDOW_SECONDS,
    step_seconds: float = config.WINDOW_STEP_SECONDS,
    min_samples: int = config.MIN_SAMPLES_PER_WINDOW,
    min_duration: float = config.MIN_WINDOW_DURATION_SECONDS,
):
    """Yield absolute-time window anchors and the rows inside each window."""
    if session.empty:
        return
    session = session.sort_values("creation_time", kind="mergesort").reset_index(drop=True)
    t = session["creation_time"].to_numpy(dtype=np.int64)
    if len(t) < min_samples:
        return

    win_ns = int(window_seconds * 1e9)
    step_ns = int(step_seconds * 1e9)
    first_anchor = (t[0] // step_ns) * step_ns
    last_anchor = t[-1] - win_ns
    if last_anchor < first_anchor:
        return
    anchors = np.arange(first_anchor, last_anchor + 1, step_ns, dtype=np.int64)
    left = np.searchsorted(t, anchors, side="left")
    right = np.searchsorted(t, anchors + win_ns, side="left")

    for anchor, lo, hi in zip(anchors, left, right):
        if hi - lo < min_samples:
            continue
        window = session.iloc[lo:hi]
        duration = (window["creation_time"].iloc[-1] - window["creation_time"].iloc[0]) / 1e9
        if duration < min_duration:
            continue
        yield int(anchor), window


def build_sensor_features_for_user(sensor_key: str, user: str) -> pd.DataFrame:
    """Build window features for one sensor and one user."""
    spec = config.SENSOR_SPECS[sensor_key]
    prefix = spec["prefix"]
    raw = read_user_sensor_data(sensor_key, user)
    rows: list[dict] = []

    for key, session_number, session in iter_group_sessions(raw):
        user_id, model, device, device_family, scope, activity, label = key
        for anchor, window in iter_session_windows(session):
            features = extract_window_features(window, prefix)
            features.update(
                {
                    "user": user_id,
                    "model": model,
                    "device": device,
                    "device_family": device_family,
                    "scope": scope,
                    "activity": activity,
                    "label": label,
                    "window_start_ns": anchor,
                    "session_number": session_number,
                }
            )
            rows.append(features)

    del raw
    gc.collect()
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def merge_sensor_pair(
    accel: pd.DataFrame,
    gyro: pd.DataFrame,
    keys: list[str] | None = None,
) -> pd.DataFrame:
    """Join accelerometer and gyroscope features on the same absolute window."""
    if accel.empty or gyro.empty:
        return pd.DataFrame()
    keys = keys or ["user", "model", "device", "activity", "window_start_ns"]
    gyro_cols = [c for c in gyro.columns if c.startswith("gyro_")]
    quality_cols = [
        "n_samples_gyro", "duration_gyro", "median_dt_gyro",
        "max_gap_gyro", "missing_ratio_gyro",
    ]
    # A recording can restart on the same absolute tick; keep one row per key.
    accel = accel.drop_duplicates(subset=keys, keep="first")
    right = gyro[keys + gyro_cols + [c for c in quality_cols if c in gyro.columns]]
    right = right.drop_duplicates(subset=keys, keep="first")
    merged = accel.merge(right, on=keys, how="inner", validate="one_to_one")
    return merged


def build_scope_features(scope: str, users: list[str] | None = None) -> pd.DataFrame:
    """Build and merge accelerometer + gyroscope features for phone or watch."""
    accel_key = f"{scope}_accel"
    gyro_key = f"{scope}_gyro"
    users = users or sorted(
        pd.read_parquet(config.CLEAN_DIR / f"{accel_key}.parquet", columns=["user"])["user"].unique()
    )
    parts: list[pd.DataFrame] = []
    for user in users:
        print(f"[features] {scope} user={user}", flush=True)
        accel = build_sensor_features_for_user(accel_key, user)
        gyro = build_sensor_features_for_user(gyro_key, user)
        merged = merge_sensor_pair(accel, gyro)
        if not merged.empty:
            parts.append(merged)
        del accel, gyro
        gc.collect()
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def build_all_features(users: list[str] | None = None) -> pd.DataFrame:
    """Build phone and watch feature tables and save them to Parquet."""
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    frames = []
    for scope in ("phone", "watch"):
        frame = build_scope_features(scope, users=users)
        if frame.empty:
            continue
        out = config.PROCESSED_DIR / f"features_{scope}.parquet"
        frame.to_parquet(out, index=False)
        print(f"[features] wrote {out} shape={frame.shape}", flush=True)
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    all_features = pd.concat(frames, ignore_index=True)
    out = config.PROCESSED_DIR / "features_all.parquet"
    all_features.to_parquet(out, index=False)
    print(f"[features] wrote {out} shape={all_features.shape}", flush=True)
    return all_features


def feature_columns(frame: pd.DataFrame) -> list[str]:
    """Return model feature columns (everything that is not metadata)."""
    excluded = set(config.METADATA_COLUMNS) | {"session_number"}
    cols = []
    for col in frame.columns:
        if col in excluded:
            continue
        if col in {"activity", "label_int"}:
            continue
        if frame[col].dtype.kind in "ifub":
            cols.append(col)
    return cols


# ---------------------------------------------------------------------------
# Raw window sampling for rotation stress tests
# ---------------------------------------------------------------------------

def save_raw_accel_windows(
    users: list[str],
    n_per_user: int = 250,
    output_path: Path | None = None,
    random_state: int = config.RANDOM_STATE,
) -> Path:
    """Reservoir-sample raw accelerometer windows for orientation testing.

    The saved arrays let us rotate the raw signal and recompute features without
    re-reading the full HHAR files.
    """
    rng = np.random.default_rng(random_state)
    output_path = output_path or config.PROCESSED_DIR / "raw_accel_windows.npz"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    x_store, y_store, z_store = [], [], []
    t_store = []
    meta: dict[str, list] = defaultdict(list)

    for user in users:
        raw = read_user_sensor_data("phone_accel", user)
        user_x, user_y, user_z, user_t = [], [], [], []
        user_meta: dict[str, list] = defaultdict(list)
        count = 0
        for key, session_number, session in iter_group_sessions(raw):
            user_id, model, device, device_family, scope, activity, label = key
            for anchor, window in iter_session_windows(session):
                vals = window[["x", "y", "z"]].to_numpy(dtype=np.float32)
                if len(vals) < config.MIN_SAMPLES_PER_WINDOW:
                    continue
                stamps = window["creation_time"].to_numpy(dtype=np.int64)
                item = {
                    "user": user_id,
                    "model": model,
                    "device": device,
                    "activity": activity,
                    "label": label,
                    "window_start_ns": anchor,
                }
                if count < n_per_user:
                    user_x.append(vals[:, 0])
                    user_y.append(vals[:, 1])
                    user_z.append(vals[:, 2])
                    user_t.append(stamps)
                    for k, v in item.items():
                        user_meta[k].append(v)
                else:
                    j = int(rng.integers(0, count + 1))
                    if j < n_per_user:
                        user_x[j] = vals[:, 0]
                        user_y[j] = vals[:, 1]
                        user_z[j] = vals[:, 2]
                        user_t[j] = stamps
                        for k, v in item.items():
                            user_meta[k][j] = v
                count += 1
        x_store.extend(user_x)
        y_store.extend(user_y)
        z_store.extend(user_z)
        t_store.extend(user_t)
        for k, values in user_meta.items():
            meta[k].extend(values)
        del raw
        gc.collect()

    if not x_store:
        return output_path
    max_len = max(len(v) for v in x_store)
    n = len(x_store)
    x_pad = np.full((n, max_len), np.nan, dtype=np.float32)
    y_pad = np.full((n, max_len), np.nan, dtype=np.float32)
    z_pad = np.full((n, max_len), np.nan, dtype=np.float32)
    t_pad = np.zeros((n, max_len), dtype=np.int64)
    lengths = np.zeros(n, dtype=np.int32)
    for i, (x, y, z, t) in enumerate(zip(x_store, y_store, z_store, t_store)):
        lengths[i] = len(x)
        x_pad[i, : len(x)] = x
        y_pad[i, : len(y)] = y
        z_pad[i, : len(z)] = z
        t_pad[i, : len(t)] = t

    np.savez_compressed(
        output_path,
        x=x_pad,
        y=y_pad,
        z=z_pad,
        creation_time=t_pad,
        lengths=lengths,
        user=np.array(meta["user"]),
        model=np.array(meta["model"]),
        device=np.array(meta["device"]),
        activity=np.array(meta["activity"]),
        label=np.array(meta["label"]),
        window_start_ns=np.array(meta["window_start_ns"], dtype=np.int64),
    )
    print(f"[features] wrote {output_path} windows={n}", flush=True)
    return output_path


def features_from_raw_arrays(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    prefix: str = "acc",
    timestamps: np.ndarray | None = None,
) -> dict[str, float]:
    """Recompute accelerometer features from raw arrays (used by rotation tests)."""
    length = len(x)
    if timestamps is None:
        timestamps = np.arange(length, dtype=np.int64) * int(1e9 / config.SPECTRAL_RESAMPLE_HZ)
    frame = pd.DataFrame(
        {
            "x": x,
            "y": y,
            "z": z,
            "creation_time": timestamps,
        }
    )
    return extract_window_features(frame, prefix)

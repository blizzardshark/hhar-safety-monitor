"""Reusable helpers for the interactive portfolio demo.

The demo deliberately reads the local, Git-ignored model and processed data. It
does not retrain anything, so opening the notebook or Streamlit app is fast after
the main pipeline has been run once.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import config
from src.features import feature_columns
from src.modeling import predict_frame

STATE_LABELS = {0: "Sedentary", 1: "Active"}


class DemoArtifactsMissing(FileNotFoundError):
    """Raised when the local model or processed data has not been generated."""


@dataclass(frozen=True)
class WindowSelection:
    """One held-out window and the raw signal used to visualise it."""

    row_index: int
    raw_index: int | None
    metadata: pd.Series
    signal: pd.DataFrame | None


@dataclass(frozen=True)
class LocalExplanation:
    """A SHAP explanation for one prediction."""

    base_value: float
    contributions: pd.DataFrame


def state_label(value: int) -> str:
    """Return the human-readable state for a binary label."""
    return STATE_LABELS.get(int(value), "Unknown")


def humanize_feature(name: str) -> str:
    """Turn a model feature name into a readable chart label."""
    if name.startswith("missingindicator_"):
        return "missing: " + name.removeprefix("missingindicator_").replace("_", " ")
    return name.replace("_", " ")


def make_signal_frame(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    timestamps: np.ndarray,
) -> pd.DataFrame:
    """Build a tidy frame for plotting one raw accelerometer window."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)
    timestamps = np.asarray(timestamps, dtype=np.int64)
    if not (len(x) == len(y) == len(z) == len(timestamps)):
        raise ValueError("x, y, z, and timestamps must have the same length")
    seconds = (timestamps - timestamps[0]) / 1e9 if len(timestamps) else timestamps.astype(float)
    return pd.DataFrame(
        {
            "seconds": seconds,
            "x": x,
            "y": y,
            "z": z,
            "magnitude": np.sqrt(x**2 + y**2 + z**2),
        }
    )


def contributions_to_frame(
    values: np.ndarray,
    feature_names: list[str],
    feature_values: np.ndarray,
    top_n: int | None = 12,
) -> pd.DataFrame:
    """Convert one row of SHAP values into a sorted, display-friendly table."""
    values = np.asarray(values, dtype=float).ravel()
    feature_values = np.asarray(feature_values, dtype=float).ravel()
    if values.size != len(feature_names) or feature_values.size != len(feature_names):
        raise ValueError("SHAP values, feature values, and names must have the same length")

    frame = pd.DataFrame(
        {
            "feature": list(feature_names),
            "value": feature_values,
            "contribution": values,
        }
    )
    frame["abs_contribution"] = frame["contribution"].abs()
    frame["direction"] = np.where(
        frame["contribution"] >= 0,
        "toward active",
        "toward sedentary",
    )
    frame = frame.sort_values("abs_contribution", ascending=False)
    if top_n is not None:
        frame = frame.head(top_n)
    return frame.reset_index(drop=True)


def _select_class_one(values: np.ndarray, expected: object) -> tuple[np.ndarray, float]:
    """Select the active-class SHAP values across SHAP and scikit-learn versions."""
    if isinstance(values, list):
        values = values[1] if len(values) > 1 else values[0]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, 1]

    expected_array = np.asarray(expected, dtype=float).ravel()
    base_value = float(expected_array[1]) if expected_array.size > 1 else float(expected_array[0])
    return values, base_value


def _resolve_root(project_root: Path | None) -> Path:
    return Path(project_root) if project_root is not None else config.PROJECT_ROOT


class DemoBundle:
    """Loaded artifacts shared by the notebook and the Streamlit app."""

    def __init__(
        self,
        model: object,
        test: pd.DataFrame,
        raw: dict[str, np.ndarray],
        catalog: pd.DataFrame,
    ) -> None:
        self.model = model
        self.test = test
        self.raw = raw
        self.catalog = catalog
        self._explainer: object | None = None

    @classmethod
    def load(cls, project_root: Path | None = None) -> DemoBundle:
        """Load the trained model, held-out features, and sampled raw windows."""
        root = _resolve_root(project_root)
        paths = {
            "model": root / "models" / "random_forest.joblib",
            "test features": root / "data" / "processed" / "primary_test_features.parquet",
            "test predictions": root / "data" / "processed" / "primary_test_predictions.parquet",
            "raw windows": root / "data" / "processed" / "raw_accel_windows.npz",
        }
        missing = [f"- {label}: {path}" for label, path in paths.items() if not path.exists()]
        if missing:
            raise DemoArtifactsMissing(
                "The local demo artifacts are missing:\n"
                + "\n".join(missing)
                + "\n\nRun the download, feature-building, and training steps first."
            )

        model = joblib.load(paths["model"])
        test = pd.read_parquet(paths["test features"]).reset_index(drop=True)
        predictions = pd.read_parquet(paths["test predictions"]).reset_index(drop=True)
        if len(test) != len(predictions):
            raise ValueError("Test features and saved predictions have different row counts")

        with np.load(paths["raw windows"]) as archive:
            raw = {key: archive[key] for key in archive.files}

        raw_meta = pd.DataFrame(
            {
                "user": raw["user"].astype(str),
                "device": raw["device"].astype(str),
                "window_start_ns": raw["window_start_ns"].astype(np.int64),
                "raw_index": np.arange(len(raw["user"]), dtype=int),
            }
        )

        metadata_cols = [
            "user",
            "model",
            "device",
            "device_family",
            "activity",
            "label",
            "label_int",
            "window_start_ns",
            "session_number",
            "n_samples_acc",
            "n_samples_gyro",
            "duration_acc",
            "duration_gyro",
        ]
        catalog = test[metadata_cols].copy()
        catalog["row_index"] = np.arange(len(catalog), dtype=int)
        catalog["prediction"] = predictions["prediction"].to_numpy(dtype=int)
        catalog["proba_active"] = predictions["proba_active"].to_numpy(dtype=float)
        catalog["correct"] = (catalog["prediction"] == catalog["label_int"]).astype(int)
        catalog["confidence"] = np.where(
            catalog["prediction"] == 1,
            catalog["proba_active"],
            1.0 - catalog["proba_active"],
        )
        catalog = catalog.merge(
            raw_meta,
            on=["user", "device", "window_start_ns"],
            how="left",
            validate="many_to_one",
        )

        return cls(model=model, test=test, raw=raw, catalog=catalog)

    @property
    def explainer(self) -> object:
        """Lazily create the SHAP explainer so the app starts quickly."""
        if self._explainer is None:
            import shap

            self._explainer = shap.TreeExplainer(self.model.named_steps["model"])
        return self._explainer

    def predict(self, row_index: int) -> tuple[int, float]:
        """Run the loaded model on one held-out window."""
        prediction, probability = predict_frame(self.model, self.test.iloc[[int(row_index)]])
        return int(prediction[0]), float(probability[0])

    def selection(self, row_index: int) -> WindowSelection:
        """Return metadata and the sampled raw signal for one test row."""
        row_index = int(row_index)
        matches = self.catalog[self.catalog["row_index"] == row_index]
        if matches.empty:
            raise KeyError(f"row_index {row_index} is not in the demo catalog")
        metadata = matches.iloc[0]
        raw_value = metadata.get("raw_index")
        raw_index = None if pd.isna(raw_value) else int(raw_value)
        signal = None
        if raw_index is not None:
            length = int(self.raw["lengths"][raw_index])
            signal = make_signal_frame(
                self.raw["x"][raw_index, :length],
                self.raw["y"][raw_index, :length],
                self.raw["z"][raw_index, :length],
                self.raw["creation_time"][raw_index, :length],
            )
        return WindowSelection(
            row_index=row_index,
            raw_index=raw_index,
            metadata=metadata,
            signal=signal,
        )

    def explain(self, row_index: int, top_n: int | None = 12) -> LocalExplanation:
        """Compute local SHAP contributions for one held-out window."""
        row = self.test.iloc[[int(row_index)]]
        columns = feature_columns(row)
        imputer = self.model.named_steps["imputer"]
        transformed = imputer.transform(row[columns])
        feature_names = list(imputer.get_feature_names_out(columns))
        raw_values = self.explainer.shap_values(transformed, check_additivity=False)
        values, base_value = _select_class_one(raw_values, self.explainer.expected_value)
        contributions = contributions_to_frame(
            values[0],
            feature_names=feature_names,
            feature_values=np.asarray(transformed)[0],
            top_n=top_n,
        )
        return LocalExplanation(base_value=base_value, contributions=contributions)


def plot_signal(signal: pd.DataFrame, title: str | None = None):
    """Plot the three accelerometer axes and their magnitude."""
    import matplotlib.pyplot as plt

    fig, (axes, magnitude_axis) = plt.subplots(
        2,
        1,
        figsize=(10, 5.2),
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.0]},
    )
    for column, color in (("x", "#D55E00"), ("y", "#0072B2"), ("z", "#009E73")):
        axes.plot(signal["seconds"], signal[column], label=column, linewidth=0.9, color=color)
    axes.set_ylabel("acceleration (g)")
    axes.legend(loc="upper right", ncol=3, frameon=False)
    axes.grid(alpha=0.2)

    magnitude_axis.plot(signal["seconds"], signal["magnitude"], color="#555555", linewidth=1.0)
    magnitude_axis.set_ylabel("magnitude")
    magnitude_axis.set_xlabel("seconds from window start")
    magnitude_axis.grid(alpha=0.2)

    if title:
        axes.set_title(title)
    fig.tight_layout()
    return fig


def plot_contributions(contributions: pd.DataFrame, title: str | None = None):
    """Plot signed SHAP contributions for one window."""
    import matplotlib.pyplot as plt

    frame = contributions.sort_values("contribution")
    colors = np.where(frame["contribution"] >= 0, "#D55E00", "#0072B2")
    height = max(3.5, 0.34 * len(frame) + 1.2)
    fig, axis = plt.subplots(figsize=(9, height))
    axis.barh(frame["feature"].map(humanize_feature), frame["contribution"], color=colors)
    axis.axvline(0, color="#333333", linewidth=0.8)
    axis.set_xlabel("SHAP contribution toward active")
    axis.grid(axis="x", alpha=0.2)
    if title:
        axis.set_title(title)
    fig.tight_layout()
    return fig

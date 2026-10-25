"""Post-hoc reliability analysis for the saved primary predictions.

This script does not load the model or retrain anything. It uses the saved
held-out predictions to study threshold choice, temporal smoothing, and
calibration.

Smoothing groups by the true activity and session metadata, so it is an offline
diagnostic rather than a deployable policy. The app and primary model are left
unchanged.

Outputs:
    reports/tables/reliability_thresholds.csv
    reports/tables/reliability_smoothing.csv
    reports/tables/reliability_calibration.csv
    reports/tables/reliability_calibration_bins.csv
    reports/figures/reliability_thresholds.png
    reports/figures/reliability_smoothing.png
    reports/figures/reliability_calibration.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.reliability import (
    attach_session_number,
    calibration_metrics,
    calibration_table,
    evaluate_smoothing,
    threshold_sweep,
)


def plot_thresholds(table: pd.DataFrame, output_path: Path) -> None:
    fig, (score_axis, error_axis) = plt.subplots(1, 2, figsize=(12, 4.8))
    score_axis.plot(
        table["threshold"],
        table["balanced_accuracy"],
        marker="o",
        linewidth=1.8,
        label="Balanced accuracy",
    )
    score_axis.plot(
        table["threshold"],
        table["recall_active"],
        marker="s",
        linewidth=1.3,
        label="Active recall",
    )
    score_axis.plot(
        table["threshold"],
        table["recall_sedentary"],
        marker="^",
        linewidth=1.3,
        label="Sedentary recall",
    )
    score_axis.axvline(0.5, color="#777777", linestyle="--", linewidth=1.0, label="Default 0.5")
    score_axis.set_xlabel("Threshold on P(active)")
    score_axis.set_ylabel("Score")
    score_axis.set_ylim(0.95, 1.005)
    score_axis.set_title("Scores across thresholds")
    score_axis.grid(alpha=0.2)
    score_axis.legend(loc="lower left")

    error_axis.plot(
        table["threshold"],
        table["fp"],
        marker="o",
        linewidth=1.5,
        label="False positives",
    )
    error_axis.plot(
        table["threshold"],
        table["fn"],
        marker="s",
        linewidth=1.5,
        label="False negatives",
    )
    error_axis.axvline(0.5, color="#777777", linestyle="--", linewidth=1.0)
    error_axis.set_xlabel("Threshold on P(active)")
    error_axis.set_ylabel("Window count")
    error_axis.set_ylim(bottom=0)
    error_axis.set_title("Error counts across thresholds")
    error_axis.grid(alpha=0.2)
    error_axis.legend(loc="upper right")

    fig.suptitle("Threshold trade-off for the saved Random Forest predictions", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_smoothing(table: pd.DataFrame, output_path: Path) -> None:
    labels = [
        "single window" if row.method == "single_window" else f"{row.method} {row.window}"
        for row in table.itertuples(index=False)
    ]
    colors = [
        "#777777" if method == "single_window" else ("#0072B2" if method == "mean" else "#D55E00")
        for method in table["method"]
    ]

    fig, (error_axis, accuracy_axis) = plt.subplots(1, 2, figsize=(12, 4.8))
    error_axis.bar(labels, table["errors"], color=colors)
    error_axis.set_ylabel("Misclassified windows")
    error_axis.set_title("Errors after trailing smoothing")
    error_axis.tick_params(axis="x", rotation=30)
    error_axis.grid(axis="y", alpha=0.2)
    for index, value in enumerate(table["errors"]):
        error_axis.text(index, value + 0.3, str(int(value)), ha="center", va="bottom", fontsize=9)

    positions = np.arange(len(table))
    accuracy_axis.plot(
        positions,
        table["balanced_accuracy"],
        marker="o",
        linestyle="-",
        color="#0072B2",
    )
    accuracy_axis.set_xticks(positions, labels)
    accuracy_axis.set_ylim(0.996, 1.0)
    accuracy_axis.set_ylabel("Balanced accuracy")
    accuracy_axis.set_title("Balanced accuracy after trailing smoothing")
    accuracy_axis.tick_params(axis="x", rotation=30)
    accuracy_axis.grid(axis="y", alpha=0.2)
    for position, value in zip(positions, table["balanced_accuracy"]):
        accuracy_axis.annotate(
            f"{value:.4f}",
            (position, value),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
        )
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_calibration(
    scores: np.ndarray,
    table: pd.DataFrame,
    summary: dict,
    output_path: Path,
) -> None:
    fig, (reliability_axis, histogram_axis) = plt.subplots(1, 2, figsize=(12, 4.8))
    reliability_axis.plot([0, 1], [0, 1], linestyle="--", color="#777777", label="Perfect calibration")
    non_empty = table[table["n"] > 0]
    reliability_axis.plot(
        non_empty["mean_probability"],
        non_empty["observed_rate"],
        marker="o",
        color="#0072B2",
        linewidth=1.6,
        label="Observed bins",
    )
    reliability_axis.set_xlim(0, 1)
    reliability_axis.set_ylim(0, 1)
    reliability_axis.set_xlabel("Mean predicted P(active)")
    reliability_axis.set_ylabel("Observed active rate")
    reliability_axis.set_title("Reliability diagram")
    reliability_axis.grid(alpha=0.2)
    reliability_axis.legend(loc="upper left")

    histogram_axis.hist(scores, bins=np.linspace(0, 1, 21), color="#009E73", edgecolor="white")
    histogram_axis.set_yscale("log")
    histogram_axis.set_xlabel("Predicted P(active)")
    histogram_axis.set_ylabel("Windows (log scale)")
    histogram_axis.set_title("Distribution of saved probabilities")
    histogram_axis.grid(axis="y", alpha=0.2)

    fig.suptitle(
        "Calibration — "
        f"Brier={summary['brier_score']:.4f}, "
        f"log loss={summary['log_loss']:.4f}, "
        f"ECE={summary['expected_calibration_error']:.4f}",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    predictions = pd.read_parquet(config.PROCESSED_DIR / "primary_test_predictions.parquet")
    features = pd.read_parquet(config.PROCESSED_DIR / "primary_test_features.parquet")
    frame = attach_session_number(predictions, features)

    config.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    thresholds = threshold_sweep(frame["label_int"], frame["proba_active"])
    thresholds.to_csv(config.TABLE_DIR / "reliability_thresholds.csv", index=False)
    plot_thresholds(thresholds, config.FIGURE_DIR / "reliability_thresholds.png")

    smoothing = evaluate_smoothing(frame)
    smoothing.to_csv(config.TABLE_DIR / "reliability_smoothing.csv", index=False)
    plot_smoothing(smoothing, config.FIGURE_DIR / "reliability_smoothing.png")

    summary = calibration_metrics(frame["label_int"], frame["proba_active"])
    bins = calibration_table(frame["label_int"], frame["proba_active"])
    pd.DataFrame([summary]).to_csv(
        config.TABLE_DIR / "reliability_calibration.csv",
        index=False,
    )
    bins.to_csv(config.TABLE_DIR / "reliability_calibration_bins.csv", index=False)
    plot_calibration(
        frame["proba_active"].to_numpy(),
        bins,
        summary,
        config.FIGURE_DIR / "reliability_calibration.png",
    )

    default_row = thresholds.loc[thresholds["threshold"].sub(0.5).abs().idxmin()]
    best_accuracy = thresholds.loc[thresholds["balanced_accuracy"].idxmax()]
    error_counts = thresholds["fp"] + thresholds["fn"]
    fewest_error_count = int(error_counts.min())
    fewest_thresholds = thresholds.loc[error_counts.eq(fewest_error_count), "threshold"].tolist()
    print(
        f"[reliability] default threshold 0.50: "
        f"balanced_accuracy={default_row['balanced_accuracy']:.4f}, "
        f"fn={int(default_row['fn'])}, fp={int(default_row['fp'])}"
    )
    print(
        f"[reliability] best balanced accuracy at threshold {best_accuracy['threshold']:.2f}: "
        f"{best_accuracy['balanced_accuracy']:.4f}, "
        f"fn={int(best_accuracy['fn'])}, fp={int(best_accuracy['fp'])}"
    )
    print(
        f"[reliability] fewest errors ({fewest_error_count}) at thresholds: "
        f"{', '.join(f'{value:.2f}' for value in fewest_thresholds)}"
    )
    print("[reliability] smoothing:")
    print(
        smoothing[
            ["method", "window", "errors", "balanced_accuracy", "fn", "fp"]
        ].to_string(index=False)
    )
    print(
        f"[reliability] calibration: Brier={summary['brier_score']:.4f}, "
        f"log_loss={summary['log_loss']:.4f}, "
        f"ECE={summary['expected_calibration_error']:.4f}"
    )


if __name__ == "__main__":
    main()

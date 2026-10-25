"""Bootstrap uncertainty and per-activity error analysis for the primary model."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config

METRICS = {
    "accuracy": accuracy_score,
    "balanced_accuracy": balanced_accuracy_score,
    "precision_active": lambda y, p: precision_score(y, p, pos_label=1, zero_division=0),
    "recall_active": lambda y, p: recall_score(y, p, pos_label=1, zero_division=0),
    "recall_sedentary": lambda y, p: recall_score(y, p, pos_label=0, zero_division=0),
    "f1_active": lambda y, p: f1_score(y, p, pos_label=1, zero_division=0),
}


def bootstrap(y: np.ndarray, pred: np.ndarray, n_boot: int = 2000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        row = {}
        for name, fn in METRICS.items():
            row[name] = fn(y[idx], pred[idx])
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(boot: pd.DataFrame) -> pd.DataFrame:
    out = []
    for metric in METRICS:
        values = boot[metric].to_numpy()
        out.append(
            {
                "metric": metric,
                "mean": float(np.mean(values)),
                "ci_low": float(np.percentile(values, 2.5)),
                "ci_high": float(np.percentile(values, 97.5)),
            }
        )
    return pd.DataFrame(out)


def main() -> None:
    preds = pd.read_parquet(config.PROCESSED_DIR / "primary_test_predictions.parquet")
    y = preds["label_int"].to_numpy()
    pred = preds["prediction"].to_numpy()

    overall = summarize(bootstrap(y, pred))
    overall.to_csv(config.TABLE_DIR / "primary_confidence_intervals.csv", index=False)

    per_user = []
    for user, group in preds.groupby("user"):
        summary = summarize(bootstrap(group["label_int"].to_numpy(), group["prediction"].to_numpy(), n_boot=1000))
        summary.insert(0, "user", user)
        summary.insert(1, "n", len(group))
        per_user.append(summary)
    per_user_df = pd.concat(per_user, ignore_index=True)
    per_user_df.to_csv(config.TABLE_DIR / "per_user_confidence_intervals.csv", index=False)

    activity = (
        preds.assign(correct=(preds["prediction"] == preds["label_int"]).astype(int))
        .groupby("activity")
        .agg(
            windows=("correct", "size"),
            accuracy=("correct", "mean"),
            mean_proba_active=("proba_active", "mean"),
        )
        .reset_index()
    )
    activity["error_rate"] = 1.0 - activity["accuracy"]
    activity.to_csv(config.TABLE_DIR / "per_activity_errors.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 4))
    sns.barplot(data=activity.sort_values("error_rate", ascending=False), x="activity", y="error_rate", ax=ax, color="#C44E52")
    ax.set_ylabel("window error rate")
    ax.set_title("Where the primary Random Forest makes mistakes")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(config.FIGURE_DIR / "error_by_activity.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    print("Overall 95% bootstrap intervals")
    print(overall.to_string(index=False))
    print("\nPer-activity errors")
    print(activity.sort_values("error_rate", ascending=False).to_string(index=False))
    print(f"\nWrote {config.TABLE_DIR / 'primary_confidence_intervals.csv'}")


if __name__ == "__main__":
    main()

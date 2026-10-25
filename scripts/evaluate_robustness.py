"""Run all robustness scenarios and produce the evaluation matrix."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.evaluation import plot_metric_heatmap, run_robustness_matrix


def main() -> None:
    matrix = run_robustness_matrix(save=True)
    plot_metric_heatmap(matrix, config.FIGURE_DIR / "robustness_matrix.png")
    cols = [
        "scenario", "n", "balanced_accuracy", "recall_active",
        "recall_sedentary", "f1_active", "roc_auc", "pr_auc",
    ]
    cols = [c for c in cols if c in matrix.columns]
    print(matrix[cols].to_string(index=False))


if __name__ == "__main__":
    main()

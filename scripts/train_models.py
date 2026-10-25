"""Train the primary user-held-out models and save report artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.evaluation import plot_confusion_matrix
from src.modeling import load_features, train_primary_model


def main() -> None:
    frame = load_features()
    print(f"[train] features={frame.shape}; phone={len(frame[frame.scope == 'phone']):,}; watch={len(frame[frame.scope == 'watch']):,}")
    payload = train_primary_model(frame)

    rows = []
    for name in ("dummy", "decision_tree", "random_forest"):
        if name in payload:
            row = {"model": name}
            row.update({k: v for k, v in payload[name].items() if k != "per_user"})
            rows.append(row)
    comparison = pd.DataFrame(rows)
    comparison.to_csv(config.TABLE_DIR / "primary_model_comparison.csv", index=False)

    for name, title in (
        ("decision_tree", "Decision Tree — unseen users"),
        ("random_forest", "Random Forest — unseen users"),
    ):
        if name in payload:
            plot_confusion_matrix(
                payload[name],
                title,
                config.FIGURE_DIR / f"confusion_{name}.png",
            )

    metric_cols = ["balanced_accuracy", "recall_active", "recall_sedentary", "f1_active", "roc_auc", "pr_auc"]
    plot_df = comparison.set_index("model")[metric_cols]
    fig, ax = plt.subplots(figsize=(9, 4))
    plot_df.T.plot(kind="bar", ax=ax)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("score")
    ax.set_title("Primary evaluation on held-out users")
    ax.legend(loc="lower right", ncol=3)
    fig.tight_layout()
    fig.savefig(config.FIGURE_DIR / "primary_model_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(json.dumps({k: v for k, v in payload.items() if k in ("train_users", "test_users")}, indent=2))
    print(comparison[["model", "balanced_accuracy", "recall_active", "recall_sedentary", "f1_active", "roc_auc"]].to_string(index=False))


if __name__ == "__main__":
    main()

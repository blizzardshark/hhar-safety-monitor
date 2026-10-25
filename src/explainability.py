"""SHAP explanations for the Random Forest safety monitor."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.features import feature_columns
from src.modeling import load_features, predict_frame


def _select_shap_values(values, expected):
    if isinstance(values, list):
        values = values[1] if len(values) > 1 else values[0]
        if isinstance(expected, (list, np.ndarray)) and np.asarray(expected).ndim > 0:
            expected = np.asarray(expected).ravel()[1] if len(np.asarray(expected).ravel()) > 1 else np.asarray(expected).ravel()[0]
    elif isinstance(values, np.ndarray) and values.ndim == 3:
        values = values[:, :, 1]
        if isinstance(expected, (list, np.ndarray)) and np.asarray(expected).ndim > 0:
            expected = np.asarray(expected).ravel()[1] if len(np.asarray(expected).ravel()) > 1 else np.asarray(expected).ravel()[0]
    return values, expected


def run_shap(
    max_samples: int = 700,
    max_display: int = 20,
    random_state: int = config.RANDOM_STATE,
) -> dict:
    import shap

    model_path = config.MODEL_DIR / "random_forest.joblib"
    if not model_path.exists():
        raise FileNotFoundError("Train the primary model first (scripts/train_models.py).")
    pipe = joblib.load(model_path)
    test = pd.read_parquet(config.PROCESSED_DIR / "primary_test_features.parquet")
    cols = feature_columns(test)
    imputer = pipe.named_steps["imputer"]
    rf = pipe.named_steps["model"]

    X = imputer.transform(test[cols])
    feature_names = list(imputer.get_feature_names_out(cols))
    rng = np.random.default_rng(random_state)
    n = min(max_samples, len(test))
    idx = rng.choice(len(test), size=n, replace=False)
    X_sample = X[idx]
    meta = test.iloc[idx].reset_index(drop=True)

    explainer = shap.TreeExplainer(rf)
    values = explainer.shap_values(X_sample, check_additivity=False)
    values, expected = _select_shap_values(values, explainer.expected_value)

    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    config.TABLE_DIR.mkdir(parents=True, exist_ok=True)

    # Global bar chart
    plt.figure()
    shap.summary_plot(
        values, X_sample, feature_names=feature_names,
        plot_type="bar", max_display=max_display, show=False,
    )
    plt.title("SHAP global importance — active vs. sedentary")
    plt.tight_layout()
    plt.savefig(config.FIGURE_DIR / "shap_bar.png", dpi=180, bbox_inches="tight")
    plt.close()

    # Beeswarm
    plt.figure()
    shap.summary_plot(
        values, X_sample, feature_names=feature_names,
        max_display=max_display, show=False,
    )
    plt.title("SHAP summary — feature direction and spread")
    plt.tight_layout()
    plt.savefig(config.FIGURE_DIR / "shap_summary.png", dpi=180, bbox_inches="tight")
    plt.close()

    importance = (
        pd.DataFrame({"feature": feature_names, "mean_abs_shap": np.abs(values).mean(axis=0)})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    importance.to_csv(config.TABLE_DIR / "shap_feature_importance.csv", index=False)

    top_feature = importance.loc[0, "feature"]
    plt.figure()
    shap.dependence_plot(
        top_feature, values, X_sample, feature_names=feature_names, show=False
    )
    plt.title(f"SHAP dependence — {top_feature}")
    plt.tight_layout()
    plt.savefig(
        config.FIGURE_DIR / f"shap_dependence_{top_feature.replace('/', '_')}.png",
        dpi=180, bbox_inches="tight",
    )
    plt.close()

    pred, proba = predict_frame(pipe, test.iloc[idx].reset_index(drop=True))
    labels = meta["label_int"].to_numpy()
    base_value = expected
    if isinstance(base_value, (list, np.ndarray)):
        arr = np.asarray(base_value).ravel()
        base_value = float(arr[1]) if len(arr) > 1 else float(arr[0])

    def waterfall(row_index: int, title: str, filename: str) -> None:
        exp = shap.Explanation(
            values=values[row_index],
            base_values=base_value,
            data=X_sample[row_index],
            feature_names=feature_names,
        )
        plt.figure()
        shap.plots.waterfall(exp, max_display=15, show=False)
        plt.title(title)
        plt.tight_layout()
        plt.savefig(config.FIGURE_DIR / filename, dpi=180, bbox_inches="tight")
        plt.close()

    false_negatives = np.where((labels == 1) & (pred == 0))[0]
    true_positives = np.where((labels == 1) & (pred == 1))[0]
    if len(false_negatives):
        waterfall(
            int(false_negatives[0]),
            "SHAP local explanation — false negative (active predicted sedentary)",
            "shap_waterfall_false_negative.png",
        )
    else:
        # The 700-window explanation sample may not contain one of the rare
        # false negatives. Pull a real missed window from the full test set so
        # the portfolio still has a concrete error explanation.
        full_pred, full_proba = predict_frame(pipe, test)
        all_false_negatives = np.where(
            (test["label_int"].to_numpy() == 1) & (full_pred == 0)
        )[0]
        if len(all_false_negatives):
            fn_index = int(all_false_negatives[np.argmax(full_proba[all_false_negatives])])
            fn_values = explainer.shap_values(X[[fn_index]], check_additivity=False)
            fn_values, fn_expected = _select_shap_values(fn_values, explainer.expected_value)
            fn_base = fn_expected
            if isinstance(fn_base, (list, np.ndarray)):
                arr = np.asarray(fn_base).ravel()
                fn_base = float(arr[1]) if len(arr) > 1 else float(arr[0])
            exp = shap.Explanation(
                values=np.asarray(fn_values)[0],
                base_values=fn_base,
                data=X[fn_index],
                feature_names=feature_names,
            )
            plt.figure()
            shap.plots.waterfall(exp, max_display=15, show=False)
            plt.title("SHAP local explanation — false negative (active predicted sedentary)")
            plt.tight_layout()
            plt.savefig(
                config.FIGURE_DIR / "shap_waterfall_false_negative.png",
                dpi=180, bbox_inches="tight",
            )
            plt.close()

    if len(true_positives):
        waterfall(
            int(true_positives[0]),
            "SHAP local explanation — true positive (active detected)",
            "shap_waterfall_true_positive.png",
        )

    summary = {
        "n_explained": int(n),
        "top_feature": top_feature,
        "top_10": importance.head(10).to_dict(orient="records"),
        "mean_abs_shap": float(importance["mean_abs_shap"].mean()),
    }
    with open(config.TABLE_DIR / "shap_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    return summary


if __name__ == "__main__":
    print(run_shap())

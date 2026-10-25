"""Generate the five portfolio notebooks from reproducible, lightweight cells."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / "notebooks"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


def write(name: str, cells: list) -> None:
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python (HHAR Monitor)",
            "language": "python",
            "name": "hhar-monitor",
        },
        "language_info": {"name": "python", "version": "3.14"},
    }
    NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NOTEBOOK_DIR / name)
    print(f"wrote {NOTEBOOK_DIR / name}")


def eda() -> None:
    write(
        "01_eda.ipynb",
        [
            md(
                """
# 01 — HHAR Exploratory Data Analysis

**Question:** what does the dataset contain before we model it?

HHAR is a large, heterogeneous wearable dataset. Before training anything we need to know:

- how many rows, users, devices, and activities there are,
- whether the classes are balanced,
- how regularly each device samples,
- how much data is missing or labelled `null`,
- whether signal magnitudes differ across activities.

The heavy work is done by `scripts/run_eda.py`; this notebook reads the saved tables and figures.
"""
            ),
            code(
                """
from pathlib import Path
import pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
TABLES = ROOT / "reports" / "tables"
FIGURES = ROOT / "reports" / "figures"
pd.set_option("display.max_columns", 30)
"""
            ),
            md("## Dataset inventory"),
            code(
                """
summary = pd.read_csv(TABLES / "dataset_summary.csv")
summary
"""
            ),
            md(
                """
Each row is a cleaned sensor sample. The project keeps the `null` ground-truth
class out of the modelling table, so the class counts below are the six real
activities only.
"""
            ),
            code(
                """
class_counts = pd.read_csv(TABLES / "class_counts.csv")
class_counts.groupby(["scope", "activity"])["rows"].sum().unstack(fill_value=0)
"""
            ),
            md("## Activity balance"),
            code("display(Image(filename=str(FIGURES / 'class_balance.png')))"),
            md(
                """
A useful baseline can look strong if one state dominates. That is why the
models are judged with **balanced accuracy** and per-class recall, not only
accuracy.
"""
            ),
            md("## User and device coverage"),
            code("display(Image(filename=str(FIGURES / 'user_device_coverage.png')))"),
            md(
                """
HHAR is not a balanced panel: some users/devices contribute far more samples
than others. Group-aware evaluation is essential because windows from the same
recording are highly correlated.
"""
            ),
            md("## Sampling regularity"),
            code(
                """
sampling = pd.read_csv(TABLES / "sampling_intervals.csv")
sampling.sort_values(["sensor_key", "median_us"]).head(20)
"""
            ),
            code("display(Image(filename=str(FIGURES / 'sampling_intervals.png')))"),
            md(
                """
Phones and watches do not sample at the same rate. This is the main reason the
feature pipeline uses **time-based** windows rather than row counts.
"""
            ),
            md("## Signal magnitude by activity"),
            code("display(Image(filename=str(FIGURES / 'magnitude_by_activity.png')))"),
            md("## Example waveform"),
            code("display(Image(filename=str(FIGURES / 'example_waveform.png')))"),
            md(
                """
The next notebook turns these streams into 5-second windows with tabular
features.
"""
            ),
        ],
    )


def features() -> None:
    write(
        "02_feature_engineering.ipynb",
        [
            md(
                """
# 02 — Windowing and Feature Engineering

A model cannot consume an arbitrarily long, irregular stream. We convert each
recording into **5-second windows** with a **2.5-second step** (50% overlap).

The feature set includes:

- per-axis and magnitude statistics,
- RMS, IQR, zero-crossing rate, signal magnitude area,
- cross-axis correlations,
- causal rolling means and standard deviations,
- spectral features on a uniform 50 Hz grid.

Causal rolling statistics only look backwards, so the same code could run in a
real-time monitor.
"""
            ),
            code(
                """
from pathlib import Path
import json
import pandas as pd
import numpy as np

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "reports" / "tables"

features = pd.read_parquet(PROCESSED / "features_all.parquet")
feature_cols = json.loads((TABLES / "feature_columns.json").read_text())
print(features.shape)
print(len(feature_cols), "model features")
features.head(3)
"""
            ),
            md("## Window counts by scope and state"),
            code(
                """
features.groupby(["scope", "label"]).size().unstack(fill_value=0)
"""
            ),
            md("## Feature groups"),
            code(
                """
groups = {
    "accelerometer": [c for c in feature_cols if c.startswith("acc_")],
    "gyroscope": [c for c in feature_cols if c.startswith("gyro_")],
}
{k: len(v) for k, v in groups.items()}
"""
            ),
            md("## Missingness in the feature table"),
            code(
                """
missing = features[feature_cols].isna().mean().sort_values(ascending=False)
missing.head(15).to_frame("missing_fraction")
"""
            ),
            md(
                """
Windows with too few samples are dropped before this table. The remaining
missing values are handled by a median imputer fitted on the training data only.
The pipeline also adds missingness indicators so the model can learn when a
value was absent rather than merely small.
"""
            ),
            md("## Why no standard scaling?"),
            md(
                """
A decision tree asks threshold questions such as `acc_mag_std <= 2.1`.
Multiplying every value by 10 does not change the ordering, so scaling does not
change the split. Random Forests inherit that property. Scaling would matter for
distance-based models (k-NN, SVM) or coefficient-based models (logistic
regression), which is why we do not apply it blindly here.
"""
            ),
            md("## Group-aware splits"),
            md(
                """
Random window splits leak near-duplicate windows from the same person and
recording into both train and test. The modelling notebook holds out **whole
users** and **whole device families** instead.
"""
            ),
        ],
    )


def modeling() -> None:
    write(
        "03_modeling.ipynb",
        [
            md(
                """
# 03 — Model Training and Grouped Evaluation

Three models are compared:

1. **Dummy majority** — the score to beat.
2. **Decision Tree** — interpretable, axis-aligned splits.
3. **Random Forest** — an ensemble that reduces the variance of one tree.

Hyperparameters are tuned with `GroupKFold` by user. The final test users are
never seen during tuning.
"""
            ),
            code(
                """
from pathlib import Path
import json
import pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
TABLES = ROOT / "reports" / "tables"
FIGURES = ROOT / "reports" / "figures"

comparison = pd.read_csv(TABLES / "primary_model_comparison.csv")
comparison[["model", "balanced_accuracy", "recall_active", "recall_sedentary", "f1_active", "roc_auc", "pr_auc"]]
"""
            ),
            md(
                """
**Positive class = active.** A false negative is an active window predicted as
sedentary. `recall_sedentary` is the recall for the other class. Reporting both
makes the safety trade-off visible.

`PR-AUC` is often more informative than ROC-AUC when classes are imbalanced.
"""
            ),
            md("## Confusion matrices"),
            code(
                """
for name in ("decision_tree", "random_forest"):
    path = FIGURES / f"confusion_{name}.png"
    if path.exists():
        display(Image(filename=str(path)))
"""
            ),
            md("## Model comparison"),
            code("display(Image(filename=str(FIGURES / 'primary_model_comparison.png')))"),
            md("## Robustness matrix"),
            code(
                """
matrix = pd.read_csv(TABLES / "evaluation_matrix.csv")
cols = ["scenario", "n", "balanced_accuracy", "recall_active", "recall_sedentary", "f1_active", "roc_auc", "pr_auc"]
matrix[[c for c in cols if c in matrix.columns]]
"""
            ),
            code("display(Image(filename=str(FIGURES / 'robustness_matrix.png')))"),
            md(
                """
The random-window split is deliberately included as a **leaky baseline**. It
should look better than the grouped splits; that gap is the point.
"""
            ),
        ],
    )


def explainability() -> None:
    write(
        "04_explainability.ipynb",
        [
            md(
                """
# 04 — SHAP and Error Analysis

SHAP answers two different questions:

- **Global:** which features does the model rely on across many windows?
- **Local:** why did this particular window receive its prediction?

We use `TreeExplainer` on the Random Forest. For a binary model, SHAP values
describe each feature's contribution to the active-vs-sedentary score.
"""
            ),
            code(
                """
from pathlib import Path
import pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
TABLES = ROOT / "reports" / "tables"
FIGURES = ROOT / "reports" / "figures"

importance = pd.read_csv(TABLES / "shap_feature_importance.csv")
importance.head(20)
"""
            ),
            md("## Global SHAP importance"),
            code("display(Image(filename=str(FIGURES / 'shap_bar.png')))"),
            code("display(Image(filename=str(FIGURES / 'shap_summary.png')))"),
            md(
                """
The beeswarm shows both importance and direction: each point is a window, the
horizontal position is the SHAP contribution, and colour is the feature value.
"""
            ),
            md("## Dependence plot"),
            code(
                """
dependence = sorted(FIGURES.glob("shap_dependence_*.png"))
if dependence:
    display(Image(filename=str(dependence[0])))
"""
            ),
            md("## Local explanations"),
            code(
                """
for filename in ("shap_waterfall_false_negative.png", "shap_waterfall_true_positive.png"):
    path = FIGURES / filename
    if path.exists():
        display(Image(filename=str(path)))
"""
            ),
            md(
                """
A waterfall explains one prediction by starting from the model's base value and
adding feature contributions. This is useful for error analysis: it shows
whether a missed active window looked sedentary because of weak motion, a
sensor gap, or a device-specific pattern.
"""
            ),
            md("## Error analysis by activity"),
            code(
                """
preds = pd.read_parquet(ROOT / "data" / "processed" / "primary_test_predictions.parquet")
preds["correct"] = (preds["prediction"] == preds["label_int"]).astype(int)
preds.groupby(["activity", "label"]).agg(
    windows=("correct", "size"),
    accuracy=("correct", "mean"),
    mean_proba_active=("proba_active", "mean"),
).reset_index()
"""
            ),
            md("## What the matrix says"),
            md(
                """
Use `reports/tables/evaluation_matrix.csv` to compare unseen users, unseen
devices, phone-to-watch transfer, missing gyroscope, feature dropout, and
orientation rotation. The model card records the limitations that no single
score can capture.
"""
            ),
        ],
    )


def demo() -> None:
    write(
        "05_portfolio_demo.ipynb",
        [
            md(
                """
# 05 — Portfolio Demo: One Window, One Decision

This is the shortest guided path through the project. It uses the trained model
and one held-out phone window to answer three questions:

1. What did the sensors record?
2. What did the model predict, and how confident was it?
3. Which features pushed that individual decision?

The app in `app.py` provides the same interaction in Streamlit. This notebook is
the reproducible, written version.
"""
            ),
            md(
                """
## Load the local artifacts

The model, processed features, and raw signal sample are intentionally
Git-ignored. Run the main pipeline first if they are missing.

The demo catalog contains all **8,446 held-out windows**. Only **490** also have
a sampled raw accelerometer window for plotting.
"""
            ),
            code(
                """
import sys
import warnings
from pathlib import Path

import pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

warnings.filterwarnings("ignore", message=".*IProgress not found.*")

from src.demo import DemoBundle, plot_contributions, plot_signal, state_label

bundle = DemoBundle.load(ROOT)
catalog = bundle.catalog

print(f"{len(catalog):,} held-out windows")
print(f"{catalog['raw_index'].notna().sum():,} windows with a saved raw signal")
catalog[["user", "device", "activity", "label", "prediction", "proba_active", "raw_index"]].head()
"""
            ),
            md(
                """
## Choose a concrete window

We deliberately start with a correctly classified **walking** window. It is an
easy example, which makes the signal and explanation easier to read. Later we
show the rare windows the model gets wrong.
"""
            ),
            code(
                """
available = catalog[catalog["raw_index"].notna()]
walking = available[(available["activity"] == "walking") & (available["prediction"] == 1)]
main = walking.sort_values("proba_active", ascending=False).iloc[0]

row_index = int(main["row_index"])
selection = bundle.selection(row_index)
selection.metadata.to_frame("value")
"""
            ),
            md("## Make a live prediction"),
            code(
                """
prediction, proba_active = bundle.predict(row_index)
actual = int(selection.metadata["label_int"])

pd.DataFrame(
    {
        "true_state": [state_label(actual)],
        "predicted_state": [state_label(prediction)],
        "p_active": [round(proba_active, 4)],
        "confidence": [round(proba_active if prediction == 1 else 1 - proba_active, 4)],
        "correct": [prediction == actual],
    }
)
"""
            ),
            md(
                """
## Look at the raw window

The model never sees this drawing. It sees the engineered features computed from
the same five-second stream. The plot is here to make the input tangible.
"""
            ),
            code(
                """
fig = plot_signal(
    selection.signal,
    title=f"Phone accelerometer — {selection.metadata['activity']} — user {selection.metadata['user']}",
)
fig
"""
            ),
            md(
                """
## Explain the decision

SHAP starts at the model's average output and adds one contribution per feature.
Positive values push toward **active**; negative values push toward
**sedentary**. The model uses both motion intensity and axis-specific shape.
"""
            ),
            code(
                """
explanation = bundle.explain(row_index)

print(f"SHAP base value: {explanation.base_value:.3f}")
display(explanation.contributions)
plot_contributions(explanation.contributions, title="Why this window was classified as active")
"""
            ),
            md(
                """
The leading features are familiar from the global SHAP analysis:
`acc_mag_iqr`, `acc_x_rollstd_mean`, and `acc_mag_rollstd_mean`. They describe
motion intensity and variability, not the raw device orientation alone.

## Where the model fails

There are only two misclassified windows among the 490 with saved raw signals:
one false negative and one false positive. They are useful because they show the
difference between an aggregate score and a single decision.
"""
            ),
            code(
                """
errors = available[available["prediction"] != available["label_int"]]
errors[["user", "device", "activity", "label", "prediction", "proba_active"]].sort_values(
    "proba_active"
)
"""
            ),
            code(
                """
failed = errors.sort_values("proba_active").iloc[0]
failed_selection = bundle.selection(int(failed["row_index"]))
failed_explanation = bundle.explain(int(failed["row_index"]))

print(
    f"True: {state_label(int(failed['label_int']))} | "
    f"Predicted: {state_label(int(failed['prediction']))} | "
    f"P(active): {failed['proba_active']:.3f}"
)
plot_signal(
    failed_selection.signal,
    title=f"False negative — {failed['activity']} — user {failed['user']}",
)
"""
            ),
            md(
                """
The false negative is a biking window with very weak motion in this five-second
slice. The model sees low accelerometer variability and predicts sedentary. This
is a reminder that a high aggregate score still leaves individual safety-relevant
errors, and that the threshold should be chosen from the real cost of a missed
active window.

## The result that matters

The in-domain score is high. The important question is what happens when the
device or coordinate frame changes.
"""
            ),
            code(
                """
matrix = pd.read_csv(ROOT / "reports" / "tables" / "evaluation_matrix.csv")
labels = {
    "user_holdout_primary": "Unseen users",
    "random_window_split": "Random window split (leaky)",
    "phone_to_watch": "Phone → watch",
    "gyro_unavailable": "Gyroscope unavailable",
    "feature_dropout_30pct": "30% feature dropout",
    "magnitude_only_user_holdout": "Magnitude-only, unseen users",
    "magnitude_only_phone_to_watch": "Magnitude-only, phone → watch",
    "orientation_original_sample": "Original windows",
    "orientation_rotated": "Randomly rotated windows",
    "orientation_original_magnitude_only": "Magnitude-only, original",
    "orientation_rotated_magnitude_only": "Magnitude-only, rotated",
}
robustness = matrix[matrix["scenario"].isin(labels)].copy()
robustness["scenario"] = robustness["scenario"].map(labels)
robustness[["scenario", "n", "balanced_accuracy", "recall_active", "recall_sedentary"]]
"""
            ),
            code(
                """
display(Image(filename=str(ROOT / "reports" / "figures" / "robustness_matrix.png")))
"""
            ),
            md(
                """
## What to remember

- The model reaches **0.997** balanced accuracy on unseen users.
- Full-feature phone-to-watch transfer collapses to **0.587**.
- A magnitude-only model recovers **0.958**, showing that much of the failure is
  coordinate-frame dependence.
- Random 3D rotation drops the full model from **0.995** to **0.795**, while the
  magnitude-only model stays at **0.992**.
- The app lets you inspect any of the 490 saved raw windows, including the two
  visible errors.

To launch the interactive version:

```bash
streamlit run app.py
```

This is a portfolio demonstration, not clinical validation. The model is not a
medical device.
"""
            ),
        ],
    )


if __name__ == "__main__":
    eda()
    features()
    modeling()
    explainability()
    demo()

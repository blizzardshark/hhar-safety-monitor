"""Interactive Streamlit demo for the placement-agnostic safety monitor.

Run locally from the project root:

    streamlit run app.py

The app reads the Git-ignored model and processed data produced by the main
pipeline. It does not retrain or download anything.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src import config
from src.demo import (
    DemoArtifactsMissing,
    DemoBundle,
    plot_contributions,
    plot_signal,
    state_label,
)

ROOT = Path(__file__).resolve().parent

ROBUSTNESS_LABELS = {
    "user_holdout_primary": "Unseen users",
    "random_window_split": "Random window split (leaky)",
    "phone_to_watch": "Phone to watch",
    "gyro_unavailable": "Gyroscope unavailable",
    "feature_dropout_30pct": "30% feature dropout",
    "magnitude_only_user_holdout": "Magnitude-only, unseen users",
    "magnitude_only_phone_to_watch": "Magnitude-only, phone to watch",
    "orientation_original_sample": "Original windows",
    "orientation_rotated": "Randomly rotated windows",
    "orientation_original_magnitude_only": "Magnitude-only, original",
    "orientation_rotated_magnitude_only": "Magnitude-only, rotated",
}


@st.cache_resource(show_spinner=False)
def load_bundle() -> DemoBundle:
    return DemoBundle.load(ROOT)


@st.cache_data(show_spinner=False)
def load_robustness_table() -> pd.DataFrame | None:
    path = ROOT / "reports" / "tables" / "evaluation_matrix.csv"
    return pd.read_csv(path) if path.exists() else None


def window_label(row: pd.Series) -> str:
    return (
        f"{row['activity']} · {row['label']} · user {row['user']} · "
        f"p(active)={row['proba_active']:.2f}"
    )


def prediction_message(prediction: int, actual: int) -> tuple[str, str]:
    if prediction == actual:
        return "success", "Correct prediction."
    if actual == 1:
        return "error", "False negative: an active window was classified as sedentary."
    return "warning", "False positive: a sedentary window was classified as active."


def show_signal(selection) -> None:
    if selection.signal is None:
        st.warning("The sampled raw waveform is not available for this window.")
        return
    st.pyplot(
        plot_signal(
            selection.signal,
            title=(
                f"Phone accelerometer · {selection.metadata['activity']} · "
                f"user {selection.metadata['user']}"
            ),
        ),
        clear_figure=True,
    )
    st.caption(
        "The model does not receive this plot. It receives the engineered features "
        "computed from the same five-second window."
    )


def show_explanation(bundle: DemoBundle, row_index: int) -> None:
    with st.spinner("Computing the local SHAP explanation..."):
        explanation = bundle.explain(row_index)

    st.caption(
        "SHAP starts from the model's average output and adds each feature's "
        f"contribution. Base value: {explanation.base_value:.3f}."
    )
    st.pyplot(
        plot_contributions(
            explanation.contributions,
            title="Why did the model make this decision?",
        ),
        clear_figure=True,
    )
    table = explanation.contributions[["feature", "value", "contribution", "direction"]].copy()
    st.dataframe(
        table,
        hide_index=True,
        column_config={
            "feature": "Feature",
            "value": st.column_config.NumberColumn("Feature value", format="%.3f"),
            "contribution": st.column_config.NumberColumn("SHAP contribution", format="%.4f"),
            "direction": "Direction",
        },
    )
    st.caption(
        "Positive values push the prediction toward active; negative values push it "
        "toward sedentary. These are model explanations, not causal effects."
    )


def show_robustness() -> None:
    matrix = load_robustness_table()
    if matrix is None:
        st.warning("Robustness results are missing. Run `scripts/evaluate_robustness.py` first.")
        return

    rows = matrix[matrix["scenario"].isin(ROBUSTNESS_LABELS)].copy()
    rows["scenario"] = rows["scenario"].map(ROBUSTNESS_LABELS)
    table = rows[
        ["scenario", "n", "balanced_accuracy", "recall_active", "recall_sedentary"]
    ].rename(
        columns={
            "scenario": "Scenario",
            "n": "Windows",
            "balanced_accuracy": "Balanced accuracy",
            "recall_active": "Active recall",
            "recall_sedentary": "Sedentary recall",
        }
    )
    st.dataframe(
        table,
        hide_index=True,
        column_config={
            "Windows": st.column_config.NumberColumn(format="%d"),
            "Balanced accuracy": st.column_config.NumberColumn(format="%.3f"),
            "Active recall": st.column_config.NumberColumn(format="%.3f"),
            "Sedentary recall": st.column_config.NumberColumn(format="%.3f"),
        },
    )

    figure = ROOT / "reports" / "figures" / "robustness_matrix.png"
    if figure.exists():
        st.image(str(figure), caption="Balanced accuracy across evaluation scenarios")

    st.markdown(
        """
**The key failure:** full-feature phone-to-watch transfer falls to **0.587**
balanced accuracy. The model still finds active windows, but it labels most
sedentary watch windows as active. Keeping only magnitude and signal-magnitude-area
features recovers **0.958**, pointing to coordinate-frame dependence rather than a
failure to recognise activity.
"""
    )


def show_about() -> None:
    st.markdown(
        """
### What this app shows

This is a portfolio demo for an active-vs-sedentary wearable monitor. It loads one
of the held-out phone windows, runs the trained Random Forest, and shows the SHAP
features behind that individual decision.

The scientific result is not the high in-domain score. It is the robustness
matrix: the model transfers well to new users and new phone hardware, but
full-feature phone-to-watch transfer collapses. An orientation-invariant
magnitude-only model recovers most of that performance.

### Data and model

- **Dataset:** UCI HHAR, six activities mapped to active and sedentary.
- **Primary model:** Random Forest trained on phone windows from six users.
- **Evaluation:** whole held-out users, never random windows.
- **Explanations:** SHAP `TreeExplainer`.

### Important limits

HHAR contains scripted activities and overlapping windows. These results are
evidence about a modelling workflow, not clinical validation. The model is not a
medical device and must not be used for diagnosis or emergency response.

**Author:** Mayank Acharya
"""
    )


def main() -> None:
    st.set_page_config(
        page_title="HHAR Safety Monitor",
        page_icon="🏃",
        layout="wide",
    )
    st.markdown(
        """
<style>
.block-container {padding-top: 1.8rem; padding-bottom: 2rem;}
[data-testid="stMetricValue"] {font-size: 1.45rem;}
</style>
""",
        unsafe_allow_html=True,
    )

    st.title("Placement-Agnostic Safety Monitor")
    st.markdown(
        "**Active vs. sedentary recognition under user, device, and orientation shift**"
    )
    st.caption("Interactive portfolio demo · Mayank Acharya · UCI HHAR")

    try:
        bundle = load_bundle()
    except DemoArtifactsMissing as exc:
        st.error("The local demo artifacts are missing.")
        st.code(str(exc))
        st.info(
            "Run the download, feature-building, and training steps from the README, "
            "then restart the app."
        )
        st.stop()

    catalog = bundle.catalog
    available = catalog[catalog["raw_index"].notna()].copy()

    st.sidebar.header("Pick a held-out window")
    activity = st.sidebar.selectbox(
        "Activity",
        ["Any"] + config.ACTIVITIES,
        index=0,
    )
    state_choice = st.sidebar.radio(
        "True state",
        ["Any", "active", "sedentary"],
        index=1,
        horizontal=True,
    )
    only_errors = st.sidebar.checkbox("Only misclassified windows", value=False)

    filtered = available
    if activity != "Any":
        filtered = filtered[filtered["activity"] == activity]
    if state_choice != "Any":
        filtered = filtered[filtered["label"] == state_choice]
    if only_errors:
        filtered = filtered[filtered["correct"] == 0]
    filtered = filtered.sort_values(["user", "activity", "row_index"]).reset_index(drop=True)

    if filtered.empty:
        st.sidebar.warning("No saved raw windows match those filters.")
        st.info(
            "There are 490 held-out phone windows with saved raw signals. "
            "Try clearing a filter."
        )
        st.stop()

    labels = {
        int(row["row_index"]): window_label(row)
        for _, row in filtered.iterrows()
    }
    selected_row = st.sidebar.selectbox(
        "Window",
        options=filtered["row_index"].astype(int).tolist(),
        format_func=lambda value: labels[int(value)],
    )
    st.sidebar.caption(
        "This app is local-only: the model and processed data are intentionally "
        "Git-ignored."
    )

    selection = bundle.selection(int(selected_row))
    metadata = selection.metadata
    prediction, proba_active = bundle.predict(int(selected_row))
    actual = int(metadata["label_int"])
    confidence = proba_active if prediction == 1 else 1.0 - proba_active

    st.subheader(f"{metadata['activity'].title()} · user {metadata['user']}")
    st.caption(
        f"{metadata['device']} · {int(metadata['n_samples_acc'])} accelerometer samples · "
        f"window start {pd.to_datetime(int(metadata['window_start_ns']), unit='ns')}"
    )

    metric_columns = st.columns(4)
    metric_columns[0].metric("True state", state_label(actual))
    metric_columns[1].metric("Model prediction", state_label(prediction))
    metric_columns[2].metric("P(active)", f"{proba_active:.3f}")
    metric_columns[3].metric("Confidence", f"{confidence:.1%}")

    level, message = prediction_message(prediction, actual)
    getattr(st, level)(message)
    st.progress(min(max(confidence, 0.0), 1.0), text=f"Model confidence: {confidence:.1%}")

    signal_tab, explanation_tab, robustness_tab, about_tab = st.tabs(
        ["Signal", "Why this prediction?", "Robustness", "About"]
    )
    with signal_tab:
        show_signal(selection)
        st.caption(
            "Raw signal is available for a fixed sample of 490 held-out phone "
            "windows; the model was evaluated on all 8,446 held-out windows."
        )
    with explanation_tab:
        show_explanation(bundle, int(selected_row))
    with robustness_tab:
        show_robustness()
    with about_tab:
        show_about()


if __name__ == "__main__":
    main()

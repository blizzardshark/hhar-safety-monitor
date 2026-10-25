"""Evaluation metrics and the placement/robustness matrix."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src import config
from src.features import feature_columns, features_from_raw_arrays
from src.modeling import (
    fit_pipeline,
    load_features,
    make_pipeline,
    predict_frame,
    split_users,
)


def evaluate_predictions(y_true, y_pred, y_score=None) -> dict:
    """Compute the metrics we will report for every experiment.

    Positive class = active. For a safety monitor, per-class recall matters more
    than raw accuracy, so we report both active and sedentary recall.
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    out = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_active": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_active": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_active": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_sedentary": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "false_negative_rate_active": float(fn / (fn + tp)) if (fn + tp) else float("nan"),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    if y_score is not None and len(np.unique(y_true)) == 2:
        out["roc_auc"] = float(roc_auc_score(y_true, y_score))
        out["pr_auc"] = float(average_precision_score(y_true, y_score))
        out["brier"] = float(brier_score_loss(y_true, y_score))
    else:
        out["roc_auc"] = float("nan")
        out["pr_auc"] = float("nan")
        out["brier"] = float("nan")
    return out


def _rf_from_params(params: dict) -> RandomForestClassifier:
    clean = {k.replace("model__", ""): v for k, v in (params or {}).items()}
    clean.setdefault("n_estimators", 250)
    clean.setdefault("max_depth", 20)
    clean.setdefault("min_samples_leaf", 2)
    clean.setdefault("max_features", "sqrt")
    clean.setdefault("class_weight", "balanced_subsample")
    clean.setdefault("random_state", config.RANDOM_STATE)
    clean["n_jobs"] = 4
    return RandomForestClassifier(**clean)


def load_primary_assets():
    metrics_path = config.TABLE_DIR / "primary_metrics.json"
    with open(metrics_path) as fh:
        primary = json.load(fh)
    model = joblib.load(config.MODEL_DIR / "random_forest.joblib")
    test = pd.read_parquet(config.PROCESSED_DIR / "primary_test_features.parquet")
    return primary, model, test


def _scenario(name: str, metrics: dict, notes: str = "") -> dict:
    row = {"scenario": name, "notes": notes}
    row.update(metrics)
    return row


def run_random_split(frame: pd.DataFrame, rf_params: dict) -> dict:
    phone = frame[frame["scope"] == "phone"].reset_index(drop=True)
    train, test = train_test_split(
        phone, test_size=0.25, random_state=config.RANDOM_STATE, stratify=phone["label_int"]
    )
    pipe = fit_pipeline(train.reset_index(drop=True), _rf_from_params(rf_params))
    pred, proba = predict_frame(pipe, test.reset_index(drop=True))
    return _scenario(
        "random_window_split",
        evaluate_predictions(test["label_int"].to_numpy(), pred, proba),
        "Deliberately leaky baseline: windows from the same users appear in train and test.",
    )


def run_device_holdout(frame: pd.DataFrame, rf_params: dict) -> list[dict]:
    phone = frame[frame["scope"] == "phone"].reset_index(drop=True)
    rows = []
    for family in sorted(phone["device_family"].dropna().unique()):
        train = phone[phone["device_family"] != family].reset_index(drop=True)
        test = phone[phone["device_family"] == family].reset_index(drop=True)
        if len(test) < 50 or train["label_int"].nunique() < 2 or test["label_int"].nunique() < 2:
            continue
        print(f"[robustness] device holdout {family}: train={len(train)} test={len(test)}", flush=True)
        pipe = fit_pipeline(train, _rf_from_params(rf_params))
        pred, proba = predict_frame(pipe, test)
        rows.append(
            _scenario(
                f"device_holdout_{family}",
                evaluate_predictions(test["label_int"].to_numpy(), pred, proba),
                "Unseen hardware family; model trained on the remaining phone families.",
            )
        )
    return rows


def run_phone_to_watch(frame: pd.DataFrame, rf_params: dict) -> dict | None:
    phone = frame[frame["scope"] == "phone"].reset_index(drop=True)
    watch = frame[frame["scope"] == "watch"].reset_index(drop=True)
    if len(watch) < 50 or watch["label_int"].nunique() < 2:
        return None
    print(f"[robustness] phone -> watch: train={len(phone)} test={len(watch)}", flush=True)
    pipe = fit_pipeline(phone, _rf_from_params(rf_params))
    pred, proba = predict_frame(pipe, watch)
    return _scenario(
        "phone_to_watch",
        evaluate_predictions(watch["label_int"].to_numpy(), pred, proba),
        "Domain shift: train on phone sensors, test on watch sensors.",
    )


def run_missing_gyro(model, test: pd.DataFrame) -> dict:
    test = test.copy()
    gyro_cols = [c for c in feature_columns(test) if c.startswith("gyro_")]
    test[gyro_cols] = np.nan
    pred, proba = predict_frame(model, test)
    return _scenario(
        "gyro_unavailable",
        evaluate_predictions(test["label_int"].to_numpy(), pred, proba),
        "All gyroscope features masked at inference; imputer fills them with training medians.",
    )


def run_random_feature_dropout(model, test: pd.DataFrame, fraction: float = 0.30) -> dict:
    test = test.copy()
    cols = feature_columns(test)
    rng = np.random.default_rng(config.RANDOM_STATE)
    mask = rng.random((len(test), len(cols))) < fraction
    test[cols] = test[cols].mask(mask)
    pred, proba = predict_frame(model, test)
    return _scenario(
        f"feature_dropout_{int(fraction * 100)}pct",
        evaluate_predictions(test["label_int"].to_numpy(), pred, proba),
        "Random 30% of feature values masked per window to mimic intermittent dropouts.",
    )


def run_magnitude_only(frame: pd.DataFrame, rf_params: dict) -> dict | None:
    phone = frame[frame["scope"] == "phone"].reset_index(drop=True)
    train, test, _, _ = split_users(phone)
    cols = [c for c in feature_columns(phone) if "_mag_" in c or c.endswith("_sma")]
    if len(cols) < 5:
        return None
    rf = _rf_from_params(rf_params)
    pipe = make_pipeline(rf)
    pipe.fit(train[cols], train["label_int"].to_numpy())
    pred = pipe.predict(test[cols])
    proba = pipe.predict_proba(test[cols])[:, 1]
    row = _scenario(
        "magnitude_only_user_holdout",
        evaluate_predictions(test["label_int"].to_numpy(), pred, proba),
        "Ablation using orientation-invariant magnitude/SMA features only.",
    )
    joblib.dump(pipe, config.MODEL_DIR / "magnitude_only.joblib")
    return row


def run_magnitude_only_transfer(frame: pd.DataFrame, rf_params: dict) -> dict | None:
    """Train only on magnitude features, then transfer from phone to watch."""
    phone = frame[frame["scope"] == "phone"].reset_index(drop=True)
    watch = frame[frame["scope"] == "watch"].reset_index(drop=True)
    cols = [c for c in feature_columns(frame) if "_mag_" in c or c.endswith("_sma")]
    if len(watch) < 50 or len(cols) < 5:
        return None
    rf = _rf_from_params(rf_params)
    pipe = make_pipeline(rf)
    pipe.fit(phone[cols], phone["label_int"].to_numpy())
    pred = pipe.predict(watch[cols])
    proba = pipe.predict_proba(watch[cols])[:, 1]
    return _scenario(
        "magnitude_only_phone_to_watch",
        evaluate_predictions(watch["label_int"].to_numpy(), pred, proba),
        "Phone-to-watch transfer using only orientation-invariant magnitude/SMA features.",
    )


def _rotation_matrix(rng: np.random.Generator) -> np.ndarray:
    # Uniform random rotation from a normalized quaternion.
    q = rng.normal(size=4)
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def run_rotation_stress(model, test: pd.DataFrame, sample_limit: int = 1200) -> list[dict]:
    """Rotate raw accelerometer windows and recompute their features.

    This is an inference-time stress test: the model and gyro features stay
    fixed, while accelerometer orientation changes.
    """
    raw_path = config.PROCESSED_DIR / "raw_accel_windows.npz"
    if not raw_path.exists():
        print("[robustness] raw window sample not found; skipping rotation test", flush=True)
        return []

    data = np.load(raw_path, allow_pickle=True)
    raw = pd.DataFrame(
        {
            "user": data["user"],
            "model": data["model"],
            "device": data["device"],
            "activity": data["activity"],
            "label": data["label"],
            "window_start_ns": data["window_start_ns"],
        }
    )
    keys = ["user", "model", "device", "activity", "window_start_ns"]
    merged = raw.merge(
        test[keys + ["label_int"] + feature_columns(test)],
        on=keys,
        how="inner",
    )
    if len(merged) > sample_limit:
        merged = merged.sample(sample_limit, random_state=config.RANDOM_STATE).reset_index(drop=True)
    if merged.empty:
        return []

    rng = np.random.default_rng(config.RANDOM_STATE)
    rotated_rows = []
    for _, row in merged.iterrows():
        # The raw sample and merged frame can be in different orders; use the
        # metadata key to look up the original arrays.
        match = np.where(
            (data["user"] == row["user"])
            & (data["device"] == row["device"])
            & (data["activity"] == row["activity"])
            & (data["window_start_ns"] == row["window_start_ns"])
        )[0]
        if len(match) == 0:
            continue
        idx = int(match[0])
        n = int(data["lengths"][idx])
        xyz = np.column_stack(
            [data["x"][idx, :n], data["y"][idx, :n], data["z"][idx, :n]]
        ).astype(float)
        xyz = np.nan_to_num(xyz, nan=0.0)
        xyz = xyz @ _rotation_matrix(rng).T
        median_dt = row.get("median_dt_acc", 0.01)
        median_dt = float(median_dt) if pd.notna(median_dt) and float(median_dt) > 0 else 0.01
        if "creation_time" in data.files:
            timestamps = data["creation_time"][idx, :n].astype(np.int64)
        else:
            timestamps = np.arange(n, dtype=np.int64) * int(round(1e9 * median_dt))
        feats = features_from_raw_arrays(
            xyz[:, 0], xyz[:, 1], xyz[:, 2], prefix="acc", timestamps=timestamps
        )
        out = row.copy()
        for k, v in feats.items():
            if k in out.index:
                out[k] = v
        rotated_rows.append(out)

    if not rotated_rows:
        return []
    rotated = pd.DataFrame(rotated_rows)
    # Baseline on exactly the same sample, before rotation.
    base_pred, base_proba = predict_frame(model, merged)
    rot_pred, rot_proba = predict_frame(model, rotated)
    rows = [
        _scenario(
            "orientation_original_sample",
            evaluate_predictions(merged["label_int"].to_numpy(), base_pred, base_proba),
            "Same sampled windows as the rotation test, before rotation.",
        ),
        _scenario(
            "orientation_rotated",
            evaluate_predictions(rotated["label_int"].to_numpy(), rot_pred, rot_proba),
            "Random 3D rotation of accelerometer windows; gyro features unchanged.",
        ),
    ]

    mag_path = config.MODEL_DIR / "magnitude_only.joblib"
    if mag_path.exists():
        mag_model = joblib.load(mag_path)
        mag_cols = [c for c in feature_columns(merged) if "_mag_" in c or c.endswith("_sma")]
        if mag_cols:
            mag_base_pred = mag_model.predict(merged[mag_cols])
            mag_base_proba = mag_model.predict_proba(merged[mag_cols])[:, 1]
            mag_rot_pred = mag_model.predict(rotated[mag_cols])
            mag_rot_proba = mag_model.predict_proba(rotated[mag_cols])[:, 1]
            rows.extend(
                [
                    _scenario(
                        "orientation_original_magnitude_only",
                        evaluate_predictions(merged["label_int"].to_numpy(), mag_base_pred, mag_base_proba),
                        "Magnitude-only model on the same sampled windows before rotation.",
                    ),
                    _scenario(
                        "orientation_rotated_magnitude_only",
                        evaluate_predictions(rotated["label_int"].to_numpy(), mag_rot_pred, mag_rot_proba),
                        "Magnitude-only model after rotating accelerometer windows.",
                    ),
                ]
            )
    return rows


def run_robustness_matrix(save: bool = True) -> pd.DataFrame:
    frame = load_features()
    primary, model, test = load_primary_assets()
    rf_params = primary.get("rf_params", {})
    rows = []

    print("[robustness] primary user holdout", flush=True)
    rows.append(
        _scenario(
            "user_holdout_primary",
            {k: primary["random_forest"][k] for k in primary["random_forest"] if k != "per_user"},
            f"Unseen users: {', '.join(primary['test_users'])}.",
        )
    )

    print("[robustness] random leaky split", flush=True)
    rows.append(run_random_split(frame, rf_params))

    print("[robustness] device holdout", flush=True)
    rows.extend(run_device_holdout(frame, rf_params))

    print("[robustness] phone to watch", flush=True)
    p2w = run_phone_to_watch(frame, rf_params)
    if p2w:
        rows.append(p2w)

    print("[robustness] missing gyro", flush=True)
    rows.append(run_missing_gyro(model, test))
    print("[robustness] feature dropout", flush=True)
    rows.append(run_random_feature_dropout(model, test))

    print("[robustness] magnitude-only ablation", flush=True)
    mag = run_magnitude_only(frame, rf_params)
    if mag:
        rows.append(mag)
    print("[robustness] magnitude-only phone -> watch", flush=True)
    mag_transfer = run_magnitude_only_transfer(frame, rf_params)
    if mag_transfer:
        rows.append(mag_transfer)

    print("[robustness] orientation stress", flush=True)
    rows.extend(run_rotation_stress(model, test))

    matrix = pd.DataFrame(rows)
    if save:
        config.TABLE_DIR.mkdir(parents=True, exist_ok=True)
        matrix.to_csv(config.TABLE_DIR / "evaluation_matrix.csv", index=False)
        with open(config.TABLE_DIR / "evaluation_matrix.json", "w") as fh:
            json.dump(rows, fh, indent=2, default=str)
        print(f"[robustness] wrote {config.TABLE_DIR / 'evaluation_matrix.csv'}", flush=True)
    return matrix


def plot_confusion_matrix(metrics: dict, title: str, path: Path) -> None:
    cm = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Pred sedentary", "Pred active"],
        yticklabels=["True sedentary", "True active"],
        ax=ax,
    )
    ax.set_title(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_metric_heatmap(matrix: pd.DataFrame, path: Path) -> None:
    metric_cols = [
        "balanced_accuracy", "recall_active", "recall_sedentary",
        "f1_active", "roc_auc", "pr_auc",
    ]
    available = [c for c in metric_cols if c in matrix.columns]
    if not available:
        return
    plot_df = matrix.set_index("scenario")[available].copy()
    fig, ax = plt.subplots(figsize=(10, max(4, 0.45 * len(plot_df))))
    sns.heatmap(
        plot_df.astype(float),
        annot=True,
        fmt=".2f",
        cmap="RdYlGn",
        vmin=0,
        vmax=1,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Robustness matrix: active vs. sedentary HHAR")
    ax.set_xlabel("")
    ax.set_ylabel("")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)

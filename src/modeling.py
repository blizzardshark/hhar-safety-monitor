"""Group-aware model training and robustness experiments."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src import config
from src.features import feature_columns


def load_features(path: Path | None = None) -> pd.DataFrame:
    path = path or config.PROCESSED_DIR / "features_all.parquet"
    frame = pd.read_parquet(path)
    frame["label_int"] = frame["label"].map(config.STATE_TO_INT).astype(int)
    return frame


def split_users(
    frame: pd.DataFrame,
    test_fraction: float = config.TEST_USER_FRACTION,
    random_state: int = config.RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    """Hold out whole users so windows from the same person never leak."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_fraction, random_state=random_state)
    train_idx, test_idx = next(splitter.split(frame, groups=frame["user"]))
    train = frame.iloc[train_idx].reset_index(drop=True)
    test = frame.iloc[test_idx].reset_index(drop=True)
    return train, test, sorted(train["user"].unique()), sorted(test["user"].unique())


def make_pipeline(estimator) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("model", estimator),
        ]
    )


def fit_pipeline(train: pd.DataFrame, estimator) -> Pipeline:
    cols = feature_columns(train)
    pipe = make_pipeline(estimator)
    pipe.fit(train[cols], train["label_int"].to_numpy())
    return pipe


def predict_frame(pipe: Pipeline, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    cols = feature_columns(frame)
    X = frame[cols]
    pred = pipe.predict(X)
    if hasattr(pipe, "predict_proba"):
        proba = pipe.predict_proba(X)[:, 1]
    else:
        proba = pred.astype(float)
    return pred, proba


def tune_decision_tree(
    train: pd.DataFrame,
    n_iter: int = 8,
    random_state: int = config.RANDOM_STATE,
) -> tuple[Pipeline, dict]:
    cols = feature_columns(train)
    X = train[cols]
    y = train["label_int"].to_numpy()
    groups = train["user"].to_numpy()

    base = make_pipeline(DecisionTreeClassifier(random_state=random_state))
    params = {
        "model__max_depth": [3, 5, 8, 12, None],
        "model__min_samples_leaf": [1, 5, 10, 20, 40],
        "model__class_weight": ["balanced"],
        "model__criterion": ["gini", "entropy"],
    }
    search = RandomizedSearchCV(
        base,
        param_distributions=params,
        n_iter=n_iter,
        scoring="balanced_accuracy",
        cv=GroupKFold(n_splits=config.N_CV_SPLITS),
        n_jobs=2,
        random_state=random_state,
        verbose=1,
        refit=True,
    )
    search.fit(X, y, groups=groups)
    return search.best_estimator_, search.best_params_


def tune_random_forest(
    train: pd.DataFrame,
    n_iter: int = 8,
    random_state: int = config.RANDOM_STATE,
) -> tuple[Pipeline, dict]:
    cols = feature_columns(train)
    X = train[cols]
    y = train["label_int"].to_numpy()
    groups = train["user"].to_numpy()

    base = make_pipeline(
        RandomForestClassifier(
            n_estimators=200,
            random_state=random_state,
            n_jobs=4,
        )
    )
    params = {
        "model__n_estimators": [150, 250, 350],
        "model__max_depth": [None, 15, 25],
        "model__min_samples_leaf": [1, 2, 5, 10],
        "model__max_features": ["sqrt", 0.3],
        "model__class_weight": ["balanced", "balanced_subsample"],
    }
    search = RandomizedSearchCV(
        base,
        param_distributions=params,
        n_iter=n_iter,
        scoring="balanced_accuracy",
        cv=GroupKFold(n_splits=config.N_CV_SPLITS),
        n_jobs=2,
        random_state=random_state,
        verbose=1,
        refit=True,
    )
    search.fit(X, y, groups=groups)
    return search.best_estimator_, search.best_params_


def train_baselines(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, dict]:
    """Fit Dummy, Decision Tree, and Random Forest models on the same split."""
    from src.evaluation import evaluate_predictions

    results = {}
    models = {
        "dummy": DummyClassifier(strategy="most_frequent"),
    }
    for name, estimator in models.items():
        pipe = fit_pipeline(train, estimator)
        pred, proba = predict_frame(pipe, test)
        results[name] = {
            "metrics": evaluate_predictions(test["label_int"].to_numpy(), pred, proba),
            "model": pipe,
        }

    dt_pipe, dt_params = tune_decision_tree(train)
    dt_pred, dt_proba = predict_frame(dt_pipe, test)
    results["decision_tree"] = {
        "metrics": evaluate_predictions(test["label_int"].to_numpy(), dt_pred, dt_proba),
        "params": dt_params,
        "model": dt_pipe,
    }

    rf_pipe, rf_params = tune_random_forest(train)
    rf_pred, rf_proba = predict_frame(rf_pipe, test)
    results["random_forest"] = {
        "metrics": evaluate_predictions(test["label_int"].to_numpy(), rf_pred, rf_proba),
        "params": rf_params,
        "model": rf_pipe,
    }
    return results


def train_primary_model(
    frame: pd.DataFrame | None = None,
    save: bool = True,
    tune: bool = True,
) -> dict:
    """Train on some users and evaluate on completely unseen users."""
    from src.evaluation import evaluate_predictions

    frame = frame if frame is not None else load_features()
    phone = frame[frame["scope"] == "phone"].reset_index(drop=True)
    train, test, train_users, test_users = split_users(phone)

    if tune:
        rf_pipe, rf_params = tune_random_forest(train)
        dt_pipe, dt_params = tune_decision_tree(train)
    else:
        rf_pipe = fit_pipeline(train, RandomForestClassifier(
            n_estimators=250, max_depth=20, min_samples_leaf=2,
            max_features="sqrt", class_weight="balanced_subsample",
            random_state=config.RANDOM_STATE, n_jobs=4,
        ))
        dt_pipe = fit_pipeline(train, DecisionTreeClassifier(
            max_depth=8, min_samples_leaf=10, class_weight="balanced",
            random_state=config.RANDOM_STATE,
        ))
        rf_params, dt_params = {}, {}

    payload = {
        "train_users": train_users,
        "test_users": test_users,
        "n_train_windows": int(len(train)),
        "n_test_windows": int(len(test)),
        "positive_class": "active",
        "class_balance_train": train["label"].value_counts(normalize=True).to_dict(),
        "class_balance_test": test["label"].value_counts(normalize=True).to_dict(),
        "rf_params": rf_params,
        "dt_params": dt_params,
    }

    dummy_pipe = fit_pipeline(train, DummyClassifier(strategy="most_frequent"))
    dummy_pred, dummy_proba = predict_frame(dummy_pipe, test)
    payload["dummy"] = evaluate_predictions(
        test["label_int"].to_numpy(), dummy_pred, dummy_proba
    )

    for name, pipe in (("decision_tree", dt_pipe), ("random_forest", rf_pipe)):
        pred, proba = predict_frame(pipe, test)
        payload[name] = evaluate_predictions(test["label_int"].to_numpy(), pred, proba)
        payload[name]["per_user"] = {
            str(user): evaluate_predictions(
                group["label_int"].to_numpy(),
                *predict_frame(pipe, group),
            )
            for user, group in test.groupby("user")
        }
        if save:
            model_path = config.MODEL_DIR / f"{name}.joblib"
            joblib.dump(pipe, model_path)
            print(f"[model] saved {model_path}", flush=True)

    # Save predictions for error analysis and SHAP.
    rf_pred, rf_proba = predict_frame(rf_pipe, test)
    pred_frame = test[["user", "model", "device", "activity", "label", "label_int", "window_start_ns"]].copy()
    pred_frame["prediction"] = rf_pred
    pred_frame["proba_active"] = rf_proba
    pred_frame.to_parquet(config.PROCESSED_DIR / "primary_test_predictions.parquet", index=False)
    test.to_parquet(config.PROCESSED_DIR / "primary_test_features.parquet", index=False)
    train.to_parquet(config.PROCESSED_DIR / "primary_train_features.parquet", index=False)

    if save:
        with open(config.TABLE_DIR / "primary_metrics.json", "w") as fh:
            json.dump(payload, fh, indent=2, default=str)
        print("[model] wrote primary_metrics.json", flush=True)
    return payload


def random_window_split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deliberately leaky baseline: random windows, not random users."""
    phone = frame[frame["scope"] == "phone"].reset_index(drop=True)
    train, test = train_test_split(
        phone, test_size=0.25, random_state=config.RANDOM_STATE, stratify=phone["label_int"]
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.modules.setdefault("model_training", sys.modules[__name__])

RANDOM_STATE = 42
CV_SPLITS = 5
CV_REPEATS = 3
INNER_CALIBRATION_SPLITS = 3
RECALL_TARGET = 0.65
MODEL_KEY = "logistic_regression"
MODEL_NAME = "Logistic Regression"
CALIBRATION_KEY = "platt_sigmoid"
CALIBRATION_NAME = "Platt Scaling (Sigmoid)"
THRESHOLD_POLICY = "precision_at_recall_65"
MODEL_FILENAME = "logistic_regression_platt_sigmoid.joblib"
REQUIRED_FEATURES = (
    "JobSatisfaction",
    "MonthlyIncome",
    "DistanceFromHome",
)
EXCLUDED_FEATURE_REASONS = {
    "EmployeeNumber": "Employee identifier, not a predictive employee attribute.",
    "TenureDays": "Date-derived tenure measure; removed with its duplicate TenureMonths.",
    "TenureMonths": "Highly redundant date-derived measure of TenureDays.",
    "MonthsSinceLastPromotion": (
        "Date-derived feature; prefer the source YearsSinceLastPromotion field."
    ),
    "YearsToRetire": "Deterministic age proxy (Age + YearsToRetire is constant).",
}


class PriorityFeatureSelector(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        max_features=16,
        priority_features=REQUIRED_FEATURES,
        random_state=RANDOM_STATE,
    ):
        self.max_features = max_features
        self.priority_features = priority_features
        self.random_state = random_state

    def fit(self, X, y):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("PriorityFeatureSelector expects a pandas DataFrame.")

        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        priority = [
            name for name in self.priority_features if name in X.columns
        ]
        if len(priority) > self.max_features:
            raise ValueError("max_features cannot be smaller than priority_features.")

        discrete_features = np.asarray(
            [X[name].nunique(dropna=True) <= 10 for name in X.columns],
            dtype=bool,
        )
        scores = mutual_info_classif(
            X.to_numpy(),
            y,
            discrete_features=discrete_features,
            random_state=self.random_state,
        )
        ranked_features = sorted(
            zip(self.feature_names_in_, scores),
            key=lambda feature_score: feature_score[1],
            reverse=True,
        )
        remaining_count = min(
            self.max_features - len(priority),
            len(self.feature_names_in_) - len(priority),
        )
        selected = set(
            list(priority)
            + [
                name
                for name, _ in ranked_features
                if name not in priority
            ][:remaining_count]
        )
        self.selected_features_ = [
            name for name in self.feature_names_in_ if name in selected
        ]
        self.support_ = np.asarray(
            [name in selected for name in self.feature_names_in_],
            dtype=bool,
        )
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            return X.loc[:, self.selected_features_]
        return X[:, self.support_]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.selected_features_, dtype=object)


def _new_pipeline():
    imputer = SimpleImputer(strategy="median")
    imputer.set_output(transform="pandas")
    return Pipeline(
        steps=[
            ("imputer", imputer),
            ("selector", PriorityFeatureSelector()),
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=3000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def _search_parameters():
    return {
        "selector__max_features": [12, 16, 20, 24],
        "classifier__C": loguniform(0.001, 100),
    }


def _select_precision_threshold_at_recall(y_true, probabilities):
    precision, recall, thresholds = precision_recall_curve(
        y_true,
        probabilities,
    )
    feasible_indices = np.flatnonzero(recall[:-1] >= RECALL_TARGET)
    if not len(feasible_indices):
        raise ValueError(
            f"No decision threshold reaches the recall target {RECALL_TARGET:.0%}."
        )

    best_precision = np.max(precision[feasible_indices])
    best_indices = feasible_indices[
        np.isclose(precision[feasible_indices], best_precision)
    ]
    best_index = max(
        best_indices,
        key=lambda index: (recall[index], thresholds[index]),
    )
    return {
        "threshold": float(thresholds[best_index]),
        "cv_precision": float(precision[best_index]),
        "cv_recall": float(recall[best_index]),
        "minimum_recall": RECALL_TARGET,
    }


def _cross_validated_probabilities(estimator, features, target):
    splitter = RepeatedStratifiedKFold(
        n_splits=CV_SPLITS,
        n_repeats=CV_REPEATS,
        random_state=RANDOM_STATE,
    )
    probability_sums = np.zeros(len(target), dtype=float)
    prediction_counts = np.zeros(len(target), dtype=int)
    fold_metrics = []

    for fold_number, (train_indices, validation_indices) in enumerate(
        splitter.split(features, target)
    ):
        calibrated_estimator = CalibratedClassifierCV(
            estimator=clone(estimator),
            method="sigmoid",
            cv=StratifiedKFold(
                n_splits=INNER_CALIBRATION_SPLITS,
                shuffle=True,
                random_state=RANDOM_STATE + fold_number,
            ),
            ensemble=True,
            n_jobs=2,
        )
        calibrated_estimator.fit(
            features.iloc[train_indices],
            target.iloc[train_indices],
        )
        probabilities = calibrated_estimator.predict_proba(
            features.iloc[validation_indices]
        )[:, 1]
        probability_sums[validation_indices] += probabilities
        prediction_counts[validation_indices] += 1

        _, scores = _evaluate(
            target.iloc[validation_indices],
            probabilities,
            0.5,
        )
        fold_metrics.append(
            {
                metric: scores[metric]
                for metric in (
                    "precision",
                    "recall",
                    "f1",
                    "f2",
                    "balanced_accuracy",
                    "roc_auc",
                    "average_precision",
                    "brier_score",
                )
            }
        )

    if np.any(prediction_counts == 0):
        raise RuntimeError("Repeated cross-validation left rows without predictions.")

    metric_names = fold_metrics[0]
    stability = {
        "fold_count": len(fold_metrics),
        "mean": {
            metric: float(np.mean([score[metric] for score in fold_metrics]))
            for metric in metric_names
        },
        "standard_deviation": {
            metric: float(
                np.std([score[metric] for score in fold_metrics], ddof=1)
            )
            for metric in metric_names
        },
    }
    return probability_sums / prediction_counts, stability


def _fit_final_calibrator(estimator, features, target):
    calibrated_estimator = CalibratedClassifierCV(
        estimator=clone(estimator),
        method="sigmoid",
        cv=StratifiedKFold(
            n_splits=CV_SPLITS,
            shuffle=True,
            random_state=RANDOM_STATE,
        ),
        ensemble=True,
        n_jobs=2,
    )
    calibrated_estimator.fit(features, target)
    return calibrated_estimator


def _precision_recall_curve_data(target, probabilities, max_points=200):
    precision, recall, thresholds = precision_recall_curve(target, probabilities)
    point_count = min(max_points, len(precision))
    indices = np.linspace(0, len(precision) - 1, point_count, dtype=int)
    return [
        {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "threshold": (
                float(thresholds[index]) if index < len(thresholds) else None
            ),
        }
        for index in indices
    ]


def _evaluate(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = (
        int(value) for value in matrix.ravel()
    )
    specificity = (
        true_negative / (true_negative + false_positive)
        if true_negative + false_positive
        else 0.0
    )
    metrics = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "f2": float(fbeta_score(y_true, predictions, beta=2, zero_division=0)),
        "specificity": float(specificity),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "average_precision": float(average_precision_score(y_true, probabilities)),
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "confusion_matrix": matrix.tolist(),
        "classification_report": classification_report(
            y_true,
            predictions,
            labels=[0, 1],
            target_names=["Stay", "Attrition"],
            output_dict=True,
            zero_division=0,
        ),
    }
    return predictions, metrics


def _feature_diagnostics(features):
    excluded = {
        name: reason
        for name, reason in EXCLUDED_FEATURE_REASONS.items()
        if name in features.columns
    }
    excluded.update(
        {
            name: "Derived age-band duplicate; Age is retained."
            for name in features.columns
            if name.startswith("AgeGroup_")
        }
    )
    pair_correlations = {}
    for left, right in (
        ("TenureDays", "TenureMonths"),
        ("TenureDays", "YearsAtCompany"),
        ("MonthsSinceLastPromotion", "YearsSinceLastPromotion"),
        ("YearsAtCompany", "YearsInCurrentRole"),
        ("Age", "YearsToRetire"),
    ):
        if left in features and right in features:
            pair_correlations[f"{left}__{right}"] = float(
                features[left].corr(features[right])
            )
    return excluded, pair_correlations


def train_models(data, output_dir):
    if "Attrition" not in data.columns:
        raise ValueError("The dataset must contain an 'Attrition' target column.")

    data = data.dropna(subset=["Attrition"]).copy()
    labels = set(data["Attrition"].unique())
    if data["Attrition"].nunique() != 2 or not labels.issubset({0, 1}):
        raise ValueError("Attrition must contain both binary labels 0 and 1.")

    target = data["Attrition"].astype(int)
    class_counts = target.value_counts().sort_index()
    if class_counts.min() < CV_SPLITS:
        raise ValueError(
            f"At least {CV_SPLITS} examples of each Attrition class are required."
        )

    all_features = data.drop(columns=["Attrition"])
    missing_required = sorted(set(REQUIRED_FEATURES) - set(all_features.columns))
    if missing_required:
        raise ValueError(
            f"Required HR features are missing: {', '.join(missing_required)}."
        )

    excluded_features, _ = _feature_diagnostics(all_features)
    x_development_raw, x_test_raw, y_development, y_test = train_test_split(
        all_features,
        target,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=target,
    )
    _, feature_correlations = _feature_diagnostics(x_development_raw)
    x_development = x_development_raw.drop(
        columns=list(excluded_features),
        errors="ignore",
    )
    x_test = x_test_raw.drop(
        columns=list(excluded_features),
        errors="ignore",
    )

    search = RandomizedSearchCV(
        estimator=_new_pipeline(),
        param_distributions=_search_parameters(),
        n_iter=12,
        scoring="average_precision",
        cv=StratifiedKFold(
            n_splits=CV_SPLITS,
            shuffle=True,
            random_state=RANDOM_STATE,
        ),
        random_state=RANDOM_STATE,
        n_jobs=2,
        refit=False,
        return_train_score=False,
    )
    search.fit(x_development, y_development)

    base_estimator = clone(search.estimator).set_params(**search.best_params_)
    base_estimator.fit(x_development, y_development)
    selected_features = list(
        base_estimator.named_steps["selector"].selected_features_
    )

    oof_probabilities, cv_stability = _cross_validated_probabilities(
        base_estimator,
        x_development,
        y_development,
    )
    threshold_details = _select_precision_threshold_at_recall(
        y_development,
        oof_probabilities,
    )
    threshold = threshold_details["threshold"]
    _, cv_metrics = _evaluate(
        y_development,
        oof_probabilities,
        threshold,
    )

    calibrated_estimator = _fit_final_calibrator(
        base_estimator,
        x_development,
        y_development,
    )
    test_probabilities = calibrated_estimator.predict_proba(x_test)[:, 1]
    test_predictions, test_metrics = _evaluate(
        y_test,
        test_probabilities,
        threshold,
    )

    output_dir = Path(output_dir)
    model_dir = output_dir / "trained_models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / MODEL_FILENAME
    joblib.dump(
        {
            "estimator": calibrated_estimator,
            "threshold": threshold,
            "feature_columns": list(x_development.columns),
            "selected_features": selected_features,
            "model": MODEL_NAME,
            "calibration": CALIBRATION_NAME,
            "threshold_policy": THRESHOLD_POLICY,
        },
        model_path,
    )

    metadata = {
        "metadata_schema_version": 3,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "positive_class": {"label": 1, "meaning": "Attrition"},
        "dataset": {
            "rows": int(len(data)),
            "input_feature_count": int(all_features.shape[1]),
            "candidate_feature_count": int(x_development.shape[1]),
            "class_counts": {
                str(label): int(count) for label, count in class_counts.items()
            },
        },
        "split": {
            "development_percent": 80,
            "test_percent": 20,
            "random_state": RANDOM_STATE,
            "stratified": True,
            "search_cv": f"{CV_SPLITS}-fold StratifiedKFold",
            "threshold_cv": (
                f"{CV_REPEATS} repeats of {CV_SPLITS}-fold "
                "RepeatedStratifiedKFold on development data"
            ),
            "calibration_cv": (
                f"{CV_SPLITS}-fold sigmoid calibration on development data; "
                f"{INNER_CALIBRATION_SPLITS}-fold internal calibration CV"
            ),
            "test_used_for_tuning": False,
        },
        "feature_selection": {
            "method": (
                "Per-fold mutual-information ranking; max_features is tuned in "
                "cross-validation and required business features are always kept."
            ),
            "required_features": list(REQUIRED_FEATURES),
            "excluded_features": excluded_features,
            "development_feature_correlations": feature_correlations,
        },
        "model": {
            "name": MODEL_NAME,
            "calibration": CALIBRATION_NAME,
            "threshold_policy": "Precision at Recall 65%",
        },
        "threshold_selection": {
            "policy": THRESHOLD_POLICY,
            "minimum_cv_recall": RECALL_TARGET,
            "test_data_used_for_threshold_selection": False,
            **threshold_details,
        },
        "models": {
            MODEL_KEY: {
                "model": MODEL_NAME,
                "calibration": CALIBRATION_NAME,
                "calibration_method": "sigmoid",
                "model_file": f"trained_models/{MODEL_FILENAME}",
                "selected_features": selected_features,
                "best_hyperparameters": search.best_params_,
                "search_candidate_count": 12,
                "search_cv_mean_average_precision": float(search.best_score_),
                "threshold": threshold,
                "cv_stability": cv_stability,
                "precision_recall_curve": _precision_recall_curve_data(
                    y_development,
                    oof_probabilities,
                ),
                "metrics": {
                    "cross_validation": cv_metrics,
                    "test": test_metrics,
                },
            }
        },
    }
    metadata_path = output_dir / "metadata.json"
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    return {
        "metadata": metadata,
        "models": {
            MODEL_KEY: {
                "estimator": calibrated_estimator,
                "threshold": threshold,
                "metrics": {
                    "cross_validation": cv_metrics,
                    "test": test_metrics,
                },
                "predictions": test_predictions,
                "probabilities": test_probabilities,
            }
        },
        "x_test": x_test,
        "y_test": y_test,
        "employee_numbers": (
            x_test_raw["EmployeeNumber"].to_numpy()
            if "EmployeeNumber" in x_test_raw.columns
            else x_test_raw.index.to_numpy()
        ),
        "metadata_path": metadata_path,
    }


def load_saved_models(data, output_dir):
    output_dir = Path(output_dir)
    metadata_path = output_dir / "metadata.json"
    if not metadata_path.exists():
        return None

    with metadata_path.open(encoding="utf-8") as file:
        metadata = json.load(file)
    if (
        metadata.get("metadata_schema_version") != 3
        or set(metadata.get("models", {})) != {MODEL_KEY}
        or metadata["models"][MODEL_KEY].get("model_file")
        != f"trained_models/{MODEL_FILENAME}"
    ):
        return None

    data = data.dropna(subset=["Attrition"]).copy()
    target = data["Attrition"].astype(int)
    all_features = data.drop(columns=["Attrition"])
    expected_counts = {
        str(label): int(count)
        for label, count in target.value_counts().sort_index().items()
    }
    if (
        metadata.get("dataset", {}).get("rows") != len(data)
        or metadata.get("dataset", {}).get("class_counts") != expected_counts
        or metadata.get("dataset", {}).get("input_feature_count")
        != all_features.shape[1]
    ):
        return None

    excluded_features = metadata.get("feature_selection", {}).get(
        "excluded_features", {}
    )
    _, x_test_raw, _, y_test = train_test_split(
        all_features,
        target,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=target,
    )
    x_test = x_test_raw.drop(columns=list(excluded_features), errors="ignore")

    model_details = metadata["models"][MODEL_KEY]
    model_path = output_dir / model_details["model_file"]
    if not model_path.exists():
        raise FileNotFoundError(f"Saved model file is missing: {model_path}")
    bundle = joblib.load(model_path)
    if bundle.get("feature_columns") != list(x_test.columns):
        return None

    estimator = bundle["estimator"]
    probabilities = estimator.predict_proba(x_test)[:, 1]
    saved_threshold = bundle.get(
        "threshold",
        bundle.get("thresholds", {}).get(THRESHOLD_POLICY),
    )
    if saved_threshold is None:
        raise ValueError("The saved estimator does not contain its selected threshold.")
    threshold = float(saved_threshold)
    if not np.isclose(threshold, model_details["threshold"]):
        raise ValueError("The saved estimator threshold does not match metadata.")
    return {
        "metadata": metadata,
        "models": {
            MODEL_KEY: {
                "estimator": estimator,
                "threshold": threshold,
                "metrics": model_details["metrics"],
                "predictions": (probabilities >= threshold).astype(int),
                "probabilities": probabilities,
            }
        },
        "x_test": x_test,
        "y_test": y_test,
        "employee_numbers": (
            x_test_raw["EmployeeNumber"].to_numpy()
            if "EmployeeNumber" in x_test_raw.columns
            else x_test_raw.index.to_numpy()
        ),
        "metadata_path": metadata_path,
    }

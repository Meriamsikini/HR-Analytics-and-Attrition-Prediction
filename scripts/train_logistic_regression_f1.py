"""Train and evaluate an independent Logistic Regression F1 pipeline."""

import json
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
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
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = PROJECT_ROOT / "data" / "HR-Employees-cleaning.csv"
OUTPUT_DIR = PROJECT_ROOT / "models"
MODEL_DIR = OUTPUT_DIR / "trained_models"
METADATA_PATH = OUTPUT_DIR / "metadata_logistic_regression_f1.json"
MODEL_PATH = MODEL_DIR / "logistic_regression_platt_sigmoid_f1.joblib"

RANDOM_STATE = 42
CV_SPLITS = 5
CV_REPEATS = 3
INNER_CALIBRATION_SPLITS = 3
SEARCH_CANDIDATES = 12
SMOTE_NEIGHBORS = 5
MODEL_KEY = "logistic_regression"
MODEL_NAME = "Logistic Regression"
CALIBRATION_NAME = "Platt Scaling (Sigmoid)"
THRESHOLD_POLICY = "maximize_f1_on_calibrated_oof"
REQUIRED_FEATURES = (
    "JobSatisfaction",
    "MonthlyIncome",
    "DistanceFromHome",
)
EXCLUDED_FEATURE_REASONS = {
    "EmployeeNumber": "Employee identifier, not a predictive employee attribute.",
    "HireDate": "Raw date; use YearsAtCompany as the tenure measure.",
    "LastPromotionDate": (
        "Raw date; use YearsSinceLastPromotion as the promotion-tenure measure."
    ),
    "YearsToRetire": "Deterministic age proxy (Age + YearsToRetire is constant).",
}


def read_training_data(csv_path):
    """Read the selected HEAD side of the source CSV merge conflict."""
    csv_path = Path(csv_path)
    text = csv_path.read_text(encoding="utf-8-sig")
    lines = text.splitlines()
    if lines and lines[0].strip() == "<<<<<<< HEAD":
        try:
            separator = next(
                index
                for index, line in enumerate(lines[1:], start=1)
                if line.strip() == "======="
            )
        except StopIteration as error:
            raise ValueError(f"Unclosed merge conflict in {csv_path}.") from error
        head_text = "\n".join(lines[1:separator])
        if not head_text.strip():
            raise ValueError(f"The HEAD section is empty in {csv_path}.")
        return pd.read_csv(StringIO(head_text))
    if any(line.startswith(("<<<<<<<", "=======", ">>>>>>>")) for line in lines):
        raise ValueError(f"Unresolved merge markers found in {csv_path}.")
    return pd.read_csv(csv_path)


def normalize_target(target):
    if pd.api.types.is_numeric_dtype(target):
        normalized = target.astype(int)
    else:
        normalized = target.astype("string").str.strip().str.lower().map(
            {"no": 0, "yes": 1}
        )
    labels = set(normalized.dropna().unique())
    if normalized.isna().any() or labels != {0, 1}:
        raise ValueError("Attrition must contain both binary labels Yes/No or 0/1.")
    return normalized.astype(int)


def feature_types(features):
    categorical = []
    numeric = []
    unsupported = []
    for column in features.columns:
        dtype = features[column].dtype
        if (
            pd.api.types.is_object_dtype(dtype)
            or pd.api.types.is_string_dtype(dtype)
            or isinstance(dtype, pd.CategoricalDtype)
            or pd.api.types.is_bool_dtype(dtype)
        ):
            categorical.append(column)
        elif pd.api.types.is_numeric_dtype(dtype):
            numeric.append(column)
        else:
            unsupported.append(column)
    if unsupported:
        raise TypeError("Unsupported feature types: " + ", ".join(unsupported))
    return numeric, categorical


def excluded_features(features):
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
    return excluded


def build_preprocessor(numeric_features, categorical_features):
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_imputer = SimpleImputer(
        strategy="most_frequent",
        keep_empty_features=True,
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_imputer, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def build_pipeline(numeric_features, categorical_features, strategy):
    steps = [
        ("preprocessor", build_preprocessor(numeric_features, categorical_features))
    ]
    if strategy == "smotenc":
        if not categorical_features:
            raise ValueError("SMOTENC requires at least one categorical feature.")
        steps.append(
            (
                "sampler",
                SMOTENC(
                    categorical_features=categorical_features,
                    sampling_strategy="auto",
                    k_neighbors=SMOTE_NEIGHBORS,
                    random_state=RANDOM_STATE,
                ),
            )
        )
    elif strategy not in {"baseline", "class_weight_balanced"}:
        raise ValueError(f"Unknown training strategy: {strategy}")

    steps.extend(
        [
            (
                "encoder",
                ColumnTransformer(
                    transformers=[
                        ("numeric", "passthrough", numeric_features),
                        (
                            "categorical",
                            OneHotEncoder(handle_unknown="ignore"),
                            categorical_features,
                        ),
                    ],
                    remainder="drop",
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    solver="lbfgs",
                    C=1.0,
                    class_weight=(
                        "balanced" if strategy == "class_weight_balanced" else None
                    ),
                    max_iter=2000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    return Pipeline(steps=steps)


def select_f1_threshold(target, probabilities):
    precision, recall, thresholds = precision_recall_curve(target, probabilities)
    denominator = precision[:-1] + recall[:-1]
    f1_scores = np.divide(
        2 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    best_score = np.max(f1_scores)
    best_indices = np.flatnonzero(np.isclose(f1_scores, best_score))
    best_index = max(
        best_indices,
        key=lambda index: (precision[index], thresholds[index]),
    )
    return {
        "threshold": float(thresholds[best_index]),
        "cv_precision": float(precision[best_index]),
        "cv_recall": float(recall[best_index]),
        "cv_f1": float(f1_scores[best_index]),
        "minimum_precision_constraint": None,
    }


def evaluate(target, probabilities, threshold):
    probabilities = np.clip(np.asarray(probabilities), 1e-15, 1 - 1e-15)
    predictions = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(target, predictions, labels=[0, 1])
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
        "accuracy": float(accuracy_score(target, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(target, predictions)),
        "precision": float(precision_score(target, predictions, zero_division=0)),
        "recall": float(recall_score(target, predictions, zero_division=0)),
        "f1": float(f1_score(target, predictions, zero_division=0)),
        "f2": float(fbeta_score(target, predictions, beta=2, zero_division=0)),
        "specificity": float(specificity),
        "roc_auc": float(roc_auc_score(target, probabilities)),
        "average_precision": float(average_precision_score(target, probabilities)),
        "brier_score": float(brier_score_loss(target, probabilities)),
        "log_loss": float(log_loss(target, probabilities, labels=[0, 1])),
        "confusion_matrix": matrix.tolist(),
        "classification_report": classification_report(
            target,
            predictions,
            labels=[0, 1],
            target_names=["Stay", "Attrition"],
            output_dict=True,
            zero_division=0,
        ),
    }
    return predictions, metrics


def calibration_metrics(target, probabilities, max_bins=10):
    probabilities = np.clip(probabilities, 1e-15, 1 - 1e-15)
    fraction_positive, mean_predicted = calibration_curve(
        target,
        probabilities,
        n_bins=max_bins,
        strategy="quantile",
    )
    return {
        "brier_score": float(brier_score_loss(target, probabilities)),
        "log_loss": float(log_loss(target, probabilities, labels=[0, 1])),
        "calibration_curve": [
            {
                "mean_predicted_probability": float(mean),
                "fraction_positive": float(fraction),
            }
            for mean, fraction in zip(mean_predicted, fraction_positive)
        ],
    }


def calibrated_oof_probabilities(estimator, features, target):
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
        _, fold_scores = evaluate(target.iloc[validation_indices], probabilities, 0.5)
        fold_metrics.append(
            {
                metric: fold_scores[metric]
                for metric in (
                    "precision",
                    "recall",
                    "f1",
                    "f2",
                    "balanced_accuracy",
                    "roc_auc",
                    "average_precision",
                    "brier_score",
                    "log_loss",
                )
            }
        )
    if np.any(prediction_counts == 0):
        raise RuntimeError("Repeated cross-validation left rows without predictions.")

    metrics = fold_metrics[0]
    stability = {
        "fold_count": len(fold_metrics),
        "mean": {
            metric: float(np.mean([score[metric] for score in fold_metrics]))
            for metric in metrics
        },
        "standard_deviation": {
            metric: float(
                np.std([score[metric] for score in fold_metrics], ddof=1)
            )
            for metric in metrics
        },
    }
    return probability_sums / prediction_counts, stability


def fit_final_calibrator(estimator, features, target):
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


def precision_recall_curve_data(target, probabilities, max_points=200):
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


def class_distribution(target):
    counts = target.value_counts().sort_index()
    total = int(counts.sum())
    return {
        "rows": total,
        "class_counts": {str(label): int(count) for label, count in counts.items()},
        "class_percentages": {
            str(label): float(count / total * 100)
            for label, count in counts.items()
        },
    }


def train():
    if not SOURCE_PATH.exists():
        raise FileNotFoundError(f"Training dataset not found: {SOURCE_PATH}")
    data = read_training_data(SOURCE_PATH)
    if "Attrition" not in data.columns:
        raise ValueError("The training dataset has no 'Attrition' target.")
    data = data.dropna(subset=["Attrition"]).copy()
    target = normalize_target(data["Attrition"])
    data["Attrition"] = target
    class_counts = target.value_counts().sort_index()
    if class_counts.min() < CV_SPLITS:
        raise ValueError(f"At least {CV_SPLITS} examples per class are required.")

    all_features = data.drop(columns=["Attrition"])
    excluded = excluded_features(all_features)
    features = all_features.drop(columns=list(excluded), errors="ignore")
    numeric_features, categorical_features = feature_types(features)
    missing_required = sorted(set(REQUIRED_FEATURES) - set(numeric_features))
    if missing_required:
        raise ValueError(
            "Required numeric HR features are missing: "
            + ", ".join(missing_required)
        )

    x_development, x_test, y_development, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=target,
    )
    strategy_specs = {
        "baseline": {
            "name": "Logistic Regression (no resampling)",
            "pipeline_strategy": "baseline",
        },
        "smotenc": {
            "name": "SMOTENC + Logistic Regression",
            "pipeline_strategy": "smotenc",
        },
        "class_weight_balanced": {
            "name": "Logistic Regression (class_weight=balanced)",
            "pipeline_strategy": "class_weight_balanced",
        },
    }
    search_cv = StratifiedKFold(
        n_splits=CV_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    c_values = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
    fitted_strategies = {}
    strategy_comparison = {}
    for strategy, details in strategy_specs.items():
        print(f"Training strategy: {strategy}")
        search = RandomizedSearchCV(
            estimator=build_pipeline(
                numeric_features,
                categorical_features,
                details["pipeline_strategy"],
            ),
            param_distributions={"classifier__C": c_values},
            n_iter=SEARCH_CANDIDATES,
            scoring="average_precision",
            cv=search_cv,
            random_state=RANDOM_STATE,
            n_jobs=2,
            refit=True,
            return_train_score=False,
        )
        search.fit(x_development, y_development)
        oof_probabilities = cross_val_predict(
            search.best_estimator_,
            x_development,
            y_development,
            cv=search_cv,
            method="predict_proba",
            n_jobs=2,
        )[:, 1]
        _, oof_metrics = evaluate(y_development, oof_probabilities, 0.5)
        fitted_strategies[strategy] = {
            "estimator": search.best_estimator_,
            "search": search,
            "oof_probabilities": oof_probabilities,
        }
        strategy_comparison[strategy] = {
            "name": details["name"],
            "best_hyperparameters": search.best_params_,
            "search_cv_mean_average_precision": float(search.best_score_),
            "oof_average_precision": float(
                average_precision_score(y_development, oof_probabilities)
            ),
            "oof_metrics_at_threshold_0_5": oof_metrics,
        }

    selected_strategy = max(
        strategy_comparison,
        key=lambda item: strategy_comparison[item][
            "search_cv_mean_average_precision"
        ],
    )
    selected_search = fitted_strategies[selected_strategy]["search"]
    base_estimator = fitted_strategies[selected_strategy]["estimator"]
    uncalibrated_oof_probabilities = fitted_strategies[selected_strategy][
        "oof_probabilities"
    ]
    oof_probabilities, cv_stability = calibrated_oof_probabilities(
        base_estimator,
        x_development,
        y_development,
    )
    threshold_details = select_f1_threshold(y_development, oof_probabilities)
    threshold = threshold_details["threshold"]
    _, cv_metrics = evaluate(y_development, oof_probabilities, threshold)

    calibrated_estimator = fit_final_calibrator(
        base_estimator,
        x_development,
        y_development,
    )
    uncalibrated_test_probabilities = base_estimator.predict_proba(x_test)[:, 1]
    test_probabilities = calibrated_estimator.predict_proba(x_test)[:, 1]
    test_predictions, test_metrics = evaluate(y_test, test_probabilities, threshold)
    calibration_comparison = {
        "uncalibrated": {
            "cross_validation": calibration_metrics(
                y_development,
                uncalibrated_oof_probabilities,
            ),
            "test": calibration_metrics(y_test, uncalibrated_test_probabilities),
        },
        "platt_sigmoid": {
            "cross_validation": calibration_metrics(
                y_development,
                oof_probabilities,
            ),
            "test": calibration_metrics(y_test, test_probabilities),
        },
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "estimator": calibrated_estimator,
            "threshold": threshold,
            "feature_columns": list(x_development.columns),
            "selected_features": list(x_development.columns),
            "model": MODEL_NAME,
            "strategy": selected_strategy,
            "strategy_name": strategy_specs[selected_strategy]["name"],
            "calibration": CALIBRATION_NAME,
            "threshold_policy": THRESHOLD_POLICY,
        },
        MODEL_PATH,
    )

    metadata = {
        "metadata_schema_version": 6,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_data": "data/HR-Employees-cleaning.csv (HEAD section)",
        "positive_class": {"label": 1, "meaning": "Attrition"},
        "imbalance_handling": {
            "strategy_comparison": list(strategy_specs),
            "selected_strategy": selected_strategy,
            "resampling": "SMOTENC inside training folds only",
            "validation_and_test_resampled": False,
        },
        "dataset": {
            "rows": int(len(data)),
            "input_feature_count": int(all_features.shape[1]),
            "candidate_feature_count": int(features.shape[1]),
            "class_counts": {
                str(label): int(count) for label, count in class_counts.items()
            },
        },
        "split": {
            "development_percent": 80,
            "test_percent": 20,
            "random_state": RANDOM_STATE,
            "stratified": True,
            "search_cv": (
                f"{CV_SPLITS}-fold StratifiedKFold; {SEARCH_CANDIDATES} "
                "randomized C candidates per strategy"
            ),
            "threshold_cv": (
                f"{CV_REPEATS} repeats of {CV_SPLITS}-fold "
                "RepeatedStratifiedKFold on development data, with "
                f"{INNER_CALIBRATION_SPLITS}-fold internal calibration"
            ),
            "calibration_cv": (
                f"{CV_SPLITS}-fold sigmoid calibration on development data; "
                "calibration folds retain the original class distribution"
            ),
            "test_used_for_tuning": False,
        },
        "feature_selection": {
            "method": "No feature selection; all eligible features are retained.",
            "required_features": list(REQUIRED_FEATURES),
            "excluded_features": excluded,
        },
        "preprocessing": {
            "numeric_features": numeric_features,
            "categorical_features": categorical_features,
            "numeric_steps": ["median_imputation", "standard_scaling"],
            "categorical_steps": [
                "most_frequent_imputation",
                "SMOTENC_before_one_hot_encoding",
                "OneHotEncoder(handle_unknown='ignore')",
            ],
            "fit_scope": "training folds only",
        },
        "model": {
            "name": MODEL_NAME,
            "calibration": CALIBRATION_NAME,
            "threshold_policy": "Maximize F1 on calibrated out-of-fold probabilities",
            "strategy_selection_metric": (
                "5-fold cross-validated Average Precision"
            ),
            "initial_configuration": {
                "penalty": "l2",
                "solver": "lbfgs",
                "C": 1.0,
                "class_weight": None,
                "max_iter": 2000,
                "random_state": RANDOM_STATE,
            },
        },
        "threshold_selection": {
            "policy": THRESHOLD_POLICY,
            "minimum_precision_constraint": None,
            "test_data_used_for_threshold_selection": False,
            **threshold_details,
        },
        "strategy_comparison": strategy_comparison,
        "models": {
            MODEL_KEY: {
                "model": MODEL_NAME,
                "strategy": selected_strategy,
                "threshold_policy": THRESHOLD_POLICY,
                "calibration": CALIBRATION_NAME,
                "calibration_method": "sigmoid",
                "model_file": str(MODEL_PATH.relative_to(OUTPUT_DIR)).replace(
                    "\\", "/"
                ),
                "selected_features": list(x_development.columns),
                "best_hyperparameters": selected_search.best_params_,
                "search_candidate_count": SEARCH_CANDIDATES,
                "search_cv_mean_average_precision": float(
                    selected_search.best_score_
                ),
                "threshold": threshold,
                "cv_stability": cv_stability,
                "precision_recall_curve": precision_recall_curve_data(
                    y_development,
                    oof_probabilities,
                ),
                "metrics": {
                    "cross_validation": cv_metrics,
                    "test": test_metrics,
                },
                "calibration_comparison": calibration_comparison,
            }
        },
    }
    with METADATA_PATH.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    print(f"Metadata: {METADATA_PATH}")
    print(f"Model: {MODEL_PATH}")
    print(f"Selected strategy: {selected_strategy}")
    print(f"F1-optimal threshold: {threshold:.6f}")
    print(json.dumps({"cross_validation": cv_metrics, "test": test_metrics}, indent=2))
    return metadata


if __name__ == "__main__":
    train()

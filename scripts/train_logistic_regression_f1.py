"""Train and evaluate an independent Logistic Regression F1 pipeline.

Every number written to the metadata and to dataset_evaluation.json is computed
by this script; nothing is edited by hand.
"""

import json
import warnings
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
from sklearn.inspection import permutation_importance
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
METADATA_PATH = OUTPUT_DIR / "metadata.json"
MODEL_PATH = MODEL_DIR / "logistic_regression_platt_sigmoid_f1.joblib"
DATASET_EVALUATION_PATH = PROJECT_ROOT / "dataset_evaluation.json"
BALANCED_DATASET_PATH = PROJECT_ROOT / "balancing_dataset.csv"

RANDOM_STATE = 42
CV_SPLITS = 5
CV_REPEATS = 3
# The same number of internal calibration folds is used for the out-of-fold
# threshold search and for the final calibrator, so both are comparable.
INNER_CALIBRATION_SPLITS = CV_SPLITS
SEARCH_CANDIDATES = 12
SMOTE_NEIGHBORS = 5
PERMUTATION_REPEATS = 5
PRUNE_PERMUTATION_TOLERANCE = 1e-3
PRUNE_L1_C = 0.1
PRUNE_L1_MAX_SELECTION_FREQUENCY = 0.2
MODEL_KEY = "logistic_regression"
MODEL_NAME = "Logistic Regression"
CALIBRATION_NAME = "Platt Scaling (Sigmoid)"
THRESHOLD_POLICY = "maximize_f1_on_calibrated_oof"
REQUIRED_FEATURES = (
    "JobSatisfaction",
    "MonthlyIncome",
    "DistanceFromHome",
)
SATISFACTION_COLUMNS = (
    "JobSatisfaction",
    "EnvironmentSatisfaction",
    "RelationshipSatisfaction",
    "WorkLifeBalance",
)
ENGINEERED_FEATURES = {
    "IncomePerJobLevel": "MonthlyIncome / max(JobLevel, 1)",
    "TenureRatio": "YearsAtCompany / max(TotalWorkingYears, 1)",
    "SatisfactionMean": (
        "Mean of JobSatisfaction, EnvironmentSatisfaction, "
        "RelationshipSatisfaction, WorkLifeBalance"
    ),
    "PromotionStagnation": "YearsSinceLastPromotion / max(YearsAtCompany, 1)",
}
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


def source_description(csv_path):
    """Describe which part of the source CSV was actually read."""
    csv_path = Path(csv_path)
    with csv_path.open(encoding="utf-8-sig") as file:
        first_line = file.readline().strip()
    part = "HEAD section" if first_line == "<<<<<<< HEAD" else "full file"
    return f"data/{csv_path.name} ({part})"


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


def add_engineered_features(features):
    """Add deterministic, row-wise features (no fitting, hence no leakage)."""
    required = {
        "MonthlyIncome",
        "JobLevel",
        "YearsAtCompany",
        "TotalWorkingYears",
        "YearsSinceLastPromotion",
        *SATISFACTION_COLUMNS,
    }
    missing = sorted(required - set(features.columns))
    if missing:
        raise ValueError(
            "Columns needed for feature engineering are missing: "
            + ", ".join(missing)
        )
    engineered = features.copy()
    engineered["IncomePerJobLevel"] = (
        engineered["MonthlyIncome"] / engineered["JobLevel"].clip(lower=1)
    )
    engineered["TenureRatio"] = (
        engineered["YearsAtCompany"] / engineered["TotalWorkingYears"].clip(lower=1)
    )
    engineered["SatisfactionMean"] = engineered[list(SATISFACTION_COLUMNS)].mean(
        axis=1
    )
    engineered["PromotionStagnation"] = (
        engineered["YearsSinceLastPromotion"]
        / engineered["YearsAtCompany"].clip(lower=1)
    )
    return engineered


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


def encoded_name_to_source(encoded_name, categorical_features):
    """Map a one-hot / passthrough column name back to its source feature."""
    if encoded_name.startswith("numeric__"):
        return encoded_name[len("numeric__"):]
    body = encoded_name[len("categorical__"):]
    for name in sorted(categorical_features, key=len, reverse=True):
        if body.startswith(name + "_"):
            return name
    return None


def prune_noise_features(features, target, numeric_features, categorical_features):
    """Prune features that are useless on both permutation and L1 evidence.

    Runs on development data only. A feature is pruned when its mean permutation
    importance (Average Precision) is near zero AND an L1 logistic regression
    rarely keeps it across folds. Required and engineered features are protected.
    """
    protected = set(REQUIRED_FEATURES) | set(ENGINEERED_FEATURES)
    splitter = StratifiedKFold(
        n_splits=CV_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    importances = {name: [] for name in features.columns}
    l1_kept = {name: [] for name in features.columns}
    for fold, (train_idx, valid_idx) in enumerate(splitter.split(features, target)):
        x_train, x_valid = features.iloc[train_idx], features.iloc[valid_idx]
        y_train, y_valid = target.iloc[train_idx], target.iloc[valid_idx]

        pipeline = build_pipeline(numeric_features, categorical_features, "baseline")
        pipeline.fit(x_train, y_train)
        result = permutation_importance(
            pipeline,
            x_valid,
            y_valid,
            scoring="average_precision",
            n_repeats=PERMUTATION_REPEATS,
            random_state=RANDOM_STATE + fold,
            n_jobs=2,
        )
        for name, value in zip(features.columns, result.importances_mean):
            importances[name].append(float(value))

        l1_pipeline = clone(pipeline)
        l1_pipeline.set_params(
            classifier=LogisticRegression(
                penalty="l1",
                solver="liblinear",
                C=PRUNE_L1_C,
                max_iter=2000,
                random_state=RANDOM_STATE,
            )
        )
        with warnings.catch_warnings():
            # scikit-learn >= 1.8 deprecates `penalty`; it is kept for compatibility.
            warnings.filterwarnings("ignore", message=".*penalty.*")
            l1_pipeline.fit(x_train, y_train)
        encoded_names = l1_pipeline.named_steps["encoder"].get_feature_names_out()
        coefficients = l1_pipeline.named_steps["classifier"].coef_[0]
        kept_sources = {
            encoded_name_to_source(name, categorical_features)
            for name, coefficient in zip(encoded_names, coefficients)
            if coefficient != 0
        }
        for name in features.columns:
            l1_kept[name].append(name in kept_sources)

    diagnostics = {
        name: {
            "permutation_importance_mean": float(np.mean(importances[name])),
            "l1_selection_frequency": float(np.mean(l1_kept[name])),
        }
        for name in features.columns
    }
    pruned = {}
    for name, scores in diagnostics.items():
        if name in protected:
            continue
        if (
            scores["permutation_importance_mean"] <= PRUNE_PERMUTATION_TOLERANCE
            and scores["l1_selection_frequency"] < PRUNE_L1_MAX_SELECTION_FREQUENCY
        ):
            pruned[name] = (
                "Near-zero permutation importance "
                f"({scores['permutation_importance_mean']:.4f}) and kept by L1 in "
                f"{scores['l1_selection_frequency']:.0%} of development folds."
            )
    return pruned, diagnostics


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
    """Return averaged calibrated OOF probabilities and per-fold predictions."""
    splitter = RepeatedStratifiedKFold(
        n_splits=CV_SPLITS,
        n_repeats=CV_REPEATS,
        random_state=RANDOM_STATE,
    )
    probability_sums = np.zeros(len(target), dtype=float)
    prediction_counts = np.zeros(len(target), dtype=int)
    fold_predictions = []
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
        fold_predictions.append((validation_indices, probabilities))
    if np.any(prediction_counts == 0):
        raise RuntimeError("Repeated cross-validation left rows without predictions.")
    return probability_sums / prediction_counts, fold_predictions


def cv_stability_summary(target, fold_predictions, threshold):
    """Per-fold metrics evaluated at the final selected threshold."""
    metric_names = (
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
    fold_metrics = []
    for validation_indices, probabilities in fold_predictions:
        _, scores = evaluate(target.iloc[validation_indices], probabilities, threshold)
        fold_metrics.append({metric: scores[metric] for metric in metric_names})
    return {
        "fold_count": len(fold_metrics),
        "evaluated_at_threshold": float(threshold),
        "mean": {
            metric: float(np.mean([score[metric] for score in fold_metrics]))
            for metric in metric_names
        },
        "standard_deviation": {
            metric: float(np.std([score[metric] for score in fold_metrics], ddof=1))
            for metric in metric_names
        },
    }


def fit_final_calibrator(estimator, features, target):
    calibrated_estimator = CalibratedClassifierCV(
        estimator=clone(estimator),
        method="sigmoid",
        cv=StratifiedKFold(
            n_splits=INNER_CALIBRATION_SPLITS,
            shuffle=True,
            random_state=RANDOM_STATE,
        ),
        ensemble=True,
        n_jobs=2,
    )
    calibrated_estimator.fit(features, target)
    return calibrated_estimator


def precision_recall_curve_data(
    target, probabilities, selected_threshold, max_points=200
):
    """Downsampled PR curve that always contains the selected threshold."""
    precision, recall, thresholds = precision_recall_curve(target, probabilities)
    point_count = min(max_points, len(precision))
    indices = set(
        np.linspace(0, len(precision) - 1, point_count, dtype=int).tolist()
    )
    if len(thresholds):
        indices.add(int(np.argmin(np.abs(thresholds - selected_threshold))))
    ordered = sorted(indices)
    curve = [
        {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "threshold": (
                float(thresholds[index]) if index < len(thresholds) else None
            ),
        }
        for index in ordered
    ]
    if len(curve) < len(precision):
        note = (
            f"Downsampled for readability ({len(curve)} points instead of "
            f"{len(precision)})."
        )
    else:
        note = f"Full curve ({len(curve)} points)."
    return curve, note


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
        "majority_to_minority_ratio": float(counts.max() / counts.min()),
    }


def write_dataset_evaluation(
    x_development,
    y_development,
    y_test,
    target,
    numeric_features,
    categorical_features,
    excluded,
    pruned,
    source,
):
    """Apply SMOTENC to the development split only and report the result."""
    preprocessor = build_preprocessor(numeric_features, categorical_features)
    processed = preprocessor.fit_transform(x_development)
    sampler = SMOTENC(
        categorical_features=categorical_features,
        sampling_strategy="auto",
        k_neighbors=SMOTE_NEIGHBORS,
        random_state=RANDOM_STATE,
    )
    resampled_x, resampled_y = sampler.fit_resample(processed, y_development)

    scaler = preprocessor.named_transformers_["numeric"].named_steps["scaler"]
    restored = resampled_x.copy()
    restored[numeric_features] = scaler.inverse_transform(
        resampled_x[numeric_features].astype(float)
    )
    for column in numeric_features:
        if pd.api.types.is_integer_dtype(x_development[column]):
            restored[column] = restored[column].round().astype(int)
    restored["Attrition"] = np.asarray(resampled_y)
    restored.to_csv(BALANCED_DATASET_PATH, index=False)

    evaluation = {
        "dataset_evaluation_schema_version": 4,
        "source_file": source,
        "balanced_dataset_file": BALANCED_DATASET_PATH.name,
        "target_column": "Attrition",
        "excluded_features": excluded,
        "pruned_features": pruned,
        "engineered_features": ENGINEERED_FEATURES,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "split": {
            "method": "stratified train/test split",
            "test_size": 0.2,
            "random_state": RANDOM_STATE,
            "training_rows_before_smote": int(len(x_development)),
            "test_rows_untouched": int(len(y_test)),
        },
        "before_smote": {
            "full_dataset": class_distribution(target),
            "training_data": class_distribution(y_development),
        },
        "test_data_untouched": class_distribution(y_test),
        "after_smote": {
            "balanced_training_data": class_distribution(resampled_y),
            "synthetic_rows_added": int(len(resampled_y) - len(y_development)),
        },
        "preprocessing": {
            "numeric": ["median_imputation", "standard_scaling"],
            "categorical": [
                "most_frequent_imputation",
                "SMOTENC_before_one_hot_encoding",
            ],
            "fitted_on_training_split_only": True,
            "scaling_reversed_for_saved_csv": True,
        },
        "smote": {
            "method": "SMOTENC",
            "sampling_strategy": "auto",
            "k_neighbors": SMOTE_NEIGHBORS,
            "random_state": RANDOM_STATE,
            "test_data_resampled": False,
        },
    }
    with DATASET_EVALUATION_PATH.open("w", encoding="utf-8") as file:
        json.dump(evaluation, file, indent=2)
    return evaluation


def train():
    if not SOURCE_PATH.exists():
        raise FileNotFoundError(f"Training dataset not found: {SOURCE_PATH}")
    data = read_training_data(SOURCE_PATH)
    source = source_description(SOURCE_PATH)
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
    candidate_features = add_engineered_features(
        all_features.drop(columns=list(excluded), errors="ignore")
    )

    x_dev_full, x_test_full, y_development, y_test = train_test_split(
        candidate_features,
        target,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=target,
    )

    # Pruning is decided on development data only.
    candidate_numeric, candidate_categorical = feature_types(candidate_features)
    pruned, pruning_diagnostics = prune_noise_features(
        x_dev_full,
        y_development,
        candidate_numeric,
        candidate_categorical,
    )
    x_development = x_dev_full.drop(columns=list(pruned))
    x_test = x_test_full.drop(columns=list(pruned))
    numeric_features, categorical_features = feature_types(x_development)
    missing_required = sorted(set(REQUIRED_FEATURES) - set(numeric_features))
    if missing_required:
        raise ValueError(
            "Required numeric HR features are missing: "
            + ", ".join(missing_required)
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
    oof_probabilities, fold_predictions = calibrated_oof_probabilities(
        base_estimator,
        x_development,
        y_development,
    )
    threshold_details = select_f1_threshold(y_development, oof_probabilities)
    threshold = threshold_details["threshold"]
    _, cv_metrics = evaluate(y_development, oof_probabilities, threshold)
    cv_stability = cv_stability_summary(y_development, fold_predictions, threshold)
    pr_curve, pr_curve_note = precision_recall_curve_data(
        y_development,
        oof_probabilities,
        threshold,
    )

    calibrated_estimator = fit_final_calibrator(
        base_estimator,
        x_development,
        y_development,
    )
    uncalibrated_test_probabilities = base_estimator.predict_proba(x_test)[:, 1]
    test_probabilities = calibrated_estimator.predict_proba(x_test)[:, 1]
    _, test_metrics = evaluate(y_test, test_probabilities, threshold)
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
            "engineered_features": list(ENGINEERED_FEATURES),
            "pruned_features": list(pruned),
            "model": MODEL_NAME,
            "strategy": selected_strategy,
            "strategy_name": strategy_specs[selected_strategy]["name"],
            "calibration": CALIBRATION_NAME,
            "threshold_policy": THRESHOLD_POLICY,
        },
        MODEL_PATH,
    )

    write_dataset_evaluation(
        x_development,
        y_development,
        y_test,
        target,
        numeric_features,
        categorical_features,
        excluded,
        pruned,
        source,
    )

    resampling_note = (
        "SMOTENC inside training folds only"
        if selected_strategy == "smotenc"
        else "None for the selected strategy; SMOTENC evaluated inside training "
        "folds only"
    )
    metadata = {
        "metadata_schema_version": 7,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_data": source,
        "positive_class": {"label": 1, "meaning": "Attrition"},
        "imbalance_handling": {
            "strategy_comparison": list(strategy_specs),
            "selected_strategy": selected_strategy,
            "resampling": resampling_note,
            "validation_and_test_resampled": False,
        },
        "dataset": {
            "rows": int(len(data)),
            "input_feature_count": int(all_features.shape[1]),
            "excluded_feature_count": len(excluded),
            "engineered_feature_count": len(ENGINEERED_FEATURES),
            "pruned_feature_count": len(pruned),
            "candidate_feature_count": int(candidate_features.shape[1]),
            "model_feature_count": int(x_development.shape[1]),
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
                f"{INNER_CALIBRATION_SPLITS}-fold internal calibration "
                "(same as final calibrator)"
            ),
            "calibration_cv": (
                f"{INNER_CALIBRATION_SPLITS}-fold sigmoid calibration on "
                "development data; calibration folds retain the original class "
                "distribution"
            ),
            "test_used_for_tuning": False,
        },
        "feature_selection": {
            "method": (
                "Permutation importance + L1 stability pruning on development "
                f"folds only; {len(ENGINEERED_FEATURES)} engineered features added "
                "(deterministic row-wise formulas, no fitting)."
            ),
            "required_features": list(REQUIRED_FEATURES),
            "excluded_features": excluded,
            "pruned_features": pruned,
            "pruning_rule": {
                "permutation_importance_tolerance": PRUNE_PERMUTATION_TOLERANCE,
                "l1_C": PRUNE_L1_C,
                "l1_max_selection_frequency": PRUNE_L1_MAX_SELECTION_FREQUENCY,
                "permutation_repeats": PERMUTATION_REPEATS,
            },
            "pruning_diagnostics": pruning_diagnostics,
            "engineered_features": ENGINEERED_FEATURES,
        },
        "preprocessing": {
            "numeric_features": numeric_features,
            "categorical_features": categorical_features,
            "numeric_steps": ["median_imputation", "standard_scaling"],
            "categorical_steps": [
                "most_frequent_imputation",
                "OneHotEncoder(handle_unknown='ignore')",
            ],
            "resampling_step": (
                "SMOTENC between imputation and one-hot encoding "
                "(smotenc strategy only)"
            ),
            "fit_scope": "training folds only",
        },
        "model": {
            "name": MODEL_NAME,
            "calibration": CALIBRATION_NAME,
            "threshold_policy": "Maximize F1 on calibrated out-of-fold probabilities",
            "strategy_selection_metric": (
                f"{CV_SPLITS}-fold cross-validated Average Precision"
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
                "precision_recall_curve_note": pr_curve_note,
                "precision_recall_curve": pr_curve,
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
    print(f"Dataset evaluation: {DATASET_EVALUATION_PATH}")
    print(f"Model: {MODEL_PATH}")
    print(f"Selected strategy: {selected_strategy}")
    print(f"Pruned features: {list(pruned) or 'none'}")
    print(f"F1-optimal threshold: {threshold:.6f}")
    print(json.dumps({"cross_validation": cv_metrics, "test": test_metrics}, indent=2))
    return metadata


if __name__ == "__main__":
    train()

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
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
    ParameterSampler,
    RandomizedSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.modules.setdefault("model_training", sys.modules[__name__])

RANDOM_STATE = 42
CV_SPLITS = 5
CV_REPEATS = 3
INNER_CALIBRATION_SPLITS = 3
RECALL_TARGET = 0.65
TARGET_METRICS = {
    "recall": 0.65,
    "precision": 0.45,
    "f1": 0.52,
    "balanced_accuracy": 0.72,
    "roc_auc": 0.80,
    "average_precision": 0.55,
}
CALIBRATION_METHODS = {
    "uncalibrated": None,
    "platt_sigmoid": "sigmoid",
    "isotonic": "isotonic",
}
THRESHOLD_POLICIES = (
    "f1",
    "f2",
    "precision_at_recall_65",
)
SCALE_POS_WEIGHT_VALUES = (1, 2, 3, 4, 5, 6, 8, 10)
INCUMBENT_XGBOOST_PARAMETERS = {
    "classifier__colsample_bytree": 0.6296178606936361,
    "classifier__gamma": 0.1792328642721363,
    "classifier__learning_rate": 0.032015121309774644,
    "classifier__max_depth": 2,
    "classifier__min_child_weight": 4,
    "classifier__n_estimators": 182,
    "classifier__reg_lambda": 1.5720251525742128,
    "classifier__subsample": 0.7588438126004817,
    "selector__max_features": 24,
}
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
        selected = set(list(priority) + [
            name
            for name, _ in ranked_features
            if name not in priority
        ][:remaining_count])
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


def _new_pipeline(model_name, random_state=RANDOM_STATE):
    imputer = SimpleImputer(strategy="median")
    imputer.set_output(transform="pandas")

    if model_name == "Random Forest":
        classifier = RandomForestClassifier(
            random_state=random_state,
            n_jobs=1,
        )
    elif model_name == "XGBoost":
        classifier = XGBClassifier(
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=1,
        )
    else:
        classifier = LogisticRegression(
            max_iter=3000,
            random_state=random_state,
        )

    steps = [
        ("imputer", imputer),
        ("selector", PriorityFeatureSelector()),
    ]
    if model_name == "Logistic Regression":
        steps.append(("scaler", StandardScaler()))
    steps.append(("classifier", classifier))
    return Pipeline(steps=steps)


def _search_parameters(model_name):
    common = {
        "selector__max_features": [12, 16, 20, 24],
    }
    if model_name == "Random Forest":
        return {
            **common,
            "classifier__n_estimators": randint(200, 601),
            "classifier__max_depth": [None, 5, 8, 12, 16],
            "classifier__min_samples_split": randint(2, 12),
            "classifier__min_samples_leaf": randint(1, 7),
            "classifier__max_features": ["sqrt", 0.7, 1.0],
        }

    if model_name == "XGBoost":
        return {
            **common,
            "classifier__n_estimators": randint(150, 501),
            "classifier__max_depth": randint(2, 7),
            "classifier__learning_rate": uniform(0.01, 0.19),
            "classifier__subsample": uniform(0.65, 0.35),
            "classifier__colsample_bytree": uniform(0.6, 0.4),
            "classifier__min_child_weight": randint(1, 8),
            "classifier__gamma": uniform(0.0, 0.5),
            "classifier__reg_lambda": uniform(1.0, 9.0),
        }

    return {
        **common,
        "classifier__C": loguniform(0.001, 100),
    }


def _xgboost_search_candidates():
    sampled_parameters = list(
        ParameterSampler(
            _search_parameters("XGBoost"),
            n_iter=3,
            random_state=RANDOM_STATE,
        )
    )
    sampled_parameters.insert(0, INCUMBENT_XGBOOST_PARAMETERS)
    candidates = []
    for scale_weight in SCALE_POS_WEIGHT_VALUES:
        for parameters in sampled_parameters:
            candidate = {
                name: [value] for name, value in parameters.items()
            }
            candidate["classifier__scale_pos_weight"] = [scale_weight]
            candidates.append(candidate)
    return candidates


def _select_threshold_policies(y_true, probabilities):
    precision, recall, thresholds = precision_recall_curve(
        y_true,
        probabilities,
    )
    f1_scores = (
        2 * precision[:-1] * recall[:-1]
        / np.maximum(precision[:-1] + recall[:-1], np.finfo(float).eps)
    )
    f2_scores = (
        5 * precision[:-1] * recall[:-1]
        / np.maximum(4 * precision[:-1] + recall[:-1], np.finfo(float).eps)
    )

    def best_index(scores):
        best_score = np.max(scores)
        candidates = np.flatnonzero(np.isclose(scores, best_score))
        return max(
            candidates,
            key=lambda index: (
                min(precision[index], recall[index]),
                thresholds[index],
            ),
        )

    f1_index = best_index(f1_scores)
    f2_index = best_index(f2_scores)
    recall_feasible = np.flatnonzero(recall[:-1] >= RECALL_TARGET)
    if not len(recall_feasible):
        raise ValueError(
            f"No decision threshold reaches the recall target {RECALL_TARGET:.0%}."
        )
    precision_index = max(
        recall_feasible,
        key=lambda index: (
            precision[index],
            recall[index],
            thresholds[index],
        ),
    )

    def policy(index, objective):
        return {
            "threshold": float(thresholds[index]),
            "objective": objective,
            "cv_precision": float(precision[index]),
            "cv_recall": float(recall[index]),
            "cv_f1": float(f1_scores[index]),
            "cv_f2": float(f2_scores[index]),
        }

    return {
        "f1": policy(f1_index, "Maximize F1"),
        "f2": policy(f2_index, "Maximize F2"),
        "precision_at_recall_65": policy(
            precision_index,
            f"Maximize precision with recall >= {RECALL_TARGET:.0%}",
        ),
    }


def _cross_validated_probabilities(estimator, features, target, calibration_method):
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
        fold_estimator = clone(estimator)
        if calibration_method is not None:
            fold_estimator = CalibratedClassifierCV(
                estimator=fold_estimator,
                method=calibration_method,
                cv=StratifiedKFold(
                    n_splits=INNER_CALIBRATION_SPLITS,
                    shuffle=True,
                    random_state=RANDOM_STATE + fold_number,
                ),
                ensemble=True,
                n_jobs=2,
            )
        fold_estimator.fit(
            features.iloc[train_indices],
            target.iloc[train_indices],
        )
        validation_probabilities = fold_estimator.predict_proba(
            features.iloc[validation_indices]
        )[:, 1]
        probability_sums[validation_indices] += validation_probabilities
        prediction_counts[validation_indices] += 1
        _, fold_score = _evaluate(
            target.iloc[validation_indices],
            validation_probabilities,
            0.5,
        )
        fold_metrics.append(
            {
                metric: fold_score[metric]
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
            metric: float(np.std([score[metric] for score in fold_metrics], ddof=1))
            for metric in metric_names
        },
    }
    return probability_sums / prediction_counts, stability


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


def _target_status(metrics):
    achieved = {
        metric: bool(metrics[metric] >= target)
        for metric, target in TARGET_METRICS.items()
    }
    return {
        "targets": TARGET_METRICS,
        "achieved": achieved,
        "all_targets_met": all(achieved.values()),
    }


def _fit_final_calibrator(estimator, features, target, calibration_method):
    if calibration_method is None:
        final_estimator = clone(estimator)
    else:
        final_estimator = CalibratedClassifierCV(
            estimator=clone(estimator),
            method=calibration_method,
            cv=StratifiedKFold(
                n_splits=CV_SPLITS,
                shuffle=True,
                random_state=RANDOM_STATE,
            ),
            ensemble=True,
            n_jobs=2,
        )
    final_estimator.fit(features, target)
    return final_estimator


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
        "average_precision": float(
            average_precision_score(y_true, probabilities)
        ),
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
    if data["Attrition"].nunique() != 2 or not set(data["Attrition"].unique()).issubset({0, 1}):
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
    cv_search = StratifiedKFold(
        n_splits=CV_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    output_dir = Path(output_dir)
    model_dir = output_dir / "trained_models"
    model_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "metadata_schema_version": 2,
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
            "outer_cv": (
                f"{CV_REPEATS} repeats of {CV_SPLITS}-fold "
                "RepeatedStratifiedKFold on development data"
            ),
            "calibration_cv": (
                f"{CV_SPLITS}-fold StratifiedKFold on development data; "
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
        "threshold_selection": {
            "policies": {
                "f1": "Maximize F1 on averaged out-of-fold development probabilities.",
                "f2": "Maximize F2 on averaged out-of-fold development probabilities.",
                "precision_at_recall_65": (
                    "Maximize precision with out-of-fold recall >= 0.65."
                ),
            },
            "test_data_used_for_threshold_selection": False,
            "target_metrics": TARGET_METRICS,
        },
        "models": {},
    }
    trained_models = {}

    for model_name, model_key in (
        ("Random Forest", "random_forest"),
        ("XGBoost", "xgboost"),
        ("Logistic Regression", "logistic_regression"),
    ):
        search_parameters = (
            _xgboost_search_candidates()
            if model_name == "XGBoost"
            else _search_parameters(model_name)
        )
        search_iterations = (
            len(search_parameters)
            if model_name == "XGBoost"
            else 12
        )
        search = RandomizedSearchCV(
            estimator=_new_pipeline(model_name),
            param_distributions=search_parameters,
            n_iter=search_iterations,
            scoring="average_precision",
            cv=cv_search,
            random_state=RANDOM_STATE,
            n_jobs=2,
            refit=False,
            return_train_score=False,
        )
        search.fit(x_development, y_development)
        final_estimator = None
        fold_scores_by_weight = None
        best_hyperparameters = search.best_params_
        search_average_precision = float(search.best_score_)

        if model_name == "XGBoost":
            cv_results = search.cv_results_
            candidate_parameters = cv_results["params"]
            fold_scores_by_weight = {}
            for scale_weight in SCALE_POS_WEIGHT_VALUES:
                candidate_indices = [
                    index
                    for index, parameters in enumerate(candidate_parameters)
                    if parameters["classifier__scale_pos_weight"] == scale_weight
                ]
                best_index = max(
                    candidate_indices,
                    key=lambda index: cv_results["mean_test_score"][index],
                )
                best_fold_scores = [
                    float(cv_results[f"split{fold}_test_score"][best_index])
                    for fold in range(CV_SPLITS)
                ]
                fold_scores_by_weight[str(scale_weight)] = {
                    "candidate_count": len(candidate_indices),
                    "fold_average_precision": best_fold_scores,
                    "mean_average_precision": float(
                        cv_results["mean_test_score"][best_index]
                    ),
                }
            best_scale_weight = max(
                SCALE_POS_WEIGHT_VALUES,
                key=lambda weight: (
                    fold_scores_by_weight[str(weight)]["mean_average_precision"],
                    -weight,
                ),
            )
            best_index_for_weight = max(
                (
                    index
                    for index, parameters in enumerate(candidate_parameters)
                    if parameters["classifier__scale_pos_weight"]
                    == best_scale_weight
                ),
                key=lambda index: cv_results["mean_test_score"][index],
            )
            best_hyperparameters = candidate_parameters[best_index_for_weight]
            final_estimator = clone(search.estimator).set_params(
                **best_hyperparameters
            )
            final_estimator.fit(x_development, y_development)
            search_average_precision = fold_scores_by_weight[
                str(best_scale_weight)
            ]["mean_average_precision"]
        else:
            final_estimator = clone(search.estimator).set_params(
                **best_hyperparameters
            )
            final_estimator.fit(x_development, y_development)

        selected_features = list(
            final_estimator.named_steps["selector"].selected_features_
        )
        metadata["models"][model_key] = {
            "model": model_name,
            "selected_features": selected_features,
            "best_hyperparameters": {
                key: value for key, value in best_hyperparameters.items()
            },
            "search_candidate_count": search_iterations,
            "search_cv_mean_average_precision": search_average_precision,
            "calibrations": {},
        }
        if fold_scores_by_weight is not None:
            metadata["models"][model_key]["scale_pos_weight_cv"] = {
                "tested_values": list(SCALE_POS_WEIGHT_VALUES),
                "scores": fold_scores_by_weight,
                "selected_value": int(best_scale_weight),
            }

        for calibration_key, calibration_method in CALIBRATION_METHODS.items():
            oof_probabilities, cv_stability = _cross_validated_probabilities(
                final_estimator,
                x_development,
                y_development,
                calibration_method,
            )
            thresholds = _select_threshold_policies(
                y_development,
                oof_probabilities,
            )
            calibrated_estimator = _fit_final_calibrator(
                final_estimator,
                x_development,
                y_development,
                calibration_method,
            )
            test_probabilities = calibrated_estimator.predict_proba(x_test)[:, 1]
            calibration_metadata = {
                "method": calibration_method or "none",
                "model_file": str(
                    (model_dir / f"{model_key}_{calibration_key}.joblib").relative_to(
                        output_dir
                    )
                ),
                "cv_stability": cv_stability,
                "precision_recall_curve": _precision_recall_curve_data(
                    y_development,
                    oof_probabilities,
                ),
                "threshold_policies": {},
            }

            for policy_name in THRESHOLD_POLICIES:
                threshold = thresholds[policy_name]["threshold"]
                _, cv_metrics = _evaluate(
                    y_development,
                    oof_probabilities,
                    threshold,
                )
                _, test_metrics = _evaluate(
                    y_test,
                    test_probabilities,
                    threshold,
                )
                calibration_metadata["threshold_policies"][policy_name] = {
                    **thresholds[policy_name],
                    "cv_metrics": cv_metrics,
                    "test_metrics": test_metrics,
                    "test_target_status": _target_status(test_metrics),
                }

            model_path = model_dir / f"{model_key}_{calibration_key}.joblib"
            joblib.dump(
                {
                    "estimator": calibrated_estimator,
                    "thresholds": {
                        policy_name: thresholds[policy_name]["threshold"]
                        for policy_name in THRESHOLD_POLICIES
                    },
                    "feature_columns": list(x_development.columns),
                    "selected_features": selected_features,
                    "model": model_name,
                    "calibration": calibration_key,
                },
                model_path,
            )
            metadata["models"][model_key]["calibrations"][
                calibration_key
            ] = calibration_metadata
            trained_models[f"{model_key}__{calibration_key}"] = {
                "model_key": model_key,
                "calibration": calibration_key,
                "estimator": calibrated_estimator,
                "thresholds": thresholds,
                "metrics": calibration_metadata["threshold_policies"],
                "probabilities": test_probabilities,
            }

    metadata_path = output_dir / "metadata.json"
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    return {
        "metadata": metadata,
        "models": trained_models,
        "x_test": x_test,
        "y_test": y_test,
        "metadata_path": metadata_path,
    }


def load_saved_models(data, output_dir):
    output_dir = Path(output_dir)
    metadata_path = output_dir / "metadata.json"
    if not metadata_path.exists():
        return None

    with metadata_path.open(encoding="utf-8") as file:
        metadata = json.load(file)
    model_keys = {
        "random_forest",
        "xgboost",
        "logistic_regression",
    }
    if (
        metadata.get("metadata_schema_version") != 2
        or set(metadata.get("models", {})) != model_keys
        or any(
            set(details.get("calibrations", {})) != set(CALIBRATION_METHODS)
            for details in metadata.get("models", {}).values()
        )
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
    trained_models = {}

    for model_key, details in metadata["models"].items():
        for calibration_key, calibration_details in details["calibrations"].items():
            model_path = output_dir / calibration_details["model_file"]
            if not model_path.exists():
                raise FileNotFoundError(
                    f"Saved model file is missing: {model_path}"
                )
            bundle = joblib.load(model_path)
            if bundle.get("feature_columns") != list(x_test.columns):
                return None
            estimator = bundle["estimator"]
            probabilities = estimator.predict_proba(x_test)[:, 1]
            trained_models[f"{model_key}__{calibration_key}"] = {
                "model_key": model_key,
                "calibration": calibration_key,
                "estimator": estimator,
                "thresholds": bundle["thresholds"],
                "metrics": calibration_details["threshold_policies"],
                "probabilities": probabilities,
            }

    return {
        "metadata": metadata,
        "models": trained_models,
        "x_test": x_test,
        "y_test": y_test,
        "metadata_path": metadata_path,
    }

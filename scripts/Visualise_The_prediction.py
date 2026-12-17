"""Streamlit dashboard for the Logistic Regression F1-threshold model."""

import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

# Reuse the exact data-loading and feature-engineering code used for training,
# so the dashboard can never drift from the training pipeline.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_logistic_regression_f1 import (  # noqa: E402
    add_engineered_features,
    normalize_target,
    read_training_data,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "HR-Employees-cleaning.csv"
METADATA_PATH = PROJECT_ROOT / "models" / "metadata_logistic_regression_f1.json"
MODEL_KEY = "logistic_regression"

st.set_page_config(
    page_title="Attrition — Logistic Regression F1",
    layout="wide",
    initial_sidebar_state="collapsed",
)

cached_read_training_data = st.cache_data(read_training_data)


@st.cache_resource
def load_saved_model(metadata_path):
    metadata_path = Path(metadata_path)
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"F1 metadata not found: {metadata_path}. "
            "Run scripts/train_logistic_regression_f1.py first."
        )
    with metadata_path.open(encoding="utf-8") as file:
        metadata = json.load(file)
    if metadata.get("threshold_selection", {}).get("policy") != (
        "maximize_f1_on_calibrated_oof"
    ):
        raise ValueError("The selected metadata does not describe F1 thresholding.")

    model_details = metadata.get("models", {}).get(MODEL_KEY)
    if model_details is None:
        raise ValueError("F1 metadata does not contain Logistic Regression results.")
    model_path = metadata_path.parent / model_details["model_file"]
    if not model_path.exists():
        raise FileNotFoundError(f"F1 model artifact not found: {model_path}")
    bundle = joblib.load(model_path)
    threshold = float(metadata["threshold_selection"]["threshold"])
    if bundle.get("threshold_policy") != "maximize_f1_on_calibrated_oof":
        raise ValueError("The loaded estimator is not the F1-optimized model.")
    if not np.isclose(float(bundle["threshold"]), threshold):
        raise ValueError("Saved model and metadata contain different thresholds.")
    return metadata, model_details, bundle["estimator"], threshold


st.title("Prévision de l'attrition — Logistic Regression")
if not DATA_PATH.exists():
    raise FileNotFoundError(f"Training dataset not found: {DATA_PATH}")

metadata, model_details, estimator, threshold = load_saved_model(str(METADATA_PATH))
data = cached_read_training_data(str(DATA_PATH))
if "Attrition" not in data:
    raise ValueError("The training dataset has no 'Attrition' target.")
data = data.dropna(subset=["Attrition"]).copy()
target = normalize_target(data["Attrition"])
raw_features = data.drop(columns=["Attrition"])
excluded = metadata["feature_selection"]["excluded_features"]
features = add_engineered_features(
    raw_features.drop(columns=list(excluded), errors="ignore")
)

feature_columns = model_details["selected_features"]
missing_columns = [name for name in feature_columns if name not in features.columns]
if missing_columns:
    raise ValueError(
        "The dataset no longer contains the model features: "
        + ", ".join(missing_columns)
    )

_, x_test_all, _, y_test = train_test_split(
    features,
    target,
    test_size=0.2,
    random_state=metadata["split"]["random_state"],
    stratify=target,
)
x_test = x_test_all[feature_columns]
probabilities = estimator.predict_proba(x_test)[:, 1]
predictions = (probabilities >= threshold).astype(int)
test_metrics = model_details["metrics"]["test"]
actual_confusion = np.asarray(test_metrics["confusion_matrix"])
computed_confusion = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1],
)
if not np.array_equal(actual_confusion, computed_confusion):
    raise ValueError("Predictions do not match the test metrics in F1 metadata.")

st.caption(
    f"Modèle calibré Platt · stratégie : {model_details['strategy']} · "
    f"seuil maximisant F1 : {threshold:.3f}"
)
st.caption(
    "Les résultats ci-dessous correspondent au jeu de test indépendant "
    "et non rééchantillonné."
)

st.subheader("Métriques du test")
metric_cards = (
    ("Accuracy", "accuracy", "percent"),
    ("Précision", "precision", "percent"),
    ("Rappel Attrition", "recall", "percent"),
    ("F1-score", "f1", "percent"),
    ("Balanced accuracy", "balanced_accuracy", "percent"),
    ("ROC-AUC", "roc_auc", "percent"),
    ("Average Precision", "average_precision", "percent"),
    ("Log loss", "log_loss", "decimal"),
)
for start in range(0, len(metric_cards), 4):
    columns = st.columns(4)
    for column, (label, metric, display_format) in zip(
        columns,
        metric_cards[start : start + 4],
    ):
        value = test_metrics[metric]
        formatted_value = (
            f"{value:.1%}" if display_format == "percent" else f"{value:.3f}"
        )
        column.metric(label, formatted_value)

threshold_details = metadata["threshold_selection"]
cv_metrics = model_details["metrics"]["cross_validation"]
st.info(
    f"Seuil choisi exclusivement sur les prédictions OOF de développement : "
    f"{threshold:.3f} · F1 OOF : {cv_metrics['f1']:.1%} · "
    f"Précision OOF : {threshold_details['cv_precision']:.1%} · "
    f"Rappel OOF : {threshold_details['cv_recall']:.1%}. "
    "Le test n'a pas servi au choix du seuil."
)

prediction_labels = {0: "Stay", 1: "Attrition"}
# EmployeeNumber is excluded from the model features, so read it from the raw data.
if "EmployeeNumber" in data:
    employee_ids = data.loc[x_test.index, "EmployeeNumber"].to_numpy()
else:
    employee_ids = x_test.index.to_numpy()
prediction_table = pd.DataFrame(
    {
        "Identifiant employé": employee_ids,
        "Attrition réelle": [prediction_labels[int(value)] for value in y_test],
        "Attrition prédite": [
            prediction_labels[int(value)] for value in predictions
        ],
        "Probabilité d'attrition (%)": probabilities * 100,
    }
)
with st.expander("Prédictions individuelles sur le test", expanded=False):
    st.dataframe(
        prediction_table,
        hide_index=True,
        width="stretch",
        column_config={
            "Probabilité d'attrition (%)": st.column_config.NumberColumn(
                format="%.1f"
            )
        },
    )

chart_columns = st.columns(2)
with chart_columns[0]:
    st.subheader("Matrice de confusion")
    figure, axis = plt.subplots(figsize=(7, 5))
    sns.heatmap(
        actual_confusion,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Stay", "Attrition"],
        yticklabels=["Stay", "Attrition"],
        ax=axis,
    )
    axis.set_xlabel("Prédiction")
    axis.set_ylabel("Valeur réelle")
    st.pyplot(figure, width="stretch")
    plt.close(figure)

with chart_columns[1]:
    st.subheader("Courbe précision-rappel (OOF)")
    curve = pd.DataFrame(model_details["precision_recall_curve"])
    figure, axis = plt.subplots(figsize=(7, 5))
    axis.plot(curve["recall"], curve["precision"], label="Validation croisée")
    axis.scatter(
        threshold_details["cv_recall"],
        threshold_details["cv_precision"],
        color="crimson",
        label=f"Seuil F1 retenu ({threshold:.3f})",
        zorder=3,
    )
    axis.set_xlabel("Rappel")
    axis.set_ylabel("Précision")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.legend()
    st.pyplot(figure, width="stretch")
    plt.close(figure)
    if model_details.get("precision_recall_curve_note"):
        st.caption(model_details["precision_recall_curve_note"])

st.subheader("Calibration avant / après Platt (test)")
calibration_comparison = model_details["calibration_comparison"]
figure, axis = plt.subplots(figsize=(7, 5))
axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Idéale")
for key, label in (
    ("uncalibrated", "Avant calibration"),
    ("platt_sigmoid", "Après Platt"),
):
    metrics = calibration_comparison[key]["test"]
    calibration_curve_data = pd.DataFrame(metrics["calibration_curve"])
    axis.plot(
        calibration_curve_data["mean_predicted_probability"],
        calibration_curve_data["fraction_positive"],
        marker="o",
        label=label,
    )
    st.caption(
        f"{label} — Brier : {metrics['brier_score']:.4f}, "
        f"Log loss : {metrics['log_loss']:.4f}"
    )
axis.set_xlabel("Probabilité moyenne prédite")
axis.set_ylabel("Fraction observée d'attrition")
axis.set_xlim(0, 1)
axis.set_ylim(0, 1)
axis.legend()
st.pyplot(figure, width="stretch")
plt.close(figure)

st.subheader("Comparaison des stratégies sur le développement")
strategy_rows = []
for strategy, details in metadata["strategy_comparison"].items():
    scores = details["oof_metrics_at_threshold_0_5"]
    strategy_rows.append(
        {
            "Stratégie": details["name"],
            "Average Precision CV": details["search_cv_mean_average_precision"],
            "Average Precision OOF": details["oof_average_precision"],
            "F1 OOF au seuil 0,5 (%)": scores["f1"] * 100,
            "Précision OOF au seuil 0,5 (%)": scores["precision"] * 100,
            "Rappel OOF au seuil 0,5 (%)": scores["recall"] * 100,
            "Sélectionnée": (
                strategy == metadata["imbalance_handling"]["selected_strategy"]
            ),
        }
    )
st.dataframe(
    pd.DataFrame(strategy_rows),
    hide_index=True,
    width="stretch",
    column_config={
        "Average Precision CV": st.column_config.NumberColumn(format="%.3f"),
        "Average Precision OOF": st.column_config.NumberColumn(format="%.3f"),
        "F1 OOF au seuil 0,5 (%)": st.column_config.NumberColumn(format="%.1f"),
        "Précision OOF au seuil 0,5 (%)": st.column_config.NumberColumn(
            format="%.1f"
        ),
        "Rappel OOF au seuil 0,5 (%)": st.column_config.NumberColumn(format="%.1f"),
    },
)

details_columns = st.columns(2)
with details_columns[0]:
    st.subheader("Stabilité en validation croisée")
    stability = model_details["cv_stability"]
    st.caption(
        f"{stability['fold_count']} plis, métriques évaluées au seuil "
        f"{stability['evaluated_at_threshold']:.3f}."
    )
    stability_table = pd.DataFrame(
        [
            {
                "Métrique": metric.replace("_", " ").title(),
                "Moyenne": mean,
                "Écart-type": stability["standard_deviation"][metric],
            }
            for metric, mean in stability["mean"].items()
        ]
    )
    st.dataframe(stability_table, hide_index=True, width="stretch")

with details_columns[1]:
    st.subheader("Rapport de classification sur le test")
    report = pd.DataFrame(test_metrics["classification_report"]).T
    report.index.name = "Classe"
    st.dataframe(report, width="stretch")

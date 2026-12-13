"""Streamlit dashboard for the Logistic Regression F1-threshold model."""

import json
from io import StringIO
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "HR-Employees-cleaning.csv"
METADATA_PATH = PROJECT_ROOT / "models" / "metadata_logistic_regression_f1.json"
MODEL_KEY = "logistic_regression"

st.set_page_config(
    page_title="Attrition — Logistic Regression F1",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_data
def read_training_data(csv_path):
    csv_path = Path(csv_path)
    lines = csv_path.read_text(encoding="utf-8-sig").splitlines()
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


@st.cache_resource
def load_saved_model(metadata_path):
    metadata_path = Path(metadata_path)
    if not metadata_path.exists():
        raise FileNotFoundError(f"F1 metadata not found: {metadata_path}")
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
data = read_training_data(str(DATA_PATH))
if "Attrition" not in data:
    raise ValueError("The training dataset has no 'Attrition' target.")
data = data.dropna(subset=["Attrition"]).copy()
target = normalize_target(data["Attrition"])
features = data.drop(columns=["Attrition"])
excluded = metadata["feature_selection"]["excluded_features"]
features = features.drop(columns=list(excluded), errors="ignore")

_, x_test_raw, _, y_test = train_test_split(
    features,
    target,
    test_size=0.2,
    random_state=metadata["split"]["random_state"],
    stratify=target,
)
feature_columns = model_details["selected_features"]
x_test = x_test_raw.reindex(columns=feature_columns)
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
employee_ids = (
    x_test_raw["EmployeeNumber"].to_numpy()
    if "EmployeeNumber" in x_test_raw
    else x_test_raw.index.to_numpy()
)
prediction_table = pd.DataFrame(
    {
        "Identifiant employé": employee_ids,
        "Attrition réelle": [prediction_labels[int(value)] for value in y_test],
        "Attrition prédite": [
            prediction_labels[int(value)] for value in predictions
        ],
        "Probabilité d'attrition": probabilities,
    }
)
with st.expander("Prédictions individuelles sur le test", expanded=False):
    st.dataframe(
        prediction_table,
        hide_index=True,
        width="stretch",
        column_config={
            "Probabilité d'attrition": st.column_config.NumberColumn(format="%.1%")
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
            "F1 OOF au seuil 0,5": scores["f1"],
            "Précision OOF au seuil 0,5": scores["precision"],
            "Rappel OOF au seuil 0,5": scores["recall"],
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
        "F1 OOF au seuil 0,5": st.column_config.NumberColumn(format="%.1%"),
        "Précision OOF au seuil 0,5": st.column_config.NumberColumn(format="%.1%"),
        "Rappel OOF au seuil 0,5": st.column_config.NumberColumn(format="%.1%"),
    },
)

details_columns = st.columns(2)
with details_columns[0]:
    st.subheader("Stabilité en validation croisée")
    stability = model_details["cv_stability"]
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

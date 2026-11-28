import os
import sys

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

st.set_page_config(
    page_title="Prévision de l'attrition",
    layout="wide",
    initial_sidebar_state="collapsed",
)

script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, "../models/encode_featured.csv")
project_root = os.path.abspath(os.path.join(script_dir, ".."))
sys.path.insert(0, project_root)

from scripts.model_training import MODEL_KEY, load_saved_models


@st.cache_resource
def load_training_results(dataset_path, dataset_modified_time):
    data = pd.read_csv(dataset_path)
    output_dir = os.path.abspath(os.path.join(script_dir, "../models"))
    saved_results = load_saved_models(data, output_dir)
    if saved_results is None:
        raise FileNotFoundError(
            "The saved Logistic Regression + sigmoid results are unavailable. "
            "The dashboard will not retrain the model automatically."
        )
    return saved_results


training_results = load_training_results(csv_path, os.path.getmtime(csv_path))
model = training_results["models"][MODEL_KEY]
model_metadata = training_results["metadata"]["models"][MODEL_KEY]
test_metrics = model_metadata["metrics"]["test"]
cv_stability = model_metadata["cv_stability"]

st.title("Prévision de l'attrition")
st.caption(
    "Logistic Regression · Platt Scaling (Sigmoid) · Precision at Recall 65% "
    f"· Seuil : {model['threshold']:.3f}"
)
st.caption(
    "Les métriques affichées sont calculées sur le jeu de test indépendant."
)

st.subheader("Métriques du modèle")
metric_cards = (
    ("Précision", "precision", "percent"),
    ("Rappel", "recall", "percent"),
    ("F1-score", "f1", "percent"),
    ("Balanced accuracy", "balanced_accuracy", "percent"),
    ("ROC-AUC", "roc_auc", "percent"),
    ("Average precision", "average_precision", "percent"),
    ("Brier score", "brier_score", "decimal"),
)
for start in range(0, len(metric_cards), 4):
    columns = st.columns(4)
    for column, (label, metric, display_format) in zip(
        columns,
        metric_cards[start : start + 4],
    ):
        value = test_metrics[metric]
        formatted_value = f"{value:.1%}" if display_format == "percent" else f"{value:.3f}"
        with column:
            st.metric(label, formatted_value)

prediction_labels = {
    0: "Reste",
    1: "Attrition",
}
prediction_table = pd.DataFrame(
    {
        "Identifiant employé": training_results["employee_numbers"],
        "Attrition réelle": [
            prediction_labels[int(label)]
            for label in training_results["y_test"].to_numpy()
        ],
        "Attrition prédite": [
            prediction_labels[int(label)]
            for label in model["predictions"]
        ],
        "Probabilité d'attrition": model["probabilities"],
    }
)
with st.expander("Tableau des prédictions sur le test", expanded=False):
    st.caption(
        "Prédictions de la partition test, calculées avec le modèle sauvegardé."
    )
    st.dataframe(
        prediction_table,
        hide_index=True,
        width="stretch",
        column_config={
            "Probabilité d'attrition": st.column_config.NumberColumn(
                format="%.1%"
            )
        },
    )

chart_columns = st.columns(2)
with chart_columns[0]:
    st.subheader("Matrice de confusion")
    figure, axis = plt.subplots(figsize=(7, 5))
    sns.heatmap(
        test_metrics["confusion_matrix"],
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Reste", "Attrition"],
        yticklabels=["Reste", "Attrition"],
        ax=axis,
    )
    axis.set_xlabel("Prédiction")
    axis.set_ylabel("Valeur réelle")
    st.pyplot(figure, width="stretch")
    plt.close(figure)

with chart_columns[1]:
    st.subheader("Courbe précision-rappel")
    curve = pd.DataFrame(model_metadata["precision_recall_curve"])
    figure, axis = plt.subplots(figsize=(7, 5))
    axis.plot(curve["recall"], curve["precision"], label="Validation croisée")
    threshold_info = training_results["metadata"]["threshold_selection"]
    axis.scatter(
        threshold_info["cv_recall"],
        threshold_info["cv_precision"],
        color="crimson",
        label=f"Seuil retenu ({model['threshold']:.3f})",
        zorder=3,
    )
    axis.set_xlabel("Rappel")
    axis.set_ylabel("Précision")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.legend()
    st.pyplot(figure, width="stretch")
    plt.close(figure)

details_columns = st.columns(2)
with details_columns[0]:
    st.subheader("Stabilité en validation croisée")
    stability_table = pd.DataFrame(
        [
            {
                "Métrique": metric.replace("_", " ").title(),
                "Moyenne": mean,
                "Écart-type": cv_stability["standard_deviation"][metric],
            }
            for metric, mean in cv_stability["mean"].items()
        ]
    )
    st.dataframe(stability_table, hide_index=True, width="stretch")

with details_columns[1]:
    st.subheader("Rapport de classification")
    report = pd.DataFrame(test_metrics["classification_report"]).T
    report.index.name = "Classe"
    st.dataframe(report, width="stretch")

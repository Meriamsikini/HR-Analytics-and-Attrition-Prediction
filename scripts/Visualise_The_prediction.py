<<<<<<< HEAD
import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
import sys

script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, "../models/encode_featured.csv")
project_root = os.path.abspath(os.path.join(script_dir, ".."))
sys.path.insert(0, project_root)
from scripts.model_training import load_saved_models, train_models


@st.cache_resource
def load_training_results(dataset_path, dataset_modified_time):
    data = pd.read_csv(dataset_path)
    output_dir = os.path.abspath(os.path.join(script_dir, "../models"))
    saved_results = load_saved_models(data, output_dir)
    if saved_results is not None:
        return saved_results
    return train_models(data, output_dir)


training_results = load_training_results(csv_path, os.path.getmtime(csv_path))
model_results = training_results["models"]
metadata_models = training_results["metadata"]["models"]
policy_labels = {
    "f1": "Maximize F1",
    "f2": "Maximize F2",
    "precision_at_recall_65": "Maximize precision (recall >= 65%)",
}
model_metric_rows = []
for variant_key, variant_details in model_results.items():
    model_key = variant_details["model_key"]
    calibration_key = variant_details["calibration"]
    model_metadata = metadata_models[model_key]
    calibration_metadata = model_metadata["calibrations"][calibration_key]
    for policy_key, policy_details in variant_details["metrics"].items():
        cv_metrics = policy_details["cv_metrics"]
        test_metrics = policy_details["test_metrics"]
        cv_target_count = sum(
            cv_metrics[metric] >= target
            for metric, target in training_results["metadata"][
                "threshold_selection"
            ]["target_metrics"].items()
        )
        model_metric_rows.append(
            {
                "key": variant_key,
                "policy": policy_key,
                "Model": model_metadata["model"],
                "Calibration": calibration_key,
                "Threshold policy": policy_labels[policy_key],
                "Features": len(model_metadata["selected_features"]),
                "Scale pos weight": model_metadata.get(
                    "scale_pos_weight_cv", {}
                ).get("selected_value"),
                "Threshold": policy_details["threshold"],
                "CV target count": cv_target_count,
                "CV Precision": cv_metrics["precision"],
                "CV Recall": cv_metrics["recall"],
                "CV F1": cv_metrics["f1"],
                "CV F2": cv_metrics["f2"],
                "CV Balanced accuracy": cv_metrics["balanced_accuracy"],
                "CV ROC AUC": cv_metrics["roc_auc"],
                "CV Average precision": cv_metrics["average_precision"],
                "CV Recall std": calibration_metadata["cv_stability"][
                    "standard_deviation"
                ]["recall"],
                "CV F1 std": calibration_metadata["cv_stability"][
                    "standard_deviation"
                ]["f1"],
                "CV AP std": calibration_metadata["cv_stability"][
                    "standard_deviation"
                ]["average_precision"],
                "Test Precision": test_metrics["precision"],
                "Test Recall": test_metrics["recall"],
                "Test F1": test_metrics["f1"],
                "Test F2": test_metrics["f2"],
                "Test Balanced accuracy": test_metrics["balanced_accuracy"],
                "Test ROC AUC": test_metrics["roc_auc"],
                "Test Average precision": test_metrics["average_precision"],
                "Test Brier score": test_metrics["brier_score"],
                "Targets met": sum(
                    policy_details["test_target_status"]["achieved"].values()
                ),
            }
        )
model_metrics = pd.DataFrame(model_metric_rows).sort_values(
    ["CV target count", "CV F1", "CV Average precision"],
    ascending=False,
).reset_index(drop=True)

st.title("Employee Attrition Prediction Dashboard")
st.caption(
    "Thresholds and calibration are selected on development data only. The "
    "stratified test split remains independent of model and threshold selection."
)

class_counts = training_results["metadata"]["dataset"]["class_counts"]
variant_keys = list(model_results)
best_variant_key = model_metrics.iloc[0]["key"]
st.header("Vue d'ensemble")
balance_columns = st.columns(2)
with balance_columns[0]:
    st.metric("Employés restés", f"{class_counts.get('0', 0):,}")
with balance_columns[1]:
    st.metric("Attritions", f"{class_counts.get('1', 0):,}")

selection_columns = st.columns(2)
with selection_columns[0]:
    selected_model_key = st.selectbox(
        "Modèle et calibration",
        variant_keys,
        index=variant_keys.index(best_variant_key),
        format_func=lambda key: (
            f"{metadata_models[model_results[key]['model_key']]['model']} / "
            f"{model_results[key]['calibration']}"
        ),
    )
with selection_columns[1]:
    selected_policy = st.selectbox(
        "Règle de seuil",
        list(policy_labels),
        format_func=lambda policy: policy_labels[policy],
    )

selected_model = model_results[selected_model_key]
selected_metrics = selected_model["metrics"][selected_policy]
selected_threshold = selected_metrics["threshold"]
selected_predictions = (
    selected_model["probabilities"] >= selected_threshold
).astype(int)

st.subheader("Indicateurs du modèle sélectionné")
test_metrics = selected_metrics["test_metrics"]
target_status = selected_metrics["test_target_status"]
metric_cards = (
    ("Précision", "precision"),
    ("Rappel", "recall"),
    ("F1-score", "f1"),
    ("Balanced accuracy", "balanced_accuracy"),
    ("ROC-AUC", "roc_auc"),
    ("Average precision", "average_precision"),
)
for start in (0, 3):
    metric_columns = st.columns(3)
    for column, (label, metric) in zip(
        metric_columns,
        metric_cards[start : start + 3],
    ):
        goal = target_status["targets"][metric]
        achieved = target_status["achieved"][metric]
        with column:
            st.metric(
                label,
                f"{test_metrics[metric]:.1%}",
                delta="Atteint" if achieved else "À atteindre",
                delta_color="normal" if achieved else "inverse",
                help=f"Objectif : {goal:.0%}",
            )
st.caption(
    f"Seuil appliqué : {selected_threshold:.3f}. "
    f"{sum(target_status['achieved'].values())}/6 objectifs atteints sur le test."
)

with st.expander("Comparaison détaillée des modèles", expanded=False):
    st.caption(
        "Comparaison des 3 modèles, 3 calibrations et 3 règles de seuil. "
        "La sélection repose sur la validation croisée; le jeu de test reste indépendant."
    )
    st.dataframe(
        model_metrics[
            [
                "Model",
                "Calibration",
                "Threshold policy",
                "Threshold",
                "CV F1",
                "CV Recall",
                "CV Precision",
                "CV Average precision",
                "CV Recall std",
                "Test Precision",
                "Test Recall",
                "Test F1",
                "Test Balanced accuracy",
                "Test ROC AUC",
                "Test Average precision",
                "Test Brier score",
                "Targets met",
            ]
        ],
        hide_index=True,
        column_config={
            "Threshold": st.column_config.NumberColumn(format="%.3f"),
            "CV Precision": st.column_config.NumberColumn(format="%.3f"),
            "CV Recall": st.column_config.NumberColumn(format="%.3f"),
            "CV F1": st.column_config.NumberColumn(format="%.3f"),
            "CV Average precision": st.column_config.NumberColumn(format="%.3f"),
            "CV Recall std": st.column_config.NumberColumn(format="%.3f"),
            "Test Precision": st.column_config.NumberColumn(format="%.3f"),
            "Test Recall": st.column_config.NumberColumn(format="%.3f"),
            "Test F1": st.column_config.NumberColumn(format="%.3f"),
            "Test Balanced accuracy": st.column_config.NumberColumn(format="%.3f"),
            "Test ROC AUC": st.column_config.NumberColumn(format="%.3f"),
            "Test Average precision": st.column_config.NumberColumn(format="%.3f"),
            "Test Brier score": st.column_config.NumberColumn(format="%.3f"),
        },
    )
    st.caption(
        "La stabilité CV est mesurée par l'écart-type des métriques entre plis "
        "répétés. Un score de Brier plus faible indique une meilleure calibration."
    )

x_test = training_results["x_test"]
y_test = training_results["y_test"]
employee_numbers = (
    x_test["EmployeeNumber"].to_numpy()
    if "EmployeeNumber" in x_test.columns
    else x_test.index.to_numpy()
)
results = pd.DataFrame(
    {
        "EmployeeNumber": employee_numbers,
        "Actual Attrition": y_test.to_numpy(),
        "Predicted Attrition": selected_predictions,
        "Attrition Probability": selected_model["probabilities"],
        "Will Stay?": [
            "No" if value == 1 else "Yes" for value in selected_predictions
        ],
    }
)
stats = (
    results["Will Stay?"]
    .value_counts()
    .rename_axis("Will Stay?")
    .reset_index(name="Count")
)
selected_variant_metadata = metadata_models[
    selected_model["model_key"]
]["calibrations"][selected_model["calibration"]]

with st.expander("Détail des prédictions de test", expanded=False):
    st.dataframe(results, hide_index=True)
    st.caption(
        "Répartition prédite : "
        + " · ".join(
            f"{row['Will Stay?']} : {row['Count']}"
            for _, row in stats.iterrows()
        )
    )
    distribution_columns = st.columns(2)
    with distribution_columns[0]:
        st.subheader("Prédictions")
        fig_bar, ax_bar = plt.subplots()
        sns.countplot(
            data=results,
            x="Will Stay?",
            hue="Will Stay?",
            palette="Set2",
            legend=False,
            ax=ax_bar,
        )
        st.pyplot(fig_bar)
        plt.close(fig_bar)
    with distribution_columns[1]:
        st.subheader("Proportions")
        fig_pie, ax_pie = plt.subplots()
        ax_pie.pie(
            stats["Count"],
            labels=stats["Will Stay?"],
            autopct="%1.1f%%",
            colors=["#66c2a5", "#fc8d62"][: len(stats)],
        )
        ax_pie.axis("equal")
        st.pyplot(fig_pie)
        plt.close(fig_pie)

chart_columns = st.columns(2)
with chart_columns[0]:
    st.subheader("Matrice de confusion")
    cm = selected_metrics["test_metrics"]["confusion_matrix"]
    fig_cm, ax_cm = plt.subplots()
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Stay", "Attrition"],
        yticklabels=["Stay", "Attrition"],
        ax=ax_cm,
    )
    ax_cm.set_xlabel("Predicted")
    ax_cm.set_ylabel("Actual")
    st.pyplot(fig_cm)
    plt.close(fig_cm)
with chart_columns[1]:
    st.subheader("Courbe précision-rappel")
    curve = pd.DataFrame(selected_variant_metadata["precision_recall_curve"])
    fig_pr, ax_pr = plt.subplots()
    ax_pr.plot(curve["recall"], curve["precision"], label="Repeated OOF curve")
    for policy_key, policy_label in policy_labels.items():
        policy_cv = selected_model["metrics"][policy_key]["cv_metrics"]
        ax_pr.scatter(
            policy_cv["recall"],
            policy_cv["precision"],
            label=policy_label,
            s=35,
        )
    ax_pr.axvline(0.65, color="gray", linestyle="--", label="Recall target (65%)")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_xlim(0, 1)
    ax_pr.set_ylim(0, 1)
    ax_pr.legend()
    st.pyplot(fig_pr)
    plt.close(fig_pr)

with st.expander("Stabilité CV et rapport détaillé", expanded=False):
    detail_columns = st.columns(2)
    stability = selected_variant_metadata["cv_stability"]
    stability_rows = [
        {
            "Metric": metric.replace("_", " ").title(),
            "Mean": mean,
            "Standard deviation": stability["standard_deviation"][metric],
        }
        for metric, mean in stability["mean"].items()
    ]
    target_rows = [
        {
            "Metric": metric.replace("_", " ").title(),
            "Target": target,
            "Test result": test_metrics[metric],
            "Met": target_status["achieved"][metric],
        }
        for metric, target in target_status["targets"].items()
    ]
    with detail_columns[0]:
        st.subheader("Stabilité en validation croisée")
        st.caption("Écart-type des métriques entre plis répétés, au seuil 0,5.")
        st.dataframe(pd.DataFrame(stability_rows), hide_index=True)
        st.subheader("Objectifs")
        st.dataframe(pd.DataFrame(target_rows), hide_index=True)
    with detail_columns[1]:
        st.subheader("Rapport de classification")
        st.json(selected_metrics["test_metrics"]["classification_report"])
=======
import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from xgboost import XGBClassifier
import os

# Obtenir le chemin absolu du dossier contenant le script
script_dir = os.path.dirname(os.path.abspath(__file__))

# Construire le chemin vers le fichier CSV
csv_path = os.path.join(script_dir, "../models/encode_featured.csv")

# Charger le fichier
df = pd.read_csv(csv_path)



#df = pd.read_csv("encode_featured.csv")

X = df.drop(['Attrition'], axis=1)
y = df['Attrition']

# train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

#  XGBoost
xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
xgb.fit(X_train, y_train)
y_pred_xgb = xgb.predict(X_test)


results = pd.DataFrame({
    'EmployeeNumber': X_test['EmployeeNumber'] if 'EmployeeNumber' in X_test.columns else X_test.index,
    'Attrition_True': y_test,
    'RF_Prediction': y_pred_rf,
    'XGB_Prediction': y_pred_xgb
})


results['Will Stay?'] = results[['RF_Prediction', 'XGB_Prediction']].mode(axis=1)[0].apply(lambda x: "No" if x == 1 else "Yes")


st.title("Employee Attrition Prediction Dashboard")


st.header("Current Employees ")
st.dataframe(df[df["Attrition"] == 0])


st.header("Prediction Results ")
st.dataframe(results[['EmployeeNumber', 'Will Stay?', 'RF_Prediction', 'XGB_Prediction']])


st.header("Prediction Statistics")
stats = results['Will Stay?'].value_counts().reset_index()
stats.columns = ['Will Stay?', 'Count']
st.dataframe(stats)

# Diagramme : Répartition des prédictions
st.subheader("Bar Chart: Prediction Distribution")
fig_bar, ax_bar = plt.subplots()
sns.countplot(data=results, x='Will Stay?', palette="Set2", ax=ax_bar)
st.pyplot(fig_bar)

#Pie Chart
st.subheader("Pie Chart")
fig_pie, ax_pie = plt.subplots()
ax_pie.pie(stats['Count'], labels=stats['Will Stay?'], autopct='%1.1f%%', colors=['#66c2a5', '#fc8d62'])
ax_pie.axis('equal')
st.pyplot(fig_pie)

# Confusion Matrix
st.subheader("Confusion Matrix: Random Forest")
cm = confusion_matrix(y_test, y_pred_rf)
fig_cm, ax_cm = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Stay", "Leave"], yticklabels=["Stay", "Leave"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
st.pyplot(fig_cm)

# Classification Report
st.subheader("Classification Report - Random Forest")
st.text(classification_report(y_test, y_pred_rf))

st.subheader("Classification Report - XGBoost")
st.text(classification_report(y_test, y_pred_xgb))


#to run the app, use the command:streamlit run "HR-Analytics-and-Attrition-Prediction-main/scripts/Visualise_The_prediction.py"
>>>>>>> 6446cb41e37cd85e8ac3a8783b21c1658bbed814

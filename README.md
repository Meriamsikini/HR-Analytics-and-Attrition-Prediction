# HR Attrition Prediction

Streamlit dashboard for predicting employee attrition with one saved model:
**Logistic Regression + Platt Scaling (Sigmoid)**.

## Data and class imbalance

The encoded dataset contains 1,475 employees: 1,237 non-attrition cases (83.86%)
and 238 attrition cases (16.14%), approximately a 5.2:1 imbalance. The workflow
does not use SMOTE or class weights. Instead, it uses stratified splits and
selects a decision threshold on repeated out-of-fold development predictions
to maximize precision while maintaining recall of at least 65%.

## Training and evaluation

- Stratified 80/20 development/test split; the test partition is reserved for
  final evaluation.
- Five-fold stratified randomized search for Logistic Regression, scored by
  Average Precision.
- Median imputation, mutual-information feature selection within folds, and
  standardization. `JobSatisfaction`, `MonthlyIncome`, and `DistanceFromHome`
  are always retained.
- Sigmoid probability calibration and repeated stratified 5-fold CV (3 repeats)
  for threshold selection and stability analysis.

Saved test metrics for the selected threshold:

| Precision | Recall | F1 | Balanced accuracy | ROC-AUC | Average precision | Brier |
|---:|---:|---:|---:|---:|---:|---:|
| 46.27% | 64.58% | 53.91% | 75.00% | 80.19% | 60.48% | 0.1000 |

The selected threshold is 0.24297. It met the recall constraint on development
cross-validation; test recall is 64.58%, so the constraint is not fully met on
the held-out test data.

Metrics and evaluation details are stored in `models/metadata.json`; the model
is `models/trained_models/logistic_regression_platt_sigmoid.joblib`.

## Dashboard

The dashboard reads its evaluation metrics from `models/metadata.json` and
loads the saved estimator without retraining. It presents side-by-side metric
cards, a test-set prediction table, a confusion matrix, a precision-recall
curve, cross-validation stability, and the classification report.

## Run locally

Install dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Start Streamlit:

```powershell
.\.venv\Scripts\python.exe -m streamlit run scripts\Visualise_The_prediction.py
```

Screenshot PNG files are ignored by `.gitignore`.

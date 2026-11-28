# HR Attrition Prediction

Streamlit dashboard for employee attrition prediction using Logistic Regression
with Platt Scaling (sigmoid) probability calibration.

## Model workflow

- Uses a stratified 80/20 development/test split.
- Tunes Logistic Regression with 5-fold stratified cross-validation.
- Selects features within folds using mutual information while retaining
  JobSatisfaction, MonthlyIncome, and DistanceFromHome.
- Uses repeated stratified 5-fold cross-validation (3 repeats) to select the
  decision threshold that maximizes precision subject to recall of at least 65%.
- Fits probability calibration using sigmoid scaling. The test split is reserved
  for final evaluation.
- Saves evaluation metrics and the selected estimator to `models/metadata.json`
  and `models/trained_models/logistic_regression_platt_sigmoid.joblib`.

The dashboard displays only this model's metrics, confusion matrix,
precision-recall curve, cross-validation stability, and classification report.
It loads the saved estimator and does not retrain the model automatically.

## Run locally

Install dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Start Streamlit:

```powershell
.\.venv\Scripts\python.exe -m streamlit run scripts\Visualise_The_prediction.py
```

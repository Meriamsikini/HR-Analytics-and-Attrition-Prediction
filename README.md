# HR Attrition: Logistic Regression with F1 Threshold Selection

This repository keeps the standalone Logistic Regression training pipeline
whose classification threshold is selected to maximize F1. The script does not
import other project scripts.

## Dataset

The pipeline reads `data/HR-Employees-cleaning.csv`. If the file contains
unresolved Git conflict markers, only its selected `HEAD` section is loaded.
That section contains 1,475 employees: 1,237 Stay (83.86%) and 238 Attrition
(16.14%).

## Training methodology

- Stratified 80/20 development/test split with a fixed random seed.
- Compares baseline Logistic Regression, `class_weight="balanced"`, and
  SMOTENC; each strategy is evaluated separately.
- Tunes `C` using five-fold stratified cross-validation and Average Precision.
- Fits imputers, scaler, encoder, and SMOTENC only inside training folds.
- Applies Platt sigmoid calibration using development data.
- Selects the classification threshold by maximizing F1 on calibrated,
  repeated out-of-fold development probabilities. The test split is not used
  for tuning or threshold selection.
- Reports final metrics on the untouched test split.

## Run

Install the pipeline dependencies and train:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\train_logistic_regression_f1.py
```

Launch the dashboard for the saved F1-optimized model:

```powershell
.\.venv\Scripts\python.exe -m streamlit run scripts\Visualise_The_prediction.py
```

Screenshot PNG files are ignored by `.gitignore`.

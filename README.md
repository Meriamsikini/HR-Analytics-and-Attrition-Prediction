# HR Analytics & Employee Attrition Prediction

An end-to-end HR analytics and machine learning project designed to analyze employee data, identify workforce trends, and predict employee attrition using a calibrated Logistic Regression model.

The project combines data cleaning, exploratory data analysis, feature engineering, model comparison, probability calibration, and an interactive prediction dashboard.

## Project Overview

Employee attrition can lead to increased recruitment costs, loss of organizational knowledge, and workforce instability. This project analyzes HR data to identify patterns associated with employee turnover and develops a binary classification model to estimate the likelihood of attrition.

**Key figures:**
- **1,475 employees** analyzed.
- **16.14% attrition rate**, highlighting class imbalance.
- **34 initial input features** before feature engineering and selection.
- **74% F1-score** on an independent test set.
- **77.08% recall** for the Attrition class.

## Repository Structure

```text
HR-Analytics-and-Attrition-Prediction/
│
├── data/
│   └── HR-Employees-cleaning.csv
│
├── models/
│   ├── metadata.json
│   └── trained_models/
│       └── logistic_regression_platt_sigmoid_f1.joblib
│
├── notebooks/
│   └── HR_Analytics_Workflow.ipynb
│
├── scripts/
│   ├── train_logistic_regression_f1.py
│   └── Visualise_The_prediction.py
│
├── visualisation/
│   └── HR-Employees-visualisation.pbix
│
├── requirements.txt
└── README.md
```

## 1. Data Preparation & Exploratory Analysis

The dataset contains 1,475 employee records and a binary target variable, `Attrition`:

- `No` (0): Employee stayed.
- `Yes` (1): Employee left.

The target distribution is imbalanced:
- Stay: 1,237 employees (83.86%).
- Attrition: 238 employees (16.14%).

### Data cleaning

The preparation workflow includes:

- Removing constant and irrelevant columns.
- Handling missing values in `Age` and `MonthlyIncome` using median imputation.
- Identifying and removing duplicate records.
- Converting employment and promotion dates to datetime.
- Checking inconsistent values and filtering invalid age and gender records.
- Creating a derived `YearsToRetire` variable for exploratory analysis.

### Exploratory Data Analysis

The analysis explores:
- Numerical distributions and descriptive statistics.
- Employee age distribution.
- Relationships and correlations between numerical variables.
- HR indicators related to job satisfaction, compensation, tenure, and work conditions.

A Power BI report is also included in the `visualisation/` directory.

## 2. Machine Learning Pipeline

The predictive workflow is implemented in `scripts/train_logistic_regression_f1.py`.

### Feature engineering

Four additional features are created:

| Feature | Definition |
|---|---|
| `IncomePerJobLevel` | Monthly income relative to job level |
| `TenureRatio` | Years at company relative to total working years |
| `SatisfactionMean` | Mean of four satisfaction and work-life indicators |
| `PromotionStagnation` | Years since last promotion relative to company tenure |

Identifier and raw date variables are excluded. The deterministic `YearsToRetire` feature is also excluded to avoid redundant information.

### Feature selection

Feature selection is performed using two complementary approaches:

1. **Permutation importance:** evaluates the contribution of each feature to Average Precision.
2. **L1 stability pruning:** evaluates how consistently features are retained across development folds.

Features are pruned only when both methods indicate low predictive value. Required and engineered features are protected.

The selection process uses development data only.

### Preprocessing

The preprocessing pipeline includes:

- Median imputation for numerical variables.
- Standard scaling for numerical features.
- Most-frequent imputation for categorical variables.
- One-hot encoding with unknown-category handling.

All preprocessing steps are fitted within training folds to prevent data leakage.

### Class imbalance and model comparison

Three Logistic Regression strategies are evaluated:

- Baseline Logistic Regression.
- Logistic Regression with `class_weight="balanced"`.
- SMOTENC combined with Logistic Regression.

Hyperparameter optimization is performed through 5-fold stratified cross-validation, exploring 12 candidate values of the regularization parameter `C`.

Average Precision is used to compare the strategies. The baseline strategy achieved the highest cross-validated Average Precision in the recorded experiment and was selected for the final model.

SMOTENC is applied only within training folds when evaluating that strategy.

### Probability calibration and threshold optimization

The selected model uses **Platt Scaling (sigmoid calibration)** to improve probability calibration.

Instead of relying on the default classification threshold of 0.50, the project selects a threshold that maximizes the F1-score using calibrated out-of-fold predictions on development data.

The final threshold is approximately **0.3513**.

The independent test set is not used for hyperparameter tuning, calibration fitting, feature selection, or threshold selection.

## 3. Model Evaluation

The final model is evaluated on an independent stratified test set containing 295 employees, including 48 attrition cases.

### Test performance

| Metric | Score |
|---|---:|
| Accuracy | 91.19% |
| Precision (Attrition) | 71.15% |
| Recall (Attrition) | 77.08% |
| F1-score (Attrition) | 74.00% |
| Balanced Accuracy | 85.51% |
| ROC-AUC | 89.50% |
| Average Precision | 78.00% |

### Confusion Matrix

| | Predicted Stay | Predicted Attrition |
|---|---:|---:|
| Actual Stay | 232 | 15 |
| Actual Attrition | 11 | 37 |

The selected threshold identifies 37 of the 48 employees who left in the test set, while maintaining a precision of approximately 71%.

## 4. Interactive Dashboard

The Streamlit dashboard provides:

- Test-set performance metrics.
- Confusion matrix.
- Precision-recall curve and selected F1 threshold.
- Calibration comparison before and after Platt Scaling.
- Comparison of the three imbalance-handling strategies.
- Cross-validation stability analysis.
- Classification report.
- Individual employee predictions and estimated attrition probabilities.

## 5. Installation & Execution

### Requirements

Python 3.10+ is recommended.

Clone the repository:

```bash
git clone https://github.com/Meriamsikini/HR-Analytics-and-Attrition-Prediction.git
cd HR-Analytics-and-Attrition-Prediction
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### Train the model

```bash
python scripts/train_logistic_regression_f1.py
```

The training script generates:
- The calibrated Logistic Regression model.
- Model metadata and evaluation results.
- Dataset balancing and evaluation outputs.

### Launch the Streamlit dashboard

```bash
streamlit run scripts/Visualise_The_prediction.py
```

**Note:** The dashboard metadata path must point to `models/metadata.json` to match the current training script.

## Technologies

Python · Pandas · NumPy · Scikit-learn · Imbalanced-learn · Joblib · Matplotlib · Seaborn · Streamlit · Power BI

## Author

**Meriam Sikini**

[GitHub](https://github.com/Meriamsikini) · [Portfolio](https://meriam-sikini.vercel.app)

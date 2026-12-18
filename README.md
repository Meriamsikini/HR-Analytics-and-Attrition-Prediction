# HR Analytics & Employee Attrition Prediction

An end-to-end HR analytics and machine learning project focused on understanding employee turnover patterns and predicting employee attrition. The project combines data preprocessing, exploratory analysis, feature engineering, class imbalance evaluation, hyperparameter optimization, and predictive modeling using Logistic Regression and XGBoost.

The objective is to identify employees at risk of leaving while balancing prediction quality, model interpretability, and practical HR decision-making.

## Project Overview

Employee attrition can increase recruitment costs, disrupt workforce planning, and result in the loss of organizational knowledge.

This project analyzes HR data to identify factors associated with employee turnover and develops machine learning models to estimate employee attrition risk.

**Dataset statistics:**
- 1,475 employee records.
- 16.1% employee attrition rate.
- 38 input features after feature engineering and constant-feature removal.
- Stratified 80/20 development/test split.
- 1,180 training employees and 295 independent test employees.

## Repository Structure

```text
HR-Analytics-and-Attrition-Prediction/
│
├── data/
│   ├── HR-Employees.csv
│   └── HR-Employees-cleaning.csv
│
├── models/
│   └── trained_models/
│
├── notebooks/
│   └── HR_Analytics_Workflow.ipynb
│
├── scripts/
│   ├── logistic_attrition.py
│   ├── xgboost_attrition.py
│   └── Visualise_The_prediction.py
│
├── visualisation/
│   └── HR-Employees-visualisation.pbix
│
├── requirements.txt
└── README.md
```

## 1. Data Preparation & Exploratory Analysis

The dataset contains 1,475 employee records with a binary target variable:

- `No`: Employee stayed.
- `Yes`: Employee left.

### Target distribution

| Class | Employees | Percentage |
|---|---:|---:|
| Stay | 1,237 | 83.86% |
| Attrition | 238 | 16.14% |
| **Total** | **1,475** | **100%** |

The dataset exhibits a class imbalance, with employees who left representing approximately 16.1% of the observations.

### Data preprocessing

The training pipelines include:
- Duplicate record removal.
- Handling of missing numerical and categorical values.
- Detection and removal of constant features.
- Date transformation and consistency checks.
- Exclusion of identifiers and raw date columns.
- Categorical encoding and numerical standardization.

### Feature engineering

Several additional HR indicators are constructed:

| Feature | Description |
|---|---|
| `TenureRatio` | Years at the company relative to total working experience. |
| `IncomePerLevel` | Monthly income relative to job level. |
| `IncomePerYearWorked` | Monthly income relative to total working experience. |
| `PromoGap` | Difference between company tenure and years since the last promotion. |
| `SatisfactionMean` | Average of satisfaction and work-life balance indicators. |
| `HireYear` | Year of employee recruitment. |
| `PromoYear` | Year of the last promotion. |
| `PromoMissing` | Indicator for missing or invalid promotion dates. |


## Business Intelligence & Data Visualization

### Power BI Dashboard

An interactive Power BI dashboard was developed to transform the HR dataset into actionable insights and support data-driven decision-making.

The visualization component complements the machine learning pipeline by providing an analytical view of workforce data and employee attrition patterns.

**Key objectives:**
- Explore workforce composition and HR indicators.
- Analyze employee attrition distribution and trends.
- Identify patterns and factors associated with employee turnover.
- Present analytical findings through interactive visualizations to support HR decision-making.

### End-to-End Project Workflow

The project combines three complementary dimensions:

1. **Data Analytics:** Data cleaning, exploratory data analysis, feature engineering, and statistical exploration.
2. **Business Intelligence:** Interactive Power BI dashboard for HR data visualization and insight communication.
3. **Predictive Analytics:** Logistic Regression and XGBoost development, comparison, and evaluation using different class-imbalance strategies.

This workflow connects raw HR data to business insights and predictive modeling, covering the main stages of a Data Science project.
## 2. Machine Learning Methodology

Two classification approaches are independently developed and evaluated.

### Model 1: Logistic Regression

The first pipeline uses Logistic Regression with Elastic Net regularization (`L1` and `L2` penalties).

Three imbalance-handling strategies are compared:

- Baseline Logistic Regression.
- Class-weighted Logistic Regression.
- SMOTENC oversampling.

**Optimization and evaluation:**
- GridSearchCV for hyperparameter optimization.
- Stratified Group K-Fold cross-validation.
- Average Precision (PR-AUC) as the optimization metric.
- Repeated 5-fold cross-validation (3 repetitions).
- F1-based decision threshold optimization using out-of-fold predictions.

The final strategy is selected by considering PR-AUC performance and model simplicity.

### Model 2: XGBoost

The second pipeline uses XGBoost to capture nonlinear relationships and interactions between employee characteristics.

Three strategies are evaluated:

- Baseline XGBoost.
- XGBoost with `scale_pos_weight`.
- XGBoost combined with SMOTENC.

**Optimization and evaluation:**
- Optuna hyperparameter optimization (30 trials per strategy).
- Stratified Group K-Fold cross-validation.
- Average Precision as the optimization objective.
- Repeated 5-fold cross-validation (3 repetitions).
- F1-based decision threshold selection using out-of-fold predictions.

### Model selection

For both models, the baseline strategy is retained because its cross-validation performance is within one standard deviation of the best-performing strategy.

This avoids introducing additional complexity or artificial resampling without a meaningful improvement in predictive performance.

## 3. Experimental Results

Both models were evaluated using the same independent test split containing 295 employees, including 48 attrition cases.

### Cross-validation comparison

**Logistic Regression**

| Strategy | PR-AUC | ROC-AUC | F1 |
|---|---:|---:|---:|
| Baseline | **0.595 ± 0.014** | **0.824 ± 0.003** | **0.568 ± 0.007** |
| Class Weight | 0.591 ± 0.007 | 0.820 ± 0.002 | 0.560 ± 0.009 |
| SMOTENC | 0.562 ± 0.008 | 0.811 ± 0.003 | 0.541 ± 0.010 |

**XGBoost**

| Strategy | PR-AUC | ROC-AUC | F1 |
|---|---:|---:|---:|
| Baseline | 0.575 ± 0.008 | **0.820 ± 0.003** | **0.555 ± 0.006** |
| Scale Pos Weight | **0.576 ± 0.005** | 0.815 ± 0.002 | 0.549 ± 0.008 |
| SMOTENC | 0.566 ± 0.008 | 0.803 ± 0.004 | 0.525 ± 0.019 |

### Independent test performance

| Metric | Logistic Regression | XGBoost |
|---|---:|---:|
| Accuracy | 86.78% | **87.80%** |
| Precision (Attrition) | 59.20% | **64.30%** |
| Recall (Attrition) | **60.40%** | 56.20% |
| F1-score (Attrition) | 59.79% | **60.00%** |
| ROC-AUC | **85.10%** | 83.38% |
| PR-AUC | 65.21% | **67.10%** |
| Decision threshold | 0.347 | 0.324 |

### Confusion matrices

**Logistic Regression**

| | Predicted Stay | Predicted Attrition |
|---|---:|---:|
| Actual Stay | 227 | 20 |
| Actual Attrition | 19 | 29 |

**XGBoost**

| | Predicted Stay | Predicted Attrition |
|---|---:|---:|
| Actual Stay | 232 | 15 |
| Actual Attrition | 21 | 27 |

### Results interpretation

Both models achieve comparable F1-scores on the independent test set.

- Logistic Regression achieves higher Recall and ROC-AUC, making it a useful choice when identifying as many potential departures as possible is important.
- XGBoost achieves higher Precision and PR-AUC, reducing false-positive predictions while maintaining a comparable F1-score.

The results illustrate the importance of evaluating multiple metrics rather than relying exclusively on accuracy.

## 4. Model Interpretability

### Logistic Regression: Odds Ratios

The Logistic Regression model provides interpretable coefficients through Odds Ratios.

Selected factors associated with increased estimated attrition odds include:

- MonthlyIncome.
- JobRole: Human Resources.
- JobRole: Sales Representative.
- BusinessTravel: Travel Frequently.
- MaritalStatus: Single.

Selected factors associated with reduced estimated attrition odds include:

- JobLevel.
- OverTime: No.
- JobRole: Research Director.
- BusinessTravel: Non-Travel.
- TotalWorkingYears.

Numerical predictors are standardized, so their Odds Ratios represent a one-standard-deviation change. Categorical coefficients are interpreted relative to their reference categories.

These associations are model-based and should not be interpreted as causal effects.

### XGBoost: Feature Importance

The XGBoost model provides feature importance scores to identify influential predictors.

Top identified features include:

1. JobLevel.
2. YearsAtCompany.
3. TotalWorkingYears.
4. JobInvolvement.
5. MaritalStatus: Single.
6. OverTime.
7. WorkLifeBalance.
8. PromoGap.
9. MonthlyIncome.
10. Age.

Feature importance indicates predictive contribution, not causality or the direction of an effect.

## 5. Visual Analytics

The project also includes a Power BI report for exploring workforce characteristics and attrition patterns.

The repository contains a Streamlit visualization script. Its current implementation references a previous Logistic Regression metadata pipeline and requires alignment with the latest `logistic_attrition.py` and `xgboost_attrition.py` model artifacts before being used with these experiments.

## 6. Installation & Execution

### Requirements

Python 3.10+ is recommended.

Clone the repository:

```bash
git clone https://github.com/Meriamsikini/HR-Analytics-and-Attrition-Prediction.git
cd HR-Analytics-and-Attrition-Prediction
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
pip install xgboost
```

### Train Logistic Regression

```bash
python scripts/logistic_attrition.py --out models/trained_models/logreg_attrition.joblib
```

Optional arguments:

```bash
python scripts/logistic_attrition.py --repeats 3 --side all
```

### Train XGBoost

```bash
python scripts/xgboost_attrition.py --out models/trained_models/xgb_attrition.joblib
```

Optional arguments:

```bash
python scripts/xgboost_attrition.py --trials 30 --repeats 3 --side all
```

The training scripts save the fitted pipeline, selected strategy, decision threshold, and feature information in Joblib format.

## Technologies

Python · Pandas · NumPy · Scikit-learn · Imbalanced-learn · XGBoost · Optuna · Joblib · Matplotlib · Seaborn · Streamlit · Power BI

## Author

**Meriam Sikini**

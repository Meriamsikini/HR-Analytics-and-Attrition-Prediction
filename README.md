# HR Attrition Prediction Project

This project focuses on analyzing and predicting employee attrition using Python, machine learning models (Random Forest and XGBoost), and data visualization tools such as Power BI and Streamlit.

## 📁 Project Structure

- `data/`
  - `Hr-employees.csv`: Original dataset.
  - `Hr-employees-cleaned.csv`: Cleaned version of the dataset.
- `notebooks/`
  - `HR-analytics-workflow.ipynb`: Jupyter notebook for exploration and preprocessing.
- `scripts/`
  - `encoding-dataset.py`: Script to encode categorical features and prepare data for modeling.
  - `visualise-prediction.py`: Streamlit app to visualize prediction results.
- `models/`
  - `encode-featured.csv`: Final encoded dataset used for training the model.
- `visualisation/`
  - `HR-employyes-visualisation.pbix`: Power BI dashboard for visual analysis.

## 🧪 Steps Performed

1. **Data Cleaning**
   - Handling missing values, incorrect formats, and standardizing columns.

2. **Data Visualization**
   - Using Power BI to explore trends, department-wise attrition, satisfaction levels, and more.

3. **Feature Engineering & Encoding**
   - Encoded categorical variables using `encoding-dataset.py`.

4. **Machine Learning Modeling**
<<<<<<< HEAD
   - Compared Random Forest, XGBoost, and Logistic Regression for attrition prediction.
   - Evaluated precision, recall, F1/F2, balanced accuracy, ROC-AUC, average precision,
     Brier score, confusion matrices, and classification reports.

5. **Result Visualization**
   - Streamlit app with side-by-side KPI cards, compact model comparison, and
     expandable prediction and validation details.
=======
   - Used `RandomForestClassifier` and `XGBoost` to predict employee attrition.
   - Evaluated with accuracy, confusion matrix, and classification report.

5. **Result Visualization**
   - Streamlit app to visualize predictions interactively.
>>>>>>> 6446cb41e37cd85e8ac3a8783b21c1658bbed814

## 🧰 Technologies Used

- Python (Pandas, Scikit-learn, XGBoost, Seaborn, Matplotlib)
- Power BI
- Streamlit
- Jupyter Notebook

<<<<<<< HEAD
## ⚖️ Attrition model tuning and evaluation

The dashboard compares Random Forest, XGBoost, and Logistic Regression with
randomized search and stratified cross-validation on an 80% development split. XGBoost tests
`scale_pos_weight` values 1, 2, 3, 4, 5, 6, 8, and 10. Decision thresholds are
selected to maximize F1 on averaged out-of-fold predictions from repeated
stratified cross-validation. The 20% test split is reserved for final
evaluation. No SMOTE or class-weight strategy is used. Each model is also
evaluated with sigmoid (Platt) and isotonic probability calibration. Thresholds
are compared using F1, F2, and maximum precision subject to recall being at
least 65%. Precision-recall curves and repeated-fold metric variability are
available in the dashboard.

Feature selection keeps JobSatisfaction, MonthlyIncome, and DistanceFromHome,
then ranks other candidates by mutual information within each training fold.
Identifiers and derived duplicates are excluded. Test metrics, selected
features, search settings, all threshold-policy metrics, repeated-CV stability,
precision-recall data, and calibrated estimators are recorded in
`models/metadata.json` and `models/trained_models/`. The dashboard reports
whether each test metric reaches its target; it does not assume that tuning
will meet every target.

Install dependencies with `.venv\Scripts\python.exe -m pip install -r requirements.txt`,
then start the dashboard with
`.venv\Scripts\python.exe -m streamlit run scripts\Visualise_The_prediction.py`.

=======
>>>>>>> 6446cb41e37cd85e8ac3a8783b21c1658bbed814

### 📊 Visualization Screenshots
![Prediction Screenshot](https://github.com/Meriamsikini/HR-Analytics-and-Attrition-Prediction/blob/main/Capture%20d%E2%80%99%C3%A9cran%202025-06-27%20203840.png?raw=true.png)
![Prediction Screenshot](https://github.com/Meriamsikini/HR-Analytics-and-Attrition-Prediction/blob/main/Capture%20d'%C3%A9cran%202025-06-27%20203905.png?raw=true.png)
![Prediction Screenshot](https://github.com/Meriamsikini/HR-Analytics-and-Attrition-Prediction/blob/main/Capture%20d'%C3%A9cran%202025-06-27%20203924.png?raw=true.png)
![Prediction Screenshot](https://github.com/Meriamsikini/HR-Analytics-and-Attrition-Prediction/blob/main/Capture%20d'%C3%A9cran%202025-06-27%20203944.png?raw=true.png)

### 🤖 Prediction Results
![Prediction Screenshot](https://github.com/Meriamsikini/HR-Analytics-and-Attrition-Prediction/blob/main/Capture%20d'%C3%A9cran%202025-06-27%20204621.png?raw=true.png)
![Prediction Screenshot](https://github.com/Meriamsikini/HR-Analytics-and-Attrition-Prediction/blob/main/Capture%20d'%C3%A9cran%202025-06-27%20204724.png?raw=true.png)
![Prediction Screenshot](https://github.com/Meriamsikini/HR-Analytics-and-Attrition-Prediction/blob/main/Capture%20d'%C3%A9cran%202025-06-27%20204749.png?raw=true.png)
![Prediction Screenshot](https://github.com/Meriamsikini/HR-Analytics-and-Attrition-Prediction/blob/main/Capture%20d'%C3%A9cran%202025-06-27%20204807.png?raw=true.png)
![Prediction Screenshot](https://github.com/Meriamsikini/HR-Analytics-and-Attrition-Prediction/blob/main/Capture%20d'%C3%A9cran%202025-06-27%20204828.png?raw=true.png)

##  📌 Authors
- MERIAM SIKINI



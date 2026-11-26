# Customer Churn Prediction

An end-to-end Machine Learning project that predicts customer churn using XGBoost and explains model predictions using SHAP. The project includes a Flask web application, customer risk classification, prediction history, and an interactive analytics dashboard.

## Project Overview

Customer churn occurs when customers stop using a company's products or services. Predicting potential churn helps businesses identify customers who may leave and take proactive retention measures.

This project uses historical telecom customer data to predict whether a customer is likely to churn.

## Live Demo

Try the deployed application:

https://customer-churn-prediction-93iq.onrender.com

## Key Features

- Customer churn prediction using Machine Learning
- XGBoost classification model
- Data cleaning and exploratory data analysis
- Feature engineering
- Scikit-learn preprocessing pipelines
- Hyperparameter tuning
- Model evaluation
- SHAP-based explainability
- Flask web application
- Customer risk classification
- SQLite prediction history
- Analytics dashboard

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming |
| Pandas & NumPy | Data processing |
| Matplotlib | Data visualization |
| Scikit-learn | Preprocessing and ML |
| XGBoost | Classification model |
| SHAP | Model explainability |
| Flask | Web application |
| SQLite | Prediction history |
| Joblib | Model persistence |
| Jupyter Notebook | Experimentation |

## Dataset

**IBM Telco Customer Churn Dataset**

- 7,043 customer records
- 21 original columns
- Target variable: `Churn`
- Binary classification: Yes / No

The original dataset is not included in this repository. The cleaned dataset is included in the `data/` directory.

Original dataset source: [Telco Customer Churn Dataset – Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

## Machine Learning Workflow

1. Data Understanding
2. Exploratory Data Analysis (EDA)
3. Data Cleaning
4. Feature Engineering
5. Data Preprocessing
6. Train-Test Split
7. Model Training
8. Model Evaluation
9. Hyperparameter Tuning
10. Model Selection
11. Model Explainability
12. Flask Deployment

## Feature Engineering

The following additional features were created:

- `TenureGroup`: Groups customers based on their tenure.
- `TotalServices`: Counts the additional services subscribed to by a customer.
- `AvgMonthlySpending`: Calculates average monthly spending using total charges and tenure, with a fallback for zero-tenure customers.

## Models Explored

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

The tuned XGBoost model was selected for the final application.

## Model Performance

Recorded test-set evaluation:

| Metric | Score |
|---|---:|
| Accuracy | 75.23% |
| Precision | 52.28% |
| Recall | 76.74% |
| F1 Score | 62.19% |
| ROC-AUC | 83.87% |

**Note:** These are the recorded evaluation results from the project experiments. Model selection and exploration involved repeated use of the test set, so these results should be treated as exploratory rather than an unbiased final estimate of generalization performance.

The classification threshold used in the final application is 0.50.

## Model Explainability – SHAP

SHAP (SHapley Additive exPlanations) is used to understand how individual features influence model predictions.

The project includes:

- SHAP Feature Importance (Bar Plot)
- SHAP Summary (Beeswarm Plot)
- SHAP Waterfall Plot
- Tenure Dependence Plot
- SHAP Decision Plot

Global explainability visualizations are available in `explainability_outputs/`.

SHAP values describe model associations and contributions; they do not establish causation.

## Flask Web Application

The web application provides:

- Customer information input form
- Churn probability prediction
- No-churn probability prediction
- Low, Medium, and High illustrative risk categories
- Individual SHAP explanations
- Prediction history
- SQLite database integration
- Analytics dashboard
- Actual outcome tracking

## Application Screenshots

### Dashboard
![Dashboard](screenshots/dashboard.png)

### Customer Churn Prediction
![Prediction](screenshots/prediction.png)

### SHAP Explainability
![SHAP Explanation](screenshots/explainability.png)

### Prediction HISTORY
![History](screenshots/history.png)

## Project Structure

```text
Customer_Churn_Prediction/
│
├── data/
│   └── cleaned_customer_churn.csv
│
├── models/
│   └── final_churn_model.pkl
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_data_cleaning.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_preprocessing.ipynb
│   ├── 06_logistic_regression.ipynb
│   ├── 07_decision_tree.ipynb
│   ├── 08_decision_tree_tuning.ipynb
│   ├── 09_random_forest.ipynb
│   └── 10_xgboost.ipynb
│
├── explainability_outputs/
│   ├── shap_bar.png
│   ├── shap_beeswarm.png
│   ├── shap_decision.png
│   ├── shap_tenure_dependence.png
│   └── shap_waterfall.png
│
├── static/
│   ├── plots/
│   ├── style.css
│   └── dashboard.js
│
├── templates/
│   ├── index.html
│   └── history.html
│
├── app.py
├── explainability.py
├── requirements.txt
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/narendradewangan/Customer_Churn_Prediction.git
cd Customer_Churn_Prediction
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on macOS/Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
python app.py
```

Open your browser:

```text
http://127.0.0.1:5000
```

## Future Improvements

- Deploy the application to a cloud platform.
- Monitor performance using verified real-world customer outcomes.
- Evaluate the model on a fresh, untouched test dataset.
- Improve model calibration and decision thresholds.
- Add more customer analytics features.

## Author

**Narendra Dewangan**

B.Tech – Computer Science and Engineering (AI & ML)

GitHub: [narendrakoshta0024-ai](https://github.com/narendrakoshta0024-ai)

---

If you find this project useful, feel free to explore the repository and its implementation.
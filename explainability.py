
import joblib
import shap
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# =====================================
# 1. LOAD TRAINED PIPELINE
# =====================================

model = joblib.load("models/final_churn_model.pkl")

preprocessor = model.named_steps["preprocessor"]
xgb_model = model.named_steps["model"]

# =====================================
# 2. LOAD DATASET
# =====================================

df = pd.read_csv("data/cleaned_customer_churn.csv")

X = df.drop(
    columns=[
        "Churn",
        "customerID",
        "IsLongTermContract"
    ],
    errors="ignore"
).copy()

y = df["Churn"]

# =====================================
# 3. FEATURE ENGINEERING
# =====================================

X["TenureGroup"] = pd.cut(
    X["tenure"],
    bins=[-1, 12, 24, 48, 72],
    labels=[
        "0-12 Months",
        "13-24 Months",
        "25-48 Months",
        "49-72 Months"
    ]
)

service_columns = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies"
]

X["TotalServices"] = (
    X[service_columns] == "Yes"
).sum(axis=1)

X["TotalCharges"] = pd.to_numeric(
    X["TotalCharges"],
    errors="coerce"
)

X["AvgMonthlySpending"] = np.where(
    X["tenure"] == 0,
    X["MonthlyCharges"],
    X["TotalCharges"] / X["tenure"]
)

# =====================================
# 4. PREPROCESS DATA
# =====================================

X_transformed = preprocessor.transform(X)

feature_names = preprocessor.get_feature_names_out()

if hasattr(X_transformed, "toarray"):
    X_transformed = X_transformed.toarray()

X_transformed_df = pd.DataFrame(
    X_transformed,
    columns=feature_names,
    index=X.index
)

print("Transformed Shape:", X_transformed_df.shape)

# =====================================
# 5. SELECT SAMPLE FOR SHAP
# =====================================

X_sample = X_transformed_df.sample(
    n=min(1000, len(X_transformed_df)),
    random_state=42
)

print("\nSHAP Sample Shape:", X_sample.shape)

# =====================================
# 6. CREATE TREE EXPLAINER
# =====================================

explainer = shap.TreeExplainer(xgb_model)

print("\nSHAP Explainer Created!")

# =====================================
# 7. CALCULATE SHAP VALUES
# =====================================

shap_values = explainer(X_sample)

# Handle models returning class-wise SHAP values
if len(shap_values.values.shape) == 3:
    shap_values = shap_values[:, :, 1]

print("\nSHAP Values Shape:", shap_values.values.shape)

# =====================================
# 8. CREATE OUTPUT DIRECTORY
# =====================================

os.makedirs("explainability_outputs", exist_ok=True)

# =====================================
# 9. GLOBAL FEATURE IMPORTANCE
# =====================================

shap.plots.bar(
    shap_values,
    max_display=15,
    show=False
)

plt.title("SHAP Global Feature Importance")

plt.tight_layout()

plt.savefig(
    "explainability_outputs/shap_bar.png",
    dpi=300,
    bbox_inches="tight"
)

# plt.show()
plt.close()

# =====================================
# 10. SHAP SUMMARY / BEESWARM PLOT
# =====================================

shap.plots.beeswarm(
    shap_values,
    max_display=15,
    show=False
)

plt.title("SHAP Summary Plot")

plt.tight_layout()

plt.savefig(
    "explainability_outputs/shap_beeswarm.png",
    dpi=300,
    bbox_inches="tight"
)

# plt.show()
plt.close()

print("\nSHAP Analysis Completed Successfully!")


# =====================================
# 11. INDIVIDUAL CUSTOMER EXPLANATION
# =====================================

# Select one customer from our SHAP sample
sample_position = 0

# Get original dataset index
customer_index = X_sample.index[sample_position]

# Get original customer details
customer_raw = X.loc[[customer_index]]

# Get actual outcome
actual_outcome = y.loc[customer_index]

# Predict churn probability using complete pipeline
probabilities = model.predict_proba(customer_raw)[0]

churn_probability = probabilities[1]
no_churn_probability = probabilities[0]

# Apply project's selected threshold
threshold = 0.50

prediction = (
    "Churn"
    if churn_probability >= threshold
    else "No Churn"
)

print("\n========== CUSTOMER EXPLANATION ==========")

print("\nCustomer Index:", customer_index)

print("\nActual Outcome:", actual_outcome)

print("\nPredicted Outcome:", prediction)

print(
    "\nChurn Probability:",
    round(churn_probability * 100, 2), "%"
)

print(
    "No Churn Probability:",
    round(no_churn_probability * 100, 2), "%"
)

print("\nCustomer Details:")

print(
    customer_raw[
        [
            "tenure",
            "Contract",
            "OnlineSecurity",
            "TechSupport",
            "MonthlyCharges",
            "TotalCharges"
        ]
    ].to_string(index=False)
)

# =====================================
# 12. SHAP WATERFALL PLOT
# =====================================

customer_shap_values = shap_values[sample_position]

shap.plots.waterfall(
    customer_shap_values,
    max_display=15,
    show=False
)

plt.title("Individual Customer SHAP Explanation")

plt.tight_layout()

plt.savefig(
    "explainability_outputs/shap_waterfall.png",
    dpi=300,
    bbox_inches="tight"
)

# plt.show()

plt.close()

print("\nIndividual Customer Explanation Completed!")


# =====================================
# 14. SHAP DECISION PLOT
# =====================================

# Select first 20 customers
number_of_customers = 20

decision_values = shap_values.values[
    :number_of_customers
]

decision_base_values = shap_values.base_values[0
    # :number_of_customers
]

# Create decision plot
shap.decision_plot(
    decision_base_values,
    decision_values,
    feature_names=shap_values.feature_names,
    feature_order="importance",
    show=False
)

plt.title(
    "SHAP Decision Plot - Customer Comparison"
)

plt.tight_layout()

plt.savefig(
    "explainability_outputs/shap_decision.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close()

print("\nSHAP Decision Plot Generated Successfully!")

from flask import Flask, render_template, request
from datetime import datetime
import os
import sqlite3
import uuid
import traceback

import joblib
import shap
import pandas as pd
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =========================================================
# APP AND PATH CONFIGURATION
# =========================================================

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "final_churn_model.pkl"
)

DB_PATH = os.path.join(
    BASE_DIR,
    "data",
    "prediction_history.db"
)

PLOT_DIR = os.path.join(
    BASE_DIR,
    "static",
    "plots"
)

os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)


# =========================================================
# LOAD TRAINED MODEL
# =========================================================

model = joblib.load(MODEL_PATH)

preprocessor = model.named_steps["preprocessor"]
xgb_model = model.named_steps["model"]

# TreeExplainer explains the XGBoost model output.
shap_explainer = shap.TreeExplainer(xgb_model)

# Names after preprocessing (e.g. num__tenure, cat__Contract...)
feature_names = preprocessor.get_feature_names_out()

print("SHAP Explainer Initialized Successfully!")
print("\nMODEL PIPELINE STEPS:")
print(model.named_steps.keys())


# Threshold selected through OOF predictions.
SELECTED_THRESHOLD = 0.50


# =========================================================
# DATABASE
# =========================================================

def init_db():
    """Create the prediction history table if it does not exist."""

    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prediction TEXT NOT NULL,
            churn_probability REAL NOT NULL,
            no_churn_probability REAL NOT NULL,
            risk TEXT NOT NULL,
            created_at TEXT NOT NULL,
            actual_outcome TEXT DEFAULT NULL
        )
    """)

    # Migrate older databases that do not yet have actual_outcome.
    cursor.execute("PRAGMA table_info(predictions)")
    columns = [column[1] for column in cursor.fetchall()]

    if "actual_outcome" not in columns:
        cursor.execute("""
            ALTER TABLE predictions
            ADD COLUMN actual_outcome TEXT DEFAULT NULL
        """)
        print("actual_outcome column added successfully!")

    connection.commit()
    connection.close()

    print("Prediction database initialized!")


def save_prediction(result):
    """Save one prediction summary in SQLite."""

    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO predictions (
            prediction,
            churn_probability,
            no_churn_probability,
            risk,
            created_at
        )
        VALUES (?, ?, ?, ?, ?)
    """, (
        result["prediction"],
        result["churn_probability"],
        result["no_churn_probability"],
        result["risk"],
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    connection.commit()
    connection.close()


def get_dashboard_stats():
    """Return prediction totals and risk distribution."""

    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    cursor.execute("""
        SELECT
            COUNT(*),
            SUM(CASE WHEN prediction = 'Churn' THEN 1 ELSE 0 END),
            SUM(CASE WHEN prediction = 'No Churn' THEN 1 ELSE 0 END)
        FROM predictions
    """)

    total, churn_count, no_churn_count = cursor.fetchone()

    cursor.execute("""
        SELECT risk, COUNT(*)
        FROM predictions
        GROUP BY risk
    """)

    risk_data = dict(cursor.fetchall())
    connection.close()

    return {
        "total": total or 0,
        "churn": churn_count or 0,
        "no_churn": no_churn_count or 0,
        "low_risk": risk_data.get("Low", 0),
        "medium_risk": risk_data.get("Medium", 0),
        "high_risk": risk_data.get("High", 0)
    }


def get_model_performance():
    """
    Calculate metrics only for records where an actual outcome
    has been entered. These are live feedback metrics, not the
    offline test-set metrics used during model development.
    """

    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    cursor.execute("""
        SELECT prediction, actual_outcome, churn_probability
        FROM predictions
        WHERE actual_outcome IS NOT NULL
    """)

    records = cursor.fetchall()
    connection.close()

    if not records:
        return {
            "evaluated": 0,
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1_score": None,
            "roc_auc": None,
            "tn": 0,
            "fp": 0,
            "fn": 0,
            "tp": 0
        }

    y_true = [
        1 if actual == "Churn" else 0
        for prediction, actual, probability in records
    ]

    y_pred = [
        1 if prediction == "Churn" else 0
        for prediction, actual, probability in records
    ]

    y_probability = [
        probability / 100
        for prediction, actual, probability in records
    ]

    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        confusion_matrix,
        roc_auc_score
    )

    if len(set(y_true)) == 2:
        roc_auc = round(
            roc_auc_score(y_true, y_probability) * 100,
            2
        )
    else:
        roc_auc = None

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    return {
        "evaluated": len(records),
        "accuracy": round(
            accuracy_score(y_true, y_pred) * 100, 2
        ),
        "precision": round(
            precision_score(y_true, y_pred, zero_division=0) * 100, 2
        ),
        "recall": round(
            recall_score(y_true, y_pred, zero_division=0) * 100, 2
        ),
        "f1_score": round(
            f1_score(y_true, y_pred, zero_division=0) * 100, 2
        ),
        "roc_auc": roc_auc,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


# =========================================================
# SHAP HELPERS
# =========================================================

def get_positive_class_shap_explanation(customer_data):
    """
    Build a SHAP Explanation for one customer.

    For binary XGBoost classification, TreeExplainer commonly
    returns a 2-D array (samples, features). Some SHAP/model
    combinations may return a 3-D array with a class dimension.
    When that happens, class index 1 is the positive (Churn) class.
    """

    transformed_customer = preprocessor.transform(customer_data)

    # Modern SHAP API returns a shap.Explanation object.
    explanation = shap_explainer(transformed_customer)

    values = np.asarray(explanation.values)

    if values.ndim == 3:
        if values.shape[-1] < 2:
            raise ValueError(
                f"Unexpected SHAP class dimension: {values.shape}"
            )
        shap_values = values[0, :, 1]

    elif values.ndim == 2:
        shap_values = values[0, :]

    elif values.ndim == 1:
        shap_values = values

    else:
        raise ValueError(
            f"Unexpected SHAP values shape: {values.shape}"
        )

    base_values = np.asarray(explanation.base_values)

    if base_values.ndim == 2:
        if base_values.shape[-1] >= 2:
            base_value = base_values[0, 1]
        else:
            base_value = base_values[0, 0]

    elif base_values.ndim == 1:
        if base_values.size == 2:
            base_value = base_values[1]
        else:
            base_value = base_values[0]

    elif base_values.ndim == 0:
        base_value = base_values.item()

    else:
        raise ValueError(
            f"Unexpected SHAP base_values shape: {base_values.shape}"
        )

    if hasattr(transformed_customer, "toarray"):
        customer_features = transformed_customer.toarray()[0]
    else:
        customer_features = np.asarray(transformed_customer)[0]

    if len(shap_values) != len(feature_names):
        raise ValueError(
            "SHAP feature count does not match preprocessor feature names. "
            f"SHAP={len(shap_values)}, feature_names={len(feature_names)}"
        )

    waterfall_explanation = shap.Explanation(
        values=shap_values,
        base_values=float(base_value),
        data=customer_features,
        feature_names=feature_names
    )

    return shap_values, waterfall_explanation


def create_waterfall_plot(waterfall_explanation):
    """Save a unique Waterfall Plot image and return its static path."""

    # Unique name prevents a browser from showing a cached previous plot.
    plot_filename = f"customer_waterfall_{uuid.uuid4().hex}.png"
    plot_path = os.path.join(PLOT_DIR, plot_filename)

    shap.plots.waterfall(
        waterfall_explanation,
        max_display=12,
        show=False
    )

    fig = plt.gcf()
    fig.set_size_inches(12, 7)
    fig.tight_layout()
    fig.savefig(
        plot_path,
        dpi=150,
        bbox_inches="tight"
    )
    plt.close(fig)

    return f"plots/{plot_filename}"


# =========================================================
# HOME / PREDICTION ROUTE
# =========================================================

@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    error = None

    if request.method == "POST":
        print("POST request received!")

        try:
            # -------------------------------------------------
            # 1. COLLECT CUSTOMER INPUTS
            # -------------------------------------------------

            gender = request.form["gender"]
            senior_citizen = int(request.form["SeniorCitizen"])
            partner = request.form["Partner"]
            dependents = request.form["Dependents"]

            tenure = int(request.form["tenure"])

            phone_service = request.form["PhoneService"]
            multiple_lines = request.form["MultipleLines"]
            internet_service = request.form["InternetService"]

            online_security = request.form["OnlineSecurity"]
            online_backup = request.form["OnlineBackup"]
            device_protection = request.form["DeviceProtection"]
            tech_support = request.form["TechSupport"]
            streaming_tv = request.form["StreamingTV"]
            streaming_movies = request.form["StreamingMovies"]

            contract = request.form["Contract"]
            paperless_billing = request.form["PaperlessBilling"]
            payment_method = request.form["PaymentMethod"]

            monthly_charges = float(request.form["MonthlyCharges"])
            total_charges = float(request.form["TotalCharges"])

            # -------------------------------------------------
            # 2. VALIDATE NUMERIC INPUTS
            # -------------------------------------------------

            if tenure < 0 or tenure > 72:
                raise ValueError(
                    "Tenure must be between 0 and 72 months."
                )

            if (
                not np.isfinite(monthly_charges)
                or not np.isfinite(total_charges)
            ):
                raise ValueError("Charges must be valid numbers.")

            if monthly_charges < 0 or total_charges < 0:
                raise ValueError("Charges cannot be negative.")

            if senior_citizen not in [0, 1]:
                raise ValueError("Invalid Senior Citizen value.")

            # -------------------------------------------------
            # 3. BUSINESS LOGIC VALIDATION
            # -------------------------------------------------

            if phone_service == "No":
                if multiple_lines != "No phone service":
                    raise ValueError(
                        "Multiple Lines must be 'No phone service' "
                        "when Phone Service is No."
                    )
            elif multiple_lines not in ["Yes", "No"]:
                raise ValueError("Invalid Multiple Lines selection.")

            internet_dependent_services = [
                online_security,
                online_backup,
                device_protection,
                tech_support,
                streaming_tv,
                streaming_movies
            ]

            if internet_service == "No":
                if not all(
                    value == "No internet service"
                    for value in internet_dependent_services
                ):
                    raise ValueError(
                        "Internet-related services must be "
                        "'No internet service' when Internet Service is No."
                    )
            else:
                if not all(
                    value in ["Yes", "No"]
                    for value in internet_dependent_services
                ):
                    raise ValueError(
                        "Invalid internet-related service selection."
                    )

            # -------------------------------------------------
            # 4. FEATURE ENGINEERING
            # -------------------------------------------------

            if tenure <= 12:
                tenure_group = "0-12 Months"
            elif tenure <= 24:
                tenure_group = "13-24 Months"
            elif tenure <= 48:
                tenure_group = "25-48 Months"
            else:
                tenure_group = "49-72 Months"

            service_values = [
                online_security,
                online_backup,
                device_protection,
                tech_support,
                streaming_tv,
                streaming_movies
            ]

            total_services = sum(
                value == "Yes" for value in service_values
            )

            if tenure == 0:
                avg_monthly_spending = monthly_charges
            else:
                avg_monthly_spending = total_charges / tenure

            # -------------------------------------------------
            # 5. CREATE MODEL INPUT DATAFRAME
            # -------------------------------------------------

            customer_data = pd.DataFrame([{
                "gender": gender,
                "SeniorCitizen": senior_citizen,
                "Partner": partner,
                "Dependents": dependents,
                "tenure": tenure,
                "PhoneService": phone_service,
                "MultipleLines": multiple_lines,
                "InternetService": internet_service,
                "OnlineSecurity": online_security,
                "OnlineBackup": online_backup,
                "DeviceProtection": device_protection,
                "TechSupport": tech_support,
                "StreamingTV": streaming_tv,
                "StreamingMovies": streaming_movies,
                "Contract": contract,
                "PaperlessBilling": paperless_billing,
                "PaymentMethod": payment_method,
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges,
                "TenureGroup": tenure_group,
                "TotalServices": total_services,
                "AvgMonthlySpending": avg_monthly_spending
            }])

            # -------------------------------------------------
            # 6. PREDICT CHURN PROBABILITY
            # -------------------------------------------------

            probabilities = model.predict_proba(customer_data)[0]

            churn_probability = float(probabilities[1])
            no_churn_probability = float(probabilities[0])

            # -------------------------------------------------
            # 7. INDIVIDUAL SHAP EXPLANATION
            # -------------------------------------------------

            shap_values, waterfall_explanation = (
                get_positive_class_shap_explanation(customer_data)
            )

            # Top 5 features by absolute SHAP contribution.
            top_indices = np.argsort(
                np.abs(shap_values)
            )[::-1][:5]

            top_factors = []

            for index in top_indices:
                feature_name = str(feature_names[index])
                shap_value = float(shap_values[index])

                readable_name = (
                    feature_name
                    .replace("num__", "")
                    .replace("cat__", "")
                    .replace("_", " ")
                )

                direction = (
                    "Increases Churn"
                    if shap_value > 0
                    else "Decreases Churn"
                )

                top_factors.append({
                    "feature": readable_name,
                    "direction": direction,
                    "impact": round(abs(shap_value), 4)
                })

            print("\nTop SHAP Factors:")
            for factor in top_factors:
                print(factor)

            # -------------------------------------------------
            # 8. GENERATE WATERFALL PLOT
            # -------------------------------------------------

            waterfall_plot = create_waterfall_plot(
                waterfall_explanation
            )

            # -------------------------------------------------
            # 9. APPLY SELECTED THRESHOLD
            # -------------------------------------------------

            prediction = int(
                churn_probability >= SELECTED_THRESHOLD
            )

            # -------------------------------------------------
            # 10. DETERMINE RISK CATEGORY
            # -------------------------------------------------
            # These risk bands are illustrative business labels,
            # not independently validated risk thresholds.

            if churn_probability < 0.30:
                risk = "Low"
            elif churn_probability < 0.60:
                risk = "Medium"
            else:
                risk = "High"

            # -------------------------------------------------
            # 11. PREPARE RESULT FOR TEMPLATE
            # -------------------------------------------------

            result = {
                "prediction": (
                    "Churn" if prediction == 1 else "No Churn"
                ),
                "churn_probability": round(
                    churn_probability * 100, 2
                ),
                "no_churn_probability": round(
                    no_churn_probability * 100, 2
                ),
                "risk": risk,
                "top_factors": top_factors,
                "waterfall_plot": waterfall_plot
            }

            # Save the prediction after all explanation steps succeed.
            save_prediction(result)

        except (ValueError, KeyError) as e:
            error = str(e) or "Please enter valid customer details."
            print("Input/validation error:", error)

        except Exception:
            print("\n========== PREDICTION ERROR ==========")
            traceback.print_exc()
            print("======================================\n")

            error = (
                "Something went wrong while making prediction. "
                "Please check the terminal error."
            )

    # Always provide every object used by index.html.
    # This also prevents stats/performance undefined errors on failures.
    return render_template(
        "index.html",
        result=result,
        error=error,
        stats=get_dashboard_stats(),
        performance=get_model_performance()
    )


# =========================================================
# UPDATE ACTUAL CUSTOMER OUTCOME
# =========================================================

@app.route(
    "/update-outcome/<int:prediction_id>",
    methods=["POST"]
)
def update_actual_outcome(prediction_id):

    actual_outcome = request.form.get("actual_outcome")

    if actual_outcome not in ["Churn", "No Churn"]:
        return "Invalid actual outcome!", 400

    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    cursor.execute("""
        UPDATE predictions
        SET actual_outcome = ?
        WHERE id = ?
    """, (actual_outcome, prediction_id))

    connection.commit()
    updated_rows = cursor.rowcount
    connection.close()

    if updated_rows == 0:
        return "Prediction record not found!", 404

    return "Actual outcome updated successfully!"


# =========================================================
# PREDICTION HISTORY
# =========================================================

@app.route("/history", methods=["GET"])
def history():

    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row

    cursor = connection.cursor()

    cursor.execute("""
        SELECT *
        FROM predictions
        ORDER BY id DESC
    """)

    predictions = cursor.fetchall()
    connection.close()

    return render_template(
        "history.html",
        predictions=predictions
    )


# =========================================================
# RUN APP
# =========================================================

# Initialize database when the application starts
init_db()


# Run locally
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
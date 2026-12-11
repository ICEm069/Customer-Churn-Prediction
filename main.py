"""
Customer Churn Prediction - web dashboard edition
-------------------------------------------------
Run:   python churn_prediction.py
Then the dashboard opens in your browser (http://127.0.0.1:8000).
Add --no-browser to start the server without opening a browser tab.

The model (logistic regression) is trained in Python; the interface is an
HTML page served locally, so no extra packages beyond pandas, matplotlib
and scikit-learn are required.
"""

import base64
import io
import json
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import matplotlib

matplotlib.use("Agg")  # draw graphs off-screen; they are shown in the web page

import matplotlib.pyplot as plt
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)


# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv(
    "dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

print("\nFIRST FIVE RECORDS")
print(df.head())

print("\nORIGINAL DATASET SHAPE")
print(df.shape)


# ==========================================
# 2. DATA CLEANING
# ==========================================

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

df = df.dropna()

df = df.drop("customerID", axis=1)

print("\nDATASET AFTER CLEANING")
print(df.shape)

print("\nMISSING VALUES")
print(df.isnull().sum())


# ==========================================
# 3. DATA VISUALISATION
# ==========================================
# Every graph is drawn in its own figure and sent to the web page as an
# image, so each graph is displayed independently in the dashboard.

plt.style.use("ggplot")

BLUE = "blue"
ORANGE = "orange"


def figure_to_base64(fig):
    """Convert a Matplotlib figure into a base64 PNG string."""

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    return base64.b64encode(buffer.getvalue()).decode("ascii")


charts = {}


# GRAPH 1: CUSTOMER CHURN DISTRIBUTION

fig1, ax1 = plt.subplots(figsize=(6.4, 4.6))

churn_counts = df["Churn"].value_counts().reindex(
    ["No", "Yes"]
)

churn_counts.plot(
    kind="bar",
    color=[BLUE, ORANGE],
    title="Customer Churn Distribution",
    ax=ax1
)

ax1.set_xlabel("Churn")
ax1.set_ylabel("Number of Customers")
ax1.tick_params(axis="x", rotation=0)
fig1.tight_layout()

charts["churn_distribution"] = {
    "title": "Customer Churn Distribution",
    "caption": "How many customers stayed versus left.",
    "image": figure_to_base64(fig1)
}


# GRAPH 2: CHURN BY CONTRACT TYPE

fig2, ax2 = plt.subplots(figsize=(6.4, 4.6))

contract_churn = pd.crosstab(
    df["Contract"], df["Churn"]
).reindex(columns=["No", "Yes"])

contract_churn.plot(
    kind="bar",
    color=[BLUE, ORANGE],
    title="Customer Churn by Contract Type",
    ax=ax2
)

ax2.set_xlabel("Contract Type")
ax2.set_ylabel("Number of Customers")
ax2.tick_params(axis="x", rotation=0)
ax2.legend(["Not Churned", "Churned"])
fig2.tight_layout()

charts["contract_churn"] = {
    "title": "Churn by Contract Type",
    "caption": "Month-to-month customers leave far more often.",
    "image": figure_to_base64(fig2)
}


# GRAPH 3: TENURE BY CHURN

fig3, ax3 = plt.subplots(figsize=(6.4, 4.6))

tenure_data = [
    df[df["Churn"] == "No"]["tenure"],
    df[df["Churn"] == "Yes"]["tenure"]
]

boxplot = ax3.boxplot(
    tenure_data,
    patch_artist=True
)

# Works on every Matplotlib version
# (the "labels" argument was renamed in newer releases)
ax3.set_xticks([1, 2])
ax3.set_xticklabels(["Not Churned", "Churned"])

boxplot["boxes"][0].set_facecolor(BLUE)
boxplot["boxes"][1].set_facecolor(ORANGE)

ax3.set_title("Customer Tenure by Churn")
ax3.set_xlabel("Churn")
ax3.set_ylabel("Tenure (Months)")
fig3.tight_layout()

charts["tenure_churn"] = {
    "title": "Customer Tenure by Churn",
    "caption": "Customers who leave tend to have a shorter tenure.",
    "image": figure_to_base64(fig3)
}


# ==========================================
# 4. PREPARE FEATURES AND TARGET
# ==========================================

X = df.drop("Churn", axis=1)

y = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

# Convert SeniorCitizen into a categorical variable
X["SeniorCitizen"] = X["SeniorCitizen"].astype(str)

numeric_features = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

categorical_features = [
    column for column in X.columns
    if column not in numeric_features
]


# ==========================================
# 5. SPLIT DATASET
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTRAINING DATA SHAPE")
print(X_train.shape)

print("\nTESTING DATA SHAPE")
print(X_test.shape)


# ==========================================
# 6. DATA PREPROCESSING
# ==========================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            StandardScaler(),
            numeric_features
        ),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)


# ==========================================
# 7. CREATE LOGISTIC REGRESSION MODEL
# ==========================================

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(max_iter=1000)
        )
    ]
)


# ==========================================
# 8. TRAIN MODEL
# ==========================================

print("\nTRAINING MODEL...")

model.fit(X_train, y_train)

print("MODEL TRAINING COMPLETED!")


# ==========================================
# 9. MAKE PREDICTIONS
# ==========================================

y_pred = model.predict(X_test)


# ==========================================
# 10. EVALUATE MODEL
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL ACCURACY")
print(f"{accuracy * 100:.2f}%")

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Stayed", "Left"]
    )
)

print("\nCONFUSION MATRIX")

print(confusion_matrix(y_test, y_pred))


# CONFUSION MATRIX GRAPH

fig4, ax4 = plt.subplots(figsize=(6.4, 4.6))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    display_labels=["Stayed", "Left"],
    cmap="Blues",
    ax=ax4
)

ax4.set_title("Logistic Regression Confusion Matrix")
ax4.grid(False)
fig4.tight_layout()

charts["confusion_matrix"] = {
    "title": "Logistic Regression Confusion Matrix",
    "caption": "Correct and wrong predictions on the unseen test data.",
    "image": figure_to_base64(fig4)
}


# ==========================================
# 11. FORM DEFINITION (sent to the web page)
# ==========================================

options = {
    "gender": ["Female", "Male"],
    "SeniorCitizen": ["0", "1"],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": [
        "No",
        "Yes",
        "No phone service"
    ],
    "InternetService": [
        "DSL",
        "Fiber optic",
        "No"
    ],
    "OnlineSecurity": [
        "Yes",
        "No",
        "No internet service"
    ],
    "OnlineBackup": [
        "Yes",
        "No",
        "No internet service"
    ],
    "DeviceProtection": [
        "Yes",
        "No",
        "No internet service"
    ],
    "TechSupport": [
        "Yes",
        "No",
        "No internet service"
    ],
    "StreamingTV": [
        "Yes",
        "No",
        "No internet service"
    ],
    "StreamingMovies": [
        "Yes",
        "No",
        "No internet service"
    ],
    "Contract": [
        "Month-to-month",
        "One year",
        "Two year"
    ],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
}

defaults = {
    "gender": "Female",
    "SeniorCitizen": "0",
    "Partner": "No",
    "Dependents": "No",
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "tenure": "12",
    "MonthlyCharges": "70.00",
    "TotalCharges": "840.00"
}

field_labels = {
    "gender": "Gender",
    "SeniorCitizen": "Senior citizen",
    "Partner": "Has partner",
    "Dependents": "Has dependents",
    "tenure": "Tenure (months)",
    "PhoneService": "Phone service",
    "MultipleLines": "Multiple lines",
    "InternetService": "Internet service",
    "OnlineSecurity": "Online security",
    "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection",
    "TechSupport": "Tech support",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming movies",
    "Contract": "Contract type",
    "PaperlessBilling": "Paperless billing",
    "PaymentMethod": "Payment method",
    "MonthlyCharges": "Monthly charges",
    "TotalCharges": "Total charges"
}

field_groups = [
    {
        "title": "Customer Profile",
        "fields": ["gender", "SeniorCitizen", "Partner", "Dependents"]
    },
    {
        "title": "Services",
        "fields": [
            "PhoneService", "MultipleLines", "InternetService",
            "OnlineSecurity", "OnlineBackup", "DeviceProtection",
            "TechSupport", "StreamingTV", "StreamingMovies"
        ]
    },
    {
        "title": "Account & Billing",
        "fields": [
            "tenure", "MonthlyCharges", "TotalCharges",
            "Contract", "PaperlessBilling", "PaymentMethod"
        ]
    }
]

internet_dependent = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies"
]

config = {
    "options": options,
    "defaults": defaults,
    "labels": field_labels,
    "groups": field_groups,
    "internetDependent": internet_dependent
}


# ==========================================
# 12. PREDICTION, ACCURACY AND EXPLANATION
# ==========================================

def validate_customer(data):
    """Check the values sent by the web page and return a clean dict."""

    customer = {}

    for column in X.columns:

        if column not in data:
            raise ValueError(f"Missing value for {field_labels[column]}.")

        value = str(data[column]).strip()

        if column == "tenure":

            try:
                number = int(float(value))
            except ValueError:
                raise ValueError("Tenure must be a whole number.")

            if not 0 <= number <= 72:
                raise ValueError(
                    "Tenure must be between 0 and 72 months."
                )

            customer[column] = number

        elif column in ["MonthlyCharges", "TotalCharges"]:

            try:
                number = float(value)
            except ValueError:
                raise ValueError(
                    f"{field_labels[column]} must be a number."
                )

            if number < 0:
                raise ValueError(
                    f"{field_labels[column]} cannot be negative."
                )

            customer[column] = number

        else:

            if value not in options[column]:
                raise ValueError(
                    f"Invalid value for {field_labels[column]}."
                )

            customer[column] = value

    return customer


def explain_prediction(customer_df, limit=6):
    """Return the inputs that pushed this prediction the most.

    For logistic regression each input's contribution is simply
    (scaled value) x (coefficient), measured in log-odds.
    Positive = pushes towards leaving, negative = towards staying."""

    pre = model.named_steps["preprocessor"]
    clf = model.named_steps["classifier"]

    row = pre.transform(customer_df)

    if hasattr(row, "toarray"):
        row = row.toarray()

    contributions = row[0] * clf.coef_[0]
    names = pre.get_feature_names_out()

    ranked = sorted(
        zip(names, contributions),
        key=lambda item: abs(item[1]),
        reverse=True
    )

    drivers = []

    for name, value in ranked:

        if abs(value) < 1e-9:
            continue

        kind, _, rest = name.partition("__")

        if kind == "numeric":
            text = field_labels[rest]

        else:
            column, _, category = rest.partition("_")

            if column == "SeniorCitizen":
                text = "Senior citizen" if category == "1" \
                    else "Not a senior citizen"
            else:
                text = f"{field_labels[column]}: {category}"

        drivers.append({
            "label": text,
            "impact": round(float(value), 4)
        })

        if len(drivers) == limit:
            break

    return drivers


def predict_customer(data):

    customer = validate_customer(data)

    customer_df = pd.DataFrame(
        [customer],
        columns=X.columns
    )

    probability = float(model.predict_proba(customer_df)[0][1])
    prediction = int(model.predict(customer_df)[0])

    if probability < 0.30:
        risk = "Low"
    elif probability < 0.60:
        risk = "Medium"
    else:
        risk = "High"

    return {
        "prediction": prediction,
        "probability": probability,
        "risk": risk,
        "drivers": explain_prediction(customer_df)
    }


def calculate_metrics():
    """Calculate the accuracy (and related scores) on the test data."""

    test_predictions = model.predict(X_test)

    matrix = confusion_matrix(y_test, test_predictions)

    return {
        "accuracy": float(accuracy_score(y_test, test_predictions)),
        "trainAccuracy": float(model.score(X_train, y_train)),
        "precision": float(precision_score(y_test, test_predictions)),
        "recall": float(recall_score(y_test, test_predictions)),
        "f1": float(f1_score(y_test, test_predictions)),
        "correct": int((test_predictions == y_test.values).sum()),
        "total": int(len(y_test)),
        "matrix": {
            "trueStay": int(matrix[0][0]),
            "falseLeave": int(matrix[0][1]),
            "falseStay": int(matrix[1][0]),
            "trueLeave": int(matrix[1][1])
        }
    }


dataset_info = {
    "customers": int(len(df)),
    "churnRate": float((df["Churn"] == "Yes").mean()),
    "features": int(X.shape[1]),
    "trainSize": int(len(X_train)),
    "testSize": int(len(X_test))
}


# ==========================================
# 13. WEB INTERFACE (HTML)
# ==========================================

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Customer Churn Prediction</title>
<style>
  :root {
    --bg: #f1f4f9;
    --card: #ffffff;
    --ink: #172033;
    --muted: #64708a;
    --line: #e2e7f0;
    --navy: #183153;
    --navy-2: #294c78;
    --stay: #2563eb;
    --leave: #f59e0b;
    --good: #16a34a;
    --bad: #dc2626;
    --shadow: 0 1px 2px rgba(16,24,40,.05), 0 8px 24px rgba(16,24,40,.06);
    --radius: 16px;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #0e1420;
      --card: #172033;
      --ink: #e8edf7;
      --muted: #94a0b8;
      --line: #27324a;
      --navy: #0b1220;
      --navy-2: #1d2c4a;
      --shadow: 0 1px 2px rgba(0,0,0,.3), 0 8px 24px rgba(0,0,0,.25);
    }
  }
  * { box-sizing: border-box; }
  html { scroll-behavior: smooth; }
  body {
    margin: 0;
    font-family: "Segoe UI", system-ui, -apple-system, Roboto, Arial, sans-serif;
    background: var(--bg);
    color: var(--ink);
    line-height: 1.45;
  }
  .wrap { max-width: 1240px; margin: 0 auto; padding: 0 20px; }

  /* ---------- hero ---------- */
  .hero {
    background: linear-gradient(135deg, var(--navy) 0%, var(--navy-2) 100%);
    color: #fff;
    padding: 30px 0 70px;
  }
  .hero .wrap { display: flex; flex-wrap: wrap; gap: 16px;
    align-items: center; justify-content: space-between; }
  .hero h1 { margin: 0 0 6px; font-size: 28px; letter-spacing: .3px; }
  .hero p { margin: 0; color: #c9d6e8; max-width: 640px; }
  .badge {
    background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.25);
    padding: 7px 14px; border-radius: 999px; font-size: 13px; font-weight: 600;
  }

  /* ---------- KPI strip ---------- */
  .kpis {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px;
    margin-top: -46px;
  }
  .kpi {
    background: var(--card); border-radius: var(--radius);
    box-shadow: var(--shadow); padding: 16px 18px;
  }
  .kpi span { display: block; font-size: 12px; color: var(--muted);
    text-transform: uppercase; letter-spacing: .6px; font-weight: 600; }
  .kpi strong { display: block; font-size: 26px; margin-top: 4px; }

  /* ---------- main layout ---------- */
  .layout {
    display: grid; grid-template-columns: minmax(0, 1.55fr) minmax(330px, 1fr);
    gap: 20px; margin-top: 20px; align-items: start;
  }
  .card {
    background: var(--card); border-radius: var(--radius);
    box-shadow: var(--shadow); padding: 20px 22px; margin-bottom: 18px;
  }
  .card h2 { margin: 0 0 14px; font-size: 16px; color: var(--navy);
    display: flex; align-items: center; gap: 8px; }
  @media (prefers-color-scheme: dark) { .card h2 { color: #9db8e6; } }
  .card h2::before { content: ""; width: 4px; height: 18px; border-radius: 3px;
    background: var(--leave); }

  .fields { display: grid; grid-template-columns: repeat(2, 1fr); gap: 14px 18px; }
  .field label { display: block; font-size: 12.5px; font-weight: 600;
    color: var(--muted); margin-bottom: 5px; }
  .field select, .field input {
    width: 100%; padding: 10px 12px; font-size: 14.5px; color: var(--ink);
    background: var(--bg); border: 1.5px solid var(--line); border-radius: 10px;
    outline: none; transition: border-color .15s, box-shadow .15s;
    font-family: inherit;
  }
  .field select:focus, .field input:focus {
    border-color: var(--stay); box-shadow: 0 0 0 3px rgba(37,99,235,.18);
  }
  .field.invalid input { border-color: var(--bad);
    box-shadow: 0 0 0 3px rgba(220,38,38,.15); }
  .field.locked select { opacity: .65; }
  .hint { font-size: 11.5px; color: var(--muted); margin-top: 4px; }

  /* ---------- buttons ---------- */
  .btn {
    border: 0; border-radius: 12px; padding: 12px 16px; font-size: 14.5px;
    font-weight: 700; cursor: pointer; font-family: inherit; width: 100%;
    transition: transform .08s, filter .15s, background .15s;
  }
  .btn:active { transform: scale(.985); }
  .btn:focus-visible { outline: 3px solid rgba(37,99,235,.4); outline-offset: 2px; }
  .btn.primary { background: var(--navy-2); color: #fff; font-size: 16px; padding: 14px; }
  .btn.primary:hover { filter: brightness(1.15); }
  .btn.green { background: var(--good); color: #fff; }
  .btn.green:hover { filter: brightness(1.1); }
  .btn.ghost { background: transparent; color: var(--muted);
    border: 1.5px solid var(--line); }
  .btn.ghost:hover { background: var(--bg); }
  .btn.outline { background: transparent; color: var(--navy-2);
    border: 1.5px solid var(--navy-2); }
  @media (prefers-color-scheme: dark) {
    .btn.outline { color: #9db8e6; border-color: #9db8e6; } }
  .btn.outline:hover { background: rgba(41,76,120,.08); }
  .btn[disabled] { opacity: .6; cursor: wait; }
  .btn-row { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 10px; }

  .side { position: sticky; top: 16px; }

  /* ---------- gauge ---------- */
  .gauge { position: relative; width: 240px; margin: 6px auto 0; }
  .gauge svg { width: 100%; display: block; }
  .gauge .track { fill: none; stroke: var(--line); stroke-width: 16; stroke-linecap: round; }
  .gauge .value { fill: none; stroke: var(--stay); stroke-width: 16;
    stroke-linecap: round; stroke-dasharray: 0 100;
    transition: stroke-dasharray .9s cubic-bezier(.2,.8,.2,1), stroke .3s; }
  .gauge .center { position: absolute; left: 0; right: 0; bottom: 4px; text-align: center; }
  .gauge .pct { font-size: 38px; font-weight: 800; line-height: 1; }
  .gauge .sub { font-size: 12px; color: var(--muted); }
  .verdict { text-align: center; font-size: 19px; font-weight: 800; margin-top: 10px; }
  .verdict.stay { color: var(--stay); }
  .verdict.leave { color: var(--leave); }
  .risk { display: flex; justify-content: center; margin-top: 8px; }
  .pill { padding: 4px 12px; border-radius: 999px; font-size: 12.5px; font-weight: 700;
    background: var(--bg); color: var(--muted); }
  .pill.Low { background: rgba(22,163,74,.14); color: var(--good); }
  .pill.Medium { background: rgba(245,158,11,.18); color: #b45309; }
  .pill.High { background: rgba(220,38,38,.14); color: var(--bad); }

  .drivers { margin-top: 16px; border-top: 1px solid var(--line); padding-top: 12px; }
  .drivers h3 { margin: 0 0 8px; font-size: 13px; color: var(--muted);
    text-transform: uppercase; letter-spacing: .5px; }
  .driver { display: grid; grid-template-columns: 1fr 110px; gap: 10px;
    align-items: center; font-size: 13px; margin: 6px 0; }
  .driver .bar { height: 8px; border-radius: 6px; background: var(--line);
    position: relative; overflow: hidden; }
  .driver .bar i { position: absolute; top: 0; bottom: 0; border-radius: 6px; }
  .legend { display: flex; justify-content: space-between; font-size: 11.5px;
    color: var(--muted); margin-top: 6px; }
  .legend b.up { color: var(--leave); } .legend b.down { color: var(--stay); }

  /* ---------- accuracy ---------- */
  .acc { display: flex; align-items: center; gap: 18px; margin: 14px 0 6px; }
  .ring { position: relative; width: 112px; height: 112px; flex: none; }
  .ring svg { width: 100%; height: 100%; transform: rotate(-90deg); }
  .ring circle { fill: none; stroke-width: 11; }
  .ring .bg { stroke: var(--line); }
  .ring .fg { stroke: var(--navy-2); stroke-linecap: round; stroke-dasharray: 0 100;
    transition: stroke-dasharray 1s cubic-bezier(.2,.8,.2,1); }
  @media (prefers-color-scheme: dark) { .ring .fg { stroke: #6ea0ff; } }
  .ring .num { position: absolute; inset: 0; display: grid; place-items: center;
    font-size: 21px; font-weight: 800; }
  table.stats { width: 100%; border-collapse: collapse; font-size: 13px; }
  table.stats td { padding: 4px 0; border-bottom: 1px dashed var(--line); }
  table.stats td:last-child { text-align: right; font-weight: 700; }
  .cm { display: grid; grid-template-columns: repeat(2, 1fr); gap: 6px;
    margin-top: 12px; text-align: center; font-size: 12px; }
  .cm div { padding: 9px 4px; border-radius: 10px; }
  .cm b { display: block; font-size: 18px; }
  .cm .ok { background: rgba(37,99,235,.14); }
  .cm .no { background: rgba(245,158,11,.18); }

  /* ---------- graphs ---------- */
  .section-title { margin: 14px 0 12px; font-size: 20px; display: flex;
    align-items: baseline; gap: 12px; flex-wrap: wrap; }
  .section-title small { color: var(--muted); font-size: 13px; font-weight: 400; }
  .graphs { display: grid; grid-template-columns: repeat(2, 1fr); gap: 18px;
    margin-bottom: 40px; }
  .graph { background: var(--card); border-radius: var(--radius);
    box-shadow: var(--shadow); padding: 16px; cursor: zoom-in;
    transition: transform .15s; }
  .graph:hover { transform: translateY(-3px); }
  .graph img { width: 100%; border-radius: 10px; display: block; background: #fff; }
  .graph h3 { margin: 12px 4px 2px; font-size: 15px; }
  .graph p { margin: 0 4px 4px; font-size: 13px; color: var(--muted); }

  .modal { position: fixed; inset: 0; background: rgba(8,12,22,.8); display: none;
    place-items: center; z-index: 50; padding: 24px; cursor: zoom-out; }
  .modal.open { display: grid; }
  .modal img { max-width: min(1000px, 100%); max-height: 90vh; background: #fff;
    border-radius: 12px; }

  /* ---------- toast ---------- */
  .toast { position: fixed; left: 50%; bottom: 24px; transform: translate(-50%, 30px);
    background: #172033; color: #fff; padding: 11px 18px; border-radius: 12px;
    font-size: 14px; opacity: 0; pointer-events: none; z-index: 60;
    transition: all .25s; box-shadow: 0 10px 30px rgba(0,0,0,.3); max-width: 90vw; }
  .toast.show { opacity: 1; transform: translate(-50%, 0); }
  .toast.error { background: var(--bad); }
  .toast.ok { background: var(--good); }

  footer { text-align: center; color: var(--muted); font-size: 12.5px; padding: 0 0 30px; }

  @media (max-width: 980px) {
    .layout { grid-template-columns: 1fr; }
    .side { position: static; }
    .kpis { grid-template-columns: repeat(2, 1fr); }
    .graphs { grid-template-columns: 1fr; }
  }
  @media (max-width: 560px) {
    .fields { grid-template-columns: 1fr; }
    .hero h1 { font-size: 22px; }
  }
</style>
</head>
<body>

<header class="hero">
  <div class="wrap">
    <div>
      <h1>Customer Churn Prediction</h1>
      <p>Describe a customer (or generate a random one) and the model estimates
         whether they are likely to leave.</p>
    </div>
    <div class="badge">Logistic Regression model</div>
  </div>
</header>

<main class="wrap">

  <section class="kpis" aria-label="Dataset summary">
    <div class="kpi"><span>Customers analysed</span><strong id="kpiCustomers">-</strong></div>
    <div class="kpi"><span>Overall churn rate</span><strong id="kpiChurn">-</strong></div>
    <div class="kpi"><span>Input features</span><strong id="kpiFeatures">-</strong></div>
    <div class="kpi"><span>Train / test split</span><strong id="kpiSplit">-</strong></div>
  </section>

  <div class="layout">

    <!-- ================= FORM ================= -->
    <div id="formArea"></div>

    <!-- ================= SIDE PANEL ================= -->
    <aside class="side">

      <div class="card">
        <h2>Prediction</h2>

        <button class="btn green" id="randomBtn" type="button">Generate random sample</button>
        <div class="btn-row">
          <button class="btn ghost" id="resetBtn" type="button">Reset form</button>
          <button class="btn primary" id="predictBtn" type="button"
                  style="font-size:14.5px;padding:12px">Predict churn</button>
        </div>

        <div class="gauge" aria-live="polite">
          <svg viewBox="0 0 200 112">
            <path class="track" pathLength="100" d="M 14 100 A 86 86 0 0 1 186 100"></path>
            <path class="value" id="gaugeValue" pathLength="100" d="M 14 100 A 86 86 0 0 1 186 100"></path>
          </svg>
          <div class="center">
            <div class="pct" id="gaugePct">--</div>
            <div class="sub">churn probability</div>
          </div>
        </div>

        <div class="verdict" id="verdict">Fill in the form and click Predict</div>
        <div class="risk"><span class="pill" id="riskPill">Risk level: -</span></div>

        <div class="drivers" id="drivers" hidden>
          <h3>What influenced this result</h3>
          <div id="driverList"></div>
          <div class="legend"><span><b class="down">&#9664;</b> pushes towards staying</span>
            <span>pushes towards leaving <b class="up">&#9654;</b></span></div>
        </div>
      </div>

      <div class="card">
        <h2>Model accuracy</h2>
        <button class="btn outline" id="accBtn" type="button">Calculate model accuracy</button>

        <div class="acc">
          <div class="ring">
            <svg viewBox="0 0 120 120">
              <circle class="bg" cx="60" cy="60" r="50" pathLength="100"></circle>
              <circle class="fg" id="ringFg" cx="60" cy="60" r="50" pathLength="100"></circle>
            </svg>
            <div class="num" id="accNum">--</div>
          </div>
          <table class="stats">
            <tr><td>Correct (test set)</td><td id="stCorrect">-</td></tr>
            <tr><td>Training accuracy</td><td id="stTrain">-</td></tr>
            <tr><td>Precision (left)</td><td id="stPrecision">-</td></tr>
            <tr><td>Recall (left)</td><td id="stRecall">-</td></tr>
            <tr><td>F1-score (left)</td><td id="stF1">-</td></tr>
          </table>
        </div>

        <div class="cm" id="cm" hidden>
          <div class="ok"><b id="cmTS">0</b>stayed &amp; predicted stay</div>
          <div class="no"><b id="cmFL">0</b>stayed but predicted leave</div>
          <div class="no"><b id="cmFS">0</b>left but predicted stay</div>
          <div class="ok"><b id="cmTL">0</b>left &amp; predicted leave</div>
        </div>
      </div>

    </aside>
  </div>

  <!-- ================= GRAPHS ================= -->
  <h2 class="section-title">Data insights <small>Click any graph to enlarge it</small></h2>
  <section class="graphs" id="graphs"></section>

</main>

<footer>Customer Churn Prediction System &middot; Logistic Regression &middot; scikit-learn</footer>

<div class="modal" id="modal"><img id="modalImg" alt=""></div>
<div class="toast" id="toast"></div>

<script>
(function () {
  "use strict";

  var CFG = null;
  var $ = function (id) { return document.getElementById(id); };

  /* ---------- helpers ---------- */
  var toastTimer;
  function toast(message, kind) {
    var el = $("toast");
    el.textContent = message;
    el.className = "toast show " + (kind || "");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(function () { el.className = "toast " + (kind || ""); }, 2800);
  }
  function pick(list) { return list[Math.floor(Math.random() * list.length)]; }
  function weighted(items, weights) {
    var total = weights.reduce(function (a, b) { return a + b; }, 0);
    var r = Math.random() * total;
    for (var i = 0; i < items.length; i++) { r -= weights[i]; if (r < 0) return items[i]; }
    return items[items.length - 1];
  }
  function pct(x, digits) { return (x * 100).toFixed(digits === undefined ? 2 : digits) + "%"; }

  /* ---------- build the form ---------- */
  function buildForm() {
    var area = $("formArea");
    CFG.groups.forEach(function (group) {
      var card = document.createElement("div");
      card.className = "card";
      card.innerHTML = "<h2>" + group.title + "</h2>";
      var grid = document.createElement("div");
      grid.className = "fields";

      group.fields.forEach(function (name) {
        var field = document.createElement("div");
        field.className = "field";
        field.id = "wrap_" + name;

        var label = document.createElement("label");
        label.htmlFor = "f_" + name;
        label.textContent = CFG.labels[name];
        field.appendChild(label);

        var input;
        if (CFG.options[name]) {
          input = document.createElement("select");
          CFG.options[name].forEach(function (opt) {
            var o = document.createElement("option");
            o.value = opt;
            o.textContent = (name === "SeniorCitizen")
              ? (opt === "1" ? "Yes (1)" : "No (0)") : opt;
            input.appendChild(o);
          });
        } else {
          input = document.createElement("input");
          input.type = "number";
          input.inputMode = "decimal";
          input.min = "0";
          if (name === "tenure") { input.max = "72"; input.step = "1"; }
          else { input.step = "0.01"; }
        }
        input.id = "f_" + name;
        input.name = name;
        input.value = CFG.defaults[name];
        input.addEventListener("input", function () {
          field.classList.remove("invalid");
        });
        field.appendChild(input);

        if (name === "tenure") {
          var h = document.createElement("div");
          h.className = "hint"; h.textContent = "Between 0 and 72 months";
          field.appendChild(h);
        }
        grid.appendChild(field);
      });

      card.appendChild(grid);
      area.appendChild(card);
    });

    $("f_PhoneService").addEventListener("change", syncServices);
    $("f_InternetService").addEventListener("change", syncServices);
    syncServices();
  }

  function setValue(name, value) { $("f_" + name).value = value; }
  function getValue(name) { return $("f_" + name).value; }

  /* keep dependent services consistent */
  function syncServices() {
    var noPhone = getValue("PhoneService") === "No";
    var noNet = getValue("InternetService") === "No";

    if (noPhone) setValue("MultipleLines", "No phone service");
    else if (getValue("MultipleLines") === "No phone service") setValue("MultipleLines", "No");

    CFG.internetDependent.forEach(function (name) {
      if (noNet) setValue(name, "No internet service");
      else if (getValue(name) === "No internet service") setValue(name, "No");
    });

    lockOptions("MultipleLines", noPhone);
    CFG.internetDependent.forEach(function (n) { lockOptions(n, noNet); });
  }

  /* hide the "No ... service" choice unless it applies */
  function lockOptions(name, locked) {
    var select = $("f_" + name);
    Array.prototype.forEach.call(select.options, function (o) {
      var isSpecial = o.value.indexOf("No ") === 0 && o.value.indexOf("service") > -1;
      if (isSpecial) o.disabled = !locked;
      else o.disabled = locked;
    });
    $("wrap_" + name).classList.toggle("locked", locked);
  }

  /* ---------- random sample ---------- */
  function randomSample() {
    var phone = weighted(["Yes", "No"], [90, 10]);
    var internet = weighted(["DSL", "Fiber optic", "No"], [34, 44, 22]);
    var s = {
      gender: pick(CFG.options.gender),
      SeniorCitizen: weighted(["0", "1"], [84, 16]),
      Partner: pick(["Yes", "No"]),
      Dependents: weighted(["Yes", "No"], [30, 70]),
      PhoneService: phone,
      InternetService: internet,
      MultipleLines: phone === "No" ? "No phone service" : pick(["Yes", "No"])
    };
    CFG.internetDependent.forEach(function (n) {
      s[n] = internet === "No" ? "No internet service" : pick(["Yes", "No"]);
    });
    s.Contract = weighted(CFG.options.Contract, [55, 21, 24]);
    s.PaperlessBilling = pick(["Yes", "No"]);
    s.PaymentMethod = pick(CFG.options.PaymentMethod);

    var tenure = 1 + Math.floor(Math.random() * 72);
    var monthly = 0;
    if (phone === "Yes") { monthly += 20; if (s.MultipleLines === "Yes") monthly += 5; }
    if (internet === "DSL") monthly += 30;
    else if (internet === "Fiber optic") monthly += 55;
    CFG.internetDependent.forEach(function (n) { if (s[n] === "Yes") monthly += 5; });
    monthly = Math.max(18.25, monthly + (Math.random() * 6 - 3));
    var total = monthly * tenure * (0.95 + Math.random() * 0.1);

    s.tenure = tenure;
    s.MonthlyCharges = monthly.toFixed(2);
    s.TotalCharges = total.toFixed(2);

    Object.keys(s).forEach(function (k) { setValue(k, s[k]); });
    syncServices();
    clearResult();
    $("predictBtn").scrollIntoView({ block: "nearest", behavior: "smooth" });
    toast("Random sample generated - now click Predict churn", "ok");
  }

  function resetForm() {
    Object.keys(CFG.defaults).forEach(function (k) { setValue(k, CFG.defaults[k]); });
    syncServices();
    clearResult();
    toast("Form reset to default values");
  }

  /* ---------- prediction ---------- */
  function collect() {
    var data = {}, ok = true;
    Object.keys(CFG.defaults).forEach(function (name) {
      var value = getValue(name).trim();
      var field = $("wrap_" + name);
      field.classList.remove("invalid");
      if (name === "tenure") {
        var t = Number(value);
        if (value === "" || !isFinite(t) || t < 0 || t > 72 || Math.floor(t) !== t) {
          field.classList.add("invalid"); ok = false;
        }
      } else if (name === "MonthlyCharges" || name === "TotalCharges") {
        var n = Number(value);
        if (value === "" || !isFinite(n) || n < 0) { field.classList.add("invalid"); ok = false; }
      }
      data[name] = value;
    });
    return ok ? data : null;
  }

  function setGauge(p, leave) {
    var g = $("gaugeValue");
    g.style.strokeDasharray = (p * 100) + " 100";
    g.style.stroke = leave ? "var(--leave)" : "var(--stay)";
  }

  function clearResult() {
    setGauge(0, false);
    $("gaugePct").textContent = "--";
    var v = $("verdict");
    v.textContent = "Fill in the form and click Predict";
    v.className = "verdict";
    var pill = $("riskPill");
    pill.textContent = "Risk level: -"; pill.className = "pill";
    $("drivers").hidden = true;
  }

  function showDrivers(list) {
    var box = $("driverList");
    box.innerHTML = "";
    var max = Math.max.apply(null, list.map(function (d) { return Math.abs(d.impact); }).concat([0.0001]));
    list.forEach(function (d) {
      var row = document.createElement("div");
      row.className = "driver";
      var name = document.createElement("span");
      name.textContent = d.label;
      var bar = document.createElement("div");
      bar.className = "bar";
      var fill = document.createElement("i");
      var w = Math.max(3, Math.abs(d.impact) / max * 50);
      fill.style.width = w + "%";
      fill.style.background = d.impact > 0 ? "var(--leave)" : "var(--stay)";
      if (d.impact > 0) fill.style.left = "50%"; else fill.style.right = "50%";
      bar.appendChild(fill);
      row.appendChild(name); row.appendChild(bar);
      box.appendChild(row);
    });
    $("drivers").hidden = !list.length;
  }

  function predict() {
    var data = collect();
    if (!data) { toast("Please correct the highlighted fields", "error"); return; }

    var btn = $("predictBtn");
    btn.disabled = true;
    fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data)
    })
      .then(function (r) { return r.json().then(function (j) { return { ok: r.ok, body: j }; }); })
      .then(function (res) {
        if (!res.ok) throw new Error(res.body.error || "Prediction failed");
        var d = res.body, leave = d.prediction === 1;
        setGauge(d.probability, leave);
        $("gaugePct").textContent = pct(d.probability, 1);
        var v = $("verdict");
        v.textContent = leave ? "Customer may LEAVE" : "Customer may STAY";
        v.className = "verdict " + (leave ? "leave" : "stay");
        var pill = $("riskPill");
        pill.textContent = "Churn risk: " + d.risk; pill.className = "pill " + d.risk;
        showDrivers(d.drivers);
      })
      .catch(function (e) { toast(e.message, "error"); })
      .then(function () { btn.disabled = false; });
  }

  /* ---------- accuracy ---------- */
  function calculateAccuracy() {
    var btn = $("accBtn");
    btn.disabled = true; btn.textContent = "Calculating...";
    fetch("/api/metrics")
      .then(function (r) { return r.json(); })
      .then(function (m) {
        $("accNum").textContent = pct(m.accuracy, 1);
        $("ringFg").style.strokeDasharray = (m.accuracy * 100) + " 100";
        $("stCorrect").textContent = m.correct + " / " + m.total;
        $("stTrain").textContent = pct(m.trainAccuracy);
        $("stPrecision").textContent = pct(m.precision);
        $("stRecall").textContent = pct(m.recall);
        $("stF1").textContent = pct(m.f1);
        $("cmTS").textContent = m.matrix.trueStay;
        $("cmFL").textContent = m.matrix.falseLeave;
        $("cmFS").textContent = m.matrix.falseStay;
        $("cmTL").textContent = m.matrix.trueLeave;
        $("cm").hidden = false;
        toast("Accuracy calculated on " + m.total + " unseen test customers", "ok");
      })
      .catch(function () { toast("Could not calculate accuracy", "error"); })
      .then(function () { btn.disabled = false; btn.textContent = "Calculate model accuracy"; });
  }

  /* ---------- graphs ---------- */
  function buildGraphs(charts) {
    var box = $("graphs");
    Object.keys(charts).forEach(function (key) {
      var c = charts[key];
      var card = document.createElement("div");
      card.className = "graph";
      card.innerHTML = '<img alt=""><h3></h3><p></p>';
      card.querySelector("img").src = "data:image/png;base64," + c.image;
      card.querySelector("img").alt = c.title;
      card.querySelector("h3").textContent = c.title;
      card.querySelector("p").textContent = c.caption;
      card.addEventListener("click", function () {
        $("modalImg").src = "data:image/png;base64," + c.image;
        $("modal").classList.add("open");
      });
      box.appendChild(card);
    });
    $("modal").addEventListener("click", function () { $("modal").classList.remove("open"); });
    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape") $("modal").classList.remove("open");
    });
  }

  /* ---------- start ---------- */
  fetch("/api/init")
    .then(function (r) { return r.json(); })
    .then(function (d) {
      CFG = d.config;
      buildForm();
      buildGraphs(d.charts);
      $("kpiCustomers").textContent = d.dataset.customers.toLocaleString();
      $("kpiChurn").textContent = pct(d.dataset.churnRate, 1);
      $("kpiFeatures").textContent = d.dataset.features;
      $("kpiSplit").textContent = d.dataset.trainSize.toLocaleString() + " / " +
                                  d.dataset.testSize.toLocaleString();
      $("randomBtn").addEventListener("click", randomSample);
      $("resetBtn").addEventListener("click", resetForm);
      $("predictBtn").addEventListener("click", predict);
      $("accBtn").addEventListener("click", calculateAccuracy);
    })
    .catch(function () { toast("Could not load the dashboard data", "error"); });
})();
</script>
</body>
</html>
"""


# ==========================================
# 14. LOCAL WEB SERVER
# ==========================================

class DashboardHandler(BaseHTTPRequestHandler):

    def _send(self, status, body, content_type="application/json"):

        if isinstance(body, (dict, list)):
            body = json.dumps(body)

        payload = body.encode("utf-8")

        self.send_response(status)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):

        path = self.path.split("?")[0]

        if path in ("/", "/index.html"):
            self._send(200, HTML_PAGE, "text/html")

        elif path == "/api/init":
            self._send(200, {
                "config": config,
                "charts": charts,
                "dataset": dataset_info
            })

        elif path == "/api/metrics":
            self._send(200, calculate_metrics())

        else:
            self._send(404, {"error": "Not found"})

    def do_POST(self):

        if self.path.split("?")[0] != "/api/predict":
            self._send(404, {"error": "Not found"})
            return

        try:
            length = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(length) or b"{}")
            self._send(200, predict_customer(data))

        except ValueError as error:
            self._send(400, {"error": str(error)})

        except Exception as error:
            self._send(500, {"error": "Server error: " + str(error)})

    def log_message(self, format, *args):
        pass  # keep the console clean


def start_server(first_port=8000):

    for port in range(first_port, first_port + 20):
        try:
            return ThreadingHTTPServer(("127.0.0.1", port), DashboardHandler)
        except OSError:
            continue

    raise RuntimeError("No free port found between "
                       f"{first_port} and {first_port + 19}.")


# ==========================================
# 15. RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    server = start_server()
    url = f"http://127.0.0.1:{server.server_address[1]}"

    print(f"\nDASHBOARD RUNNING AT {url}")
    print("Press Ctrl+C in this window to stop it.")

    if "--no-browser" not in sys.argv:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server.server_close()
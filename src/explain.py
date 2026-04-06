import shap
import joblib
import pandas as pd
import os

# -----------------------------
# Paths
# -----------------------------
BASE_DIR = "D:/carbon_ai_project"

MODEL_PATH = os.path.join(BASE_DIR, "model", "model.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "model", "encoders.pkl")
COLUMNS_PATH = os.path.join(BASE_DIR, "model", "columns.pkl")

# -----------------------------
# Load
# -----------------------------
model = joblib.load(MODEL_PATH)
encoders = joblib.load(ENCODER_PATH)
columns = joblib.load(COLUMNS_PATH)

# -----------------------------
# Safe transform
# -----------------------------
def safe_transform(le, value):
    if value in le.classes_:
        return le.transform([value])[0]
    else:
        return le.transform([le.classes_[0]])[0]

# -----------------------------
# Explain function (UNCHANGED)
# -----------------------------
def explain_prediction(data_dict):

    df = pd.DataFrame([data_dict])

    for col, le in encoders.items():
        if col in df.columns:
            df[col] = df[col].apply(lambda x: safe_transform(le, x))

    df = df[columns]

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(df)

    feature_contributions = {}

    for i, col in enumerate(df.columns):
        feature_contributions[col] = shap_values[0][i]

    return feature_contributions


# ✅ NEW FUNCTION (FOR GRAPH)
def get_shap_values_for_plot(data_dict):

    df = pd.DataFrame([data_dict])

    for col, le in encoders.items():
        if col in df.columns:
            df[col] = df[col].apply(lambda x: safe_transform(le, x))

    df = df[columns]

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(df)

    return df.columns, shap_values[0]
import joblib
import pandas as pd
import os


# -----------------------------
# Base path
# -----------------------------
BASE_DIR = "D:/carbon_ai_project"

MODEL_PATH = os.path.join(BASE_DIR, "model", "model.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "model", "encoders.pkl")
COLUMNS_PATH = os.path.join(BASE_DIR, "model", "columns.pkl")


# -----------------------------
# Load files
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
# Predict function
# -----------------------------
def predict(data_dict):

    df = pd.DataFrame([data_dict])

    # encode categorical
    for col, le in encoders.items():

        if col in df.columns:
            df[col] = df[col].apply(
                lambda x: safe_transform(le, x)
            )

    # reorder columns
    df = df[columns]

    pred = model.predict(df)[0]

    return pred
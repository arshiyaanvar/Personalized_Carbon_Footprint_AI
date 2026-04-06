import pandas as pd
import joblib
import os

from sklearn.metrics import r2_score


# -----------------------------
# Base path
# -----------------------------
BASE_DIR = "D:/carbon_ai_project"

DATA_PATH = os.path.join(BASE_DIR, "data", "carbon.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model", "model.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "model", "encoders.pkl")
COLUMNS_PATH = os.path.join(BASE_DIR, "model", "columns.pkl")


# -----------------------------
# Load dataset
# -----------------------------
df = pd.read_csv(DATA_PATH)

target = "CarbonEmission"

X = df.drop(target, axis=1)
y = df[target]


# -----------------------------
# Load encoders
# -----------------------------
encoders = joblib.load(ENCODER_PATH)

for col, le in encoders.items():
    X[col] = le.transform(X[col])


# -----------------------------
# Load columns order
# -----------------------------
columns = joblib.load(COLUMNS_PATH)

X = X[columns]


# -----------------------------
# Load model
# -----------------------------
model = joblib.load(MODEL_PATH)


# -----------------------------
# Predict
# -----------------------------
y_pred = model.predict(X)


# -----------------------------
# Accuracy (R2 score)
# -----------------------------
score = r2_score(y, y_pred)

print("R2 Score:", score)
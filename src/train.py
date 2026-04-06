import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor


# -----------------------------
# Base project path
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
# Encode categorical columns
# -----------------------------
encoders = {}

for col in X.columns:
    if X[col].dtype == "object":
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        encoders[col] = le


# -----------------------------
# Split data
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# -----------------------------
# Train model
# -----------------------------
model = RandomForestRegressor()

model.fit(X_train, y_train)


# -----------------------------
# Save model
# -----------------------------
joblib.dump(model, MODEL_PATH)

# save encoders
joblib.dump(encoders, ENCODER_PATH)

# save column order
joblib.dump(list(X.columns), COLUMNS_PATH)


print("✅ Model saved at:", MODEL_PATH)
print("✅ Encoders saved at:", ENCODER_PATH)
print("✅ Columns saved at:", COLUMNS_PATH)
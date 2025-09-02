# train.py
import os
import joblib
import json
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor

DATA_PATH = "salaries.csv"
ARTIFACT_DIR = "artifacts"
PIPELINE_PATH = os.path.join(ARTIFACT_DIR, "pipeline.pkl")
METADATA_PATH = os.path.join(ARTIFACT_DIR, "metadata.json")

print("Loading dataset...")
df = pd.read_csv(DATA_PATH)
print("Columns found:", df.columns.tolist())

categorical_cols = ["experience_level", "employment_type", "job_title",
                    "salary_currency", "employee_residence",
                    "company_location", "company_size"]
numeric_cols = ["work_year", "remote_ratio"]

print("Categorical columns:", categorical_cols)
print("Numeric columns:", numeric_cols)

# X and y
X = df[categorical_cols + numeric_cols]
y = df["salary_in_usd"]

# Preprocessing
preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ("num", StandardScaler(), numeric_cols)
])

# Pipeline
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(n_estimators=100, random_state=42))
])

print("Training model...")
pipeline.fit(X, y)

# Save artifacts
os.makedirs(ARTIFACT_DIR, exist_ok=True)
joblib.dump(pipeline, PIPELINE_PATH)

metadata = {
    "job_title_levels": sorted(df["job_title"].unique().tolist()),
    "experience_levels": sorted(df["experience_level"].unique().tolist()),
    "employment_types": sorted(df["employment_type"].unique().tolist()),
    "company_sizes": sorted(df["company_size"].unique().tolist()),
    "employee_residence_levels": sorted(df["employee_residence"].unique().tolist()),
    "company_location_levels": sorted(df["company_location"].unique().tolist())
}
with open(METADATA_PATH, "w") as f:
    json.dump(metadata, f)

print(f"Saved pipeline to {PIPELINE_PATH}")
print(f"Saved metadata to {METADATA_PATH}")

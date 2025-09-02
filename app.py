import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

from utils import PIPELINE_PATH, METADATA_PATH, load_metadata

st.set_page_config(page_title="Job Salary Prediction", page_icon="💼", layout="centered")
st.title("💼 Job Salary Prediction")
st.caption("Powered by a scikit-learn Pipeline trained on public domain AI/ML/Data Science salary data.")

if not (os.path.exists(PIPELINE_PATH) and os.path.exists(METADATA_PATH)):
    st.warning("Model artifacts not found. Please run the notebook to train and generate artifacts first.")
    st.stop()

# Load pipeline and metadata
pipeline = joblib.load(PIPELINE_PATH)
meta = load_metadata()

# Inputs
job_title = st.selectbox("Job Title", sorted(meta["job_title_levels"]))
experience_level = st.selectbox("Experience Level", sorted(meta["experience_levels"]))  # EN, MI, SE, EX
employment_type = st.selectbox("Employment Type", sorted(meta["employment_types"]))     # FT, PT, CT, FL
company_size = st.selectbox("Company Size", sorted(meta["company_sizes"]))              # S, M, L
employee_residence = st.selectbox("Employee Residence (Country)", sorted(meta["employee_residence_levels"]))
company_location = st.selectbox("Company Location (Country)", sorted(meta["company_location_levels"]))
remote_ratio = st.slider("Remote Ratio (0=Onsite, 50=Hybrid, 100=Remote)", min_value=0, max_value=100, step=50, value=50)

with st.form("predict_form"):
    st.write("### Provide Details")
    submitted = st.form_submit_button("Predict Salary")

if submitted:
    # Add missing features with defaults
    input_df = pd.DataFrame([{
        "job_title": job_title,
        "experience_level": experience_level,
        "employment_type": employment_type,
        "company_size": company_size,
        "employee_residence": employee_residence,
        "company_location": company_location,
        "remote_ratio": remote_ratio,
        "work_year": 2025,            # default year (can also expose as input if you want)
        "salary_currency": "USD"      # default currency (can also expose as input)
    }])

    # Prediction
    pred = pipeline.predict(input_df)[0]
    st.success(f"Estimated Salary (USD): ${pred:,.0f}")
    st.caption("Note: This is an estimate based on historical data and features provided.")

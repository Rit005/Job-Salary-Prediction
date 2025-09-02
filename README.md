# Job Market Analysis & Salary Prediction (Fresher-Friendly)

An end-to-end data science project you can showcase in interviews. It covers:
- Data acquisition (programmatic download)
- Cleaning & EDA (clear visuals and insights)
- ML modeling (Linear Regression & Random Forest)
- A production-style **scikit-learn Pipeline** saved with `joblib`
- A **Streamlit** app to make predictions with a user-friendly UI

**Dataset**: Global AI/ML/Data Science Salaries (Public Domain / CC0)  
Direct CSV: `https://aijobs.net/salaries/download/salaries.csv`

## 🧰 Tech Stack
- Python 3.9+
- pandas, numpy, scikit-learn, matplotlib, joblib
- streamlit

## 📦 Setup
```bash
# 1) Create venv (recommended)
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 2) Install dependencies
pip install -r requirements.txt
```

## 📘 Run the Notebook
Open the notebook and run all cells:
```bash
jupyter notebook Job_Market_Analysis_and_Salary_Prediction.ipynb
```

The notebook will:
1. Download the dataset
2. Perform EDA
3. Train & evaluate models
4. Save a production-ready pipeline to `artifacts/salary_pipeline.joblib`
5. Save metadata (categorical levels) to `artifacts/metadata.json`

## 🚀 Run the Streamlit App
After running the notebook and generating the pipeline:
```bash
streamlit run app.py
```

Then open the local URL displayed in your terminal.

## 🗂 Project Structure
```
ds-salary-project/
├── app.py
├── utils.py
├── requirements.txt
├── README.md
├── Job_Market_Analysis_and_Salary_Prediction.ipynb
└── artifacts/                # created by the notebook
    ├── salary_pipeline.joblib
    └── metadata.json
```

## 🤝 Interview Talking Points
- Why a Pipeline? Reproducibility, same preprocessing for train & inference.
- Feature choices: role, experience, location, remote ratio, company size.
- Metrics: R² and RMSE; how you chose the best model.
- Business angle: helps freshers set realistic expectations by role/location/skills.

## 📄 License
This project uses the public domain data from AIJobs. Your code in this repo is MIT-licensed by default; you may change it.
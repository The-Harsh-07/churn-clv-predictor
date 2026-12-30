# Customer Churn & Lifetime Value (CLV) Predictor

An end-to-end machine learning web application that combines **Classification** and **Regression** to help subscription businesses reduce customer churn and prioritize high-value accounts.

## Features
- **Classification (`RandomForestClassifier`):** Predicts the probability of customer churn.
- **Regression (`RandomForestRegressor`):** Estimates Customer Lifetime Value (CLV) in USD.
- **Business Metric:** Computes **Expected Revenue at Risk** (`Churn Probability × CLV`).
- **Interactive UI:** Built with Streamlit and scikit-learn pipelines.

## Run Locally (Windows PowerShell)
```powershell
git clone [https://github.com/The-Harsh-07/churn-clv-predictor.git](https://github.com/The-Harsh-07/churn-clv-predictor.git)
cd churn-clv-predictor
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.train
python -m streamlit run app.py

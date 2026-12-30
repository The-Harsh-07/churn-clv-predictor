import os
import joblib
import pandas as pd
import streamlit as st

from src.train import train_models

st.set_page_config(
    page_title="Customer Churn & CLV Predictor",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource
def load_models():
    clf_path = "models/churn_classifier.joblib"
    reg_path = "models/clv_regressor.joblib"
    if not (os.path.exists(clf_path) and os.path.exists(reg_path)):
        with st.spinner("Training models for first-time setup..."):
            train_models()
    clf = joblib.load(clf_path)
    reg = joblib.load(reg_path)
    return clf, reg


clf_model, reg_model = load_models()

st.title("📊 Customer Churn & Lifetime Value (CLV) Predictor")
st.markdown(
    "Dual machine learning app combining **Classification** (predicting churn risk) "
    "and **Regression** (estimating Customer Lifetime Value)."
)

st.sidebar.header("Customer Profile")
tenure = st.sidebar.slider("Tenure (Months)", 1, 72, 12)
contract = st.sidebar.selectbox(
    "Contract Type", ["Month-to-month", "One year", "Two year"]
)
internet = st.sidebar.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
tech_support = st.sidebar.selectbox("Tech Support", ["No", "Yes"])
payment = st.sidebar.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
)
tickets = st.sidebar.slider("Support Tickets (Last 6 Months)", 0, 10, 2)
monthly_charges = st.sidebar.slider("Monthly Charges ($)", 18.0, 120.0, 70.0, 0.5)

input_df = pd.DataFrame(
    [
        {
            "tenure_months": tenure,
            "contract_type": contract,
            "internet_service": internet,
            "tech_support": tech_support,
            "payment_method": payment,
            "support_tickets": tickets,
            "monthly_charges": monthly_charges,
        }
    ]
)

st.subheader("Prediction Results")
if st.button("Run Prediction", type="primary"):
    churn_prob = float(clf_model.predict_proba(input_df)[0][1])
    churn_pred = "High Risk (Will Churn)" if churn_prob >= 0.5 else "Low Risk (Retained)"
    clv_pred = float(reg_model.predict(input_df)[0])
    revenue_at_risk = churn_prob * clv_pred

    col1, col2, col3 = st.columns(3)
    col1.metric("Churn Status", churn_pred, f"{churn_prob:.1%} probability")
    col2.metric("Estimated CLV", f"${clv_pred:,.2f}")
    col3.metric("Expected Revenue at Risk", f"${revenue_at_risk:,.2f}")

    st.progress(min(max(churn_prob, 0.0), 1.0))

    if churn_prob >= 0.65:
        st.error(
            "**Recommended Action:** Immediate outreach — offer a 1-year contract "
            "discount or complimentary tech support upgrade."
        )
    elif churn_prob >= 0.35:
        st.warning(
            "**Recommended Action:** Monitor account — send proactive satisfaction "
            "check-in and review recent support tickets."
        )
    else:
        st.success(
            "**Recommended Action:** Healthy account — eligible for loyalty "
            "referral program or upsell."
        )
else:
    st.info("Adjust the customer attributes in the sidebar and click **Run Prediction**.")

with st.expander("View Input Data"):
    st.json(input_df.to_dict(orient="records")[0])



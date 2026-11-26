"""Streamlit dashboard: predict churn risk for a single customer."""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "models" / "churn_model.joblib")


st.title("📉 Customer Churn Predictor")
st.caption("Enter customer details to estimate the probability they will leave.")

try:
    model = load_model()
except FileNotFoundError:
    st.error("Model not found. Run `python src/generate_data.py` and `python src/train.py` first.")
    st.stop()

c1, c2, c3 = st.columns(3)
with c1:
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    payment = st.selectbox("Payment method", ["Electronic check", "Mailed check", "Bank transfer", "Credit card"])
    paperless = st.selectbox("Paperless billing", ["Yes", "No"])
with c2:
    internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
    no_net = internet == "No"
    security = "No internet service" if no_net else st.selectbox("Online security", ["Yes", "No"])
    support = "No internet service" if no_net else st.selectbox("Tech support", ["Yes", "No"])
with c3:
    monthly = st.number_input("Monthly charges ($)", 18.0, 120.0, 70.0)
    senior = st.selectbox("Senior citizen", [0, 1])
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])

row = pd.DataFrame([{
    "tenure": tenure, "MonthlyCharges": monthly, "TotalCharges": monthly * tenure,
    "SeniorCitizen": str(senior), "Partner": partner, "Dependents": dependents,
    "InternetService": internet, "OnlineSecurity": security, "TechSupport": support,
    "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
}])

if st.button("Predict churn risk", type="primary"):
    p = float(model.predict_proba(row)[0, 1])
    st.metric("Churn probability", f"{p:.1%}")
    st.progress(min(p, 1.0))
    if p >= 0.6:
        st.error("High risk: consider a retention offer or a contract upgrade incentive.")
    elif p >= 0.3:
        st.warning("Medium risk: monitor and engage proactively.")
    else:
        st.success("Low risk.")

st.divider()
with st.expander("Model performance & explainability"):
    for img, cap in [("evaluation.png", "ROC curve & confusion matrix"),
                     ("shap_summary.png", "SHAP feature impact"),
                     ("feature_importance.png", "Feature importance")]:
        path = ROOT / "models" / img
        if path.exists():
            st.image(str(path), caption=cap)

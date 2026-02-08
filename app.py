import streamlit as st
import pickle
import pandas as pd
from pathlib import Path

st.set_page_config(page_title="Loan Approval", layout="centered")

# Load model and preprocessor
with open("loan_model.pkl", "rb") as f:
    model = pickle.load(f)
with open("preprocessor.pkl", "rb") as f:
    preprocessor = pickle.load(f)

st.title("Loan Approval Predictor")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    married = st.selectbox("Married", ["Yes", "No"], index=0)
    dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"], index=0)
    education = st.selectbox("Education", ["Graduate", "Not Graduate"], index=0)

with col2:
    applicant_income = st.number_input("Income", min_value=0, value=5000, step=100)
    coapplicant_income = st.number_input("Co-applicant Income", min_value=0, value=1500, step=100)
    loan_amount = st.number_input("Loan Amount", min_value=0, value=150, step=10)
    loan_term = st.number_input("Loan Term (months)", min_value=12, value=360, step=12)

self_employed = st.selectbox("Self Employed", ["No", "Yes"], index=0)
credit_history = st.selectbox("Credit History", ["Good (1)", "Bad (0)"], index=0)
property_area = st.selectbox("Area", ["Urban", "Semiurban", "Rural"], index=0)

if st.button("Check Status"):
    # Prepare input
    input_df = pd.DataFrame({
        'Gender': [gender],
        'Married': [married],
        'Dependents': [dependents],
        'Education': [education],
        'Self_Employed': [self_employed],
        'ApplicantIncome': [applicant_income],
        'CoapplicantIncome': [coapplicant_income],
        'LoanAmount': [loan_amount],
        'Loan_Amount_Term': [loan_term],
        'Credit_History': [1 if "1" in credit_history else 0],
        'Property_Area': [property_area]
    })
    
    # Predict
    X_processed = preprocessor.transform(input_df)
    pred = model.predict(X_processed)[0]
    prob = model.predict_proba(X_processed)[0]
    
    st.divider()
    
    if pred == 1:
        st.success("✅ APPROVED")
        st.metric("Confidence", f"{prob[1]:.0%}")
    else:
        st.error("❌ REJECTED")
        st.metric("Confidence", f"{prob[0]:.0%}")
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Page configuration
st.set_page_config(page_title="FraudShield AI", page_icon="🛡️", layout="wide")

# Load selected model
model = joblib.load("models/best_model.pkl")
features = joblib.load("models/best_model_features.pkl")

# Application title
st.title("🛡️ FraudShield AI")
st.caption("Intelligent Financial Fraud Detection System")
st.info("Selected Model: Random Forest")

st.divider()

# Final test performance
st.subheader("Model Performance - Test Set")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Dataset", "5,000")
col2.metric("Accuracy", "96.6%")
col3.metric("Precision", "29.41%")
col4.metric("Recall", "50%")

st.divider()

# Transaction analysis
st.header("Transaction Analysis")

amount = st.number_input("Transaction Amount (AED)", min_value=0.0, value=15000.0)

hour = st.slider("Transaction Hour", 0, 23, 2)

transaction_type = st.selectbox("Transaction Type", ["Online", "POS", "ATM", "Transfer"])

international = st.checkbox("International Transaction")

# Feature engineering
transaction = pd.DataFrame(dict(
    log_amount=[np.log1p(amount)],
    hour=[hour],
    international=[int(international)],
    is_night=[int(hour >= 22 or hour < 6)],
    is_high_amount=[int(amount >= 5000)],
    is_online=[int(transaction_type == "Online")]
))

# Generate prediction
prediction = model.predict(transaction[features])[0]

probability = model.predict_proba(transaction[features])[0][1]

# Display analysis
st.divider()

st.header("Analysis Results")

st.error("Suspicious Transaction") if prediction == 1 else st.success("Normal Transaction")

st.metric("Model Fraud Probability", f"{probability:.2%}")

st.progress(float(probability))

st.caption("Experimental model trained on synthetic data. Predictions are not proof of fraud.")

# Model comparison
st.divider()

st.header("Model Comparison - Validation Set")

comparison = pd.read_csv("reports/model_comparison.csv")

st.dataframe(comparison)

st.bar_chart(comparison.set_index("Model")[["Precision", "Recall", "F1 Score"]])

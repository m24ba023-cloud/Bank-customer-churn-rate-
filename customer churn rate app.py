import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load the scaler and the model
try:
    std = joblib.load('model/scaler.pkl')
    clS = joblib.load('model/logistic_regression_model.pkl')
except FileNotFoundError:
    st.error("Model files not found. Make sure 'scaler.pkl' and 'logistic_regression_model.pkl' are in the 'model' directory.")
    st.stop()

st.title("Bank Customer Churn Prediction")

st.write("Enter customer details to predict churn.")

# Input fields for customer data
credit_score = st.number_input("Credit Score", min_value=0, max_value=1000, value=600)
country = st.selectbox("Country", ['France', 'Germany', 'Spain']) # Assuming original countries for input
gender = st.selectbox("Gender", ['Female', 'Male'])
age = st.number_input("Age", min_value=18, max_value=100, value=35)
tenure = st.number_input("Tenure (Years)", min_value=0, max_value=10, value=5)
balance = st.number_input("Balance", min_value=0.0, value=50000.0)
products_number = st.number_input("Number of Products", min_value=1, max_value=4, value=1)
credit_card = st.selectbox("Has Credit Card", [0, 1], format_func=lambda x: 'Yes' if x == 1 else 'No')
active_member = st.selectbox("Is Active Member", [0, 1], format_func=lambda x: 'Yes' if x == 1 else 'No')
estimated_salary = st.number_input("Estimated Salary", min_value=0.0, value=60000.0)

# Map categorical inputs to numerical
country_mapping = {'France': 0, 'Germany': 1, 'Spain': 2}
gender_mapping = {'Female': 0, 'Male': 1}

input_data = {
    'credit_score': [credit_score],
    'country': [country_mapping[country]],
    'gender': [gender_mapping[gender]],
    'age': [age],
    'tenure': [tenure],
    'balance': [balance],
    'products_number': [products_number],
    'credit_card': [credit_card],
    'active_member': [active_member],
    'estimated_salary': [estimated_salary]
}

input_df = pd.DataFrame(input_data)

if st.button("Predict Churn"):
    # Scale the input data
    input_scaled = std.transform(input_df)

    # Make prediction
    prediction = clS.predict(input_scaled)
    prediction_proba = clS.predict_proba(input_scaled)[:, 1] # Probability of churn

    if prediction[0] == 1:
        st.write(f"Prediction: This customer is likely to churn. (Probability: {prediction_proba[0]:.2f})")
    else:
        st.write(f"Prediction: This customer is unlikely to churn. (Probability: {prediction_proba[0]:.2f})")

st.write("Note: This is a simplified prediction based on the provided data and model.")
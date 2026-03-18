import streamlit as st
import joblib
import pandas as pd

model = joblib.load("churn_model.pkl")
columns = joblib.load("columns.pkl")

st.title("Customer Churn Prediction")

tenure = st.slider("Tenure",0,72)
monthly = st.number_input("Monthly Charges")

contract = st.selectbox("Contract", ["Month-to-Month", "One Year","Two year"])

input_data = {
    "tenure": tenure,
    "MonthlyCharges": monthly,
    "Contract_One Year": 1 if contract == "One Year" else 0,
    "Contract_Two year": 1 if contract == "Two year" else 0
}

input_df = pd.DataFrame([input_data])

input_df = input_df.reindex(columns=columns, fill_value=0)

if st.button("Predict"):
    result = model.predict(input_df)[0]

    if result == 1:
        st.error("Customer likely to churn")
    else:
        st.success("Customer likely to stay")
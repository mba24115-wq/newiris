import streamlit as st
import pandas as pd
import joblib
import json

st.title("Iris Flower Prediction App")

# Load model
model = joblib.load("iris_model.pkl")

# Load feature columns
with open("feature_columns.json", "r") as f:
    feature_cols = json.load(f)

# Input fields
inputs = {}
for col in feature_cols:
    inputs[col] = st.number_input(col, value=0.0)

# Prediction
if st.button("Predict"):
    df = pd.DataFrame([inputs])
    pred = model.predict(df)[0]
    st.success(f"Predicted Class: {pred}")

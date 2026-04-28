import streamlit as st
import pandas as pd

# Title
st.title("💳 Fraud Detection Dashboard")

# Load fraud results file
df = pd.read_csv("fraud_results.csv")

# Show first rows
st.subheader("Data Preview")
st.write(df.head())

# Summary Section
st.subheader("Summary")
st.write("Total Transactions:", len(df))
st.write("Rule-Based Fraud Transactions:", df["Predicted_Fraud"].sum())
st.write("ML Predicted Fraud Transactions:", df["ML_Prediction"].sum())

# Graph 1: Rule-Based Fraud
st.subheader("Fraud vs Normal (Rule-Based)")
st.bar_chart(df["Predicted_Fraud"].value_counts())

# Graph 2: Amount Distribution
st.subheader("Transaction Amount Distribution")
st.line_chart(df["Amount"])

# Graph 3: Transactions by Hour
st.subheader("Transactions by Hour")
hour_counts = df["Hour"].value_counts().sort_index()
st.bar_chart(hour_counts)

# Graph 4: ML Prediction Results
st.subheader("ML Model Results")
st.bar_chart(df["ML_Prediction"].value_counts())

# Comparison Section
st.subheader("Rule vs ML Comparison")
comparison = df[["Predicted_Fraud", "ML_Prediction"]]
st.write(comparison.head())


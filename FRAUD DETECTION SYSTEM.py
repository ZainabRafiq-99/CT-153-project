import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Load dataset
df = pd.read_csv("creditcard.csv").sample(20000, random_state=42)

# Create Hour column from Time
df["Hour"] = (df["Time"] // 3600) % 24

# Simple Rule-Based Fraud Detection
# Condition:
# 1. Amount greater than 1000 
# 2. Transaction between 12 AM to 5 AM

df["Predicted_Fraud"] = (
    (df["Amount"] > 1000) |
    ((df["Hour"] >= 0) & (df["Hour"] <= 5))
).astype(int)

# Machine Learning Prediction

# Features and target
X = df.drop(["Class", "Predicted_Fraud"], axis=1, errors="ignore")
y = df["Class"]

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Logistic Regression Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predict on full dataset for dashboard
df["ML_Prediction"] = model.predict(X)

# Save final file for dashboard
df.to_csv("fraud_results.csv", index=False)

print("fraud_results.csv created successfully")
print(df[["Amount", "Hour", "Predicted_Fraud", "ML_Prediction"]].head())



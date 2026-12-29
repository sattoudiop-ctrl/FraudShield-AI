import pandas as pd
import numpy as np
import joblib

# Load model
model = joblib.load("models/best_model.pkl")
features = joblib.load("models/best_model_features.pkl")

# Create test transactions
transactions = pd.DataFrame()

transactions["amount"] = [100, 250, 15000, 50000, 8000]
transactions["hour"] = [12, 15, 2, 3, 23]
transactions["international"] = [0, 0, 1, 1, 0]
transactions["transaction_type"] = ["POS", "Online", "Online", "Transfer", "ATM"]

# Feature engineering
transactions["log_amount"] = np.log1p(transactions["amount"])
transactions["is_night"] = ((transactions["hour"] >= 22) | (transactions["hour"] < 6)).astype(int)
transactions["is_high_amount"] = (transactions["amount"] >= 5000).astype(int)
transactions["is_online"] = (transactions["transaction_type"] == "Online").astype(int)

# Predictions
transactions["prediction"] = model.predict(transactions[features])
transactions["fraud_score"] = model.predict_proba(transactions[features])[:, 1]
transactions["result"] = transactions["prediction"].map({0: "Normal", 1: "Suspicious"})

# Verification
assert len(transactions) == 5
assert transactions["prediction"].isin([0, 1]).all()
assert transactions["fraud_score"].between(0, 1).all()

# Display results
print(transactions[["amount", "hour", "result", "fraud_score"]])

# Save report
transactions.to_csv("reports/test_results.csv", index=False)

print("All basic tests passed!")
print("Test report successfully saved!")



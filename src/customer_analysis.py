import pandas as pd

# Load transaction dataset
df = pd.read_csv("data/transactions.csv")

# Customer behavior analysis
print("--- Customer Behavior Analysis ---")

customer_stats = df.groupby("customer_id")["amount"].agg(
    ["count", "sum", "mean", "min", "max"]
)

print(customer_stats)

# Behavioral anomaly detection
print("\n--- Behavioral Anomaly Detection ---")

customer_history = df.groupby("customer_id")["amount"]

df["historical_average"] = customer_history.transform(
    lambda x: x.shift(1).expanding().mean()
)

df["amount_ratio"] = (
    df["amount"] / df["historical_average"]
)

df["behavioral_anomaly"] = df["amount_ratio"] > 3

print(df[[
    "transaction_id",
    "customer_id",
    "amount",
    "historical_average",
    "amount_ratio",
    "behavioral_anomaly"
]])

# Behavioral analysis report
print("\n--- Behavioral Analysis Report ---")

suspicious_transactions = df[df["behavioral_anomaly"]]

print("Total transactions:", len(df))

print("Behavioral anomalies:", len(suspicious_transactions))

print("Transactions without history:",
      df["historical_average"].isna().sum())

print(suspicious_transactions)

# Export analysis results
df.to_csv("reports/customer_analysis_report.csv", index=False)

print("Customer analysis report exported successfully.")

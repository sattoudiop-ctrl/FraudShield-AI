import pandas as pd

# Load analyzed transactions
df = pd.read_csv("reports/customer_analysis_report.csv")

# Statistical anomaly detection
Q1 = df["amount"].quantile(0.25)
Q3 = df["amount"].quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

df["statistical_anomaly"] = (
    (df["amount"] < lower_bound) |
    (df["amount"] > upper_bound)
)

# Initialize risk score
df["risk_score"] = 0

# Risk factors
df.loc[df["amount"] >= 5000, "risk_score"] += 20

df.loc[
    (df["hour"] >= 22) | (df["hour"] < 6),
    "risk_score"
] += 15

df.loc[df["international"] == True, "risk_score"] += 15

df.loc[df["statistical_anomaly"], "risk_score"] += 25

df.loc[df["behavioral_anomaly"], "risk_score"] += 25

# Display results
print("--- Advanced Fraud Risk Scoring ---")

print(df[["transaction_id", "amount", "risk_score"]])

# Risk level classification

def classify_risk(score):
    if score >= 75:
        return "Critical Risk"
    elif score >= 50:
        return "High Risk"
    elif score >= 25:
        return "Medium Risk"
    else:
        return "Low Risk"


df["risk_level"] = df["risk_score"].apply(classify_risk)

print("\n--- Risk Classification ---")

print(df[["transaction_id", "amount",
          "risk_score", "risk_level"]])

# Risk summary report

print("\n--- Fraud Risk Summary ---")

print("Total transactions:", len(df))

print("\nRisk distribution:")
print(df["risk_level"].value_counts())

high_risk = df[df["risk_score"] >= 50]

print("\nHigh and critical risk transactions:",
      len(high_risk))

print("Total amount at risk:",
      high_risk["amount"].sum(), "AED")

risk_rate = len(high_risk) / len(df) * 100

print("High risk rate:", round(risk_rate, 2), "%")

# Export fraud risk reports

df.to_csv("reports/fraud_risk_report.csv", index=False)

high_risk.to_csv("reports/high_risk_transactions.csv", index=False)

print("\n--- Report Export ---")
print("Full fraud risk report exported successfully.")
print("High risk transactions exported successfully.")

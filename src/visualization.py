import pandas as pd
import matplotlib.pyplot as plt

# Load fraud risk report
df = pd.read_csv("reports/fraud_risk_report.csv")

# Count transactions by risk level
risk_counts = df["risk_level"].value_counts()

risk_counts = risk_counts.reindex(
    ["Low Risk", "Medium Risk",
     "High Risk", "Critical Risk"],
    fill_value=0
)

# Create bar chart
plt.figure(figsize=(10, 6))

plt.bar(
    risk_counts.index,
    risk_counts.values,
    color=["green", "gold", "orange", "red"]
)

plt.title("FraudShield AI - Risk Distribution")
plt.xlabel("Risk Level")
plt.ylabel("Number of Transactions")

plt.tight_layout()

# Save chart
plt.savefig("reports/risk_distribution.png", dpi=300)

plt.show()


# Transaction amount vs risk score
plt.figure(figsize=(10, 6))

plt.scatter(
    df["amount"],
    df["risk_score"],
    c=df["risk_score"],
    cmap="RdYlGn_r",
    vmin=0,
    vmax=100,
    s=100,
    edgecolors="black"
)

plt.colorbar(label="Risk Score")

plt.title("FraudShield AI - Amount vs Risk Score")
plt.xlabel("Transaction Amount (AED)")
plt.ylabel("Risk Score")
plt.ylim(-5, 105)

plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig("reports/amount_vs_risk.png", dpi=300)

plt.show()

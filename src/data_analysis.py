# Import Pandas library
import pandas as pd

# Load financial dataset
df = pd.read_csv("data/transactions.csv")

# Display the dataset
print(df) 

# Dataset exploration
print("\n--- Dataset Overview ---")
print("Dataset shape:", df.shape)
print("\nColumn names:")
print(df.columns)
print("\nData types:")
print(df.dtypes)
print("\nDataset information:")
df.info()

# Financial statistics
print("\n--- Financial Statistics ---")
print("Total transactions:", len(df))
print("Total amount:", df["amount"].sum())
print("Average amount:", df["amount"].mean())
print("Maximum amount:", df["amount"].max())
print("Minimum amount:", df["amount"].min())
print("Median amount:", df["amount"].median())

# Data quality checks
print("\n--- Data Quality Checks ---")

print("Missing values:")
print(df.isnull().sum())

print("Duplicate rows:", df.duplicated().sum())

print("Invalid amounts:")
print(df[df["amount"] <= 0])

# Statistical anomaly detection
print("\n--- Anomaly Detection ---")

Q1 = df["amount"].quantile(0.25)
Q3 = df["amount"].quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)
print("Lower bound:", lower_bound)
print("Upper bound:", upper_bound)

# Identify anomalous transactions

df["is_anomaly"] = (
    (df["amount"] < lower_bound) |
    (df["amount"] > upper_bound)
)

anomalies = df[df["is_anomaly"] == True]

print("\n--- Detected Anomalies ---")
print(anomalies)

print("Total anomalies:", len(anomalies))

anomaly_rate = len(anomalies) / len(df) * 100

print("Anomaly rate:", anomaly_rate, "%")

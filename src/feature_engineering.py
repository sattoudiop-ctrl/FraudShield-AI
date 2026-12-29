import pandas as pd
import numpy as np

# Load synthetic dataset
df = pd.read_csv("data/synthetic_transactions.csv")

# Feature 1: Night transactions
df["is_night"] = (
    (df["hour"] >= 22) | (df["hour"] < 6)
).astype(int)

# Feature 2: High amount transactions
df["is_high_amount"] = (
    df["amount"] >= 5000
).astype(int)

# Feature 3: Logarithmic amount
df["log_amount"] = np.log1p(df["amount"])

# Feature 4: Online transactions
df["is_online"] = (
    df["transaction_type"] == "Online"
).astype(int)

# Display engineered features
print(df[[
    "amount",
    "hour",
    "is_night",
    "is_high_amount",
    "log_amount",
    "is_online"
]].head(10))

print("\nDataset shape:", df.shape)


# Select machine learning features
features = [
    "log_amount",
    "hour",
    "international",
    "is_night",
    "is_high_amount",
    "is_online"
]

# Create feature matrix
X = df[features]

# Store actual fraud labels
y = df["is_fraud"]

# Check missing values
print("\nMissing values:")
print(X.isnull().sum())

# Display feature matrix information
print("\nFeature matrix shape:", X.shape)
print("Labels shape:", y.shape)

# Export prepared dataset
df.to_csv(
    "data/processed_transactions.csv",
    index=False
)

print("\nProcessed dataset successfully saved!")

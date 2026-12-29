import pandas as pd
import numpy as np

# Random number generator
rng = np.random.default_rng(42)

# Number of transactions
n_transactions = 5000

# Generate transaction data
amounts = rng.lognormal(
    mean=6,
    sigma=1.2,
    size=n_transactions
).round(2)

hours = rng.integers(0, 24, size=n_transactions)

print("Transaction amounts:", amounts[:10])
print("Transaction hours:", hours[:10])

# Generate transaction IDs
transaction_ids = [
    f"TXN{i:05d}" 
    for i in range(1, n_transactions + 1)
]

# Generate customer IDs
customer_ids = rng.integers(
    1, 501, size=n_transactions
)

# Generate transaction types
transaction_types = rng.choice(
    ["Online", "ATM", "POS", "Transfer"],
    size=n_transactions
)

# Generate locations
locations = rng.choice(
    ["Dubai", "Abu Dhabi", "Sharjah", "International"],
    size=n_transactions,
    p=[0.50, 0.25, 0.20, 0.05]
)

# Identify international transactions
international = (locations == "International").astype(int)

print("Customer IDs:", customer_ids[:10])
print("Transaction types:", transaction_types[:10])
print("Locations:", locations[:10])
print("International:", international[:10])

# Generate fraudulent transactions
n_fraud = int(n_transactions * 0.02)

fraud_indices = rng.choice(
    n_transactions,
    size=n_fraud,
    replace=False
)

# Create fraud labels
is_fraud = np.zeros(n_transactions, dtype=int)
is_fraud[fraud_indices] = 1

# Simulate unusual transaction amounts
amounts[fraud_indices] *= rng.uniform(
    5, 15, size=n_fraud
)

amounts = amounts.round(2)

# Simulate unusual transaction hours
hours[fraud_indices] = rng.choice(
    [0, 1, 2, 3, 4, 5, 23],
    size=n_fraud
)

# Display fraud statistics
print("Total transactions:", n_transactions)
print("Fraudulent transactions:", is_fraud.sum())
print("Normal transactions:", n_transactions - is_fraud.sum())

# Create transaction DataFrame
df = pd.DataFrame({
    "transaction_id": transaction_ids,
    "customer_id": customer_ids,
    "amount": amounts,
    "currency": "AED",
    "location": locations,
    "transaction_type": transaction_types,
    "hour": hours,
    "international": international,
    "is_fraud": is_fraud
})

# Display dataset information
print("\nDataset preview:")
print(df.head())

print("\nDataset shape:", df.shape)

# Export dataset to CSV
df.to_csv(
    "data/synthetic_transactions.csv",
    index=False
)

print("\nDataset successfully exported!")

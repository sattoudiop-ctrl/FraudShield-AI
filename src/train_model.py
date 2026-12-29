import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split

# Load processed dataset
df = pd.read_csv("data/processed_transactions.csv")

# Select features
features = [
    "log_amount",
    "hour",
    "international",
    "is_night",
    "is_high_amount",
    "is_online"
]

X = df[features]
y = df["is_fraud"]

# Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Create Isolation Forest model
model = IsolationForest(
    n_estimators=100,
    contamination=0.02,
    random_state=42
)

# Train the model
model.fit(X_train)

print("Model successfully trained!")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# Import evaluation metrics
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Generate predictions
predictions = model.predict(X_test)

# Convert predictions to fraud labels
y_pred = (predictions == -1).astype(int)

# Evaluate model performance
print("\n--- Model Performance ---")

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, zero_division=0))
print("Recall:", recall_score(y_test, y_pred, zero_division=0))
print("F1 Score:", f1_score(y_test, y_pred, zero_division=0))

# Confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Detailed classification report
print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Normal", "Fraud"],
    zero_division=0
))

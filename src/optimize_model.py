import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("data/processed_transactions.csv")

# Select machine learning features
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

# ==========================================
# 2. DATA SPLITTING
# ==========================================

# Separate testing data
X_temp, X_test, y_temp, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Separate training and validation data
X_train, X_val, y_train, y_val = train_test_split(
    X_temp,
    y_temp,
    test_size=0.25,
    random_state=42,
    stratify=y_temp
)

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))

# ==========================================
# 3. HYPERPARAMETER CONFIGURATIONS
# ==========================================

n_estimators_list = [100, 200, 300]

contamination_list = [
    0.02,
    0.03,
    0.05,
    0.10
]

best_f1 = -1
best_model = None
best_params = None

results = []

# ==========================================
# 4. HYPERPARAMETER TUNING
# ==========================================

for n in n_estimators_list:
    for c in contamination_list:

        model = IsolationForest(
            n_estimators=n,
            contamination=c,
            random_state=42
        )

        # Train model
        model.fit(X_train)

        # Generate validation predictions
        predictions = model.predict(X_val)

        y_pred = (predictions == -1).astype(int)

        # Calculate evaluation metrics
        precision = precision_score(
            y_val, y_pred, zero_division=0
        )

        recall = recall_score(
            y_val, y_pred, zero_division=0
        )

        f1 = f1_score(
            y_val, y_pred, zero_division=0
        )

        # Store results
        results.append({
            "n_estimators": n,
            "contamination": c,
            "precision": precision,
            "recall": recall,
            "f1_score": f1
        })

        # Select best model
        if f1 > best_f1:

            best_f1 = f1
            best_model = model

            best_params = {
                "n_estimators": n,
                "contamination": c
            }

# ==========================================
# 5. OPTIMIZATION RESULTS
# ==========================================

results_df = pd.DataFrame(results)

print("\n--- Optimization Results ---")
print(results_df.to_string(index=False))

print("\nBest Parameters:", best_params)
print("Best Validation F1 Score:", best_f1)

# Export optimization results
results_df.to_csv(
    "reports/model_optimization_results.csv",
    index=False
)

# ==========================================
# 6. MODEL TESTING
# ==========================================

test_predictions = best_model.predict(X_test)

y_test_pred = (test_predictions == -1).astype(int)

# ==========================================
# 7. MODEL EVALUATION
# ==========================================

print("\n--- Selected Model Test Results ---")

print("Accuracy:", accuracy_score(
    y_test, y_test_pred
))

print("Precision:", precision_score(
    y_test, y_test_pred, zero_division=0
))

print("Recall:", recall_score(
    y_test, y_test_pred, zero_division=0
))

print("F1 Score:", f1_score(
    y_test, y_test_pred, zero_division=0
))

# Confusion matrix
print("\nConfusion Matrix:")

print(confusion_matrix(
    y_test, y_test_pred
))

# Classification report
print("\nClassification Report:")

print(classification_report(
    y_test,
    y_test_pred,
    target_names=["Normal", "Fraud"],
    zero_division=0
))

print("\nModel optimization completed!")


# ==========================================
# 8. SAVE TRAINED MODEL
# ==========================================

import joblib

# Save the selected model
joblib.dump(
    best_model,
    "models/isolation_forest.pkl"
)

# Save the selected features
joblib.dump(
    features,
    "models/model_features.pkl"
)

print("\nModel successfully saved!")
print("Model features successfully saved!")


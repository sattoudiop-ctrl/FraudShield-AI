import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# Load dataset
df = pd.read_csv("data/processed_transactions.csv")

features = ["log_amount", "hour", "international", "is_night", "is_high_amount", "is_online"]

X = df[features]
y = df["is_fraud"]

# Split dataset
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp)

# Create Random Forest model
model = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42)

# Train model
model.fit(X_train, y_train)

# Generate validation predictions
y_pred = model.predict(X_val)

# Evaluate model
print("Random Forest - Validation Results")
print(classification_report(y_val, y_pred, target_names=["Normal", "Fraud"], zero_division=0))

print("Confusion Matrix:")
print(confusion_matrix(y_val, y_pred))

# Final test predictions
y_test_pred = model.predict(X_test)

# Final model evaluation
print("\nRandom Forest - Final Test Results")

print(classification_report(y_test, y_test_pred, target_names=["Normal", "Fraud"], zero_division=0))

print("\nFinal Confusion Matrix:")
print(confusion_matrix(y_test, y_test_pred))

# Save Random Forest model
import joblib

joblib.dump(model, "models/random_forest.pkl")

print("\nRandom Forest model successfully saved!")


# Compare both models on the validation set
from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

isolation_model = IsolationForest(n_estimators=100, contamination=0.02, random_state=42)

isolation_model.fit(X_train)

iso_pred = (isolation_model.predict(X_val) == -1).astype(int)

# Calculate performance metrics
comparison = pd.DataFrame({
    "Model": ["Isolation Forest", "Random Forest"],
    "Accuracy": [accuracy_score(y_val, iso_pred), accuracy_score(y_val, y_pred)],
    "Precision": [precision_score(y_val, iso_pred, zero_division=0), precision_score(y_val, y_pred, zero_division=0)],
    "Recall": [recall_score(y_val, iso_pred), recall_score(y_val, y_pred)],
    "F1 Score": [f1_score(y_val, iso_pred), f1_score(y_val, y_pred)]
})

# Export comparison report
comparison.to_csv("reports/model_comparison.csv", index=False)

print("\nModel Comparison:")
print(comparison.round(4).to_string(index=False))

print("\nComparison report successfully saved!")

# Select the best model
best_index = comparison["F1 Score"].idxmax()

best_model_name = comparison.loc[best_index, "Model"]

selected_model = model if best_model_name == "Random Forest" else isolation_model

# Save the selected model and features
joblib.dump(selected_model, "models/best_model.pkl")
joblib.dump(features, "models/best_model_features.pkl")

print("\nSelected Model:", best_model_name)
print("Best model successfully saved!")

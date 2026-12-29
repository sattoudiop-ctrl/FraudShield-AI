import pandas as pd
import numpy as np
import joblib

# Load selected model and features
model = joblib.load("models/best_model.pkl")
features = joblib.load("models/best_model_features.pkl")

# New transaction
amount = 15000
hour = 2
international = 1
transaction_type = "Online"

# Feature engineering
transaction = pd.DataFrame(dict(
    log_amount=[np.log1p(amount)],
    hour=[hour],
    international=[international],
    is_night=[int(hour >= 22 or hour < 6)],
    is_high_amount=[int(amount >= 5000)],
    is_online=[int(transaction_type == "Online")]
))

# Generate prediction
prediction = model.predict(transaction[features])[0]

# Generate model probability
probability = model.predict_proba(transaction[features])[0][1]

# Display results
print("\n--- FraudShield AI ---")
print("Model: Random Forest")
print("Amount:", amount, "AED")
print("Hour:", hour)
print("International:", international)
print("Transaction type:", transaction_type)

result = "Suspicious Transaction" if prediction == 1 else "Normal Transaction"

print("Prediction:", result)
print("Model Fraud Probability:", round(probability * 100, 2), "%")

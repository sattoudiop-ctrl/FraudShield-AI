print("Welcome to FraudShield AI")
print("Financial Fraud Detection System")
print("System initialized")

# Transaction information

transaction_id = "TXN001"
customer_id = "CUST001"
amount = 250.00
currency = "AED"
location = "Dubai"
transaction_type = "Online Payment"
transaction_hour = 14
is_international = False
# Display transaction information

print("Transaction ID:", transaction_id)
print("Customer ID:", customer_id)
print("Amount:", amount, currency)
print("Location:", location)
print("Transaction Type:", transaction_type)
print("Transaction Hour:", transaction_hour)
print("International:", is_international)



# Fraud detection rules
print("\n--- Fraud Analysis ---")

if amount >= 5000:
    print("Alert: High transaction amount")

if transaction_hour >= 23 or transaction_hour < 6:
    print("Alert: Unusual transaction hour")

if is_international:
    print("Alert: International transaction")
    
    
# Fraud risk score
risk_score = 0

if amount >= 5000:
    risk_score += 40

if transaction_hour >= 23 or transaction_hour < 6:
    risk_score += 30

if is_international:
    risk_score += 30

print("Risk Score:", risk_score, "/ 100")


# Risk classification
if risk_score >= 80:
    risk_level = "Critical Risk"

elif risk_score >= 60:
    risk_level = "High Risk"

elif risk_score >= 30:
    risk_level = "Medium Risk"

else:
    risk_level = "Low Risk"

print("Risk Level:", risk_level)



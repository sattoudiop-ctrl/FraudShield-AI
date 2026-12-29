# Fiancial transaction daaset 

transactions = [
{"id": "TXN001", "amount": 5000, "hour": 23, "international": True},
{"id": "TXN002", "amount": 250, "hour": 14, "international": False},
{"id": "TXN003", "amount": 6000, "hour": 14, "international": False},
{"id": "TXN004", "amount": 500, "hour": 2, "international": True},
{"id": "TXN005", "amount": 12000, "hour": 1, "international": True}
]

# Display all transactions 
for transaction in transactions:
    print(transaction["id"], transaction["amount"])
    

# Risk scoring function
def calculate_risk(amount, hour, international):
    score = 0

    if amount >= 5000:
        score += 40

    if hour >= 23 or hour < 6:
        score += 30

    if international:
        score += 30

    return score

# Risk classification function
def classify_risk(score):
    if score >= 80:
        return "Critical Risk"
    elif score >= 60:
        return "High Risk"
    elif score >= 30:
        return "Medium Risk"
    else:
        return "Low Risk"

# Automated transaction analysis
print("\n--- Transaction Risk Report ---")

for transaction in transactions:

    score = calculate_risk(
        transaction["amount"],
        transaction["hour"],
        transaction["international"]
    )

    level = classify_risk(score)

    print(transaction["id"], "|", score, "/100", "|", level)
    
    
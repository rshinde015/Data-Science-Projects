
import joblib
import pandas as pd
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load trained model
model = joblib.load(BASE_DIR / "output" / "fraud_model.pkl")

# Input transaction details
print("===== UPI FRAUD DETECTION SYSTEM =====")

time = float(input("Enter Transaction Time: "))
amount = float(input("Enter Transaction Amount: "))

# Prepare input
transaction = pd.DataFrame({
    "Time": [time],
    "Amount": [amount]
})

# Predict
prediction = model.predict(transaction)

print("\n===== PREDICTION RESULT =====")

if prediction[0] == 1:
    print("WARNING: FRAUDULENT TRANSACTION!")
else:
    print("SUCCESS: GENUINE TRANSACTION!")

print("Transaction Amount:", amount)


from preprocessing import prepare_data

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

import joblib
from pathlib import Path

print("Starting UPI Fraud Detection Training...")

# Load preprocessed data
X, y = prepare_data()

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Create model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train model
print("Training Random Forest Model...")

model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Training Completed!")
print("Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# Save model
BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

joblib.dump(model, OUTPUT_DIR / "fraud_model.pkl")

joblib.dump(
    X.columns.tolist(),
    OUTPUT_DIR / "feature_columns.pkl"
)

print("\nModel saved successfully!")
print("Saved inside output folder.")

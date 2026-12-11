
import pandas as pd
from pathlib import Path

def load_dataset():

    BASE_DIR = Path(__file__).resolve().parent.parent
    file_path = BASE_DIR / "data" / "upi_fraud_records.csv.xlsx"

    data = pd.read_excel(file_path)

    data.columns = data.columns.str.strip()

    return data


def prepare_data():

    data = load_dataset()

    print("Dataset loaded successfully!")
    print("Columns:", data.columns.tolist())

    # Input and target
    X = data.drop("Class", axis=1)
    y = data["Class"]

    # Remove transaction ID
    if "Transaction_ID" in X.columns:
        X = X.drop("Transaction_ID", axis=1)

    # Convert categorical data
    X = pd.get_dummies(X, drop_first=True)

    # Handle missing values
    X = X.fillna(0)

    print("Data preprocessing completed!")

    return X, y


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Project directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Dataset and output paths
DATA_PATH = os.path.join(
    BASE_DIR, "data", "upi_fraud_records.csv.xlsx"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load Excel dataset
data = pd.read_excel(DATA_PATH, engine="openpyxl")

print("Dataset loaded successfully!")
print(data.head())
print("\nColumns:", data.columns.tolist())

# Graph style
sns.set_style("whitegrid")


# 1. Fraud vs Genuine Count
plt.figure(figsize=(8, 5))

sns.countplot(data=data, x="Class")

plt.title("Fraud vs Genuine Transactions")
plt.xlabel("Class (0 = Genuine, 1 = Fraud)")
plt.ylabel("Transaction Count")

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fraud_count.png"), dpi=300)
plt.close()


# 2. Transaction Amount Distribution
plt.figure(figsize=(10, 5))

plt.hist(data["Amount"], bins=30, edgecolor="black")

plt.title("Transaction Amount Distribution")
plt.xlabel("Transaction Amount")
plt.ylabel("Frequency")

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "amount_distribution.png"), dpi=300)
plt.close()


# 3. Fraud vs Genuine Amount Comparison
plt.figure(figsize=(8, 5))

sns.boxplot(data=data, x="Class", y="Amount")

plt.title("Fraud vs Genuine Amount Comparison")
plt.xlabel("Class (0 = Genuine, 1 = Fraud)")
plt.ylabel("Transaction Amount")

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fraud_amount_comparison.png"), dpi=300)
plt.close()


# 4. Transaction Amount by Class
plt.figure(figsize=(8, 5))

sns.histplot(
    data=data,
    x="Amount",
    hue="Class",
    bins=30,
    element="step"
)

plt.title("Transaction Amount by Fraud Class")
plt.xlabel("Amount")
plt.ylabel("Frequency")

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "amount_by_class.png"), dpi=300)
plt.close()


print("\n================================")
print("ALL GRAPHS GENERATED SUCCESSFULLY!")
print("================================")
print("Output folder:", OUTPUT_DIR)

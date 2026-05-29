# Save as 'audit_distribution.py'
import pandas as pd

df = pd.read_csv("data/train_data.csv")
distribution = df['label'].value_counts(normalize=True) * 100
counts = df['label'].value_counts()

print("--- Final Class Distribution ---")
print(f"Ham (0) count: {counts[0]} ({distribution[0]:.2f}%)")
print(f"Spam (1) count: {counts[1]} ({distribution[1]:.2f}%)")

if abs(distribution[0] - distribution[1]) > 50:
    print("⚠️ WARNING: Significant imbalance detected.")
else:
    print("✅ Balance is within professional research tolerances.")
"""
Script to generate synthetic Mall Customer Segmentation dataset.
Mimics the classic Kaggle Mall Customers dataset.
"""

import numpy as np
import pandas as pd

np.random.seed(42)
n = 200

# Generate realistic customer data
customer_ids = range(1, n + 1)
genders = np.random.choice(["Male", "Female"], size=n, p=[0.44, 0.56])
ages = np.clip(np.random.normal(38, 13, n).astype(int), 18, 70)
incomes = np.clip(np.random.normal(60, 26, n).astype(int), 15, 137) * 1000
spending_scores = np.clip(np.random.normal(50, 25, n).astype(int), 1, 99)

# Inject cluster-like structure for realistic segmentation
for i in range(n):
    r = np.random.random()
    if r < 0.20:   # High income, High spending (Premium)
        incomes[i] = np.random.randint(80, 137) * 1000
        spending_scores[i] = np.random.randint(65, 99)
    elif r < 0.40: # Low income, High spending (Impulsive)
        incomes[i] = np.random.randint(15, 45) * 1000
        spending_scores[i] = np.random.randint(60, 99)
    elif r < 0.60: # High income, Low spending (Conservative)
        incomes[i] = np.random.randint(70, 137) * 1000
        spending_scores[i] = np.random.randint(1, 40)
    elif r < 0.80: # Low income, Low spending (Budget)
        incomes[i] = np.random.randint(15, 45) * 1000
        spending_scores[i] = np.random.randint(1, 40)
    # else: middle cluster stays as is

df = pd.DataFrame({
    "CustomerID": customer_ids,
    "Gender": genders,
    "Age": ages,
    "Annual Income (k$)": (incomes / 1000).astype(int),
    "Spending Score (1-100)": spending_scores,
})

df.to_csv("mall_customers.csv", index=False)
print(f"Dataset generated: {len(df)} rows")
print(df.head())

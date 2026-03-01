import numpy as np
import pandas as pd

np.random.seed(42)
n = 8000

data = pd.DataFrame()

data['age'] = np.random.randint(18, 35, n)
data['monthly_income'] = np.random.randint(20000, 100000, n)
data['avg_monthly_spend'] = np.random.randint(10000, 60000, n)
data['transaction_amount'] = np.random.randint(500, 30000, n)
data['balance'] = np.random.randint(1000, 50000, n)
data['gap_minutes'] = np.random.randint(1, 600, n)
data['day'] = np.random.randint(1, 31, n)
data['weekend'] = np.random.randint(0, 2, n)
data['late_night'] = np.random.randint(0, 2, n)

categories = ["Shopping","Entertainment","Food","Travel","Bills","Groceries"]
data['category'] = np.random.choice(categories, n)

# Probabilistic impulse logic
risk_factor = (
    0.3 * data['late_night'] +
    0.2 * data['weekend'] +
    0.2 * (data['transaction_amount'] > data['monthly_income'] * 0.3) +
    0.2 * (data['balance'] < data['monthly_income'] * 0.2) +
    0.1 * (data['day'] > 25)
)

risk_factor = risk_factor.clip(0, 1)
data['impulse'] = np.random.binomial(1, risk_factor)

data.to_csv("synthetic_impulse_data.csv", index=False)

print("Dataset generated successfully.")
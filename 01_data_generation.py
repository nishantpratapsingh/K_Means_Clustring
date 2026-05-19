import pandas as pd
import numpy as np

np.random.seed(42)

rows = 2000

data = {
    "Age": np.random.randint(18, 70, rows),
    "AnnualIncome": np.random.randint(15000, 150000, rows),
    "SpendingScore": np.random.randint(1, 100, rows),
    "FamilySize": np.random.randint(1, 8, rows),
    "OnlinePurchases": np.random.randint(0, 50, rows),
    "StoreVisits": np.random.randint(1, 30, rows),
    "CreditScore": np.random.randint(300, 900, rows),
    "Savings": np.random.randint(5000, 200000, rows),
    "Debt": np.random.randint(0, 100000, rows),
    "ShoppingFrequency": np.random.randint(1, 20, rows),
    "DiscountUsage": np.random.randint(0, 100, rows),
    "ProductReturns": np.random.randint(0, 20, rows),
    "MembershipYears": np.random.randint(0, 15, rows),
    "WebsiteTime": np.random.randint(5, 300, rows),
    "MobileAppUsage": np.random.randint(1, 100, rows)
}

df = pd.DataFrame(data)

df.to_csv("mall_customers.csv", index=False)

print("✅ Dataset generated successfully")
print(df.head())
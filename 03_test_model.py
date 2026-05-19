import pickle
import pandas as pd

# Load model
with open("kmeans_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

sample = pd.DataFrame({
    "Age": [30],
    "AnnualIncome": [60000],
    "SpendingScore": [80],
    "FamilySize": [4],
    "OnlinePurchases": [20],
    "StoreVisits": [12],
    "CreditScore": [750],
    "Savings": [50000],
    "Debt": [10000],
    "ShoppingFrequency": [15],
    "DiscountUsage": [40],
    "ProductReturns": [2],
    "MembershipYears": [5],
    "WebsiteTime": [120],
    "MobileAppUsage": [60]
})

scaled_sample = scaler.transform(sample)

prediction = model.predict(scaled_sample)

print("🛒 Customer belongs to Cluster:", prediction[0])
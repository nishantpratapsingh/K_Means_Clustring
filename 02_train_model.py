import pandas as pd
import pickle

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("mall_customers.csv")

# Scaling
scaler = StandardScaler()

scaled_data = scaler.fit_transform(df)

# Elbow Method
wcss = []

for i in range(1, 11):
    kmeans = KMeans(
        n_clusters=i,
        random_state=42,
        n_init=10
    )

    kmeans.fit(scaled_data)

    wcss.append(kmeans.inertia_)

print("WCSS Values:")
print(wcss)

# Final model
model = KMeans(
    n_clusters=5,
    random_state=42,
    n_init=10
)

model.fit(scaled_data)

# Save model
with open("kmeans_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("✅ K-Means model trained and saved")
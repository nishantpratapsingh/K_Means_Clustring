import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans

# Page Config
st.set_page_config(
    page_title="Mall Customer Segmentation",
    page_icon="🛒",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
.main {
    background-color: #f5f7fa;
}
.title {
    text-align: center;
    font-size: 42px;
    font-weight: bold;
    color: #2c3e50;
}
.subtitle {
    text-align: center;
    font-size: 18px;
    color: gray;
}
</style>
""", unsafe_allow_html=True)

# Title
st.markdown(
    "<div class='title'>🛒 Mall Customer Segmentation</div>",
    unsafe_allow_html=True
)

st.markdown(
    "<div class='subtitle'>K-Means Clustering using Machine Learning</div>",
    unsafe_allow_html=True
)

# Load Data
df = pd.read_csv("mall_customers.csv")

# Load Model
with open("kmeans_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# Sidebar
st.sidebar.header("👤 Customer Input")

age = st.sidebar.slider("Age", 18, 70, 30)
income = st.sidebar.slider("Annual Income", 15000, 150000, 60000)
score = st.sidebar.slider("Spending Score", 1, 100, 50)

# Elbow Method
st.subheader("📉 Elbow Method")

scaled_data = scaler.transform(df)

wcss = []

for i in range(1, 11):
    km = KMeans(
        n_clusters=i,
        random_state=42,
        n_init=10
    )

    km.fit(scaled_data)

    wcss.append(km.inertia_)

fig1, ax1 = plt.subplots()

ax1.plot(range(1, 11), wcss, marker='o')

ax1.set_xlabel("Number of Clusters")
ax1.set_ylabel("WCSS")
ax1.set_title("Elbow Method")

st.pyplot(fig1)

# Cluster Visualization
st.subheader("🎯 Cluster Visualization")

clusters = model.labels_

fig2, ax2 = plt.subplots()

scatter = ax2.scatter(
    df["AnnualIncome"],
    df["SpendingScore"],
    c=clusters
)

ax2.set_xlabel("Annual Income")
ax2.set_ylabel("Spending Score")
ax2.set_title("Customer Clusters")

st.pyplot(fig2)

# User Prediction
st.subheader("🧠 User Cluster Prediction")

sample = pd.DataFrame({
    "Age": [age],
    "AnnualIncome": [income],
    "SpendingScore": [score],
    "FamilySize": [3],
    "OnlinePurchases": [15],
    "StoreVisits": [10],
    "CreditScore": [700],
    "Savings": [40000],
    "Debt": [10000],
    "ShoppingFrequency": [12],
    "DiscountUsage": [30],
    "ProductReturns": [2],
    "MembershipYears": [5],
    "WebsiteTime": [100],
    "MobileAppUsage": [50]
})

scaled_sample = scaler.transform(sample)

prediction = model.predict(scaled_sample)

st.success(f"Customer belongs to Cluster {prediction[0]}")

# About
st.subheader("📚 About K-Means Clustering")

st.write("""
K-Means is an unsupervised machine learning algorithm used for grouping similar data points into clusters.

This project segments mall customers based on their purchasing behavior and financial patterns.

Key Concepts:
• Cluster Formation  
• Distance-based grouping  
• Elbow Method for optimal K selection  
• Customer behavior analysis  

Applications:
✔ Marketing Strategy  
✔ Personalized Recommendations  
✔ Customer Targeting  
✔ Business Analytics
""")
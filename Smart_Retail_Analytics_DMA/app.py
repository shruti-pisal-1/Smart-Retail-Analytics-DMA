import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from mlxtend.frequent_patterns import apriori, association_rules

st.set_page_config(page_title="Smart Retail Analytics", page_icon="🛍️", layout="wide")
st.title("🛍️ Smart Retail Analytics System")
st.caption("A Data Mining and Analytics mini-project | Sales • Customer Segmentation • Market Basket Analysis")

@st.cache_data
def load_data(uploaded_file=None):
    if uploaded_file is not None:
        data = pd.read_csv(uploaded_file)
    else:
        data = pd.read_csv("data.csv")
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    numeric = ["Quantity", "UnitPrice", "TotalAmount"]
    for col in numeric:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=["TransactionID", "CustomerID", "Product", "Date", "Quantity", "UnitPrice"])
    data["TotalAmount"] = data["Quantity"] * data["UnitPrice"]
    return data

with st.sidebar:
    st.header("Project Controls")
    uploaded = st.file_uploader("Upload a compatible retail CSV (optional)", type=["csv"])
    st.info("Using the included sample dataset by default.")
    page = st.radio("Navigate", ["Dashboard", "Sales Analytics", "Customer Segmentation", "Market Basket Analysis", "About the Project"])

try:
    data = load_data(uploaded)
except Exception as e:
    st.error(f"Could not load data: {e}")
    st.stop()

if data.empty:
    st.warning("No usable rows found in the dataset.")
    st.stop()

# Shared date filters
min_date, max_date = data["Date"].min().date(), data["Date"].max().date()
with st.sidebar:
    date_range = st.date_input("Date range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
if isinstance(date_range, tuple) and len(date_range) == 2:
    filtered = data[(data["Date"].dt.date >= date_range[0]) & (data["Date"].dt.date <= date_range[1])]
else:
    filtered = data.copy()

if filtered.empty:
    st.warning("No transactions in the selected date range.")
    st.stop()

if page == "Dashboard":
    st.subheader("Retail performance at a glance")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Revenue", f"₹{filtered['TotalAmount'].sum():,.0f}")
    c2.metric("Transactions", f"{filtered['TransactionID'].nunique():,}")
    c3.metric("Unique Customers", f"{filtered['CustomerID'].nunique():,}")
    c4.metric("Products Sold", f"{filtered['Quantity'].sum():,}")
    left, right = st.columns(2)
    with left:
        st.markdown("**Top 10 products by quantity sold**")
        top = filtered.groupby("Product")["Quantity"].sum().sort_values(ascending=False).head(10)
        fig, ax = plt.subplots()
        top.sort_values().plot(kind="barh", ax=ax)
        ax.set_xlabel("Quantity")
        ax.set_ylabel("Product")
        st.pyplot(fig)
        plt.close(fig)
    with right:
        st.markdown("**Revenue by month**")
        monthly = filtered.assign(Month=filtered["Date"].dt.to_period("M").astype(str)).groupby("Month")["TotalAmount"].sum()
        fig, ax = plt.subplots()
        monthly.plot(kind="line", marker="o", ax=ax)
        ax.set_ylabel("Revenue (₹)")
        ax.set_xlabel("Month")
        ax.tick_params(axis="x", rotation=45)
        st.pyplot(fig)
        plt.close(fig)
    st.markdown("**Dataset preview**")
    st.dataframe(filtered.head(20), use_container_width=True)

elif page == "Sales Analytics":
    st.subheader("Sales Analytics")
    product_sales = filtered.groupby("Product").agg(Units=("Quantity","sum"), Revenue=("TotalAmount","sum")).sort_values("Revenue", ascending=False)
    a, b = st.columns(2)
    with a:
        st.markdown("**Revenue by product**")
        fig, ax = plt.subplots()
        product_sales["Revenue"].sort_values().plot(kind="barh", ax=ax)
        ax.set_xlabel("Revenue (₹)")
        st.pyplot(fig)
        plt.close(fig)
    with b:
        st.markdown("**Units sold by product**")
        fig, ax = plt.subplots()
        product_sales["Units"].sort_values().plot(kind="barh", ax=ax)
        ax.set_xlabel("Units")
        st.pyplot(fig)
        plt.close(fig)
    st.markdown("**Product performance table**")
    st.dataframe(product_sales.reset_index(), use_container_width=True)
    st.download_button("Download product analysis CSV", product_sales.reset_index().to_csv(index=False), "product_analysis.csv", "text/csv")

elif page == "Customer Segmentation":
    st.subheader("Customer Segmentation using K-Means")
    st.write("Customers are grouped using three RFM-style features: Recency, Frequency and Monetary value.")
    ref_date = filtered["Date"].max() + pd.Timedelta(days=1)
    rfm = filtered.groupby("CustomerID").agg(
        Recency=("Date", lambda x: (ref_date - x.max()).days),
        Frequency=("TransactionID", "nunique"),
        Monetary=("TotalAmount", "sum")
    ).reset_index()
    if len(rfm) < 3:
        st.warning("At least three customers are needed for clustering.")
    else:
        k = st.slider("Number of customer groups (K)", 2, min(6, len(rfm)-1), 3)
        features = rfm[["Recency","Frequency","Monetary"]].copy()
        scaler = StandardScaler()
        scaled = scaler.fit_transform(features)
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        rfm["Cluster"] = model.fit_predict(scaled).astype(str)
        score = silhouette_score(scaled, model.labels_) if len(set(model.labels_)) > 1 else 0
        x, y, z = st.columns(3)
        x.metric("Customers clustered", f"{len(rfm):,}")
        y.metric("Number of clusters", k)
        z.metric("Silhouette score", f"{score:.3f}")
        st.caption("A silhouette score closer to 1 generally indicates better-separated clusters. It is a diagnostic, not a grade.")
        fig, ax = plt.subplots()
        for cluster, group in rfm.groupby("Cluster"):
            ax.scatter(group["Frequency"], group["Monetary"], label=f"Cluster {cluster}", alpha=0.7)
        ax.set_xlabel("Purchase frequency")
        ax.set_ylabel("Monetary value (₹)")
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)
        summary = rfm.groupby("Cluster").agg(Customers=("CustomerID","count"), AvgRecency=("Recency","mean"), AvgFrequency=("Frequency","mean"), AvgMonetary=("Monetary","mean")).round(2)
        st.markdown("**Cluster summary**")
        st.dataframe(summary, use_container_width=True)
        st.download_button("Download customer segments CSV", rfm.to_csv(index=False), "customer_segments.csv", "text/csv")

elif page == "Market Basket Analysis":
    st.subheader("Market Basket Analysis using Apriori")
    st.write("This finds products that frequently occur together in the same transaction.")
    min_support = st.slider("Minimum support", 0.01, 0.30, 0.04, 0.01)
    min_conf = st.slider("Minimum confidence", 0.10, 1.00, 0.30, 0.05)
    basket = filtered.groupby(["TransactionID","Product"])["Quantity"].sum().unstack(fill_value=0)
    basket = basket.gt(0)
    if basket.shape[0] < 2 or basket.shape[1] < 2:
        st.warning("Not enough transaction/product variety for association analysis.")
    else:
        try:
            frequent = apriori(basket, min_support=min_support, use_colnames=True)
            if frequent.empty:
                st.info("No frequent itemsets found. Try lowering minimum support.")
            else:
                rules = association_rules(frequent, metric="confidence", min_threshold=min_conf)
                if rules.empty:
                    st.info("No association rules found. Try lowering minimum confidence.")
                else:
                    rules["antecedents"] = rules["antecedents"].apply(lambda x: ", ".join(sorted(list(x))))
                    rules["consequents"] = rules["consequents"].apply(lambda x: ", ".join(sorted(list(x))))
                    display = rules[["antecedents","consequents","support","confidence","lift"]].sort_values(["lift","confidence"], ascending=False)
                    st.markdown("**Top product association rules**")
                    st.dataframe(display.head(20).round(3), use_container_width=True)
                    st.download_button("Download association rules CSV", display.to_csv(index=False), "association_rules.csv", "text/csv")
                    st.caption("Support = how often the item combination occurs. Confidence = how often the consequent appears when the antecedent appears. Lift > 1 suggests a positive association.")
        except Exception as e:
            st.error(f"Association analysis could not run: {e}")

else:
    st.subheader("About the Project")
    st.markdown("""
    **Problem:** Retailers collect large volumes of transaction data but may not easily identify sales trends, customer groups, or products commonly purchased together.

    **Proposed solution:** This dashboard applies data mining techniques to retail transaction data and presents understandable business insights.

    **Algorithms and methods**
    - **K-Means clustering:** groups customers based on Recency, Frequency and Monetary value.
    - **Apriori algorithm:** discovers frequent itemsets and association rules in shopping baskets.
    - **Exploratory data analysis:** summarises revenue, product sales and monthly trends.

    **Dataset fields:** TransactionID, CustomerID, Date, Product, Quantity, UnitPrice and TotalAmount.

    **Limitations:** The included dataset is synthetic and created for academic demonstration. It is not real customer or store data. Results should not be treated as actual market findings.
    """)
    st.markdown("**How to run**")
    st.code("pip install -r requirements.txt\nstreamlit run app.py", language="bash")
    st.markdown("**Expected learning outcomes**")
    st.write("Data cleaning, aggregation, feature engineering, clustering, association rule mining, visualization and interpretation.")

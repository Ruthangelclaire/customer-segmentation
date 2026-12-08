"""Customer Segmentation Dashboard (Streamlit)."""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from src.segmentation import SEGMENT_ACTIONS, predict_segment

ROOT = Path(__file__).parent
ORDER = ["Champions", "Loyal Regulars", "New / Occasional", "At Risk / Lapsed"]
COLOURS = dict(zip(ORDER, ["#E9A23B", "#34568B", "#2A9D8F", "#B8B8B8"]))

st.set_page_config(page_title="Customer Segmentation", page_icon="🛍️", layout="wide")


@st.cache_data
def load_data():
    customers = pd.read_csv(ROOT / "data" / "customer_segments.csv")
    monthly = pd.read_csv(ROOT / "data" / "monthly_revenue_by_segment.csv")
    summary = pd.read_csv(ROOT / "data" / "segment_summary.csv").set_index("Segment")
    return customers, monthly, summary


@st.cache_resource
def load_model():
    scaler = joblib.load(ROOT / "models" / "scaler.joblib")
    kmeans = joblib.load(ROOT / "models" / "kmeans.joblib")
    meta = json.loads((ROOT / "models" / "meta.json").read_text())
    names = {int(k): v for k, v in meta["cluster_names"].items()}
    return scaler, kmeans, names, meta


customers, monthly, summary = load_data()
scaler, kmeans, cluster_names, meta = load_model()

# ---------------------------------------------------------------- sidebar
st.sidebar.header("Filters")
countries = sorted(customers["Country"].unique())
picked_countries = st.sidebar.multiselect("Country", countries, placeholder="All countries")
picked_segments = st.sidebar.multiselect("Segment", ORDER, default=ORDER)

view = customers[customers["Segment"].isin(picked_segments)]
if picked_countries:
    view = view[view["Country"].isin(picked_countries)]

st.sidebar.caption(f"Data snapshot: {meta['snapshot_date']}  \nModel: K-Means, k = {meta['k']}")

# ------------------------------------------------------------------ header
st.title("🛍️ Customer Segmentation Dashboard")
st.write(
    "Customers of an online gift retailer grouped by how recently, how often and how much "
    "they buy (RFM analysis with K-Means clustering)."
)

if view.empty:
    st.warning("No customers match these filters. Widen the country or segment selection.")
    st.stop()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Customers", f"{len(view):,}")
k2.metric("Total revenue", f"£{view['Monetary'].sum():,.0f}")
k3.metric("Avg. spend per customer", f"£{view['Monetary'].mean():,.0f}")
k4.metric("Avg. orders per customer", f"{view['Frequency'].mean():.1f}")

tab_over, tab_seg, tab_trend, tab_predict, tab_biz = st.tabs(
    ["Overview", "Segment explorer", "Revenue over time", "Classify a customer", "Business recommendations"]
)

# ---------------------------------------------------------------- overview
with tab_over:
    st.subheader("Few customers, most of the revenue")
    share = (
        view.groupby("Segment")
        .agg(Customers=("CustomerID", "count"), Revenue=("Monetary", "sum"))
        .reindex([s for s in ORDER if s in view["Segment"].unique()])
    )
    share["Customers %"] = share["Customers"] / share["Customers"].sum() * 100
    share["Revenue %"] = share["Revenue"] / share["Revenue"].sum() * 100

    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.pie(share["Customers"], labels=share.index, autopct="%1.0f%%", startangle=90,
               colors=[COLOURS[s] for s in share.index])
        ax.set_title("Share of customers")
        st.pyplot(fig)
    with right:
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.pie(share["Revenue"], labels=share.index, autopct="%1.0f%%", startangle=90,
               colors=[COLOURS[s] for s in share.index])
        ax.set_title("Share of revenue")
        st.pyplot(fig)

    st.dataframe(
        share[["Customers", "Customers %", "Revenue", "Revenue %"]].round(1),
    )

# ---------------------------------------------------------------- explorer
with tab_seg:
    st.subheader("What each segment looks like")
    prof = (
        view.groupby("Segment")[["Recency", "Frequency", "Monetary"]].median()
        .reindex([s for s in ORDER if s in view["Segment"].unique()])
    )
    c1, c2, c3 = st.columns(3)
    for col, (name, label, unit) in zip(
        (c1, c2, c3),
        [("Recency", "Median days since last order", "days"),
         ("Frequency", "Median number of orders", "orders"),
         ("Monetary", "Median total spend (£)", "£")],
    ):
        with col:
            st.caption(label)
            st.bar_chart(prof[name])

    st.subheader("Segments on a 2-D map (PCA)")
    st.caption("Each dot is one customer. Customers close together buy in similar ways.")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.scatterplot(data=view, x="PC1", y="PC2", hue="Segment",
                    hue_order=[s for s in ORDER if s in view["Segment"].unique()],
                    palette=COLOURS, s=18, alpha=0.7, ax=ax)
    ax.legend(loc="lower right")
    st.pyplot(fig)

    st.subheader("Customer list")
    st.dataframe(
        view[["CustomerID", "Country", "Segment", "Recency", "Frequency", "Monetary"]]
        .sort_values("Monetary", ascending=False),
        hide_index=True,
    )
    st.download_button("Download this list as CSV", view.to_csv(index=False).encode(),
                       "customers_filtered.csv", "text/csv")

# ------------------------------------------------------------------- trend
with tab_trend:
    st.subheader("Monthly revenue by segment")
    st.caption("Uses all customers, not the filters on the left.")
    pivot = monthly.pivot(index="Month", columns="Segment", values="TotalPrice").fillna(0)
    pivot = pivot[[s for s in ORDER if s in pivot.columns]]
    st.area_chart(pivot, color=[COLOURS[s] for s in pivot.columns])
    st.caption("The last month in the data (December 2011) is incomplete.")

# ----------------------------------------------------------------- predict
with tab_predict:
    st.subheader("Which segment does a customer belong to?")
    st.write("Enter a customer's purchase history and the trained model assigns a segment.")
    with st.form("predict"):
        a, b, c = st.columns(3)
        r = a.number_input("Days since last order", 0, 400, 30)
        f = b.number_input("Number of orders", 1, 250, 3)
        m = c.number_input("Total spend (£)", 1.0, 300000.0, 800.0, step=50.0)
        go = st.form_submit_button("Find segment")
    if go:
        seg = predict_segment(r, f, m, scaler, kmeans, cluster_names)
        st.success(f"This customer is in the **{seg}** segment.")
        st.info(SEGMENT_ACTIONS[seg])

# ---------------------------------------------------------------- business
with tab_biz:
    st.subheader("What to do with each segment")
    for seg in ORDER:
        row = summary.loc[seg]
        with st.expander(
            f"{seg}: {row['Customer_share_%']:.0f}% of customers, "
            f"{row['Revenue_share_%']:.0f}% of revenue", expanded=(seg == "Champions")
        ):
            st.write(
                f"Typical customer: last ordered **{row['Recency']:.0f} days ago**, "
                f"**{row['Frequency']:.0f} orders**, **£{row['Monetary']:,.0f}** total spend."
            )
            st.write(SEGMENT_ACTIONS[seg])

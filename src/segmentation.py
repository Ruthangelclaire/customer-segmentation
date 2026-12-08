"""Customer segmentation pipeline (RFM + K-Means).

Used by train.py (to build the model and data files) and by app.py
(to assign a segment to a new customer).
"""
import numpy as np
import pandas as pd

RANDOM_STATE = 42
FEATURES = ["Recency", "Frequency", "Monetary"]


# ---------------------------------------------------------------- cleaning
def load_raw(path):
    """Read the Online Retail file (.xlsx or .csv)."""
    dtypes = {"InvoiceNo": str, "StockCode": str}
    if str(path).lower().endswith(".csv"):
        return pd.read_csv(path, parse_dates=["InvoiceDate"], dtype=dtypes)
    return pd.read_excel(path, dtype=dtypes)


def clean(df):
    """Apply the cleaning rules and add a TotalPrice column.

    Returns the cleaned frame and a dict of how many rows each rule removed.
    """
    log = {"raw_rows": len(df)}

    df = df.dropna(subset=["CustomerID"])
    log["after_missing_customer_id"] = len(df)

    df = df.drop_duplicates()
    log["after_duplicates"] = len(df)

    df = df[~df["InvoiceNo"].str.upper().str.startswith("C")]  # cancellations
    log["after_cancellations"] = len(df)

    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    log["after_invalid_qty_price"] = len(df)

    # Real products have a 5-digit stock code; POST, DOT, M, BANK CHARGES etc. do not
    df = df[df["StockCode"].str.match(r"^\d{5}")]
    log["after_non_product_codes"] = len(df)

    df = df.copy()
    df["CustomerID"] = df["CustomerID"].astype(int)
    df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]
    return df, log


# --------------------------------------------------------------------- RFM
def build_rfm(df):
    """One row per customer: Recency (days), Frequency (invoices), Monetary (spend)."""
    snapshot = df["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    rfm = (
        df.groupby("CustomerID")
        .agg(
            Recency=("InvoiceDate", lambda s: (snapshot - s.max()).days),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("TotalPrice", "sum"),
            Country=("Country", lambda s: s.mode().iat[0]),
        )
        .reset_index()
    )
    return rfm, snapshot


def log_transform(rfm):
    """log1p removes the heavy right skew so K-Means is not dominated by a few huge buyers."""
    return np.log1p(rfm[FEATURES])


# ---------------------------------------------------------------- naming
def name_segments(profile):
    """Give each cluster a business name from its median R / F / M.

    `profile` is a DataFrame indexed by cluster id with Recency, Frequency,
    Monetary columns (medians). Names are assigned by rank, so they stay
    sensible if the cluster numbering changes.
    """
    names = {}
    remaining = set(profile.index)

    # Best customers: highest spend
    champ = profile.loc[list(remaining), "Monetary"].idxmax()
    names[champ] = "Champions"
    remaining.discard(champ)

    # Lost / at risk: longest since last purchase
    lost = profile.loc[list(remaining), "Recency"].idxmax()
    names[lost] = "At Risk / Lapsed"
    remaining.discard(lost)

    # Of the rest: higher spend = Loyal, lower spend = New / Occasional
    rest = profile.loc[list(remaining)].sort_values("Monetary", ascending=False)
    for i, cid in enumerate(rest.index):
        names[cid] = "Loyal Regulars" if i == 0 else "New / Occasional"
    return names


SEGMENT_ACTIONS = {
    "Champions": "Reward and retain: VIP perks, early access to new stock, loyalty programme, ask for referrals.",
    "Loyal Regulars": "Grow their basket: bundles, cross-sell, volume discounts, nudge them toward Champion behaviour.",
    "New / Occasional": "Build the habit: welcome series, second-purchase offer, reminders before they go quiet.",
    "At Risk / Lapsed": "Win back: reactivation emails with a time-limited offer; stop spending heavily on those who never respond.",
}


# -------------------------------------------------------------- prediction
def predict_segment(recency, frequency, monetary, scaler, kmeans, cluster_names):
    """Assign a segment to a new customer from their raw R, F, M values."""
    row = pd.DataFrame([[recency, frequency, monetary]], columns=FEATURES)
    scaled = scaler.transform(np.log1p(row))
    cluster = int(kmeans.predict(scaled)[0])
    return cluster_names[cluster]

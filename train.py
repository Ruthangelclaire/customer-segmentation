"""Train the customer segmentation model.

Usage:
    python train.py "path/to/Online Retail.xlsx"

Writes:
    models/scaler.joblib, models/kmeans.joblib, models/meta.json
    data/customer_segments.csv, data/monthly_revenue_by_segment.csv
    reports/figures/*.png, reports/metrics.json
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.segmentation import (
    FEATURES, RANDOM_STATE, build_rfm, clean, load_raw, log_transform, name_segments,
)

K_CHOSEN = 4
ROOT = Path(__file__).parent
FIG = ROOT / "reports" / "figures"
for d in (FIG, ROOT / "models", ROOT / "data"):
    d.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

raw_path = sys.argv[1] if len(sys.argv) > 1 else ROOT / "data" / "Online Retail.xlsx"
print("Loading", raw_path)
raw = load_raw(raw_path)
df, clean_log = clean(raw)
rfm, snapshot = build_rfm(df)
print(clean_log)
print("Customers:", len(rfm), "| snapshot date:", snapshot.date())

# ------------------------------------------------------- distributions
fig, axes = plt.subplots(2, 3, figsize=(13, 6))
logged = log_transform(rfm)
for i, col in enumerate(FEATURES):
    sns.histplot(rfm[col], bins=40, ax=axes[0, i], color="#34568B")
    axes[0, i].set_title(f"{col} (raw)")
    sns.histplot(logged[col], bins=40, ax=axes[1, i], color="#2A9D8F")
    axes[1, i].set_title(f"{col} (log1p)")
plt.tight_layout()
plt.savefig(FIG / "01_rfm_distributions.png", dpi=130)
plt.close()

# ------------------------------------------------------- scaling
scaler = StandardScaler()
X = scaler.fit_transform(logged)

# ------------------------------------------------------- choose k
ks = list(range(2, 11))
inertia, sil = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
    inertia.append(km.inertia_)
    sil.append(silhouette_score(X, km.labels_))

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(ks, inertia, "o-", color="#34568B")
ax[0].axvline(K_CHOSEN, ls="--", color="#E76F51")
ax[0].set(title="Elbow method", xlabel="Number of clusters (k)", ylabel="Inertia")
ax[1].plot(ks, sil, "o-", color="#2A9D8F")
ax[1].axvline(K_CHOSEN, ls="--", color="#E76F51")
ax[1].set(title="Silhouette score", xlabel="Number of clusters (k)", ylabel="Score")
plt.tight_layout()
plt.savefig(FIG / "02_elbow_silhouette.png", dpi=130)
plt.close()

# ------------------------------------------------------- final model
kmeans = KMeans(n_clusters=K_CHOSEN, n_init=10, random_state=RANDOM_STATE).fit(X)
rfm["Cluster"] = kmeans.labels_
profile = rfm.groupby("Cluster")[FEATURES].median()
names = name_segments(profile)
rfm["Segment"] = rfm["Cluster"].map(names)

# PCA for visualisation
pca = PCA(n_components=2, random_state=RANDOM_STATE)
pcs = pca.fit_transform(X)
rfm["PC1"], rfm["PC2"] = pcs[:, 0], pcs[:, 1]

order = ["Champions", "Loyal Regulars", "New / Occasional", "At Risk / Lapsed"]
palette = dict(zip(order, ["#E9A23B", "#34568B", "#2A9D8F", "#B8B8B8"]))

fig, ax = plt.subplots(figsize=(8, 6))
sns.scatterplot(data=rfm, x="PC1", y="PC2", hue="Segment", hue_order=order,
                palette=palette, s=18, alpha=0.7, ax=ax)
ax.set_title(f"Customer segments in PCA space "
             f"({pca.explained_variance_ratio_.sum():.0%} of variance)")
plt.tight_layout()
plt.savefig(FIG / "03_pca_segments.png", dpi=130)
plt.close()

# segment summary
summary = (
    rfm.groupby("Segment")
    .agg(Customers=("CustomerID", "count"),
         Recency=("Recency", "median"),
         Frequency=("Frequency", "median"),
         Monetary=("Monetary", "median"),
         Revenue=("Monetary", "sum"))
    .reindex(order)
)
summary["Customer_share_%"] = (summary["Customers"] / summary["Customers"].sum() * 100).round(1)
summary["Revenue_share_%"] = (summary["Revenue"] / summary["Revenue"].sum() * 100).round(1)
print(summary.round(1))

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, col in zip(axes, FEATURES):
    sns.barplot(data=summary.reset_index(), x="Segment", y=col, order=order,
                palette=palette, hue="Segment", legend=False, ax=ax)
    ax.set_title(f"Median {col}")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=20)
plt.tight_layout()
plt.savefig(FIG / "04_segment_profiles.png", dpi=130)
plt.close()

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].pie(summary["Customers"], labels=order, colors=[palette[o] for o in order],
          autopct="%1.0f%%", startangle=90)
ax[0].set_title("Share of customers")
ax[1].pie(summary["Revenue"], labels=order, colors=[palette[o] for o in order],
          autopct="%1.0f%%", startangle=90)
ax[1].set_title("Share of revenue")
plt.tight_layout()
plt.savefig(FIG / "05_customer_vs_revenue_share.png", dpi=130)
plt.close()

# monthly revenue per segment (for the dashboard)
seg_map = rfm.set_index("CustomerID")["Segment"]
df["Segment"] = df["CustomerID"].map(seg_map)
monthly = (
    df.assign(Month=df["InvoiceDate"].dt.to_period("M").astype(str))
    .groupby(["Month", "Segment"])["TotalPrice"].sum().reset_index()
)

# ------------------------------------------------------- save everything
rfm_out = rfm[["CustomerID", "Country", *FEATURES, "Cluster", "Segment", "PC1", "PC2"]].copy()
rfm_out["Monetary"] = rfm_out["Monetary"].round(2)
rfm_out.to_csv(ROOT / "data" / "customer_segments.csv", index=False)
monthly.to_csv(ROOT / "data" / "monthly_revenue_by_segment.csv", index=False)
summary.round(2).to_csv(ROOT / "data" / "segment_summary.csv")

joblib.dump(scaler, ROOT / "models" / "scaler.joblib")
joblib.dump(kmeans, ROOT / "models" / "kmeans.joblib")
(ROOT / "models" / "meta.json").write_text(json.dumps(
    {"cluster_names": {int(k): v for k, v in names.items()}, "k": K_CHOSEN,
     "features": FEATURES, "snapshot_date": str(snapshot.date())}, indent=2))

metrics = {
    "cleaning": clean_log,
    "customers": int(len(rfm)),
    "k_chosen": K_CHOSEN,
    "silhouette_by_k": {int(k): round(float(s), 4) for k, s in zip(ks, sil)},
    "inertia_by_k": {int(k): round(float(i), 1) for k, i in zip(ks, inertia)},
    "pca_explained_variance": [round(float(v), 4) for v in pca.explained_variance_ratio_],
    "total_revenue": round(float(rfm["Monetary"].sum()), 2),
    "summary": json.loads(summary.round(2).to_json(orient="index")),
}
(ROOT / "reports" / "metrics.json").write_text(json.dumps(metrics, indent=2))
print("Done. Silhouette at k=%d: %.3f" % (K_CHOSEN, sil[ks.index(K_CHOSEN)]))

"""
Customer Segmentation — Clustering Pipeline
=============================================
Reads customer_data_raw.csv, engineers features, finds the optimal number
of clusters (elbow + silhouette), fits K-Means, auto-labels each segment
in business-friendly terms based on its centroid, and writes:

  - customer_data_segmented.csv   -> import this into Power BI
  - segment_profiles.csv          -> one row per segment with avg metrics
  - elbow_silhouette.png
  - pca_cluster_scatter.png
  - segment_radar.png
  - segment_sizes.png

This script is written to be re-run on a REAL customer export later —
just point INPUT_FILE at your own CSV with the same column names (or
adjust FEATURES below to match your columns).
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

INPUT_FILE = "/home/claude/segmentation/customer_data_raw.csv"
OUT_DIR = "/home/claude/segmentation"

# Features used for clustering: behavioral (RFM + engagement) + key demographics.
# Categorical/ID fields are excluded from the math but kept in the output file.
FEATURES = [
    "Age", "AnnualIncome", "TenureMonths",
    "RecencyDays", "FrequencyPerYear", "MonetaryAnnual", "AvgOrderValue",
    "WebVisitsPerMonth", "DiscountUsageRate", "EmailOpenRate", "NumComplaints",
]

df = pd.read_csv(INPUT_FILE)
X = df[FEATURES].copy()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---- 1. Find optimal k via elbow (inertia) + silhouette score ----
# We test a wide range for the elbow chart (educational), but constrain the
# FINAL choice to a "business-actionable" range (4-6 segments). Pure silhouette
# maximization tends to pick k=2-3 (e.g. "high income" vs "everyone else"),
# which is statistically clean but merges customer types that need different
# marketing strategies (e.g. discount-driven shoppers vs. brand-new customers
# look mathematically similar on average spend, but need very different
# treatment). When scores are close (within TIE_TOLERANCE), we prefer the
# more granular, more actionable split.
k_range = range(2, 9)
MIN_BUSINESS_K, MAX_BUSINESS_K = 4, 6
TIE_TOLERANCE = 0.02
inertias, sil_scores = [], []
for k in k_range:
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = km.fit_predict(X_scaled)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_scaled, labels))

sil_by_k = dict(zip(k_range, sil_scores))
print(f"Silhouette scores by k: {dict((k, round(v,3)) for k,v in sil_by_k.items())}")

business_candidates = {k: v for k, v in sil_by_k.items() if MIN_BUSINESS_K <= k <= MAX_BUSINESS_K}
best_score_in_band = max(business_candidates.values())
best_k = max(k for k, v in business_candidates.items() if best_score_in_band - v <= TIE_TOLERANCE)
print(f"Best k overall (pure math) = {max(sil_by_k, key=sil_by_k.get)}")
print(f"Selected k = {best_k} (most granular split within {TIE_TOLERANCE} of the best "
      f"silhouette score among k={MIN_BUSINESS_K}-{MAX_BUSINESS_K}, for actionable segments)")

fig, ax1 = plt.subplots(figsize=(7, 4.5))
ax1.plot(list(k_range), inertias, "o-", color="#4C72B0", label="Inertia (elbow)")
ax1.set_xlabel("Number of clusters (k)")
ax1.set_ylabel("Inertia", color="#4C72B0")
ax1.tick_params(axis="y", labelcolor="#4C72B0")
ax2 = ax1.twinx()
ax2.plot(list(k_range), sil_scores, "s-", color="#DD8452", label="Silhouette score")
ax2.set_ylabel("Silhouette score", color="#DD8452")
ax2.tick_params(axis="y", labelcolor="#DD8452")
ax1.axvline(best_k, color="gray", linestyle="--", alpha=0.6)
ax1.set_title(f"Choosing k: Elbow + Silhouette (selected k={best_k})")
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/elbow_silhouette.png", dpi=150)
plt.close(fig)

# ---- 2. Fit final model ----
kmeans = KMeans(n_clusters=best_k, n_init=10, random_state=42)
df["Cluster"] = kmeans.fit_predict(X_scaled)

# ---- 3. Auto-label clusters in business terms based on centroid behavior ----
centroids = df.groupby("Cluster")[FEATURES].mean()

# Z-scores vs the OVERALL population (not vs other centroids) — this stays
# robust no matter how many clusters k ends up being.
pop_mean = df[FEATURES].mean()
pop_std = df[FEATURES].std()

def label_cluster(centroid_row):
    z = (centroid_row - pop_mean) / pop_std
    if z["RecencyDays"] > 0.75:
        return "At-Risk / Lapsing"
    if z["MonetaryAnnual"] > 0.75 and z["FrequencyPerYear"] > 0.5 and z["RecencyDays"] < 0:
        return "VIP Loyalists"
    if z["DiscountUsageRate"] > 0.75:
        return "Bargain Hunters"
    if z["TenureMonths"] < -0.5 and z["FrequencyPerYear"] < 0:
        return "New & Occasional"
    return "Steady Regulars"

centroids["SegmentName"] = centroids.apply(label_cluster, axis=1)

# Guard against duplicate labels (rare edge case if k picks an unusual split):
# if two clusters get the same name, suffix with " II"
seen = {}
final_names = {}
for cid, name in centroids["SegmentName"].items():
    seen[name] = seen.get(name, 0) + 1
    final_names[cid] = name if seen[name] == 1 else f"{name} II"
centroids["SegmentName"] = centroids.index.map(final_names)

df["SegmentName"] = df["Cluster"].map(final_names)

# ---- 4. Segment profile summary table ----
profile = df.groupby("SegmentName").agg(
    CustomerCount=("CustomerID", "count"),
    AvgAge=("Age", "mean"),
    AvgIncome=("AnnualIncome", "mean"),
    AvgTenureMonths=("TenureMonths", "mean"),
    AvgRecencyDays=("RecencyDays", "mean"),
    AvgFrequencyPerYear=("FrequencyPerYear", "mean"),
    AvgOrderValue=("AvgOrderValue", "mean"),
    AvgMonetaryAnnual=("MonetaryAnnual", "mean"),
    AvgWebVisitsPerMonth=("WebVisitsPerMonth", "mean"),
    AvgDiscountUsageRate=("DiscountUsageRate", "mean"),
    AvgEmailOpenRate=("EmailOpenRate", "mean"),
    LoyaltyMemberRate=("LoyaltyMember", "mean"),
).round(2).reset_index()
profile["PctOfCustomers"] = (profile["CustomerCount"] / len(df) * 100).round(1)
profile["PctOfRevenue"] = (
    df.groupby("SegmentName")["MonetaryAnnual"].sum() / df["MonetaryAnnual"].sum() * 100
).round(1).values
profile = profile.sort_values("AvgMonetaryAnnual", ascending=False).reset_index(drop=True)
profile.to_csv(f"{OUT_DIR}/segment_profiles.csv", index=False)

print("\n=== Segment Profiles ===")
print(profile.to_string(index=False))

# ---- 5. Save the enriched dataset for Power BI ----
df.drop(columns=["Cluster"]).to_csv(f"{OUT_DIR}/customer_data_segmented.csv", index=False)

# ---- 6. Visualizations ----
palette = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2", "#937860", "#DA8BC3"]
segment_order = profile["SegmentName"].tolist()
color_map = {seg: palette[i % len(palette)] for i, seg in enumerate(segment_order)}

# PCA scatter
pca = PCA(n_components=2, random_state=42)
coords = pca.fit_transform(X_scaled)
fig, ax = plt.subplots(figsize=(7, 5.5))
for seg in segment_order:
    mask = df["SegmentName"] == seg
    ax.scatter(coords[mask, 0], coords[mask, 1], s=22, alpha=0.7, label=seg, color=color_map[seg])
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.0f}% variance)")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.0f}% variance)")
ax.set_title("Customer Segments (PCA projection of clustering features)")
ax.legend(loc="best", fontsize=8)
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/pca_cluster_scatter.png", dpi=150)
plt.close(fig)

# Segment sizes bar
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(profile["SegmentName"], profile["CustomerCount"], color=[color_map[s] for s in profile["SegmentName"]])
ax.set_ylabel("Number of customers")
ax.set_title("Segment Sizes")
plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/segment_sizes.png", dpi=150)
plt.close(fig)

# Radar chart of normalized profile metrics
radar_metrics = ["AvgFrequencyPerYear", "AvgMonetaryAnnual", "AvgOrderValue",
                  "AvgWebVisitsPerMonth", "AvgEmailOpenRate", "LoyaltyMemberRate"]
radar_labels = ["Frequency", "Annual Spend", "Order Value", "Web Visits", "Email Open Rate", "Loyalty Rate"]
norm = profile[radar_metrics].copy()
norm = (norm - norm.min()) / (norm.max() - norm.min() + 1e-9)

angles = np.linspace(0, 2 * np.pi, len(radar_metrics), endpoint=False).tolist()
angles += angles[:1]

fig, ax = plt.subplots(figsize=(6.5, 6.5), subplot_kw=dict(polar=True))
for i, seg in enumerate(profile["SegmentName"]):
    values = norm.iloc[i].tolist()
    values += values[:1]
    ax.plot(angles, values, label=seg, color=color_map[seg], linewidth=2)
    ax.fill(angles, values, color=color_map[seg], alpha=0.08)
ax.set_xticks(angles[:-1])
ax.set_xticklabels(radar_labels, fontsize=9)
ax.set_yticklabels([])
ax.set_title("Segment Profile Comparison (normalized 0-1)", pad=20)
ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=8)
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/segment_radar.png", dpi=150)
plt.close(fig)

print("\nSaved: customer_data_segmented.csv, segment_profiles.csv,")
print("       elbow_silhouette.png, pca_cluster_scatter.png, segment_sizes.png, segment_radar.png")

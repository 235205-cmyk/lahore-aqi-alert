"""Group Lahore days into three pollution regimes with K-Means.
This is an unsupervised exploratory analysis, not a next-day prediction model.
Clusters are named by their mean PM2.5, from lowest to highest.
"""
import os
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

os.makedirs("data", exist_ok=True)
os.makedirs("docs/assets", exist_ok=True)
df = pd.read_csv("data/lahore_daily_clean.csv", parse_dates=["date"])
features = ["pm2_5", "pm10", "no2"]
work = df[["date"] + features].dropna().copy()
if len(work) < 3:
    raise RuntimeError("K-Means requires at least three complete daily observations.")
X = StandardScaler().fit_transform(work[features])
model = KMeans(n_clusters=3, random_state=42, n_init=20)
work["cluster_id"] = model.fit_predict(X)
order = work.groupby("cluster_id")["pm2_5"].mean().sort_values().index.tolist()
names = {cluster_id: label for cluster_id, label in zip(order, ["Low pollution", "Moderate pollution", "High pollution"])}
work["pollution_group"] = work["cluster_id"].map(names)
summary = (work.groupby("pollution_group").agg(days=("date", "count"), mean_pm25=("pm2_5", "mean"), mean_pm10=("pm10", "mean"), mean_no2=("no2", "mean")).reindex(["Low pollution", "Moderate pollution", "High pollution"]).reset_index())
summary["percentage"] = summary["days"] / len(work) * 100
summary = summary.round({"mean_pm25": 2, "mean_pm10": 2, "mean_no2": 2, "percentage": 1})
silhouette = silhouette_score(X, work["cluster_id"])
work.to_csv("data/kmeans_clusters.csv", index=False)
summary.to_csv("data/kmeans_summary.csv", index=False)
work.to_csv("docs/assets/kmeans_clusters.csv", index=False)
summary.to_csv("docs/assets/kmeans_summary.csv", index=False)
plt.figure(figsize=(9, 6))
for label in ["Low pollution", "Moderate pollution", "High pollution"]:
    subset = work[work["pollution_group"] == label]
    plt.scatter(subset["pm2_5"], subset["pm10"], alpha=0.65, s=22, label=label)
plt.xlabel("Daily PM2.5 (µg/m³)")
plt.ylabel("Daily PM10 (µg/m³)")
plt.title("K-Means: Three Pollution Groups in Lahore")
plt.legend()
plt.tight_layout()
plt.savefig("docs/assets/kmeans_clusters.png", dpi=160)
plt.close()
print("K-Means clustering: 3 groups")
print("Observations:", len(work))
print("Silhouette score:", round(float(silhouette), 3))
print(summary.to_string(index=False))
print("Saved cluster CSV files and docs/assets/kmeans_clusters.png")

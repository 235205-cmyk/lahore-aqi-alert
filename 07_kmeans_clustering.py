"""Cluster Lahore daily pollution observations into three relative regimes."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ASSETS = ROOT / "docs" / "assets"
DATA.mkdir(exist_ok=True)
ASSETS.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA / "lahore_daily_clean.csv", parse_dates=["date"])
features = ["pm2_5", "pm10", "no2"]
work = df[["date"] + features].dropna().copy()
if len(work) < 3:
    raise RuntimeError("K-Means requires at least three complete daily observations.")

scaled = StandardScaler().fit_transform(work[features])
model = KMeans(n_clusters=3, random_state=42, n_init=20)
work["cluster_id"] = model.fit_predict(scaled)
if work["cluster_id"].nunique() != 3:
    raise RuntimeError("K-Means did not produce three non-empty clusters.")

order = work.groupby("cluster_id")["pm2_5"].mean().sort_values().index.tolist()
labels = ["Low pollution", "Moderate pollution", "High pollution"]
names = dict(zip(order, labels))
work["pollution_group"] = work["cluster_id"].map(names)

summary = (
    work.groupby("pollution_group")
    .agg(
        days=("date", "count"),
        mean_pm25=("pm2_5", "mean"),
        mean_pm10=("pm10", "mean"),
        mean_no2=("no2", "mean"),
    )
    .reindex(labels)
    .reset_index()
)
summary["percentage"] = summary["days"] / len(work) * 100
summary = summary.round({"mean_pm25": 2, "mean_pm10": 2, "mean_no2": 2, "percentage": 1})
score = silhouette_score(scaled, work["cluster_id"])

work.to_csv(DATA / "kmeans_clusters.csv", index=False)
summary.to_csv(DATA / "kmeans_summary.csv", index=False)
work.to_csv(ASSETS / "kmeans_clusters.csv", index=False)
summary.to_csv(ASSETS / "kmeans_summary.csv", index=False)

fig, ax = plt.subplots(figsize=(9, 6))
for label in labels:
    subset = work[work["pollution_group"] == label]
    ax.scatter(subset["pm2_5"], subset["pm10"], alpha=0.65, s=22, label=label)
ax.set_xlabel("Daily PM2.5 (µg/m³)")
ax.set_ylabel("Daily PM10 (µg/m³)")
ax.set_title("K-Means: Three Relative Pollution Groups in Lahore")
ax.legend()
fig.tight_layout()
fig.savefig(ASSETS / "kmeans_clusters.png", dpi=160)
plt.close(fig)

print(f"K-Means observations: {len(work)}")
print(f"Silhouette score: {score:.3f}")
print(summary.to_string(index=False))

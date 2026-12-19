import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

os.makedirs("figures", exist_ok=True)
df = pd.read_csv("data/lahore_daily_clean.csv", parse_dates=["date"], index_col="date")

# 1. Monthly statistics
monthly = df.groupby("month")["pm2_5"].agg(["mean", "median", "std"]).round(1)
print("Monthly PM2.5 statistics:\n", monthly)
print("\nOverall PM2.5:\n", df["pm2_5"].describe().round(1))

# 2. Probability that a November day is Hazardous
nov = df[df["month"] == 11]
print(f"\nP(Hazardous | November) = {(nov['category'] == 'Hazardous').mean():.3f}")

# 3. T-test: weekday vs weekend PM2.5
weekday = df[df["day_of_week"] < 5]["pm2_5"]
weekend = df[df["day_of_week"] >= 5]["pm2_5"]
t, p = stats.ttest_ind(weekday, weekend)
print(f"\nWeekday vs weekend: mean {weekday.mean():.1f} vs {weekend.mean():.1f}, p-value = {p:.4f}")

# 4. Correlation with weather
cols = ["pm2_5", "pm10", "no2", "temperature", "humidity", "wind_speed", "rainfall"]
corr = df[cols].corr().round(2)
print("\nCorrelation matrix:\n", corr)

# 5. Line chart: PM2.5 over time
plt.figure(figsize=(12, 4))
plt.plot(df.index, df["pm2_5"], linewidth=0.8)
plt.axhline(15, color="green", linestyle="--", label="WHO guideline (15)")
plt.title("Daily PM2.5 in Lahore (2 years)")
plt.ylabel("µg/m³"); plt.legend(); plt.tight_layout()
plt.savefig("figures/01_pm25_timeseries.png", dpi=150); plt.close()

# 6. Boxplot by month
plt.figure(figsize=(10, 5))
sns.boxplot(x="month", y="pm2_5", data=df)
plt.title("PM2.5 by month"); plt.tight_layout()
plt.savefig("figures/02_boxplot_monthly.png", dpi=150); plt.close()

# 7. Correlation heatmap
plt.figure(figsize=(7, 6))
sns.heatmap(corr, annot=True, cmap="RdBu_r", center=0)
plt.title("Correlation: pollution and weather"); plt.tight_layout()
plt.savefig("figures/03_heatmap.png", dpi=150); plt.close()

# 8. Scatter: wind speed vs PM2.5
plt.figure(figsize=(6, 5))
plt.scatter(df["wind_speed"], df["pm2_5"], s=12, alpha=0.6)
plt.xlabel("Wind speed (km/h)"); plt.ylabel("PM2.5 (µg/m³)")
plt.title("Wind speed vs PM2.5"); plt.tight_layout()
plt.savefig("figures/04_scatter_wind.png", dpi=150); plt.close()

print("\nCharts saved in the figures/ folder.")
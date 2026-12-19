import numpy as np
import pandas as pd

from aqi import category

# 1. Load hourly data
df = pd.read_csv("data/lahore_air_weather_hourly.csv", parse_dates=["time"])
print("Raw shape:", df.shape)
print("Missing values before cleaning:\n", df.isna().sum())

# 2. Impossible values: pollution cannot be negative
for col in ["pm2_5", "pm10", "no2"]:
    df.loc[df[col] < 0, col] = np.nan

# 3. Fill short gaps (up to 3 hours) by linear interpolation
num_cols = df.columns.drop("time")
df[num_cols] = df[num_cols].interpolate(method="linear", limit=3, limit_direction="both")
df = df.dropna()
print("Hourly shape after cleaning:", df.shape)

# 4. Convert hourly data to daily averages
daily = df.set_index("time").resample("D").mean().dropna()

# 5. AQI category from daily PM2.5 (same rule as aqi.py)
daily["category"] = daily["pm2_5"].apply(category)

# 6. Features
daily["month"] = daily.index.month
daily["day_of_week"] = daily.index.dayofweek
daily["pm25_lag1"] = daily["pm2_5"].shift(1)                  # yesterday's PM2.5
daily["pm25_roll3"] = daily["pm2_5"].rolling(3).mean()        # 3-day average

# 7. Targets: tomorrow's PM2.5 and tomorrow's category
daily["target_next_pm25"] = daily["pm2_5"].shift(-1)
daily["target_next_category"] = daily["category"].shift(-1)

# 8. Remove rows created by shifting (first and last days)
daily = daily.dropna()

# 9. Save
daily.to_csv("data/lahore_daily_clean.csv", index_label="date")
print("Clean daily shape:", daily.shape)
print(daily.head())

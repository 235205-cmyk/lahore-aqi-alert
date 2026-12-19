"""Daily forecast. Run once a day (locally or by GitHub Actions).

1. Trains Linear Regression (PM2.5) and Decision Tree (category) on all history.
2. Downloads the last 10 days plus today from Open-Meteo.
3. Predicts tomorrow's PM2.5 and category, and saves the alert.
4. Fills in the actual PM2.5 for earlier forecasts and appends today's
   forecast to the history file (used by the calendar page).
5. Exports the model parameters so the browser can run the same model
   on the "Predict" page.

Output: data/tomorrow_alert.json, data/forecast_history.csv, and the
website files in docs/ (tomorrow_alert.json, forecast_history.json,
model_params.json).
"""
import json
import os
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from aqi import ADVICE, category

LAT, LON, TZ = 31.52, 74.36, "Asia/Karachi"
FEATURES = ["pm2_5", "pm10", "no2", "temperature", "humidity", "wind_speed",
            "rainfall", "month", "day_of_week", "pm25_lag1", "pm25_roll3"]
HISTORY_CSV = "data/forecast_history.csv"
HISTORY_COLUMNS = ["made_on", "forecast_for", "predicted_pm25", "category", "dt_category",
                   "actual_pm25", "actual_category", "abs_error"]

SESSION = requests.Session()
RETRY = Retry(total=4, connect=4, read=4, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504), allowed_methods=frozenset(["GET"]))
SESSION.mount("https://", HTTPAdapter(max_retries=RETRY))

# Today's date in Lahore. AQI_TODAY is only used for testing.
today = pd.Timestamp(os.environ.get("AQI_TODAY") or datetime.now(ZoneInfo(TZ)).date())

os.makedirs("data", exist_ok=True)
os.makedirs("docs", exist_ok=True)

# ---------- 1. Train on the full cleaned history ----------
hist = pd.read_csv("data/lahore_daily_clean.csv", parse_dates=["date"], index_col="date")
scaler = StandardScaler().fit(hist[FEATURES])
X_hist = scaler.transform(hist[FEATURES])
reg = LinearRegression().fit(X_hist, hist["target_next_pm25"])
clf = DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=42)
clf.fit(X_hist, hist["target_next_category"])


# ---------- 2. Download recent data ----------
AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WX_URL = "https://api.open-meteo.com/v1/forecast"


def fetch(url, hourly):
    params = {"latitude": LAT, "longitude": LON, "hourly": hourly,
              "past_days": 10, "forecast_days": 1, "timezone": TZ}
    r = SESSION.get(url, params=params, timeout=(10, 120))
    r.raise_for_status()
    payload = r.json()
    if "hourly" not in payload:
        raise RuntimeError(f"API response did not contain hourly data for {url}: {payload}")
    return pd.DataFrame(payload["hourly"])


air = fetch(AIR_URL, "pm2_5,pm10,nitrogen_dioxide").rename(columns={"nitrogen_dioxide": "no2"})
wx = fetch(WX_URL, "temperature_2m,relative_humidity_2m,wind_speed_10m,rain").rename(columns={
    "temperature_2m": "temperature", "relative_humidity_2m": "humidity",
    "wind_speed_10m": "wind_speed", "rain": "rainfall"})

# ---------- 3. Daily averages up to today ----------
df = air.merge(wx, on="time", how="inner")
df["time"] = pd.to_datetime(df["time"])
daily = df.set_index("time").resample("D").mean()
daily = daily[daily.index <= today].dropna()

# ---------- 4. Features from the latest day ----------
base = daily.index[-1]
latest = daily.iloc[-1]
row = {
    "pm2_5": latest["pm2_5"], "pm10": latest["pm10"], "no2": latest["no2"],
    "temperature": latest["temperature"], "humidity": latest["humidity"],
    "wind_speed": latest["wind_speed"], "rainfall": latest["rainfall"],
    "month": base.month, "day_of_week": base.dayofweek,
    "pm25_lag1": daily["pm2_5"].iloc[-2],
    "pm25_roll3": daily["pm2_5"].iloc[-3:].mean(),
}
x = scaler.transform(pd.DataFrame([row])[FEATURES])

# ---------- 5. Predict ----------
pm_pred = max(0.0, float(reg.predict(x)[0]))
cat = category(pm_pred)                  # category follows the PM2.5 value
dt_cat = str(clf.predict(x)[0])          # Decision Tree's own category, shown for comparison
forecast_for = base + pd.Timedelta(days=1)

alert = {
    "forecast_for": str(forecast_for.date()),
    "based_on_day": str(base.date()),
    "predicted_pm25": round(pm_pred, 1),
    "category": cat,
    "dt_category": dt_cat,
    "advice": ADVICE[cat],
}

# ---------- 6. Update forecast history ----------
TEXT_COLUMNS = ["made_on", "forecast_for", "category", "dt_category", "actual_category"]
if os.path.exists(HISTORY_CSV):
    log = pd.read_csv(HISTORY_CSV, dtype={c: str for c in TEXT_COLUMNS})
else:
    log = pd.DataFrame(columns=HISTORY_COLUMNS).astype({c: object for c in HISTORY_COLUMNS})

# Fill in actual values for past forecasts whose day has finished
for i in log.index[log["actual_pm25"].isna()]:
    day = pd.Timestamp(log.at[i, "forecast_for"])
    if day < today and day in daily.index:
        actual = float(daily.loc[day, "pm2_5"])
        log.at[i, "actual_pm25"] = round(actual, 1)
        log.at[i, "actual_category"] = category(actual)
        log.at[i, "abs_error"] = round(abs(float(log.at[i, "predicted_pm25"]) - actual), 1)

# Re-label saved numeric forecasts using the new six-category rules.
# Historical Decision Tree labels came from the previous four-class model
# and are explicitly marked as legacy rather than presented as comparable.
for i in log.index:
    if pd.notna(log.at[i, "predicted_pm25"]):
        log.at[i, "category"] = category(float(log.at[i, "predicted_pm25"]))
    if pd.notna(log.at[i, "actual_pm25"]):
        log.at[i, "actual_category"] = category(float(log.at[i, "actual_pm25"]))
    if str(log.at[i, "made_on"]) < "2026-12-19" and log.at[i, "dt_category"] in {"Good", "Moderate", "Unhealthy", "Hazardous"}:
        log.at[i, "dt_category"] = "Legacy 4-class model"

# Today's forecast replaces any earlier forecast for the same day
new_row = {"made_on": str(today.date()), "forecast_for": alert["forecast_for"],
           "predicted_pm25": alert["predicted_pm25"], "category": cat, "dt_category": dt_cat,
           "actual_pm25": np.nan, "actual_category": np.nan, "abs_error": np.nan}
log = log[log["forecast_for"] != alert["forecast_for"]]
log = pd.concat([log, pd.DataFrame([new_row])], ignore_index=True)
log = log[HISTORY_COLUMNS].sort_values("forecast_for")
log.to_csv(HISTORY_CSV, index=False)

# ---------- 7. Save files for the website ----------
with open("data/tomorrow_alert.json", "w", encoding="utf-8") as f:
    json.dump(alert, f, indent=2, ensure_ascii=False)
with open("docs/tomorrow_alert.json", "w", encoding="utf-8") as f:
    json.dump(alert, f, indent=2, ensure_ascii=False)

history_json = log.astype(object).where(pd.notna(log), None).to_dict(orient="records")
with open("docs/forecast_history.json", "w", encoding="utf-8") as f:
    json.dump(history_json, f, indent=1, ensure_ascii=False)

# Parameters for the browser "Predict" page (same model, same numbers)
tree = clf.tree_
params = {
    "features": FEATURES,
    "scaler_mean": scaler.mean_.tolist(),
    "scaler_scale": scaler.scale_.tolist(),
    "lr_coef": reg.coef_.tolist(),
    "lr_intercept": float(reg.intercept_),
    "tree": {
        "children_left": tree.children_left.tolist(),
        "children_right": tree.children_right.tolist(),
        "feature": tree.feature.tolist(),
        "threshold": tree.threshold.tolist(),
        "leaf_class": [str(clf.classes_[int(np.argmax(v))]) for v in tree.value[:, 0, :]],
    },
    "trained_on_days": int(len(hist)),
    "last_training_day": str(hist.index[-1].date()),
}
with open("docs/model_params.json", "w", encoding="utf-8") as f:
    json.dump(params, f, indent=1)

print(json.dumps(alert, indent=2, ensure_ascii=False))
print(f"History rows: {len(log)} | Forecast saved for {alert['forecast_for']}")

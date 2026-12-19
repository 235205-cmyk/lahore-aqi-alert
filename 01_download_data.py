import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

LAT, LON = 31.52, 74.36
TZ = "Asia/Karachi"

SESSION = requests.Session()
RETRY = Retry(total=4, connect=4, read=4, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504), allowed_methods=frozenset(["GET"]))
SESSION.mount("https://", HTTPAdapter(max_retries=RETRY))
START = "2024-11-01"
# End at yesterday (Lahore time) so the archive data is complete.
END = (datetime.now(ZoneInfo(TZ)).date() - timedelta(days=1)).isoformat()

os.makedirs("data", exist_ok=True)

# Air quality data (PM2.5, PM10, NO2)
aq_response = SESSION.get(
    "https://air-quality-api.open-meteo.com/v1/air-quality",
    params={
        "latitude": LAT, "longitude": LON,
        "hourly": "pm2_5,pm10,nitrogen_dioxide",
        "start_date": START, "end_date": END, "timezone": TZ,
    },
    timeout=(10, 120),
)
aq_response.raise_for_status()
aq = aq_response.json()
if "hourly" not in aq:
    raise RuntimeError(f"Air-quality API response did not contain hourly data: {aq}")
air = pd.DataFrame(aq["hourly"]).rename(columns={"nitrogen_dioxide": "no2"})

# Weather data (temperature, humidity, wind speed, rainfall)
wx_response = SESSION.get(
    "https://archive-api.open-meteo.com/v1/archive",
    params={
        "latitude": LAT, "longitude": LON,
        "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,rain",
        "start_date": START, "end_date": END, "timezone": TZ,
    },
    timeout=(10, 120),
)
wx_response.raise_for_status()
wx = wx_response.json()
if "hourly" not in wx:
    raise RuntimeError(f"Weather API response did not contain hourly data: {wx}")
wx_df = pd.DataFrame(wx["hourly"]).rename(columns={
    "temperature_2m": "temperature",
    "relative_humidity_2m": "humidity",
    "wind_speed_10m": "wind_speed",
    "rain": "rainfall",
})

df = air.merge(wx_df, on="time", how="inner")
df.to_csv("data/lahore_air_weather_hourly.csv", index=False)
print(f"Saved {df.shape} for {START} to {END}")

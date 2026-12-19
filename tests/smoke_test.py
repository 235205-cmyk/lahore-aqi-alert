import json
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aqi import category

assert category(9.0) == "Good"
assert category(9.1) == "Moderate"
assert category(35.4) == "Moderate"
assert category(35.5) == "Unhealthy"
assert category(150.4) == "Unhealthy"
assert category(150.5) == "Hazardous"

daily = pd.read_csv(ROOT / "data/lahore_daily_clean.csv", parse_dates=["date"])
required = {
    "pm2_5", "pm10", "no2", "temperature", "humidity", "wind_speed",
    "rainfall", "month", "day_of_week", "pm25_lag1", "pm25_roll3",
    "target_next_pm25", "target_next_category", "category",
}
assert required.issubset(daily.columns), f"Missing columns: {required - set(daily.columns)}"
assert not daily.empty
assert daily["date"].is_monotonic_increasing
assert not daily[list(required)].isna().any().any()
assert (daily[["pm2_5", "pm10", "no2"]] >= 0).all().all()
assert set(daily["category"]).issubset({"Good", "Moderate", "Unhealthy", "Hazardous"})
assert set(daily["target_next_category"]).issubset({"Good", "Moderate", "Unhealthy", "Hazardous"})
assert daily["date"].duplicated().sum() == 0

params = json.loads((ROOT / "docs/model_params.json").read_text(encoding="utf-8"))
n = len(params["features"])
assert len(params["scaler_mean"]) == n
assert len(params["scaler_scale"]) == n
assert len(params["lr_coef"]) == n
assert all(math.isfinite(float(x)) for x in params["scaler_mean"] + params["scaler_scale"] + params["lr_coef"])
assert all(float(x) > 0 for x in params["scaler_scale"])
tree = params["tree"]
node_count = len(tree["children_left"])
assert all(len(tree[k]) == node_count for k in ("children_right", "feature", "threshold", "leaf_class"))
assert node_count > 0

alert = json.loads((ROOT / "docs/tomorrow_alert.json").read_text(encoding="utf-8"))
assert {"forecast_for", "based_on_day", "predicted_pm25", "category", "advice"}.issubset(alert)
assert math.isfinite(float(alert["predicted_pm25"]))
assert alert["category"] == category(float(alert["predicted_pm25"]))

history = json.loads((ROOT / "docs/forecast_history.json").read_text(encoding="utf-8"))
assert isinstance(history, list)
assert all("forecast_for" in row and "predicted_pm25" in row for row in history)

print(f"Smoke tests passed: {len(daily)} daily rows, {node_count} tree nodes, {len(history)} forecast history records.")

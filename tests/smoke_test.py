import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aqi import LABELS, category

assert category(9.0) == "Good"
assert category(9.09) == "Good"
assert category(9.1) == "Moderate"
assert category(35.4) == "Moderate"
assert category(35.49) == "Moderate"
assert category(35.5) == "Unhealthy for Sensitive Groups"
assert category(55.4) == "Unhealthy for Sensitive Groups"
assert category(55.5) == "Unhealthy"
assert category(125.4) == "Unhealthy"
assert category(125.5) == "Very Unhealthy"
assert category(225.4) == "Very Unhealthy"
assert category(225.5) == "Hazardous"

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
assert set(daily["category"]).issubset({"Good", "Moderate", "Unhealthy for Sensitive Groups", "Unhealthy", "Very Unhealthy", "Hazardous"})
assert set(daily["target_next_category"]).issubset(set(LABELS))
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
assert set(tree["leaf_class"]).issubset(set(LABELS))

clusters = pd.read_csv(ROOT / "data/kmeans_clusters.csv")
cluster_summary = pd.read_csv(ROOT / "data/kmeans_summary.csv")
assert len(clusters) == len(daily)
assert clusters["date"].is_unique
assert set(clusters["pollution_group"]) == {"Low pollution", "Moderate pollution", "High pollution"}
assert len(cluster_summary) == 3
assert (ROOT / "docs/assets/kmeans_clusters.png").exists()
assert (ROOT / "docs/assets/kmeans_clusters.csv").exists()
assert (ROOT / "docs/assets/kmeans_summary.csv").exists()

alert = json.loads((ROOT / "docs/tomorrow_alert.json").read_text(encoding="utf-8"))
assert {"forecast_for", "based_on_day", "predicted_pm25", "category", "advice"}.issubset(alert)
assert math.isfinite(float(alert["predicted_pm25"]))
assert float(alert["predicted_pm25"]) >= 0
assert alert["category"] == category(float(alert["predicted_pm25"]))

history = json.loads((ROOT / "docs/forecast_history.json").read_text(encoding="utf-8"))
assert isinstance(history, list)
assert all("forecast_for" in row and "predicted_pm25" in row for row in history)

print(f"Smoke tests passed: {len(daily)} daily rows, {node_count} tree nodes, {len(history)} forecast history records.")

pages = [
    "index.html", "predict.html", "history.html", "data.html",
    "analysis.html", "about.html", "model-results.html",
]
DAILY_RUN_FILES = {"daily_drivers.json", "daily_drivers_history.csv"}
for page in pages:
    html_path = ROOT / "docs" / page
    html = html_path.read_text(encoding="utf-8")
    assert "<nav" in html and "</nav>" in html, f"Navigation missing in {page}"
    assert "data-mobile-menu-toggle" in html, f"Mobile navigation missing in {page}"
    ids = re.findall(r'\bid="([^"]+)"', html)
    duplicates = [key for key, count in Counter(ids).items() if count > 1]
    assert not duplicates, f"Duplicate HTML IDs in {page}: {duplicates}"
    refs = re.findall(r'(?:href|src)="([^"]+)"', html)
    for ref in refs:
        if ref.startswith(("http://", "https://", "#", "mailto:", "data:", "javascript:")):
            continue
        local_path = (html_path.parent / ref.split("#", 1)[0]).resolve()
        # Daily driver files are created by the daily GitHub Actions run, so they may
        # not exist before the first run. The page shows a message until they do.
        if ref.split("#", 1)[0] in DAILY_RUN_FILES:
            continue
        assert local_path.exists(), f"Broken local reference in {page}: {ref}"

print(f"Website smoke tests passed: {len(pages)} pages and all local references.")

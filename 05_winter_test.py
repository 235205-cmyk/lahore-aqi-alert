"""Winter test: train on everything before Nov 2025, test on Nov 2025 to Feb 2026.

Also writes data/model_results_powerbi.csv (summer + winter) for Power BI.
"""
import os

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             mean_squared_error, precision_recall_fscore_support, r2_score)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from aqi import LABELS, category

df = pd.read_csv("data/lahore_daily_clean.csv", parse_dates=["date"], index_col="date")

FEATURES = ["pm2_5", "pm10", "no2", "temperature", "humidity", "wind_speed",
            "rainfall", "month", "day_of_week", "pm25_lag1", "pm25_roll3"]

train = df[df.index < "2025-11-01"]
test = df[(df.index >= "2025-11-01") & (df.index <= "2026-02-28")]
print(f"Train: {len(train)} days | Winter test: {len(test)} days")

X_train, X_test = train[FEATURES], test[FEATURES]
scaler = StandardScaler().fit(X_train)
Xs_train, Xs_test = scaler.transform(X_train), scaler.transform(X_test)
rows, per_class = [], []


def add(model_type, model, metric, value):
    rows.append({"test_period": "Winter", "model_type": model_type,
                 "model": model, "metric": metric, "value": round(float(value), 3)})


# ---------- Regression ----------
print("\n=== REGRESSION: winter next-day PM2.5 ===")
y_reg = test["target_next_pm25"]
reg_pred = {"Baseline (today = tomorrow)": X_test["pm2_5"].values}
lr = LinearRegression().fit(Xs_train, train["target_next_pm25"])
reg_pred["Linear Regression"] = lr.predict(Xs_test)
knn_r = KNeighborsRegressor(n_neighbors=15).fit(Xs_train, train["target_next_pm25"])
reg_pred["KNN (k=15)"] = knn_r.predict(Xs_test)
for name, pred in reg_pred.items():
    rmse = np.sqrt(mean_squared_error(y_reg, pred))
    mae = mean_absolute_error(y_reg, pred)
    r2 = r2_score(y_reg, pred)
    print(f"{name:30s} RMSE {rmse:.3f}  MAE {mae:.3f}  R2 {r2:.3f}")
    add("Regression", name, "RMSE", rmse)
    add("Regression", name, "MAE", mae)
    add("Regression", name, "R2", r2)

# ---------- Classification ----------
print("\n=== CLASSIFICATION: winter next-day category ===")
y_cls = test["target_next_category"]
cls_pred = {
    "Majority-class baseline": DummyClassifier(strategy="most_frequent").fit(
        Xs_train, train["target_next_category"]).predict(Xs_test),
    "Same category as today": X_test["pm2_5"].apply(category).values,
}
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=42),
    "KNN (k=15)": KNeighborsClassifier(n_neighbors=15),
}
for name, model in models.items():
    cls_pred[name] = model.fit(Xs_train, train["target_next_category"]).predict(Xs_test)

for name, pred in cls_pred.items():
    acc = accuracy_score(y_cls, pred)
    present = [l for l in LABELS if l in set(y_cls)]
    macro_f1 = f1_score(y_cls, pred, labels=present, average="macro", zero_division=0)
    p, r, f, sup = precision_recall_fscore_support(y_cls, pred, labels=LABELS, zero_division=0)
    print(f"{name:28s} Accuracy {acc:.3f}  Macro F1 (present classes) {macro_f1:.3f}")
    add("Classification", name, "Accuracy", acc)
    add("Classification", name, "Macro F1", macro_f1)
    for lab, pi, ri, fi, si in zip(LABELS, p, r, f, sup):
        per_class.append({"model": name, "class": lab, "support": int(si),
                          "precision": round(pi, 3), "recall": round(ri, 3), "f1": round(fi, 3)})
        if name in ("Decision Tree", "Logistic Regression"):
            add("Classification", name, f"Recall {lab}", ri)
            add("Classification", name, f"Precision {lab}", pi)

pd.DataFrame(per_class).to_csv("data/classification_per_class_winter.csv", index=False)
print("\nPer class (winter):")
print(pd.DataFrame(per_class).to_string(index=False))

# ---------- Combine summer + winter for Power BI ----------
winter = pd.DataFrame(rows)
summer_path = "data/model_results_summer.csv"
if os.path.exists(summer_path):
    combined = pd.concat([pd.read_csv(summer_path), winter], ignore_index=True)
else:
    combined = winter
combined.to_csv("data/model_results_powerbi.csv", index=False)
os.makedirs("docs", exist_ok=True)
pd.DataFrame(per_class).to_csv("docs/classification_per_class_winter.csv", index=False)
combined.to_csv("docs/model_results_powerbi.csv", index=False)
print("\nSaved Power BI and website result files with", len(combined), "rows")

"""Summer test: 80/20 time-based split of the full history (no shuffling).

Permitted algorithms used (brief list): Linear Regression, Random Forest, KNN
(regression); Logistic Regression, Decision Tree, KNN (classification).
Baselines (not models): "tomorrow = today" and majority class, plus a
"same category as today" classification baseline.
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, mean_absolute_error, mean_squared_error,
                             precision_recall_fscore_support, precision_score,
                             r2_score, recall_score)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from aqi import LABELS, category

os.makedirs("figures", exist_ok=True)
os.makedirs("docs/figures", exist_ok=True)
os.makedirs("data", exist_ok=True)

df = pd.read_csv("data/lahore_daily_clean.csv", parse_dates=["date"], index_col="date")

# Keep the reported summer evaluation fixed to the two-year study window.
df = df.loc[df.index <= "2026-10-30"].copy()
if df.empty:
    raise RuntimeError("No data is available for the summer evaluation window.")

FEATURES = ["pm2_5", "pm10", "no2", "temperature", "humidity", "wind_speed",
            "rainfall", "month", "day_of_week", "pm25_lag1", "pm25_roll3"]
X = df[FEATURES]
y_reg = df["target_next_pm25"]
y_cls = df["target_next_category"]

split = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
yr_train, yr_test = y_reg.iloc[:split], y_reg.iloc[split:]
yc_train, yc_test = y_cls.iloc[:split], y_cls.iloc[split:]
print(f"Train: {len(X_train)} days | Test: {len(X_test)} days")

scaler = StandardScaler().fit(X_train)
Xs_train, Xs_test = scaler.transform(X_train), scaler.transform(X_test)

rows = []  # long format for Power BI

# ---------- 1. REGRESSION: next-day PM2.5 ----------
print("\n=== REGRESSION: next-day PM2.5 (summer test) ===")
reg_pred = {"Baseline (today = tomorrow)": X_test["pm2_5"].values}
reg_models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42),
    "KNN (k=15)": KNeighborsRegressor(n_neighbors=15),
}
for name, model in reg_models.items():
    model.fit(Xs_train, yr_train)
    reg_pred[name] = model.predict(Xs_test)

for name, pred in reg_pred.items():
    rmse = np.sqrt(mean_squared_error(yr_test, pred))
    mae = mean_absolute_error(yr_test, pred)
    r2 = r2_score(yr_test, pred)
    print(f"{name:30s} RMSE {rmse:.3f}  MAE {mae:.3f}  R2 {r2:.3f}")
    for metric, value in [("RMSE", rmse), ("MAE", mae), ("R2", r2)]:
        rows.append({"test_period": "Summer", "model_type": "Regression",
                     "model": name, "metric": metric, "value": round(value, 3)})

# ---------- 2. CLASSIFICATION: next-day AQI category ----------
print("\n=== CLASSIFICATION: next-day AQI category (summer test) ===")
today_cat = X_test["pm2_5"].apply(category).values  # "same category as today"
cls_pred = {
    "Majority-class baseline": None,
    "Same category as today": today_cat,
}
cls_models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=42),
    "KNN (k=15)": KNeighborsClassifier(n_neighbors=15),
}
dummy = DummyClassifier(strategy="most_frequent").fit(Xs_train, yc_train)
cls_pred["Majority-class baseline"] = dummy.predict(Xs_test)
for name, model in cls_models.items():
    model.fit(Xs_train, yc_train)
    cls_pred[name] = model.predict(Xs_test)

summary = []
per_class = []
for name, pred in cls_pred.items():
    acc = accuracy_score(yc_test, pred)
    p, r, f, sup = precision_recall_fscore_support(yc_test, pred, labels=LABELS,
                                                  zero_division=0)
    macro_f1 = f1_score(yc_test, pred, labels=[l for l in LABELS if l in set(yc_test)],
                        average="macro", zero_division=0)
    summary.append({"model": name, "accuracy": round(acc, 3),
                    "macro_f1_present_classes": round(macro_f1, 3)})
    rows.append({"test_period": "Summer", "model_type": "Classification",
                 "model": name, "metric": "Accuracy", "value": round(acc, 3)})
    rows.append({"test_period": "Summer", "model_type": "Classification",
                 "model": name, "metric": "Macro F1", "value": round(macro_f1, 3)})
    for lab, pi, ri, fi, si in zip(LABELS, p, r, f, sup):
        per_class.append({"model": name, "class": lab, "support": int(si),
                          "precision": round(pi, 3), "recall": round(ri, 3), "f1": round(fi, 3)})
    if name in ("Logistic Regression", "Decision Tree"):
        cm = confusion_matrix(yc_test, pred, labels=LABELS)
        ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(cmap="Reds")
        plt.title(f"Confusion matrix: {name} (summer test)")
        plt.tight_layout()
        cm_path = f"05_cm_{name.replace(' ', '_').lower()}.png"
        plt.savefig(f"figures/{cm_path}", dpi=150)
        plt.savefig(f"docs/figures/{cm_path}", dpi=150)
        plt.close()

print(pd.DataFrame(summary).to_string(index=False))
print("\nPer class:")
print(pd.DataFrame(per_class).to_string(index=False))

pd.DataFrame(rows).to_csv("data/model_results_summer.csv", index=False)
pd.DataFrame(per_class).to_csv("data/classification_per_class_summer.csv", index=False)
os.makedirs("docs", exist_ok=True)
pd.DataFrame(rows).to_csv("docs/model_results_summer.csv", index=False)
pd.DataFrame(per_class).to_csv("docs/classification_per_class_summer.csv", index=False)
print("\nSaved summer results in data/ and docs/")


# ---------- 3. Export full-history models for the browser Predict page ----------
full_df = pd.read_csv("data/lahore_daily_clean.csv", parse_dates=["date"], index_col="date")
full_scaler = StandardScaler().fit(full_df[FEATURES])
full_X = full_scaler.transform(full_df[FEATURES])
full_reg = LinearRegression().fit(full_X, full_df["target_next_pm25"])
full_clf = DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=42)
full_clf.fit(full_X, full_df["target_next_category"])
full_tree = full_clf.tree_
browser_params = {
    "features": FEATURES,
    "scaler_mean": full_scaler.mean_.tolist(),
    "scaler_scale": full_scaler.scale_.tolist(),
    "lr_coef": full_reg.coef_.tolist(),
    "lr_intercept": float(full_reg.intercept_),
    "tree": {
        "children_left": full_tree.children_left.tolist(),
        "children_right": full_tree.children_right.tolist(),
        "feature": full_tree.feature.tolist(),
        "threshold": full_tree.threshold.tolist(),
        "leaf_class": [str(full_clf.classes_[int(np.argmax(v))]) for v in full_tree.value[:, 0, :]],
    },
    "trained_on_days": int(len(full_df)),
    "last_training_day": str(full_df.index[-1].date()),
}
with open("docs/model_params.json", "w", encoding="utf-8") as f:
    json.dump(browser_params, f, indent=1)
print(f"\nExported browser models trained on {len(full_df)} days.")

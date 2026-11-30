"""Builds the tidy CSVs the dashboard reads. Run once from the repo root:
    python dashboard/prepare_data.py
(Already run; the CSVs in dashboard/data/ are included.)"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "data"
OUT.mkdir(exist_ok=True)

INDICATORS = {
    # name: (unit label, horizon in months)
    "Nonfarm employment": ("thousand jobs", 3),
    "WTI crude oil": ("USD per barrel", 1),
    "House Price Index": ("index", 3),
    "Real personal income growth": ("% per year", 12),
}

def long(df, ind, origin_col, actual_col, models):
    rows = []
    for model, col in models.items():
        t = pd.DataFrame({
            "indicator": ind,
            "model": model,
            "origin_date": pd.to_datetime(df[origin_col]),
            "actual": df[actual_col].values,
            "prediction": df[col].values,
        })
        rows.append(t)
    return pd.concat(rows)

parts = []

# --- Nonfarm employment (repo root results) ---
b = pd.read_csv(ROOT / "results/baseline_predictions.csv")
r = pd.read_csv(ROOT / "results/regression_predictions.csv")
x = pd.read_csv(ROOT / "XGBoost/xgboost_predictions_and_metrics.csv")
d = b.merge(r[["observation_date", "Regression_Prediction"]], on="observation_date") \
     .merge(x[["observation_date", "XGBoost_Prediction"]], on="observation_date")
parts.append(long(d, "Nonfarm employment", "observation_date", "Actual_Future_Target",
    {"Persistence": "Baseline_Prediction", "Linear Regression": "Regression_Prediction",
     "XGBoost": "XGBoost_Prediction"}))

# --- WTI crude oil ---
b = pd.read_csv(ROOT / "wti-crude-oil/results/baseline_predictions.csv")
r = pd.read_csv(ROOT / "wti-crude-oil/results/regression_predictions.csv")
x = pd.read_csv(ROOT / "wti-crude-oil/results/xgboost_predictions.csv")
d = b.merge(r[["Date", "regression_prediction"]], on="Date").merge(x[["Date", "xgboost_prediction"]], on="Date")
parts.append(long(d, "WTI crude oil", "Date", "actual_future",
    {"Persistence": "baseline_prediction", "Linear Regression": "regression_prediction",
     "XGBoost": "xgboost_prediction"}))

# --- House Price Index (XGBoost file already holds all models on the same rows) ---
x = pd.read_csv(ROOT / "House_Price_Index/results/xgboost_predictions.csv")
parts.append(long(x, "House Price Index", "date", "actual",
    {"Persistence": "baseline", "Linear Regression": "regression",
     "XGBoost": "xgboost_prediction", "XGBoost (change model)": "xgboost_change_prediction"}))

# --- Real personal income growth ---
b = pd.read_csv(ROOT / "real_personal_income_growth/results/baseline_predictions.csv")
r = pd.read_csv(ROOT / "real_personal_income_growth/results/regression_predictions.csv")
x = pd.read_csv(ROOT / "real_personal_income_growth/results/xgboost_predictions.csv")
d = b.merge(r[["Date", "regression_prediction"]], on="Date").merge(x[["Date", "xgboost_prediction"]], on="Date")
parts.append(long(d, "Real personal income growth", "Date", "actual_future",
    {"Persistence": "baseline_prediction", "Linear Regression": "regression_prediction",
     "XGBoost": "xgboost_prediction"}))

pred = pd.concat(parts, ignore_index=True)
pred["horizon_months"] = pred["indicator"].map(lambda k: INDICATORS[k][1])
pred["date"] = [o + pd.DateOffset(months=int(h)) for o, h in zip(pred["origin_date"], pred["horizon_months"])]
pred["residual"] = pred["actual"] - pred["prediction"]
pred.to_csv(OUT / "predictions.csv", index=False)

# --- Metrics computed from the predictions ---
def metrics(g):
    e = g["actual"] - g["prediction"]
    ss_tot = ((g["actual"] - g["actual"].mean()) ** 2).sum()
    return pd.Series({
        "MAE": e.abs().mean(),
        "RMSE": np.sqrt((e ** 2).mean()),
        "R2": 1 - (e ** 2).sum() / ss_tot,
        "test_points": len(g),
    })
m = pred.groupby(["indicator", "model"], sort=False).apply(metrics).reset_index()
m.to_csv(OUT / "metrics.csv", index=False)

# --- Full history for the trend view ---
h = []
t = pd.read_csv(ROOT / "data/TXNA-2.csv").rename(columns={"observation_date": "date", "TXNA": "value"})
h.append(t.assign(indicator="Nonfarm employment"))
t = pd.read_csv(ROOT / "data/cleaned/wti-crude-oil/MCOILWTICO_cleaned.csv").rename(
    columns={"Date": "date", "WTI_Price_USD_per_Barrel": "value"})[["date", "value"]]
h.append(t.assign(indicator="WTI crude oil"))
t = pd.read_csv(ROOT / "House_Price_Index/data/TXSTHPI_clean.csv")[["date", "hpi"]].rename(columns={"hpi": "value"})
h.append(t.assign(indicator="House Price Index"))
t = pd.read_csv(ROOT / "real_personal_income_growth/data/modeling_data.csv")
g = pd.concat([
    t[["Date", "income_growth"]].rename(columns={"Date": "date", "income_growth": "value"}),
    pd.DataFrame({"date": [(pd.to_datetime(t["Date"].iloc[-1]) + pd.DateOffset(years=1)).strftime("%Y-%m-%d")],
                  "value": [t["actual_future"].iloc[-1]]}),
])
h.append(g.assign(indicator="Real personal income growth"))
hist = pd.concat(h, ignore_index=True)
hist["date"] = pd.to_datetime(hist["date"])
hist.to_csv(OUT / "history.csv", index=False)

print(m.round(4).to_string())
print(hist.groupby("indicator")["date"].agg(["min", "max", "count"]))

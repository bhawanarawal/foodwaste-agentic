"""Train and save the demand forecasting model on real cafeteria data.

Usage:
    python train_model.py [data/raw/Train.csv] [target_col]

Defaults:
    data path  -> data/raw/Train.csv
    target col -> auto-detected from columns containing sold/quantity/count/demand/plates
                  (falls back to the last column)
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from agents.data_agent import DataAgent
from agents.demand_predictor import DemandPredictor


def _auto_detect_target(df: pd.DataFrame) -> str:
    candidates = [
        c for c in df.columns
        if any(k in c.lower() for k in ("sold", "quantity", "count", "demand", "plates"))
    ]
    return candidates[0] if candidates else df.columns[-1]


def main(data_path: str = "data/raw/Train.csv", target_col: str | None = None) -> None:
    df = pd.read_csv(data_path)
    date_cols = [c for c in df.columns if "date" in c.lower()]
    if not date_cols:
        raise ValueError("No date column found in data")
    df[date_cols[0]] = pd.to_datetime(df[date_cols[0]])

    if target_col is None:
        target_col = _auto_detect_target(df)

    agent = DataAgent("config.yaml")
    featured = agent.prepare(df)

    train = featured[featured[date_cols[0]] < "2024-01-01"].copy()
    test = featured[featured[date_cols[0]] >= "2024-01-01"].copy()

    feature_cols = ["weekday", "month", "is_weekend", "is_holiday",
                    "day_before_holiday", "day_after_holiday",
                    "lag_1", "lag_7", "rolling_7_mean"]
    feature_cols = [c for c in feature_cols if c in featured.columns]

    train_clean = train.dropna(subset=feature_cols + [target_col])
    test_clean = test.dropna(subset=feature_cols + [target_col])

    X_train = train_clean[feature_cols]
    y_train = train_clean[target_col]
    X_test = test_clean[feature_cols]
    y_test = test_clean[target_col]

    model = DemandPredictor()
    final_model = model.tune_time_series(X_train, y_train, model_name="xgboost", n_splits=3)

    preds = final_model.predict(X_test)
    metrics = model.evaluate(y_test.values, preds)
    print(f"Test results: MAE={metrics['MAE']}, RMSE={metrics['RMSE']}, MAPE={metrics['MAPE']}%")

    Path("models").mkdir(exist_ok=True)
    model.save_model(final_model, "models/best_model.joblib")
    print("Model saved to models/best_model.joblib")


if __name__ == "__main__":
    data_path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/Train.csv"
    target_col = sys.argv[2] if len(sys.argv) > 2 else None
    main(data_path, target_col)

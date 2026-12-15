"""Simulator — replays the test year day-by-day with past-only information."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from orchestrator import Orchestrator

logger = logging.getLogger(__name__)


class Simulator:
    """Replays history day by day. System only sees the past;
    actual demand comes from real data.

    Records daily: actual sales, leftovers, waste, forecast error.
    Supports weekly retrain flag for feedback-loop evidence.
    Auto-learning: retrains the demand model every N days on accumulated
    past-only data so forecasts improve over time.
    """

    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = config_path
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)
        auto_cfg = self.config.get("auto_learn", {}) or {}
        self.auto_learn_enabled = bool(auto_cfg.get("enabled", True))
        self.retrain_every_days = int(auto_cfg.get("retrain_every_days", 7))
        self.min_history_days = int(auto_cfg.get("min_history_days", 14))
        self.model_path = str(auto_cfg.get("model_path", "models/best_model.joblib"))

        self.orch = Orchestrator(config_path)
        self.results: list[dict[str, Any]] = []
        self.training_buffer: list[dict[str, Any]] = []
        self.retrain_log: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Replay
    # ------------------------------------------------------------------
    def replay(
        self,
        start_date: str,
        end_date: str,
        sales_df: pd.DataFrame,
        weather_df: pd.DataFrame | None = None,
        trained_model: Any = None,
    ) -> pd.DataFrame:
        """Simulate each day from start_date to end_date.

        On day D, only data up to D-1 is used for features/training.
        Actual demand for D comes from sales_df (ground truth).
        """
        dates = pd.date_range(start_date, end_date, freq="D")
        sales_df = sales_df.copy()
        date_col = [c for c in sales_df.columns if "date" in c.lower()][0]
        sales_df[date_col] = pd.to_datetime(sales_df[date_col])

        current_model = trained_model

        for i, current_date in enumerate(dates):
            date_str = current_date.strftime("%Y-%m-%d")
            logger.info("Simulator day %d/%d: %s", i + 1, len(dates), date_str)

            # Past-only data: everything strictly before current_date
            past_data = sales_df[sales_df[date_col] < current_date]

            if len(past_data) == 0:
                logger.warning("No past data available for %s — skipping", date_str)
                continue

            # Orchestrator runs the full agent pipeline
            result = self.orch.run_day(date_str, past_data, weather_df, current_model)

            # Attach actual demand from ground truth for this date
            actual = sales_df[sales_df[date_col] == current_date]
            actual_demand = float(actual.iloc[0].get("plates_sold", actual.iloc[0].iloc[-1])) if len(actual) else 0.0

            # Compute waste proxy: waste = max(prepared - actual, 0)
            prepared = float(result["prep_list"]["prep_qty"].sum()) if len(result["prep_list"]) else 0.0
            waste = max(prepared - actual_demand, 0)

            # --- Waste Monitoring & Action (Kitchen Agent extended) ---
            # Log leftovers per menu item
            prep_list = result.get("prep_list")
            leftovers = {}
            if prep_list is not None and len(prep_list) > 0:
                for _, row in prep_list.iterrows():
                    item = row["menu_item"]
                    p = float(row["prep_qty"])
                    f = float(row["forecast_plates"])
                    w = max(0.0, p - f)
                    if w > 0:
                        leftovers[item] = {
                            "prepared": p,
                            "actual": f,
                            "waste": w,
                            "waste_gbp": w * 1.0,
                            "reason": "Overproduction vs forecast",
                        }
            if leftovers:
                self.orch.kitchen.log_leftovers(date_str, leftovers)

            # Forecast error (MAE for this day)
            forecast_vals = result["forecast"]["forecast"].values
            day_mae = float(np_mean_abs(forecast_vals, actual_demand)) if len(forecast_vals) else 0.0

            self.results.append(
                {
                    "date": date_str,
                    "actual_demand": actual_demand,
                    "prepared": prepared,
                    "waste_portions": waste,
                    "forecast_mae": day_mae,
                    "n_orders": result["log_row"]["n_orders"],
                    "n_approvals_needed": result["log_row"]["n_approvals_needed"],
                    "total_order_cost_gbp": result["log_row"]["total_order_cost_gbp"],
                    "n_alerts": result["log_row"]["n_alerts"],
                    "warnings": result["log_row"]["warnings"],
                    "n_waste_proposals": result["log_row"].get("n_waste_proposals", 0),
                    "prepared_total": result["log_row"].get("prepared_total", 0.0),
                }
            )

            # --- Auto-learning: accumulate featured data + actuals for retraining ---
            featured = result.get("featured")
            if featured is not None and len(featured) > 0:
                # Use the last row of featured data as the feature vector for today's prediction target
                last_row = featured.sort_values([c for c in featured.columns if "date" in c.lower()][0]).iloc[-1]
                feature_cols = [
                    "weekday", "month", "is_weekend", "is_holiday",
                    "day_before_holiday", "day_after_holiday",
                    "lag_1", "lag_7", "rolling_7_mean",
                ]
                feature_cols = [c for c in feature_cols if c in last_row.index]
                if len(feature_cols) > 0:
                    self.training_buffer.append(
                        {
                            "date": date_str,
                            "features": last_row[feature_cols].to_dict(),
                            "actual_demand": actual_demand,
                        }
                    )

            # --- Periodic retrain (auto-learning) ---
            if self.auto_learn_enabled and (i + 1) % self.retrain_every_days == 0:
                if len(self.training_buffer) >= self.min_history_days:
                    current_model = self._retrain_model(current_model)
                else:
                    logger.info(
                        "Skipping retrain at %s — only %d rows (min %d)",
                        date_str, len(self.training_buffer), self.min_history_days,
                    )

        results_df = pd.DataFrame(self.results)
        self.orch.save_log()

        # Persist retrain history
        self._save_retrain_log()

        # Persist demand predictor training history
        if hasattr(self.orch.predictor, "save_training_history"):
            self.orch.predictor.save_training_history()

        return results_df

    # ------------------------------------------------------------------
    # Auto-learning helpers
    # ------------------------------------------------------------------
    def _retrain_model(self, current_model: Any) -> Any:
        """Retrain the demand model on all accumulated past-only data."""
        logger.info("=== AUTO-LEARNING: retraining on %d accumulated rows ===", len(self.training_buffer))

        # Build X and y from the training buffer
        records = []
        for buf in self.training_buffer:
            row = dict(buf["features"])
            row["actual_demand"] = buf["actual_demand"]
            records.append(row)
        train_df = pd.DataFrame(records)

        feature_cols = [
            "weekday", "month", "is_weekend", "is_holiday",
            "day_before_holiday", "day_after_holiday",
            "lag_1", "lag_7", "rolling_7_mean",
        ]
        feature_cols = [c for c in feature_cols if c in train_df.columns]

        X = train_df[feature_cols].fillna(0).astype(float)
        y = train_df["actual_demand"].astype(float)

        new_model = self.orch.predictor.retrain(X, y, model_name="xgboost", n_splits=3)

        self.retrain_log.append(
            {
                "n_rows": int(len(X)),
                "model": "xgboost",
                "metrics": self.orch.predictor.training_history[-1]["metrics"]
                if self.orch.predictor.training_history
                else {},
            }
        )
        logger.info("=== AUTO-LEARNING retrain complete ===")
        return new_model

    def _save_retrain_log(self, path: str = "data/processed/retrain_log.json") -> None:
        """Persist the retrain log for audit / evidence."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.retrain_log, f, indent=2)
        logger.info("Retrain log saved to %s (%d retrain events)", path, len(self.retrain_log))

    # ------------------------------------------------------------------
    # Feedback loop evidence
    # ------------------------------------------------------------------
    def feedback_summary(self, results_df: pd.DataFrame) -> dict[str, Any]:
        """Return whether forecast error falls over time (feedback loop evidence)."""
        if len(results_df) < 14:
            return {"evidence": "insufficient data"}

        first_half = results_df.iloc[: len(results_df) // 2]["forecast_mae"].mean()
        second_half = results_df.iloc[len(results_df) // 2 :]["forecast_mae"].mean()
        improved = second_half < first_half

        return {
            "first_half_mae": round(first_half, 4),
            "second_half_mae": round(second_half, 4),
            "error_fell": bool(improved),
            "improvement_pct": round((first_half - second_half) / first_half * 100, 2) if first_half > 0 else 0.0,
            "retrain_events": len(self.retrain_log),
            "auto_learn_enabled": self.auto_learn_enabled,
        }


def np_mean_abs(arr, scalar: float) -> float:
    import numpy as np

    return float(np.mean(np.abs(arr - scalar)))
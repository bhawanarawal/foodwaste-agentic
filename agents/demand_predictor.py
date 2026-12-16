"""Demand Predictor Agent — baselines + XGBoost/Random Forest + SHAP."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor

logger = logging.getLogger(__name__)


class DemandPredictor:
    """Forecasts daily demand per menu item using baselines + ML models.

    Features:
        - 3 baselines: naive, 4-week moving average, manager rule
        - Random Forest + XGBoost with TimeSeriesSplit tuning
        - MAE / RMSE / MAPE comparison table
        - SHAP global importance + per-day explanation
        - Save best model with joblib
        - LLM-powered forecast explanations
        - Periodic retraining (auto-learning)
    """

    def __init__(self, random_state: int = 42, llm_client=None):
        self.random_state = random_state
        self.models: dict[str, Any] = {}
        self.best_model: Any = None
        self.best_name: str = ""
        self.feature_cols: list[str] = []
        self.results: dict[str, dict[str, float]] = {}
        self.llm_client = llm_client
        self.training_history: list[dict[str, Any]] = []
        self.last_mape: float | None = None

    # ------------------------------------------------------------------
    # Baselines
    # ------------------------------------------------------------------
    def naive_forecast(self, df: pd.DataFrame, target_col: str, group_col: str = "menu_item") -> pd.DataFrame:
        """Same weekday last week."""
        df = df.copy()
        df["naive"] = df.groupby(group_col)[target_col].shift(7)
        return df

    def moving_average_forecast(self, df: pd.DataFrame, target_col: str, window_weeks: int = 4) -> pd.DataFrame:
        """4-week (28-day) moving average, past only."""
        df = df.copy()
        window = window_weeks * 7
        df["ma_4w"] = df.groupby("menu_item")[target_col].transform(
            lambda x: x.shift(1).rolling(window, min_periods=1).mean()
        )
        return df

    def manager_rule_forecast(
        self,
        df: pd.DataFrame,
        target_col: str,
        base_col: str | None = None,
        pct: float = 0.5,
        buffer: float = 0.10,
    ) -> pd.DataFrame:
        """Enrolment/covers × fixed % + 10% buffer."""
        df = df.copy()
        if base_col and base_col in df.columns:
            df["manager_rule"] = df[base_col] * pct * (1 + buffer)
        else:
            # Fallback: rolling mean of target
            df["manager_rule"] = (
                df.groupby("menu_item")[target_col]
                .transform(lambda x: x.shift(1).rolling(30, min_periods=1).mean())
                * (1 + buffer)
            )
        return df

    # ------------------------------------------------------------------
    # ML training
    # ------------------------------------------------------------------
    def _prepare_xy(
        self,
        df: pd.DataFrame,
        target_col: str,
        feature_cols: list[str],
    ) -> tuple[pd.DataFrame, pd.Series]:
        """Split into X and y, dropping NaNs."""
        df = df.dropna(subset=feature_cols + [target_col]).copy()
        X = df[feature_cols]
        y = df[target_col]
        return X, y

    def train_random_forest(self, X_train: pd.DataFrame, y_train: pd.Series) -> RandomForestRegressor:
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            min_samples_leaf=5,
            random_state=self.random_state,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)
        return model

    def train_xgboost(self, X_train: pd.DataFrame, y_train: pd.Series) -> XGBRegressor:
        model = XGBRegressor(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=self.random_state,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)
        return model

    def tune_time_series(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        model_name: str = "xgboost",
        n_splits: int = 3,
    ) -> Any:
        """Light TimeSeriesSplit tuning over 3-4 settings."""
        tscv = TimeSeriesSplit(n_splits=n_splits)

        if model_name == "xgboost":
            param_grid = [
                {"n_estimators": 100, "max_depth": 5, "learning_rate": 0.1},
                {"n_estimators": 200, "max_depth": 7, "learning_rate": 0.05},
                {"n_estimators": 100, "max_depth": 3, "learning_rate": 0.2},
            ]
            best_score = np.inf
            best_model = None
            best_params = None

            for params in param_grid:
                scores = []
                for train_idx, val_idx in tscv.split(X):
                    X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
                    y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
                    m = XGBRegressor(random_state=self.random_state, n_jobs=-1, **params)
                    m.fit(X_tr, y_tr)
                    pred = m.predict(X_val)
                    scores.append(mean_absolute_error(y_val, pred))
                avg_score = np.mean(scores)
                logger.info("XGBoost params %s -> MAE %.4f", params, avg_score)
                if avg_score < best_score:
                    best_score = avg_score
                    best_params = params
                    best_model = XGBRegressor(random_state=self.random_state, n_jobs=-1, **best_params)
                    best_model.fit(X, y)

            logger.info("Best XGBoost params: %s (MAE %.4f)", best_params, best_score)
            return best_model

        if model_name == "random_forest":
            param_grid = [
                {"n_estimators": 100, "max_depth": 10},
                {"n_estimators": 200, "max_depth": 15},
                {"n_estimators": 100, "max_depth": 5},
            ]
            best_score = np.inf
            best_model = None
            best_params = None

            for params in param_grid:
                scores = []
                for train_idx, val_idx in tscv.split(X):
                    X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
                    y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
                    m = RandomForestRegressor(random_state=self.random_state, n_jobs=-1, **params)
                    m.fit(X_tr, y_tr)
                    pred = m.predict(X_val)
                    scores.append(mean_absolute_error(y_val, pred))
                avg_score = np.mean(scores)
                logger.info("RF params %s -> MAE %.4f", params, avg_score)
                if avg_score < best_score:
                    best_score = avg_score
                    best_params = params
                    best_model = RandomForestRegressor(random_state=self.random_state, n_jobs=-1, **best_params)
                    best_model.fit(X, y)

            logger.info("Best RF params: %s (MAE %.4f)", best_params, best_score)
            return best_model

        raise ValueError(f"Unknown model: {model_name}")

    # ------------------------------------------------------------------
    # Auto-learning: periodic retraining
    # ------------------------------------------------------------------
    def retrain(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        model_name: str = "xgboost",
        n_splits: int = 3,
    ) -> Any:
        """Retrain the demand model on accumulated data (auto-learning).

        Reuses the TimeSeriesSplit tuning logic so the model improves as more
        history is collected. Stores a record of each retraining run.
        """
        logger.info("Retraining demand model on %d rows (%s)", len(X_train), model_name)
        self.best_model = self.tune_time_series(
            X_train, y_train, model_name=model_name, n_splits=n_splits
        )
        self.best_name = model_name

        # Evaluate on the training data for a quick health check
        if self.best_model is not None:
            preds = self.best_model.predict(X_train)
            metrics = self.evaluate(y_train.values, preds)
            self.last_mape = metrics.get("MAPE")
            record = {
                "n_rows": int(len(X_train)),
                "model": model_name,
                "metrics": metrics,
            }
            self.training_history.append(record)
            logger.info("Retrain complete: %s", metrics)

        return self.best_model

    def save_training_history(self, path: str = "data/processed/training_history.json") -> None:
        """Persist the retraining history for audit / evidence."""
        from pathlib import Path

        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.training_history, f, indent=2)
        logger.info("Training history saved to %s (%d runs)", path, len(self.training_history))

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------
    @staticmethod
    def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mape = float(np.mean(np.abs((y_true - y_pred) / np.where(y_true == 0, 1, y_true))) * 100)
        return {"MAE": round(mae, 4), "RMSE": round(rmse, 4), "MAPE": round(mape, 2)}

    # ------------------------------------------------------------------
    # Confidence
    # ------------------------------------------------------------------
    @staticmethod
    def confidence_from_mape(mape: float | None) -> dict[str, Any]:
        """Convert a MAPE value into a 0-100 confidence score and label.

        Lower error => higher confidence. If MAPE is unknown we return an
        'unknown' label so callers can display 'n/a' instead of guessing.
        """
        if mape is None:
            return {"score": None, "label": "unknown", "mape": None}
        # MAPE can exceed 100 on sparse/zero-demand days; clamp to 0-100.
        score = max(0.0, min(100.0, 100.0 - mape))
        if score >= 80:
            label = "high"
        elif score >= 60:
            label = "medium"
        else:
            label = "low"
        return {"score": round(score, 1), "label": label, "mape": round(mape, 2)}

    def forecast_confidence(self, mape: float | None = None) -> dict[str, Any]:
        """Return the confidence for the current model (uses last_mape by default)."""
        return self.confidence_from_mape(self.last_mape if mape is None else mape)

    def compare_all(
        self,
        results: dict[str, dict[str, float]],
    ) -> pd.DataFrame:
        """Return comparison table of all strategies."""
        rows = []
        for name, metrics in results.items():
            rows.append({"Strategy": name, **metrics})
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # SHAP
    # ------------------------------------------------------------------
    def shap_explain(
        self,
        model: Any,
        X_sample: pd.DataFrame,
        output_path: str = "reports/figures/shap_summary.png",
    ) -> None:
        """Global SHAP importance + save figure."""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)
        plt.figure(figsize=(10, 6))
        shap.summary_plot(shap_values, X_sample, feature_names=X_sample.columns.tolist(), show=False)
        plt.tight_layout()
        plt.savefig(output_path, bbox_inches="tight", dpi=150)
        plt.close()
        logger.info("SHAP summary saved to %s", output_path)

    # ------------------------------------------------------------------
    # LLM explanation
    # ------------------------------------------------------------------
    def explain_forecast(
        self,
        forecast: float,
        menu_item: str,
        feature_values: dict[str, float] | None = None,
        mape: float | None = None,
        llm_client=None,
    ) -> str:
        """Return a plain-language LLM explanation of a demand forecast."""
        client = llm_client or self.llm_client
        if not client or not client.enabled:
            return (
                f"Forecast for {menu_item}: {forecast:.1f} plates. "
                f"Model: {self.best_name or 'baseline'}. "
                "(No live LLM configured — install an API key for AI explanations.)"
            )

        features_text = ""
        if feature_values:
            features_text = "\nKey features: " + ", ".join(
                f"{k}={v}" for k, v in feature_values.items()
            )
        accuracy_text = f"Recent model MAPE: {mape:.1f}%" if mape is not None else ""

        prompt = (
            "You are a cafeteria demand-forecasting assistant. Explain this demand "
            "forecast in plain language for a kitchen manager. Keep it short "
            "(2-3 sentences), practical, and actionable.\n\n"
            f"Menu item: {menu_item}\n"
            f"Forecast: {forecast:.1f} plates{features_text}\n"
            f"{accuracy_text}"
        )
        return client.generate(prompt)

    # ------------------------------------------------------------------
    # Save / load
    # ------------------------------------------------------------------
    def save_model(self, model: Any, path: str = "models/best_model.joblib") -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, p)
        logger.info("Model saved to %s", path)

    def load_model(self, path: str = "models/best_model.joblib") -> Any:
        model = joblib.load(path)
        logger.info("Model loaded from %s", path)
        return model

    def predict(self, X: pd.DataFrame, path: str = "models/best_model.joblib") -> np.ndarray:
        """Make predictions with the trained model (loads from disk if not in memory)."""
        if self.best_model is None:
            self.best_model = self.load_model(path)
        return self.best_model.predict(X)
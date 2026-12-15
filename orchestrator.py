"""Orchestrator — chains Data Agent → Demand Predictor → Plan → Kitchen Agent → log."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any

import pandas as pd
import yaml

from agents.data_agent import DataAgent
from agents.demand_predictor import DemandPredictor
from agents.kitchen_agent import KitchenAgent
from agents.llm_client import LLMClient

logger = logging.getLogger(__name__)


class Orchestrator:
    """run_day(date): executes one full agentic cycle for a given date."""

    def __init__(
        self,
        config_path: str = "config.yaml",
        llm_client: LLMClient | None = None,
    ):
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)
        self.config_path = config_path
        self.llm_client = llm_client or LLMClient(config_path)
        self.data_agent = DataAgent(config_path, llm_client=self.llm_client)
        self.predictor = DemandPredictor(llm_client=self.llm_client)
        self.kitchen = KitchenAgent(config_path, llm_client=self.llm_client)
        self.day_log: list[dict[str, Any]] = []
        self.last_featured: pd.DataFrame | None = None

    # ------------------------------------------------------------------
    # Single-day execution
    # ------------------------------------------------------------------
    def run_day(
        self,
        date: str | pd.Timestamp,
        sales_df: pd.DataFrame,
        weather_df: pd.DataFrame | None = None,
        trained_model: Any = None,
    ) -> dict[str, Any]:
        """Data Agent → Demand Predictor → Plan → Kitchen Agent → log.

        Only past data is visible (simulator enforces this).
        """
        date_str = pd.Timestamp(date).strftime("%Y-%m-%d")
        logger.info("=== Orchestrator run_day: %s ===", date_str)

        # ---- 1. Data Agent ----
        cleaned = self.data_agent.clean(sales_df)
        featured = self.data_agent.add_features(cleaned, weather_df)
        warnings = self.data_agent.validate(featured)
        self.last_featured = featured

        # ---- 2. Demand Predictor ----
        target_col = None
        for c in featured.columns:
            if any(k in c.lower() for k in ("sold", "quantity", "count", "demand", "plates")):
                target_col = c
                break

        if target_col is None:
            raise ValueError("No demand target column found in sales data")

        date_col_name = [c for c in featured.columns if "date" in c.lower()][0]

        # Build forecast for THIS date only
        # Use the most recent feature values as input for predicting target_date
        forecast_rows = []
        target_date = pd.Timestamp(date_str)

        if "menu_item" in featured.columns:
            # Per-menu-item data: one forecast row per menu item
            menu_items_list = featured["menu_item"].unique()
            for item in menu_items_list:
                item_data = featured[featured["menu_item"] == item].sort_values(date_col_name)
                if len(item_data) == 0:
                    continue
                last_row = item_data.iloc[-1]
                if trained_model is not None and "lag_1" in featured.columns:
                    feature_row = last_row[
                        ["weekday", "month", "is_weekend", "is_holiday",
                         "day_before_holiday", "day_after_holiday",
                         "lag_1", "lag_7", "rolling_7_mean"]
                    ].to_frame().T
                    feature_row = feature_row.fillna(0).astype(float)
                    pred = trained_model.predict(feature_row)[0]
                else:
                    pred = last_row.get("lag_7", last_row[target_col])
                forecast_rows.append(
                    {
                        "date": date_str,
                        "menu_item": item,
                        "forecast": max(0, round(pred, 1)),
                    }
                )
        else:
            # Aggregate daily data: one forecast row for the whole day
            last_row = featured.sort_values(date_col_name).iloc[-1]
            if trained_model is not None and "lag_1" in featured.columns:
                feature_row = last_row[
                    ["weekday", "month", "is_weekend", "is_holiday",
                     "day_before_holiday", "day_after_holiday",
                     "lag_1", "lag_7", "rolling_7_mean"]
                ].to_frame().T
                feature_row = feature_row.fillna(0).astype(float)
                pred = trained_model.predict(feature_row)[0]
            else:
                pred = last_row.get("lag_7", last_row[target_col])
            forecast_rows.append(
                {
                    "date": date_str,
                    "menu_item": "default",
                    "forecast": max(0, round(pred, 1)),
                }
            )
        forecast_df = pd.DataFrame(forecast_rows)

        # ---- 3. Plan → Kitchen Agent ----
        menu_items = self.config.get("menu_items", [])
        buffer_pct = self.config.get("safety_buffer_pct", 0.10)
        prep_list = self.kitchen.generate_prep_list(forecast_df, None, buffer_pct)

        recipes = {m["name"]: m.get("ingredients", {}) for m in menu_items}
        current_stock = self.kitchen.get_inventory()
        suppliers = self.config.get("suppliers", [])

        orders = self.kitchen.generate_orders(prep_list, recipes, current_stock, suppliers)

        # Alerts
        shelf_life = {m["name"]: m.get("shelf_life_days", 1) for m in menu_items}
        self.kitchen.raise_alerts(current_stock, shelf_life)

        # ---- 3b. Waste Monitoring & Action (Kitchen Agent extended) ----
        waste_cfg = self.config.get("waste_action", {})
        current_hour = pd.Timestamp.now().hour
        prepared_total = float(prep_list["prep_qty"].sum()) if len(prep_list) else 0.0

        # Build a simple demand map from forecast (used for surplus detection)
        demand_map = {}
        for _, row in forecast_df.iterrows():
            item = row.get("menu_item", "default")
            demand_map[item] = row.get("forecast", 0)

        # Detect surplus ingredients for discounts
        surplus = self.kitchen.detect_surplus(current_stock, demand_map, current_hour)
        discount_proposals = self.kitchen.propose_discounts(surplus) if surplus else []

        # Log leftovers as waste proxy (prepared - forecast actual proxy)
        leftovers = {}
        for _, row in prep_list.iterrows():
            item = row["menu_item"]
            prepared = row["prep_qty"]
            forecast = row["forecast_plates"]
            waste = max(0.0, prepared - forecast)
            if waste > 0:
                leftovers[item] = {
                    "prepared": prepared,
                    "actual": forecast,
                    "waste": waste,
                    "waste_gbp": waste * 1.0,
                    "reason": "Overproduction vs forecast",
                }

        donation_proposals = self.kitchen.propose_donation(leftovers) if leftovers else []
        repurpose_proposals = self.kitchen.suggest_repurpose(leftovers) if leftovers else []

        # Combine all waste action proposals
        all_waste_proposals = discount_proposals + donation_proposals + repurpose_proposals
        self.kitchen.log_leftovers(date_str, leftovers)

        waste_summary = {
            "prepared_total": round(prepared_total, 2),
            "surplus_detected": len(surplus),
            "discount_proposals": len(discount_proposals),
            "donation_proposals": len(donation_proposals),
            "repurpose_proposals": len(repurpose_proposals),
            "total_proposals": len(all_waste_proposals),
        }

        # ---- 4. Log ----
        log_row = {
            "date": date_str,
            "warnings": "; ".join(warnings) if warnings else "none",
            "n_prep_items": len(prep_list),
            "n_orders": len(orders),
            "n_approvals_needed": int(orders["needs_approval"].sum()) if "needs_approval" in orders.columns else 0,
            "total_order_cost_gbp": round(float(orders["total_cost_gbp"].sum()), 2) if len(orders) else 0.0,
            "n_alerts": len(self.kitchen.alerts),
            "prepared_total": round(prepared_total, 2),
            "n_waste_proposals": len(all_waste_proposals),
        }
        self.day_log.append(log_row)
        logger.info("Day log: %s", log_row)

        return {
            "date": date_str,
            "forecast": forecast_df,
            "prep_list": prep_list,
            "orders": orders,
            "alerts": self.kitchen.alerts,
            "warnings": warnings,
            "warnings_explanation": self.data_agent.explain_warnings(self.llm_client),
            "featured": featured,
            "log_row": log_row,
            "waste_summary": waste_summary,
            "discount_proposals": discount_proposals,
            "donation_proposals": donation_proposals,
            "repurpose_proposals": repurpose_proposals,
            "leftovers": leftovers,
        }

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save_log(self, path: str = "data/processed/day_log.csv") -> None:
        from pathlib import Path

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(self.day_log).to_csv(path, index=False)
        logger.info("Day log saved to %s (%d rows)", path, len(self.day_log))
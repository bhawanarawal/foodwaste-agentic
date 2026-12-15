"""Autopilot — runs the full daily agentic cycle with no manual input.

The autopilot reads the real cafeteria sales history and, for every run:

1. **Plans** the next day: forecasts per-dish demand from the same weekday
   over the last few weeks, builds the prep list, and generates supplier
   orders (Demand Predictor + Kitchen Agent).
2. **Reconciles** the latest day with actual sales: works out what was
   prepared vs. actually sold, logs real leftovers, and proposes waste
   actions (discount / donation / repurpose).
3. **Acts** on its own: low-risk and (configurable) medium-risk actions are
   approved automatically by ``decide(..., "approved", "autopilot")``.
   High-risk actions are escalated to the manager.

Every run is recorded in the ``automation_runs`` table so the same day is
never reconciled twice. This is what makes the system feel agentic: it does
the routine thinking by itself and only interrupts a human for risky calls.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import yaml

from agents.kitchen_agent import KitchenAgent

logger = logging.getLogger(__name__)


class Autopilot:
    """Runs plan → reconcile → decide automatically from real data."""

    def __init__(
        self,
        config_path: str = "config.yaml",
        data_path: str = "data/raw/cafeteria_sales.csv",
        kitchen: KitchenAgent | None = None,
        db_path: str | None = None,
    ):
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)
        self.config_path = config_path
        self.data_path = data_path
        self.kitchen = kitchen or KitchenAgent(config_path)
        self.db_path = db_path or getattr(self.kitchen, "db_path", "data/processed/kitchen.db")

        auto = self.config.get("autopilot", {}) or {}
        self.enabled = bool(auto.get("enabled", True))
        self.lookback_weeks = int(auto.get("lookback_weeks", 4))
        self.backtest_days = int(auto.get("backtest_days", 14))
        self.auto_approve_medium = bool(auto.get("auto_approve_medium", True))
        self.auto_approve_high = bool(auto.get("auto_approve_high", False))

        self._df: pd.DataFrame | None = None
        self._init_runs_table()

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------
    def _init_runs_table(self) -> None:
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS automation_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_date TEXT,
                plan_date TEXT,
                reconciled_date TEXT,
                summary_json TEXT,
                created_at TEXT
            )
            """
        )
        conn.commit()
        conn.close()

    def _load(self) -> pd.DataFrame:
        if self._df is None:
            df = pd.read_csv(self.data_path, parse_dates=["date"])
            df["date"] = pd.to_datetime(df["date"])
            self._df = df.sort_values(["menu_item", "date"]).reset_index(drop=True)
        return self._df

    def latest_date(self) -> pd.Timestamp:
        """The most recent day that has real sales data."""
        return self._load()["date"].max()

    # ------------------------------------------------------------------
    # Forecasting (past-only, per dish)
    # ------------------------------------------------------------------
    def forecast_for(self, target_date: str | pd.Timestamp) -> pd.DataFrame:
        """Forecast each menu item's demand for ``target_date``.

        Uses the same weekday over the last ``lookback_weeks`` weeks, with a
        recent-mean fallback when history is thin. Only data *before* the
        target date is used, so this is always honest.
        """
        df = self._load()
        target = pd.Timestamp(target_date)
        hist = df[df["date"] < target]
        weekday = target.dayofweek

        rows: list[dict[str, Any]] = []
        for item in sorted(df["menu_item"].unique()):
            item_hist = hist[hist["menu_item"] == item]
            same_weekday = item_hist[item_hist["date"].dt.dayofweek == weekday].tail(
                self.lookback_weeks
            )
            if len(same_weekday) >= 2:
                value = float(same_weekday["plates_sold"].mean())
                method = f"same-weekday mean ({len(same_weekday)} weeks)"
            else:
                recent = item_hist.tail(14)
                value = float(recent["plates_sold"].mean()) if len(recent) else float(
                    df[df["menu_item"] == item]["plates_sold"].mean()
                )
                method = "recent 14-day mean"
            rows.append(
                {
                    "date": str(target.date()),
                    "menu_item": item,
                    "forecast": round(max(0.0, value), 1),
                    "method": method,
                }
            )
        return pd.DataFrame(rows)

    def backtest_confidence(self, end_date: str | pd.Timestamp) -> dict[str, Any]:
        """Estimate forecast quality by backtesting recent real days."""
        df = self._load()
        end = pd.Timestamp(end_date)
        past_days = list(pd.Series(df[df["date"] < end]["date"].unique()).sort_values().tail(self.backtest_days))

        abs_errors: list[float] = []
        actual_values: list[float] = []
        for day in past_days:
            fc = self.forecast_for(day).set_index("menu_item")["forecast"]
            actual = df[df["date"] == day].set_index("menu_item")["plates_sold"]
            common = fc.index.intersection(actual.index)
            for item in common:
                abs_errors.append(abs(float(fc[item]) - float(actual[item])))
                actual_values.append(float(actual[item]))

        if not abs_errors:
            return {"mae": 0.0, "mape": 0.0, "confidence": 100, "label": "No history"}

        mae = float(np.mean(abs_errors))
        mean_actual = float(np.mean(actual_values)) if actual_values else 0.0
        mape = float(
            np.mean(
                [abs(e) / a * 100 for e, a in zip(abs_errors, actual_values) if a > 0]
            )
        ) if actual_values else 0.0

        # Confidence is relative error: how close forecasts were to reality.
        rel = mae / mean_actual if mean_actual > 0 else 1.0
        score = int(max(0, min(100, round(100 * (1 - rel)))))
        if score >= 80:
            label = "High"
        elif score >= 60:
            label = "Moderate"
        else:
            label = "Low"
        return {
            "mae": round(mae, 1),
            "mape": round(mape, 1),
            "confidence": score,
            "label": label,
            "backtest_days": len(past_days),
        }

    # ------------------------------------------------------------------
    # Plan (next day)
    # ------------------------------------------------------------------
    def plan(self, target_date: str | pd.Timestamp) -> dict[str, Any]:
        """Build the forecast, prep list and supplier orders for a date."""
        forecast = self.forecast_for(target_date)
        buffer_pct = float(self.config.get("safety_buffer_pct", 0.10))
        prep_list = self.kitchen.generate_prep_list(forecast, None, buffer_pct)

        recipes = {m["name"]: m.get("ingredients", {}) for m in self.config.get("menu_items", [])}
        current_stock = self.kitchen.get_inventory()
        orders = self.kitchen.generate_orders(
            prep_list, recipes, current_stock, self.config.get("suppliers", [])
        )

        covers = int(round(float(forecast["forecast"].sum())))
        total = float(forecast["forecast"].sum()) or 1.0
        menu_mix = {
            row["menu_item"]: round(float(row["forecast"]) / total * 100)
            for _, row in forecast.iterrows()
        }
        # Re-normalise the rounded mix so it sums to exactly 100.
        diff = 100 - sum(menu_mix.values())
        if menu_mix and diff != 0:
            top = max(menu_mix, key=menu_mix.get)
            menu_mix[top] += diff

        return {
            "date": str(pd.Timestamp(target_date).date()),
            "forecast": forecast,
            "prep_list": prep_list,
            "orders": orders,
            "covers": covers,
            "menu_mix": menu_mix,
        }

    # ------------------------------------------------------------------
    # Reconcile (latest day with real actuals)
    # ------------------------------------------------------------------
    def reconcile(self, date: str | pd.Timestamp, persist: bool = True) -> dict[str, Any]:
        """Compare prepared vs. actually sold for a real day and act on waste."""
        df = self._load()
        day = pd.Timestamp(date)
        actual = df[df["date"] == day].set_index("menu_item")["plates_sold"]

        plan = self.plan(day)
        prep_list = plan["prep_list"]

        leftovers: dict[str, dict[str, Any]] = {}
        for _, row in prep_list.iterrows():
            item = row["menu_item"]
            prepared = float(row["prep_qty"])
            sold = float(actual.get(item, row["forecast_plates"]))
            waste = max(0.0, prepared - sold)
            if waste >= 1:
                unit_cost = float(self.config.get("impact", {}).get("avg_meal_cost_gbp", 1.0))
                leftovers[item] = {
                    "prepared": round(prepared, 1),
                    "actual": round(sold, 1),
                    "waste": round(waste, 1),
                    "waste_gbp": round(waste * unit_cost, 2),
                    "reason": "Prepared more than sold",
                }

        if persist and leftovers:
            self.kitchen.log_leftovers(str(day.date()), leftovers)

        proposals: list[dict[str, Any]] = []
        if leftovers:
            proposals += self.kitchen.propose_donation(leftovers)
            proposals += self.kitchen.suggest_repurpose(leftovers)
            surplus = [
                {
                    "ingredient": item,
                    "stock_kg": q["prepared"],
                    "needed_kg": q["actual"],
                    "excess_kg": q["waste"],
                    "hour": 15,
                }
                for item, q in leftovers.items()
            ]
            proposals += self.kitchen.propose_discounts(surplus)

        approved: list[dict[str, Any]] = []
        escalated: list[dict[str, Any]] = []
        for proposal in proposals:
            tier = proposal.get("tier") or self.kitchen.classify_risk(
                proposal.get("action_type", "unknown")
            )
            auto = (
                tier == "low"
                or (tier == "medium" and self.auto_approve_medium)
                or (tier == "high" and self.auto_approve_high)
            )
            if auto:
                if persist:
                    self.kitchen.decide(proposal, "approved", "autopilot", date=str(day.date()))
                approved.append(self._slim(proposal))
            else:
                escalated.append(self._slim(proposal))

        total_waste = round(sum(q["waste"] for q in leftovers.values()), 1)
        total_gbp = round(sum(q["waste_gbp"] for q in leftovers.values()), 2)
        return {
            "date": str(day.date()),
            "leftovers": leftovers,
            "proposals": [self._slim(p) for p in proposals],
            "approved": approved,
            "escalated": escalated,
            "waste_portions": total_waste,
            "waste_gbp": total_gbp,
        }

    @staticmethod
    def _slim(proposal: dict[str, Any]) -> dict[str, Any]:
        """Keep only JSON-friendly, displayable fields of a proposal."""
        keep = (
            "action_type",
            "ingredient",
            "portions",
            "excess_kg",
            "proposed_discount_pct",
            "recipient",
            "pickup_time",
            "suggested_dish",
            "tier",
            "reason",
        )
        return {k: proposal.get(k) for k in keep if k in proposal}

    # ------------------------------------------------------------------
    # Full autonomous run
    # ------------------------------------------------------------------
    def _already_ran(self, reconciled_date: str) -> dict[str, Any] | None:
        conn = sqlite3.connect(self.db_path)
        row = conn.execute(
            "SELECT summary_json FROM automation_runs WHERE reconciled_date = ? ORDER BY id DESC LIMIT 1",
            (reconciled_date,),
        ).fetchone()
        conn.close()
        if row and row[0]:
            try:
                return json.loads(row[0])
            except json.JSONDecodeError:
                return None
        return None

    def _save_run(self, summary: dict[str, Any]) -> None:
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            "INSERT INTO automation_runs (run_date, plan_date, reconciled_date, summary_json, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                summary.get("plan_date"),
                summary.get("reconcile_date"),
                json.dumps(summary, default=str),
                datetime.now().isoformat(),
            ),
        )
        conn.commit()
        conn.close()

    def _reset_day(self, reconcile_date: str) -> None:
        """Remove this autopilot's own output for a day before a forced re-run."""
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            "DELETE FROM waste_log WHERE date = ? AND reason = 'Prepared more than sold'",
            (reconcile_date,),
        )
        conn.execute(
            "DELETE FROM waste_actions WHERE date = ? AND decided_by = 'autopilot'",
            (reconcile_date,),
        )
        conn.execute(
            "DELETE FROM automation_runs WHERE reconciled_date = ?",
            (reconcile_date,),
        )
        conn.commit()
        conn.close()

    def run(self, force: bool = False) -> dict[str, Any]:
        """Plan tomorrow, reconcile the latest real day, decide automatically."""
        latest = self.latest_date()
        reconcile_date = str(latest.date())
        plan_date = str((latest + timedelta(days=1)).date())

        plan = self.plan(plan_date)
        cached = None if force else self._already_ran(reconcile_date)
        if force:
            self._reset_day(reconcile_date)

        if cached is None:
            rec = self.reconcile(reconcile_date, persist=True)
            confidence = self.backtest_confidence(reconcile_date)
            summary = {
                "plan_date": plan_date,
                "reconcile_date": reconcile_date,
                "covers": plan["covers"],
                "menu_mix": plan["menu_mix"],
                "confidence": confidence,
                "leftovers": rec["leftovers"],
                "waste_portions": rec["waste_portions"],
                "waste_gbp": rec["waste_gbp"],
                "approved": rec["approved"],
                "escalated": rec["escalated"],
                "already_ran": False,
                "ran_at": datetime.now().strftime("%H:%M"),
            }
            self._save_run(summary)
        else:
            rec = self.reconcile(reconcile_date, persist=False)
            summary = dict(cached)
            summary["already_ran"] = True
            # Refresh the human-facing leftovers so figures stay accurate.
            summary["leftovers"] = rec["leftovers"]
            summary["waste_portions"] = rec["waste_portions"]
            summary["waste_gbp"] = rec["waste_gbp"]

        summary["forecast"] = plan["forecast"]
        summary["prep_list"] = plan["prep_list"]
        summary["orders"] = plan["orders"]
        return summary

    # ------------------------------------------------------------------
    # Reporting helpers used by the dashboard
    # ------------------------------------------------------------------
    def status_line(self, summary: dict[str, Any]) -> str:
        """One-line description of what the autopilot just did."""
        n_approved = len(summary.get("approved", []))
        n_escalated = len(summary.get("escalated", []))
        conf = summary.get("confidence", {})
        return (
            f"Autopilot planned **{summary['plan_date']}** ({summary['covers']} covers, "
            f"forecast confidence {conf.get('label', 'n/a')}) and reconciled **"
            f"{summary['reconcile_date']}** — logged {summary['waste_portions']:.0f} leftover "
            f"portions (£{summary['waste_gbp']:.0f}), auto-approved {n_approved} action(s), "
            f"escalated {n_escalated} high-risk decision(s)."
        )

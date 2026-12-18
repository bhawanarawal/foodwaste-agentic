"""Kitchen Agent — prep lists, supplier orders, inventory, alerts, approvals."""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import yaml

logger = logging.getLogger(__name__)


class KitchenAgent:
    """Generates prep list, supplier orders, manages SQLite inventory,
    raises alerts, and runs the manager approval queue."""

    def __init__(
        self,
        config_path: str = "config.yaml",
        db_path: str = "data/processed/kitchen.db",
        llm_client=None,
    ):
        self.config_path = config_path
        self.db_path = db_path
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)
        self.alerts: list[str] = []
        self.approval_log: list[dict[str, Any]] = []
        self.llm_client = llm_client
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_waste_tables(self) -> None:
        """Apply additive schema migrations (safe to run on existing databases)."""
        conn = sqlite3.connect(self.db_path)
        existing = {row[1] for row in conn.execute("PRAGMA table_info(waste_actions)").fetchall()}
        if "tier" not in existing:
            conn.execute("ALTER TABLE waste_actions ADD COLUMN tier TEXT")
            conn.commit()

        # Inventory date tracking migration
        inv_cols = {row[1] for row in conn.execute("PRAGMA table_info(inventory)").fetchall()}
        if "date_added" not in inv_cols:
            conn.execute("ALTER TABLE inventory ADD COLUMN date_added TEXT")
            conn.execute("UPDATE inventory SET date_added = last_updated WHERE date_added IS NULL")
            conn.commit()
        conn.close()

    # ------------------------------------------------------------------
    # Database
    # ------------------------------------------------------------------
    def _init_db(self) -> None:
        conn = sqlite3.connect(self.db_path)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS inventory (
                ingredient TEXT PRIMARY KEY,
                current_stock_kg REAL DEFAULT 0,
                last_updated TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS approvals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT,
                order_id TEXT,
                ingredient TEXT,
                amount REAL,
                decision TEXT,
                decided_by TEXT,
                decided_at TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS day_log (
                date TEXT,
                strategy TEXT,
                waste_portions REAL,
                waste_gbp REAL,
                stockout_days INTEGER,
                cost_gbp REAL,
                approvals INTEGER,
                forecast_mae REAL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS waste_log (
                date TEXT,
                menu_item TEXT,
                prepared_portions REAL,
                actual_portions REAL,
                waste_portions REAL,
                waste_gbp REAL,
                reason TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS waste_actions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT,
                action_type TEXT,       -- discount / donate / repurpose
                ingredient TEXT,
                portions REAL,
                qty_kg REAL,
                discount_pct REAL,
                recipient TEXT,
                reason TEXT,
                tier TEXT,              -- low / medium / high autonomy
                decision TEXT,          -- approved / rejected / pending
                decided_by TEXT,
                decided_at TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS preorders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT,
                student TEXT,
                menu_item TEXT,
                created_at TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS student_points (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student TEXT,
                points INTEGER,
                reason TEXT,
                created_at TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS menu_votes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT,
                student TEXT,
                option TEXT,
                created_at TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS notifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                channel TEXT,
                message TEXT,
                status TEXT,
                created_at TEXT
            )
        """)
        conn.commit()
        conn.close()
        self._init_waste_tables()

    def get_inventory(self) -> dict[str, float]:
        conn = sqlite3.connect(self.db_path)
        cur = conn.execute("SELECT ingredient, current_stock_kg FROM inventory")
        rows = {r[0]: r[1] for r in cur.fetchall()}
        conn.close()
        return rows

    def get_inventory_detailed(self) -> dict[str, dict]:
        """Return inventory with stock and date_added for real expiry tracking."""
        conn = sqlite3.connect(self.db_path)
        cur = conn.execute("SELECT ingredient, current_stock_kg, date_added FROM inventory")
        rows = {}
        for r in cur.fetchall():
            rows[r[0]] = {
                "stock": r[1],
                "date_added": r[2] if r[2] else datetime.now().strftime("%Y-%m-%d"),
            }
        conn.close()
        return rows

    def set_inventory(self, ingredient: str, qty_kg: float, date_added: str | None = None) -> None:
        today = datetime.now().strftime("%Y-%m-%d")
        if date_added is None:
            date_added = today
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            """
            INSERT INTO inventory (ingredient, current_stock_kg, last_updated, date_added)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(ingredient) DO UPDATE SET
                current_stock_kg = ?,
                last_updated = ?,
                date_added = ?
            """,
            (
                ingredient,
                qty_kg,
                today,
                date_added,
                qty_kg,
                today,
                date_added,
            ),
        )
        conn.commit()
        conn.close()

    def update_inventory(self, ingredient: str, delta_kg: float) -> None:
        """Deduct use (negative) or add deliveries (positive)."""
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            """
            INSERT INTO inventory (ingredient, current_stock_kg, last_updated)
            VALUES (?, ?, ?)
            ON CONFLICT(ingredient) DO UPDATE SET
                current_stock_kg = current_stock_kg + ?,
                last_updated = ?
            """,
            (ingredient, delta_kg, datetime.now().isoformat(), delta_kg, datetime.now().isoformat()),
        )
        conn.commit()
        conn.close()

    # ------------------------------------------------------------------
    # Prep list
    # ------------------------------------------------------------------
    def generate_prep_list(
        self,
        forecast_df: pd.DataFrame,
        menu_mix: dict[str, float] | None = None,
        safety_buffer_pct: float = 0.10,
    ) -> pd.DataFrame:
        """prep qty = forecast × (1 + safety_buffer).

        forecast_df already has one row per menu item with its forecast.
        menu_mix is kept for API compatibility when a total forecast needs
        splitting across items.
        """
        prep_rows = []
        for _, row in forecast_df.iterrows():
            date = row["date"]
            item = row.get("menu_item", "default")
            forecast = row.get("forecast", row.get("plates_sold", 0))

            # If menu_mix is provided and forecast is a total, split by share.
            # Otherwise forecast is already per-item, so use it directly.
            if menu_mix and item in menu_mix and len(forecast_df) == 1:
                qty = forecast * menu_mix[item] * (1 + safety_buffer_pct)
            else:
                qty = forecast * (1 + safety_buffer_pct)

            prep_rows.append(
                {
                    "date": date,
                    "menu_item": item,
                    "forecast_plates": round(forecast, 1),
                    "prep_qty": round(qty, 1),
                    "safety_buffer_pct": safety_buffer_pct,
                }
            )
        return pd.DataFrame(prep_rows)

    # ------------------------------------------------------------------
    # Supplier orders
    # ------------------------------------------------------------------
    def generate_orders(
        self,
        prep_list: pd.DataFrame,
        recipes: dict[str, dict[str, float]],
        current_stock: dict[str, float],
        suppliers: list[dict[str, Any]],
    ) -> pd.DataFrame:
        """ingredient needs = prep × recipe; order = needs over lead time − stock,
        rounded up to MOQ; flag if over budget threshold."""
        supplier_map = {s["ingredient"]: s for s in suppliers}
        order_rows = []

        for _, row in prep_list.iterrows():
            item = row["menu_item"]
            prep_qty = row["prep_qty"]
            item_recipes = recipes.get(item, {})

            for ingredient, per_portion in item_recipes.items():
                need_kg = prep_qty * per_portion
                have_kg = current_stock.get(ingredient, 0.0)
                order_qty = max(0.0, need_kg - have_kg)

                if order_qty <= 0:
                    continue

                supp = supplier_map.get(ingredient, {})
                lead_time = supp.get("lead_time_days", 1)
                min_order = supp.get("min_order_kg", 0)
                unit_cost = supp.get("unit_cost_per_kg", 0)

                # Round up to minimum order
                if min_order > 0 and order_qty < min_order:
                    order_qty = min_order

                total_cost = order_qty * unit_cost
                threshold = self.config.get("manager_approval_threshold_gbp", 300)
                needs_approval = total_cost > threshold

                order_rows.append(
                    {
                        "date": row["date"],
                        "menu_item": item,
                        "ingredient": ingredient,
                        "need_kg": round(need_kg, 2),
                        "stock_kg": round(have_kg, 2),
                        "order_qty_kg": round(order_qty, 2),
                        "lead_time_days": lead_time,
                        "unit_cost_gbp": unit_cost,
                        "total_cost_gbp": round(total_cost, 2),
                        "needs_approval": needs_approval,
                    }
                )

        return pd.DataFrame(order_rows)

    # ------------------------------------------------------------------
    # Alerts
    # ------------------------------------------------------------------
    def raise_alerts(
        self,
        inventory: dict[str, float],
        shelf_life: dict[str, int],
        days_until_expiry: dict[str, int] | None = None,
    ) -> list[str]:
        """Overstock, likely shortage, expiring within 2 days."""
        self.alerts = []
        days_until_expiry = days_until_expiry or {}

        for ingredient, stock in inventory.items():
            if stock < 1.0:
                self.alerts.append(f"LOW STOCK: {ingredient} ({stock:.1f} kg remaining)")
            if stock > 50.0:
                self.alerts.append(f"OVERSTOCK: {ingredient} ({stock:.1f} kg on hand)")
            shelf = shelf_life.get(ingredient)
            days_left = days_until_expiry.get(ingredient)
            if shelf is not None and days_left is not None and days_left <= 2:
                self.alerts.append(
                    f"EXPIRING SOON: {ingredient} expires in {days_left} day(s) (shelf life {shelf} days)"
                )

        if self.alerts:
            logger.warning("Kitchen alerts: %s", "; ".join(self.alerts))
        return self.alerts

    # ------------------------------------------------------------------
    # LLM explanation
    # ------------------------------------------------------------------
    def explain_order(
        self,
        ingredient: str,
        order_qty_kg: float,
        total_cost_gbp: float,
        needs_approval: bool,
        llm_client=None,
    ) -> str:
        """Return a plain-language LLM explanation of a supplier order."""
        client = llm_client or self.llm_client
        threshold = self.config.get("manager_approval_threshold_gbp", 300)
        if not client or not client.enabled:
            status = "NEEDS MANAGER APPROVAL" if needs_approval else "auto-approved"
            return (
                f"Order {order_qty_kg:.1f} kg of {ingredient} (£{total_cost_gbp:.2f}) — "
                f"{status} (threshold £{threshold})."
            )

        prompt = (
            "You are a kitchen purchasing assistant. Explain this supplier order "
            "in plain language for a kitchen manager. Keep it short (2 sentences), "
            "practical, and actionable.\n\n"
            f"Ingredient: {ingredient}\n"
            f"Order quantity: {order_qty_kg:.1f} kg\n"
            f"Total cost: £{total_cost_gbp:.2f}\n"
            f"Needs manager approval: {needs_approval} (threshold £{threshold})"
        )
        return client.generate(prompt)

    def explain_alerts(self, llm_client=None) -> str:
        """Return a plain-language LLM explanation of all current kitchen alerts."""
        client = llm_client or self.llm_client
        if not self.alerts:
            return "No kitchen alerts — stock and expiry levels are healthy."

        alerts_text = "; ".join(self.alerts)
        if client and client.enabled:
            prompt = (
                "You are a kitchen operations assistant. Explain these kitchen "
                "alerts in plain language for a kitchen manager. Keep it short "
                "(2-3 sentences), practical, and actionable.\n\n"
                f"Alerts: {alerts_text}"
            )
            return client.generate(prompt)

        return f"Kitchen alerts: {alerts_text}. Review flagged items before service."

    # ------------------------------------------------------------------
    # Approval queue
    # ------------------------------------------------------------------
    def approval_queue(
        self,
        order: dict[str, Any],
        decision: str,
        decided_by: str = "manager",
    ) -> dict[str, Any]:
        """Approve / Edit / Reject, logging who and when."""
        entry = {
            "date": datetime.now().strftime("%Y-%m-%d"),
            "time": datetime.now().strftime("%H:%M:%S"),
            "order_id": order.get("order_id", "ORD-UNKNOWN"),
            "ingredient": order.get("ingredient", "unknown"),
            "amount": order.get("amount", order.get("total_cost_gbp", 0)),
            "decision": decision,
            "decided_by": decided_by,
            "decided_at": datetime.now().isoformat(),
        }
        self.approval_log.append(entry)

        conn = sqlite3.connect(self.db_path)
        conn.execute(
            """
            INSERT INTO approvals
            (date, order_id, ingredient, amount, decision, decided_by, decided_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                entry["date"],
                entry["order_id"],
                entry["ingredient"],
                entry["amount"],
                entry["decision"],
                entry["decided_by"],
                entry["decided_at"],
            ),
        )
        conn.commit()
        conn.close()

        logger.info("Approval %s: %s by %s", decision, entry["order_id"], decided_by)
        return entry

    def log_day(
        self,
        date: str,
        strategy: str,
        waste_portions: float,
        waste_gbp: float,
        stockout_days: int,
        cost_gbp: float,
        approvals: int,
        forecast_mae: float,
    ) -> None:
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            """
            INSERT INTO day_log
            (date, strategy, waste_portions, waste_gbp, stockout_days, cost_gbp, approvals, forecast_mae)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (date, strategy, waste_portions, waste_gbp, stockout_days, cost_gbp, approvals, forecast_mae),
        )
        conn.commit()
        conn.close()

    # ------------------------------------------------------------------
    # Waste Monitoring & Action (extended role of Kitchen Agent)
    # ------------------------------------------------------------------
    def classify_risk(self, action_type: str, params: dict[str, Any] | None = None) -> str:
        """Classify an action into an autonomy tier: low / medium / high.

        low    -> auto-act (no approval)
        medium -> one-tap approval
        high   -> manager decides
        """
        autonomy = self.config.get("autonomy", {})
        params = params or {}

        if action_type in ("log_waste", "notify_students", "update_prep_list"):
            return "low"
        if action_type == "discount":
            limit = autonomy.get("medium_risk", {}).get("discount_pct", 30)
            pct = params.get("discount_pct", 0)
            return "medium" if pct <= limit else "high"
        if action_type == "repurpose":
            return "medium"
        if action_type == "donate":
            # Contacting an NGO is high risk by default.
            return "high"
        if action_type == "quantity_change":
            limit = autonomy.get("medium_risk", {}).get("qty_change_pct", 15)
            pct = abs(params.get("qty_change_pct", 0))
            return "medium" if pct <= limit else "high"
        if action_type in ("menu_change", "large_order"):
            return "high"
        return "medium"

    def log_leftovers(self, date: str, leftovers: dict[str, float]) -> None:
        """Record live leftover levels for the day."""
        conn = sqlite3.connect(self.db_path)
        for item, qty in leftovers.items():
            conn.execute(
                """
                INSERT INTO waste_log
                (date, menu_item, prepared_portions, actual_portions, waste_portions, waste_gbp, reason)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    date,
                    item,
                    qty.get("prepared", 0),
                    qty.get("actual", 0),
                    qty.get("waste", 0),
                    qty.get("waste_gbp", 0.0),
                    qty.get("reason", ""),
                ),
            )
        conn.commit()
        conn.close()
        logger.info("Leftovers logged for %s: %s", date, leftovers)

    def compute_waste(self, prepared: float, actual: float, unit_cost_gbp: float = 0.0) -> dict[str, float]:
        """Compute waste from prepared vs actual demand."""
        waste_portions = max(0.0, prepared - actual)
        waste_gbp = waste_portions * unit_cost_gbp
        return {
            "prepared": round(prepared, 2),
            "actual": round(actual, 2),
            "waste_portions": round(waste_portions, 2),
            "waste_gbp": round(waste_gbp, 2),
        }

    def detect_surplus(self, inventory: dict[str, float], demand: dict[str, float], hour: int) -> list[dict[str, Any]]:
        """Detect ingredients with surplus stock relative to remaining demand."""
        surplus = []
        waste_cfg = self.config.get("waste_action", {})
        start_hour = waste_cfg.get("discount_start_hour", 14)
        if hour < start_hour:
            return surplus
        for ingredient, stock_kg in inventory.items():
            needed_kg = demand.get(ingredient, 0.0)
            excess_kg = stock_kg - needed_kg
            if excess_kg > 0:
                surplus.append({
                    "ingredient": ingredient,
                    "stock_kg": round(stock_kg, 2),
                    "needed_kg": round(needed_kg, 2),
                    "excess_kg": round(excess_kg, 2),
                    "hour": hour,
                })
        return surplus

    def propose_discounts(self, surplus: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Propose last-hour discounts for surplus items."""
        waste_cfg = self.config.get("waste_action", {})
        max_auto_pct = waste_cfg.get("max_auto_discount_pct", 30)
        steps = waste_cfg.get("discount_steps", [10, 20, 30])
        proposals = []
        for item in surplus:
            excess = item["excess_kg"]
            if excess <= 0:
                continue
            discount_pct = min(max_auto_pct, steps[-1] if steps else max_auto_pct)
            proposals.append({
                "action_type": "discount",
                "ingredient": item["ingredient"],
                "excess_kg": item["excess_kg"],
                "proposed_discount_pct": discount_pct,
                "tier": self.classify_risk("discount", {"discount_pct": discount_pct}),
                "reason": f"Surplus {item['excess_kg']:.1f} kg of {item['ingredient']} at hour {item['hour']}; suggest {discount_pct}% off to clear before close.",
                "decision": "pending",
            })
        return proposals

    def propose_donation(self, leftovers: dict[str, float]) -> list[dict[str, Any]]:
        """Propose donation of leftovers to NGOs/food banks."""
        waste_cfg = self.config.get("waste_action", {})
        min_portions = waste_cfg.get("donation_min_portions", 10)
        ngo_contacts = waste_cfg.get("ngo_contacts", [])
        proposals = []
        for item, qty in leftovers.items():
            portions = qty.get("waste", 0)
            if portions >= min_portions and ngo_contacts:
                proposals.append({
                    "action_type": "donate",
                    "ingredient": item,
                    "portions": portions,
                    "recipient": ngo_contacts[0]["name"],
                    "pickup_time": ngo_contacts[0].get("pickup_time", "17:30"),
                    "tier": self.classify_risk("donate"),
                    "reason": f"{portions:.0f} portions of {item} will go to waste; suggest donation to {ngo_contacts[0]['name']}.",
                    "decision": "pending",
                })
        return proposals

    def suggest_repurpose(self, leftovers: dict[str, float]) -> list[dict[str, Any]]:
        """Suggest repurposing leftovers into next-day dishes."""
        waste_cfg = self.config.get("waste_action", {})
        repurpose_map = waste_cfg.get("repurpose_map", {})
        proposals = []
        for item, qty in leftovers.items():
            ingredient = item.lower()
            # Match on the ingredient stem so "Chicken Curry" hits "chicken".
            match = next(
                (
                    dish
                    for key, dish in repurpose_map.items()
                    if key.lower().rstrip("s") and key.lower().rstrip("s") in ingredient
                ),
                None,
            )
            if match and match.lower() != item.lower() and qty.get("waste", 0) > 0:
                proposals.append({
                    "action_type": "repurpose",
                    "ingredient": item,
                    "portions": qty.get("waste", 0),
                    "suggested_dish": match,
                    "tier": self.classify_risk("repurpose"),
                    "reason": f"{qty.get('waste', 0):.0f} portions of {item} leftover; repurpose as {match} tomorrow.",
                    "decision": "pending",
                })
        return proposals

    def decide(
        self,
        proposal: dict[str, Any],
        decision: str,
        decided_by: str = "manager",
        date: str | None = None,
    ) -> dict[str, Any]:
        """Approve / Reject / Edit a waste action proposal. High-risk needs manager.

        ``date`` defaults to today but can be set to the logical day being
        reconciled (e.g. the autopilot processing yesterday's real sales).
        """
        action_date = date or datetime.now().strftime("%Y-%m-%d")
        entry = {
            "date": action_date,
            "time": datetime.now().strftime("%H:%M:%S"),
            "action_type": proposal.get("action_type", "unknown"),
            "ingredient": proposal.get("ingredient", "unknown"),
            "portions": proposal.get("portions", proposal.get("excess_kg", 0)),
            "qty_kg": proposal.get("excess_kg", proposal.get("portions", 0)),
            "discount_pct": proposal.get("proposed_discount_pct", 0),
            "recipient": proposal.get("recipient", ""),
            "reason": proposal.get("reason", ""),
            "tier": proposal.get("tier") or self.classify_risk(proposal.get("action_type", "unknown")),
            "decision": decision,
            "decided_by": decided_by,
            "decided_at": datetime.now().isoformat(),
        }
        self.approval_log.append(entry)

        conn = sqlite3.connect(self.db_path)
        conn.execute(
            """
            INSERT INTO waste_actions
            (date, action_type, ingredient, portions, qty_kg, discount_pct, recipient, reason, tier, decision, decided_by, decided_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                entry["date"],
                entry["action_type"],
                entry["ingredient"],
                entry["portions"],
                entry["qty_kg"],
                entry["discount_pct"],
                entry["recipient"],
                entry["reason"],
                entry["tier"],
                entry["decision"],
                entry["decided_by"],
                entry["decided_at"],
            ),
        )
        conn.commit()
        conn.close()

        logger.info("Waste action %s: %s %s by %s", decision, entry["action_type"], entry["ingredient"], decided_by)

        # Push a notification when an action is approved (in-app + optional channels).
        if decision == "approved":
            if entry["action_type"] == "discount":
                message = f"Flash deal: {entry['ingredient']} {entry['discount_pct']}% off right now."
            elif entry["action_type"] == "donate":
                message = (
                    f"Donation approved: {entry['portions']:.0f} portions of "
                    f"{entry['ingredient']} to {entry['recipient']}."
                )
            elif entry["action_type"] == "repurpose":
                message = f"Repurpose approved: {entry['ingredient']} becomes tomorrow's special."
            else:
                message = f"Action approved: {entry['action_type']} {entry['ingredient']}."
            self.notify(message)

        return entry

    # ------------------------------------------------------------------
    # Notifications
    # ------------------------------------------------------------------
    def notify(self, message: str, channel: str = "in-app") -> dict[str, Any]:
        """Record a notification and push it to extra channels when configured.

        In-app notifications are always stored in SQLite. If a Telegram bot
        token/chat id or a generic webhook URL is configured, the same message
        is also sent there. Failures never raise — they are stored as status.
        """
        cfg = self.config.get("notifications", {})
        status = "stored"

        try:
            if channel == "telegram" or cfg.get("telegram_bot_token"):
                token = cfg.get("telegram_bot_token")
                chat_id = cfg.get("telegram_chat_id")
                if token and chat_id:
                    resp = requests.post(
                        f"https://api.telegram.org/bot{token}/sendMessage",
                        json={"chat_id": chat_id, "text": message},
                        timeout=10,
                    )
                    status = "sent" if resp.ok else f"error:{resp.status_code}"
            elif cfg.get("webhook_url"):
                resp = requests.post(cfg["webhook_url"], json={"text": message}, timeout=10)
                status = "sent" if resp.ok else f"error:{resp.status_code}"
        except Exception as exc:  # never break the kitchen flow for a notification
            logger.warning("Notification push failed: %s", exc)
            status = f"error:{exc}"

        conn = sqlite3.connect(self.db_path)
        conn.execute(
            "INSERT INTO notifications (channel, message, status, created_at) VALUES (?, ?, ?, ?)",
            (channel, message, status, datetime.now().isoformat()),
        )
        conn.commit()
        conn.close()
        logger.info("Notification [%s/%s]: %s", channel, status, message)
        return {"channel": channel, "message": message, "status": status}

    def get_notifications(self, limit: int = 10) -> list[dict[str, Any]]:
        """Return the most recent notifications, newest first."""
        conn = sqlite3.connect(self.db_path)
        rows = conn.execute(
            "SELECT channel, message, status, created_at FROM notifications "
            "ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        conn.close()
        return [
            {"channel": r[0], "message": r[1], "status": r[2], "created_at": r[3]}
            for r in rows
        ]

    def explain_decision(self, proposal: dict[str, Any]) -> str:
        """Return a plain-language explanation of a waste action proposal."""
        if proposal.get("action_type") == "discount":
            return (
                f"Surplus {proposal.get('excess_kg', proposal.get('portions', 0)):.1f} kg of "
                f"{proposal.get('ingredient', 'item')} detected. "
                f"Suggest {proposal.get('proposed_discount_pct', 0)}% off to clear before close. "
                f"{proposal.get('reason', '')}"
            )
        if proposal.get("action_type") == "donate":
            return (
                f"{proposal.get('portions', 0):.0f} portions of {proposal.get('ingredient', 'item')} "
                f"will go to waste. Suggest donation to {proposal.get('recipient', 'a food bank')} "
                f"at {proposal.get('pickup_time', 'end of service')}."
            )
        if proposal.get("action_type") == "repurpose":
            return (
                f"{proposal.get('portions', 0):.0f} portions of {proposal.get('ingredient', 'item')} "
                f"leftover. Suggest repurposing as {proposal.get('suggested_dish', 'another dish')} tomorrow."
            )
        return proposal.get("reason", "Waste action proposal.")

    def feedback_payload(self) -> dict[str, Any]:
        """Return waste data to feed back to Forecasting and Planning agents."""
        conn = sqlite3.connect(self.db_path)
        waste_rows = conn.execute(
            "SELECT date, menu_item, prepared_portions, actual_portions, waste_portions FROM waste_log"
        ).fetchall()
        action_rows = conn.execute(
            "SELECT date, action_type, ingredient, decision FROM waste_actions"
        ).fetchall()
        conn.close()

        return {
            "waste_log": [
                {
                    "date": r[0],
                    "menu_item": r[1],
                    "prepared_portions": r[2],
                    "actual_portions": r[3],
                    "waste_portions": r[4],
                }
                for r in waste_rows
            ],
            "waste_actions": [
                {
                    "date": r[0],
                    "action_type": r[1],
                    "ingredient": r[2],
                    "decision": r[3],
                }
                for r in action_rows
            ],
        }

    # ------------------------------------------------------------------
    # Impact metrics & decision log
    # ------------------------------------------------------------------
    def impact_summary(self) -> dict[str, float]:
        """Aggregate waste + approved actions into impact metrics.

        "Rescued" food = approved donations, discounts and repurposing. This is
        food that would otherwise have been thrown away, converted into kg, £
        and CO2 avoided using the configurable `impact` block.
        """
        impact_cfg = self.config.get("impact", {})
        co2_per_kg = float(impact_cfg.get("co2_kg_per_kg_food", 2.5))
        gbp_per_kg = float(impact_cfg.get("gbp_per_kg_food", 3.0))
        kg_per_portion = float(impact_cfg.get("kg_per_portion", 0.4))

        conn = sqlite3.connect(self.db_path)
        waste_portions = conn.execute(
            "SELECT COALESCE(SUM(waste_portions), 0) FROM waste_log"
        ).fetchone()[0]
        waste_gbp = conn.execute(
            "SELECT COALESCE(SUM(waste_gbp), 0) FROM waste_log"
        ).fetchone()[0]
        donate_portions = conn.execute(
            "SELECT COALESCE(SUM(portions), 0) FROM waste_actions "
            "WHERE action_type = 'donate' AND decision = 'approved'"
        ).fetchone()[0]
        discount_kg = conn.execute(
            "SELECT COALESCE(SUM(qty_kg), 0) FROM waste_actions "
            "WHERE action_type = 'discount' AND decision = 'approved'"
        ).fetchone()[0]
        repurpose_portions = conn.execute(
            "SELECT COALESCE(SUM(portions), 0) FROM waste_actions "
            "WHERE action_type = 'repurpose' AND decision = 'approved'"
        ).fetchone()[0]
        conn.close()

        rescued_portions_count = float(donate_portions + repurpose_portions)
        rescued_kg = rescued_portions_count * kg_per_portion + float(discount_kg)
        return {
            "waste_logged_portions": round(float(waste_portions), 1),
            "waste_logged_gbp": round(float(waste_gbp), 2),
            "rescued_portions": round(rescued_portions_count, 1),
            "meals_donated": round(float(donate_portions), 1),
            "kg_saved": round(rescued_kg, 1),
            "gbp_saved": round(rescued_kg * gbp_per_kg, 2),
            "co2_saved_kg": round(rescued_kg * co2_per_kg, 1),
        }

    def decision_log(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return recent decisions (waste actions + order approvals) with reasons."""
        conn = sqlite3.connect(self.db_path)
        waste_rows = conn.execute(
            "SELECT date, action_type, ingredient, decision, reason, tier, decided_by, decided_at "
            "FROM waste_actions ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        order_rows = conn.execute(
            "SELECT date, 'order' AS action_type, ingredient, decision, '' AS reason, '' AS tier, decided_by, decided_at "
            "FROM approvals ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        conn.close()

        rows = [
            {
                "date": r[0],
                "agent": "Kitchen Agent",
                "action": r[1],
                "item": r[2],
                "decision": r[3],
                "tier": r[5] or "medium",
                "reason": r[4] or "",
                "decided_by": r[6] or "",
                "decided_at": r[7] or "",
            }
            for r in (waste_rows + order_rows)
        ]
        rows.sort(key=lambda x: x.get("decided_at") or "", reverse=True)
        return rows[:limit]

    def data_context(self, days: int = 7) -> str:
        """Return a compact, factual snapshot of the database for the chat assistant.

        The assistant should answer questions like "how much did we waste last
        week?" from real numbers, so we expose a short text summary rather than
        relying on the LLM's general knowledge.
        """
        conn = sqlite3.connect(self.db_path)
        max_date = conn.execute("SELECT MAX(date) FROM waste_log").fetchone()[0]
        lines: list[str] = []

        if max_date:
            start = (pd.Timestamp(max_date) - pd.Timedelta(days=days - 1)).strftime("%Y-%m-%d")
            waste = conn.execute(
                "SELECT menu_item, COALESCE(SUM(waste_portions), 0), COALESCE(SUM(waste_gbp), 0) "
                "FROM waste_log WHERE date >= ? GROUP BY menu_item "
                "ORDER BY SUM(waste_portions) DESC",
                (start,),
            ).fetchall()
            total_p = sum(r[1] for r in waste)
            total_g = sum(r[2] for r in waste)
            lines.append(
                f"Waste recorded for the {days} days ending {max_date}: "
                f"{total_p:.0f} portions (about £{total_g:.0f})."
            )
            for item, portions, gbp in waste[:5]:
                lines.append(f"  - {item}: {portions:.0f} portions (about £{gbp:.0f}) wasted")
        else:
            lines.append("No waste has been logged yet.")

        actions = conn.execute(
            "SELECT action_type, decision, COUNT(*), COALESCE(SUM(portions), 0), "
            "COALESCE(SUM(qty_kg), 0) FROM waste_actions GROUP BY action_type, decision"
        ).fetchall()
        if actions:
            lines.append("Waste actions taken so far:")
            for action_type, decision, count, portions, kg in actions:
                qty = f"{portions:.0f} portions" if portions else f"{kg:.1f} kg"
                lines.append(f"  - {action_type}: {count} {decision} ({qty})")
        else:
            lines.append("No waste actions (discounts/donations/repurposing) have been taken yet.")

        inventory = conn.execute(
            "SELECT ingredient, current_stock_kg FROM inventory ORDER BY ingredient"
        ).fetchall()
        if inventory:
            lines.append("Current inventory (kg):")
            lines.append("  " + ", ".join(f"{name}={stock:.1f}" for name, stock in inventory))
        else:
            lines.append("Inventory is empty.")

        pending = conn.execute(
            "SELECT COUNT(*) FROM approvals WHERE decision = 'pending'"
        ).fetchone()[0]
        lines.append(f"Orders awaiting approval: {pending}.")
        conn.close()

        impact = self.impact_summary()
        lines.append(
            f"Impact so far: {impact['kg_saved']:.1f} kg rescued, £{impact['gbp_saved']:.0f} saved, "
            f"{impact['co2_saved_kg']:.1f} kg CO2 avoided, {impact['meals_donated']:.0f} meals donated."
        )
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Student engagement — pre-orders, points, deals
    # ------------------------------------------------------------------
    def log_preorder(self, student: str, menu_item: str, date: str | None = None) -> dict[str, Any]:
        """Record a student pre-order / 'I'm coming' and award points."""
        date = date or datetime.now().strftime("%Y-%m-%d")
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            "INSERT INTO preorders (date, student, menu_item, created_at) VALUES (?, ?, ?, ?)",
            (date, student, menu_item, datetime.now().isoformat()),
        )
        conn.commit()
        conn.close()
        total = self.add_points(student, 10, f"Pre-ordered {menu_item}")
        return {"date": date, "student": student, "menu_item": menu_item, "points": total}

    def preorder_counts(self, date: str | None = None) -> dict[str, int]:
        """Return how many pre-orders exist per menu item for a date."""
        date = date or datetime.now().strftime("%Y-%m-%d")
        conn = sqlite3.connect(self.db_path)
        rows = conn.execute(
            "SELECT menu_item, COUNT(*) FROM preorders WHERE date = ? GROUP BY menu_item", (date,)
        ).fetchall()
        conn.close()
        return {r[0]: int(r[1]) for r in rows}

    def add_points(self, student: str, points: int, reason: str = "") -> int:
        """Award Waste Hero points and return the student's new total."""
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            "INSERT INTO student_points (student, points, reason, created_at) VALUES (?, ?, ?, ?)",
            (student, points, reason, datetime.now().isoformat()),
        )
        conn.commit()
        total = conn.execute(
            "SELECT COALESCE(SUM(points), 0) FROM student_points WHERE student = ?", (student,)
        ).fetchone()[0]
        conn.close()
        return int(total)

    def student_total(self, student: str) -> int:
        conn = sqlite3.connect(self.db_path)
        total = conn.execute(
            "SELECT COALESCE(SUM(points), 0) FROM student_points WHERE student = ?", (student,)
        ).fetchone()[0]
        conn.close()
        return int(total)

    def leaderboard(self, limit: int = 5) -> list[dict[str, Any]]:
        """Return the top Waste Hero students by points."""
        conn = sqlite3.connect(self.db_path)
        rows = conn.execute(
            "SELECT student, SUM(points) AS pts FROM student_points "
            "GROUP BY student ORDER BY pts DESC LIMIT ?",
            (limit,),
        ).fetchall()
        conn.close()
        return [{"student": r[0], "points": int(r[1])} for r in rows]

    def last_preorder(self, student: str) -> dict[str, Any] | None:
        """Return the student's most recent pre-order (for personalized nudges)."""
        conn = sqlite3.connect(self.db_path)
        row = conn.execute(
            "SELECT menu_item, date FROM preorders WHERE student = ? ORDER BY id DESC LIMIT 1",
            (student,),
        ).fetchone()
        conn.close()
        return {"menu_item": row[0], "date": row[1]} if row else None

    def todays_deals(self, limit: int = 10) -> list[dict[str, Any]]:
        """Return approved discounts that students can see as flash deals."""
        conn = sqlite3.connect(self.db_path)
        rows = conn.execute(
            "SELECT ingredient, discount_pct, portions, qty_kg, date FROM waste_actions "
            "WHERE action_type = 'discount' AND decision = 'approved' "
            "ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        conn.close()
        return [
            {
                "item": r[0],
                "discount_pct": r[1],
                "portions": r[2],
                "qty_kg": r[3],
                "date": r[4],
            }
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Menu voting
    # ------------------------------------------------------------------
    def vote_menu(self, student: str, option: str, date: str | None = None) -> dict[str, int]:
        """Record a vote for tomorrow's menu and award points."""
        date = date or datetime.now().strftime("%Y-%m-%d")
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            "INSERT INTO menu_votes (date, student, option, created_at) VALUES (?, ?, ?, ?)",
            (date, student, option, datetime.now().isoformat()),
        )
        conn.commit()
        conn.close()
        self.add_points(student, 3, f"Voted for {option}")
        return self.vote_counts(date)

    def vote_counts(self, date: str | None = None) -> dict[str, int]:
        """Return vote totals per menu option for a date."""
        date = date or datetime.now().strftime("%Y-%m-%d")
        conn = sqlite3.connect(self.db_path)
        rows = conn.execute(
            "SELECT option, COUNT(*) FROM menu_votes WHERE date = ? GROUP BY option ORDER BY COUNT(*) DESC",
            (date,),
        ).fetchall()
        conn.close()
        return {r[0]: int(r[1]) for r in rows}

    # ------------------------------------------------------------------
    # Weekly report
    # ------------------------------------------------------------------
    def weekly_report(self, days: int = 7) -> dict[str, Any]:
        """Build a weekly summary of waste, actions and impact for the manager."""
        conn = sqlite3.connect(self.db_path)
        max_date = conn.execute("SELECT MAX(date) FROM waste_log").fetchone()[0]
        report: dict[str, Any] = {
            "days": days,
            "waste_portions": 0.0,
            "waste_gbp": 0.0,
            "top_items": [],
            "actions": {},
            "donations_portions": 0.0,
            "rescued_kg": 0.0,
            "period_end": max_date,
        }

        if max_date:
            start = (pd.Timestamp(max_date) - pd.Timedelta(days=days - 1)).strftime("%Y-%m-%d")
            total = conn.execute(
                "SELECT COALESCE(SUM(waste_portions),0), COALESCE(SUM(waste_gbp),0) "
                "FROM waste_log WHERE date >= ?",
                (start,),
            ).fetchone()
            report["waste_portions"] = round(float(total[0]), 1)
            report["waste_gbp"] = round(float(total[1]), 2)
            report["top_items"] = [
                {"item": r[0], "portions": round(float(r[1]), 1)}
                for r in conn.execute(
                    "SELECT menu_item, COALESCE(SUM(waste_portions),0) FROM waste_log "
                    "WHERE date >= ? GROUP BY menu_item ORDER BY SUM(waste_portions) DESC LIMIT 3",
                    (start,),
                ).fetchall()
            ]
            for action_type, decision, count in conn.execute(
                "SELECT action_type, decision, COUNT(*) FROM waste_actions "
                "WHERE date >= ? GROUP BY action_type, decision",
                (start,),
            ).fetchall():
                report["actions"][f"{action_type}_{decision}"] = int(count)
            report["donations_portions"] = round(
                float(
                    conn.execute(
                        "SELECT COALESCE(SUM(portions),0) FROM waste_actions "
                        "WHERE date >= ? AND action_type = 'donate' AND decision = 'approved'",
                        (start,),
                    ).fetchone()[0]
                ),
                1,
            )

        conn.close()
        impact = self.impact_summary()
        report["rescued_kg"] = impact["kg_saved"]
        report["co2_saved_kg"] = impact["co2_saved_kg"]
        report["gbp_saved"] = impact["gbp_saved"]

        top = ", ".join(f"{t['item']} ({t['portions']:.0f})" for t in report["top_items"]) or "none"
        report["summary_text"] = (
            f"Weekly food-waste report (last {days} days, ending {report['period_end'] or 'n/a'})\n"
            f"- Waste logged: {report['waste_portions']:.0f} portions (about £{report['waste_gbp']:.0f})\n"
            f"- Top wasted items: {top}\n"
            f"- Meals donated: {report['donations_portions']:.0f} portions\n"
            f"- Food rescued cumulatively: {report['rescued_kg']:.1f} kg "
            f"(£{report['gbp_saved']:.0f}, {report['co2_saved_kg']:.1f} kg CO2 avoided)\n"
            f"- Actions: {report['actions'] or 'none recorded'}"
        )
        return report
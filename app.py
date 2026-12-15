"""Kitchen AI — Food waste decision support for cafeterias (real data)."""

from __future__ import annotations

import os
import re
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from agents.llm_client import LLMClient
from agents.kitchen_agent import KitchenAgent
from autopilot import Autopilot

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Kitchen AI — Waste Control",
    page_icon=":material/analytics:",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_llm_client() -> LLMClient:
    return LLMClient("config.yaml")


@st.cache_resource
def get_kitchen_agent() -> KitchenAgent:
    return KitchenAgent("config.yaml")


@st.cache_resource
def get_autopilot() -> Autopilot:
    return Autopilot("config.yaml", kitchen=get_kitchen_agent())


@st.cache_resource
def load_config() -> dict:
    with open("config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
cfg = load_config()
menu_items_cfg = cfg.get("menu_items", [])
default_buffer_pct = int(cfg.get("safety_buffer_pct", 0.10) * 100)

# Build default menu mix from config menu items (equal share, sums to 100)
default_menu_mix = {}
if menu_items_cfg:
    n = len(menu_items_cfg)
    base_share = 100 // n
    remainder = 100 % n
    for i, m in enumerate(menu_items_cfg):
        default_menu_mix[m["name"]] = base_share + (1 if i < remainder else 0)

DEFAULTS = {
    "waste_saved": 0.0,
    "cost_saved": 0.0,
    "decisions": [],
    "buffer_pct": default_buffer_pct,
    "expected_covers": 300,
    "menu_mix": default_menu_mix,
    "mix_version": 0,
    "ai_plan_locked": False,
    "plan_generated": False,
    "prep_list": None,
    "supplier_orders": None,
    "inventory": None,
    "kitchen_alerts": None,
    "autopilot_result": None,
    "last_leftovers": {},
    "mode": "review",
    "student_name": "",
    "today_log_entries": {},
    "today_log_saved": False,
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

if "llm_client" not in st.session_state:
    st.session_state.llm_client = get_llm_client()

if "kitchen" not in st.session_state:
    st.session_state.kitchen = get_kitchen_agent()

if "messages" not in st.session_state:
    st.session_state.messages = []

kitchen: KitchenAgent = st.session_state.kitchen


# ---------------------------------------------------------------------------
# Autopilot — the AI runs the day itself, no clicks required.
# ---------------------------------------------------------------------------
AUTOPILOT_ENABLED = bool(cfg.get("autopilot", {}).get("enabled", True))


def run_autopilot(force: bool = False) -> dict:
    """Run the autonomous cycle and seed the dashboard with its output."""
    ap = get_autopilot()
    result = ap.run(force=force)
    st.session_state.autopilot_result = result
    # Seed the controls with the AI's own forecast so the manager starts from
    # a complete plan instead of typing numbers.
    st.session_state.expected_covers = result["covers"]
    st.session_state.menu_mix = result["menu_mix"]
    # Bump the widget-key version so the mix inputs pick up the new forecast.
    st.session_state.mix_version = int(st.session_state.get("mix_version", 0)) + 1
    st.session_state.prep_list = result["prep_list"]
    st.session_state.supplier_orders = result["orders"]
    st.session_state.inventory = kitchen.get_inventory()
    st.session_state.plan_generated = True
    st.session_state.ai_plan_locked = False
    return result


if AUTOPILOT_ENABLED and st.session_state.autopilot_result is None:
    try:
        run_autopilot()
    except Exception as exc:  # noqa: BLE001
        st.session_state.autopilot_error = str(exc)
        st.session_state.autopilot_result = None


# ---------------------------------------------------------------------------
# Chat helpers — database context + natural-language replanning
# ---------------------------------------------------------------------------
CHAT_SYSTEM_PROMPT = (
    "You are Kitchen AI, a food-waste assistant for a cafeteria. "
    "Answer the manager's question using ONLY the DATA below when it is about this kitchen. "
    "Be concise, quote real numbers, and suggest a concrete next action. "
    "If the data does not contain the answer, say so plainly.\n\nDATA:\n{context}"
)

SUGGESTIONS = {
    ":blue[:material/help:] How can I cut waste?": "How can I reduce food waste?",
    ":green[:material/history:] What did we waste this week?": "How much did we waste last week?",
    ":orange[:material/trending_up:] Why is the forecast uncertain?": "How does the forecast confidence work?",
    ":violet[:material/groups:] 50 extra people at 1pm": "We have 50 extra people at 1pm",
}


def _parse_covers_change(text: str) -> int | None:
    """Detect a capacity change in free text, e.g. '50 extra people at 1pm'."""
    t = text.lower()
    keywords = ("people", "persons", "guests", "covers", "students", "staff", "event", "visitors")
    if not any(k in t for k in keywords):
        return None

    # Prefer a number that sits next to a head-count word ("50 extra people").
    m = re.search(
        r"(\d+)\s*(?:[a-z]+\s*){0,2}(?:people|persons|guests|covers|students|staff|visitors)", t
    )
    if m:
        n = int(m.group(1))
    else:
        # Otherwise ignore clock times (1pm, 13:00) and take the first number left.
        cleaned = re.sub(r"\b\d{1,2}\s*(?:am|pm)\b|\b\d{1,2}:\d{2}\b", " ", t)
        m2 = re.search(r"(\d+)", cleaned)
        if not m2:
            return None
        n = int(m2.group(1))

    if any(k in t for k in ("fewer", "less", "drop", "cancel", "down", "short")):
        return -n
    if any(k in t for k in ("extra", "more", "additional", "plus", "event", "coming", "increase")):
        return n
    return None


def replan_for_change(delta: int) -> str:
    """Adjust expected covers and rebuild the prep list + orders (natural-language replan)."""
    old_covers = int(st.session_state.expected_covers)
    covers = max(10, old_covers + delta)
    st.session_state.expected_covers = covers

    mix = st.session_state.menu_mix
    rows = [
        {
            "date": datetime.now().strftime("%Y-%m-%d"),
            "menu_item": dish,
            "forecast": round(covers * pct / 100, 1),
        }
        for dish, pct in mix.items()
    ]
    forecast_df = pd.DataFrame(rows)
    prep = kitchen.generate_prep_list(forecast_df, None, st.session_state.buffer_pct / 100)
    st.session_state.prep_list = prep
    st.session_state.plan_generated = True
    st.session_state.ai_plan_locked = False

    recipes = {m["name"]: m.get("ingredients", {}) for m in menu_items_cfg}
    suppliers = cfg.get("suppliers", [])
    st.session_state.supplier_orders = kitchen.generate_orders(
        prep, recipes, kitchen.get_inventory(), suppliers
    )

    st.session_state.decisions.append(
        {
            "time": datetime.now().strftime("%H:%M"),
            "action": f"Replanned for {delta:+d} covers (new total {covers})",
        }
    )

    lines = [
        f"Done — replanned for **{covers} covers** ({delta:+d} from {old_covers}).",
        "Updated prep quantities:",
    ]
    for _, r in prep.iterrows():
        lines.append(f"- {r['menu_item']}: cook **{round(r['prep_qty'])}** portions")
    return "\n".join(lines)


def generate_plan_from_controls() -> None:
    """Rebuild the prep list + orders from the sidebar controls."""
    covers = int(st.session_state.expected_covers)
    mix = dict(st.session_state.menu_mix)

    # Student menu votes nudge the mix (30% weight) before forecasting.
    votes = kitchen.vote_counts()
    if votes and sum(votes.values()) > 0:
        total_votes = sum(votes.values())
        blended = {
            dish: 0.7 * pct + 0.3 * (votes.get(dish, 0) / total_votes * 100)
            for dish, pct in mix.items()
        }
        blend_sum = sum(blended.values())
        if blend_sum > 0:
            mix = {dish: round(v * 100 / blend_sum) for dish, v in blended.items()}

    # Pre-orders count as guaranteed covers and tighten the forecast.
    covers += sum(kitchen.preorder_counts().values())
    forecast_rows = [
        {
            "date": datetime.now().strftime("%Y-%m-%d"),
            "menu_item": dish,
            "forecast": round(covers * pct / 100, 1),
        }
        for dish, pct in mix.items()
    ]
    prep_list = kitchen.generate_prep_list(
        pd.DataFrame(forecast_rows), None, st.session_state.buffer_pct / 100
    )
    st.session_state.prep_list = prep_list

    recipes = {m["name"]: m.get("ingredients", {}) for m in menu_items_cfg}
    current_stock = kitchen.get_inventory()
    st.session_state.supplier_orders = kitchen.generate_orders(
        prep_list, recipes, current_stock, cfg.get("suppliers", [])
    )
    st.session_state.inventory = current_stock
    kitchen.raise_alerts(current_stock, {m["name"]: m.get("shelf_life_days", 1) for m in menu_items_cfg})
    st.session_state.kitchen_alerts = kitchen.alerts
    st.session_state.ai_plan_locked = False
    st.session_state.plan_generated = True


def pending_escalations(ap_result: dict | None) -> list[dict]:
    """High-risk actions the autopilot left for a human."""
    if not ap_result or not ap_result.get("escalated"):
        return []
    decided = {
        (d["action"], d["item"])
        for d in kitchen.decision_log(200)
        if d["decision"] in ("approved", "rejected")
    }
    return [
        p
        for p in ap_result["escalated"]
        if (p.get("action_type"), p.get("ingredient")) not in decided
    ]


# ---------------------------------------------------------------------------
# Sidebar — settings, kept short; everything else is done for you.
# ---------------------------------------------------------------------------
def render_sidebar() -> None:
    with st.sidebar:
        st.markdown("## :material/ramen_dining: Kitchen AI")
        st.caption("Food-waste copilot")

        st.divider()

        st.caption("AUTOPILOT")
        ap_on = st.toggle(
            "Run the day automatically",
            value=AUTOPILOT_ENABLED,
            key="autopilot_toggle",
            help="The AI forecasts, builds prep/orders and approves low/medium-risk actions by itself.",
        )
        st.session_state.autopilot_on = ap_on
        if ap_on:
            st.caption(":green-badge[On] The AI plans, reconciles and decides.")
        else:
            st.caption(":gray-badge[Paused] You drive every step.")

        if st.button("Run autopilot now", icon=":material/bolt:", type="primary", width="stretch"):
            run_autopilot(force=True)
            st.toast("Autopilot re-ran the full cycle")
            st.rerun()

        ap_result = st.session_state.autopilot_result
        if ap_result:
            st.caption(
                f"Last sync: reconciled **{ap_result.get('reconcile_date')}** · "
                f"planned **{ap_result.get('plan_date')}**"
            )

        st.divider()

        st.caption("TODAY'S FORECAST")
        st.session_state.expected_covers = st.number_input(
            "Expected customers",
            min_value=10,
            max_value=2000,
            value=int(st.session_state.expected_covers),
            step=10,
            help="Pre-filled by the AI forecast — override if you know better.",
        )
        st.session_state.buffer_pct = st.slider(
            "Safety buffer (% extra food)",
            min_value=0,
            max_value=40,
            value=int(st.session_state.buffer_pct),
            step=5,
            help="Extra portions cooked just in case.",
        )

        dishes = list(st.session_state.menu_mix.keys()) or [m["name"] for m in menu_items_cfg]
        mix_version = int(st.session_state.get("mix_version", 0))
        with st.expander("Menu mix (advanced)", expanded=False):
            st.caption("AI demand share per dish — must total 100%.")
            mix_cols = st.columns(2)
            new_mix = {}
            for i, dish in enumerate(dishes):
                with mix_cols[i % 2]:
                    new_mix[dish] = st.number_input(
                        dish,
                        min_value=0,
                        max_value=100,
                        value=int(st.session_state.menu_mix.get(dish, 0)),
                        step=1,
                        key=f"mix_{dish}_{mix_version}",
                    )
            allocated = sum(new_mix.values())
            if allocated == 100:
                st.caption(f":green-badge[{allocated}%] allocated")
                st.session_state.menu_mix = new_mix
            else:
                st.error(f"Totals {allocated}% — adjust to 100%.")

        with st.expander("Advanced", expanded=False):
            mode = st.segmented_control(
                "AI decision style",
                options=["Review everything", "Auto-approve small items", "Manual"],
                default="Review everything",
                key="mode_control",
            )
            mode_map = {
                "Review everything": "review",
                "Auto-approve small items": "auto_small",
                "Manual": "manual",
            }
            st.session_state.mode = mode_map.get(mode, "review")

            if st.button("Generate today's plan", icon=":material/play_arrow:", width="stretch"):
                generate_plan_from_controls()
                st.toast("Plan generated from real forecast + recipes")
                st.rerun()
            if st.button("Accept all AI suggestions", icon=":material/check_circle:", width="stretch"):
                st.session_state.ai_plan_locked = True
                st.session_state.decisions.append(
                    {
                        "time": datetime.now().strftime("%H:%M"),
                        "action": "Accepted all AI prep and order suggestions",
                    }
                )
                st.toast("All AI suggestions accepted")
                st.rerun()
            if st.button("Reset today", icon=":material/refresh:", width="stretch"):
                for k, v in DEFAULTS.items():
                    st.session_state[k] = v
                st.session_state.mix_version = int(st.session_state.get("mix_version", 0)) + 1
                st.session_state.messages = []
                st.toast("Reset to defaults")
                st.rerun()


# ---------------------------------------------------------------------------
# TODAY — the command centre: what the AI did, what needs you, the plan.
# ---------------------------------------------------------------------------
def render_today() -> None:
    ap_result = st.session_state.autopilot_result
    pending = pending_escalations(ap_result)

    if ap_result:
        conf = ap_result.get("confidence", {})
        with st.container(border=True):
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.metric(
                    "Planning for",
                    ap_result.get("plan_date", "—"),
                    f"{ap_result.get('covers', 0)} covers",
                    delta_color="off",
                )
            with c2:
                st.metric(
                    "Forecast confidence",
                    f"{conf.get('confidence', 0)}%",
                    conf.get("label", "n/a"),
                    delta_color="off",
                )
            with c3:
                st.metric(
                    "Handled by AI",
                    len(ap_result.get("approved", [])),
                    "actions approved",
                    delta_color="off",
                )
            with c4:
                st.metric("Needs you", len(pending), "high-risk", delta_color="off")
            if ap_result.get("already_ran"):
                st.caption(
                    f"Reconciled **{ap_result.get('reconcile_date')}** from real sales data — "
                    "this run is saved and re-runs automatically when new data arrives."
                )
            else:
                st.caption(
                    f"Autopilot ran on page load and reconciled **{ap_result.get('reconcile_date')}** "
                    f"from real sales data — {ap_result.get('waste_portions', 0):.0f} leftover portions "
                    f"(£{ap_result.get('waste_gbp', 0):.0f}) logged automatically."
                )
    else:
        st.info(
            "Autopilot is paused. Turn it on in the sidebar or click **Run autopilot now**.",
            icon=":material/bolt:",
        )

    # High-risk escalations — the only thing that should stop the manager.
    if pending:
        with st.container(border=True):
            st.markdown("### :material/gavel: Waiting for your decision")
            st.caption("I handled everything else. These high-risk actions need a human sign-off.")
            for i, p in enumerate(pending):
                kind = str(p.get("action_type", "action")).title()
                left, right = st.columns([4, 1], vertical_alignment="center")
                with left:
                    st.warning(f"**{kind} · {p.get('ingredient')}** — {p.get('reason', '')}")
                with right:
                    if st.button(
                        "Approve",
                        key=f"esc_ok_{kind}_{p.get('ingredient')}",
                        type="primary",
                        width="stretch",
                    ):
                        kitchen.decide(
                            p, "approved", "manager", date=ap_result.get("reconcile_date")
                        )
                        st.toast(f"{kind} approved")
                        st.rerun()
                    if st.button(
                        "Reject",
                        key=f"esc_no_{kind}_{p.get('ingredient')}",
                        width="stretch",
                    ):
                        kitchen.decide(
                            p, "rejected", "manager", date=ap_result.get("reconcile_date")
                        )
                        st.toast(f"{kind} rejected")
                        st.rerun()
                if i < len(pending) - 1:
                    st.divider()

    # Impact KPIs
    impact = kitchen.impact_summary()
    total_order_cost = 0.0
    day_log_path = Path("data/processed/day_log.csv")
    if day_log_path.exists():
        day_log_df = pd.read_csv(day_log_path)
        if "total_order_cost_gbp" in day_log_df.columns:
            total_order_cost = float(day_log_df["total_order_cost_gbp"].sum())
        elif "cost_gbp" in day_log_df.columns:
            total_order_cost = float(day_log_df["cost_gbp"].sum())

    st.subheader("Impact so far", icon=":material/insights:")
    k1, k2, k3, k4 = st.columns(4, border=True)
    with k1:
        st.metric("Food rescued", f"{impact['kg_saved']:.1f} kg")
    with k2:
        st.metric("Money saved", f"£{impact['gbp_saved']:.0f}")
    with k3:
        st.metric("CO₂ avoided", f"{impact['co2_saved_kg']:.1f} kg")
    with k4:
        st.metric("Meals donated", f"{impact['meals_donated']:.0f}")
    st.caption(
        f"Waste logged: {impact['waste_logged_portions']:.0f} portions "
        f"(£{impact['waste_logged_gbp']:.0f}) · Order cost: £{total_order_cost:.0f} · "
        f"Expected covers: {st.session_state.expected_covers} · Kitchen alerts: {len(kitchen.alerts or [])}"
    )

    # Prep plan
    st.subheader("Prep plan", icon=":material/lunch_dining:")
    base = int(st.session_state.expected_covers)
    buf = 1 + st.session_state.buffer_pct / 100
    mix = st.session_state.menu_mix

    prep_list = st.session_state.prep_list
    if prep_list is not None and len(prep_list) > 0:
        plan_df = pd.DataFrame(
            {
                "Dish": prep_list["menu_item"].tolist(),
                "Expected orders": [int(round(r)) for r in prep_list["forecast_plates"].tolist()],
                "AI prep qty": [int(round(r)) for r in prep_list["prep_qty"].tolist()],
                "Your prep qty": [int(round(r)) for r in prep_list["prep_qty"].tolist()],
            }
        )
    else:
        plan_df = pd.DataFrame(
            {
                "Dish": list(mix.keys()),
                "Expected orders": [int(base * m / 100) for m in mix.values()],
                "AI prep qty": [int(base * m / 100 * buf) for m in mix.values()],
                "Your prep qty": [int(base * m / 100 * buf) for m in mix.values()],
            }
        )

    if st.session_state.ai_plan_locked:
        st.caption(":green-badge[Plan accepted] The kitchen has this.")
    else:
        st.caption(
            f"{base} expected covers · {st.session_state.buffer_pct}% safety buffer · "
            "adjust **You will cook** only if the kitchen disagrees."
        )

    dish_filter = st.pills(
        "Filter dishes",
        options=list(mix.keys()),
        selection_mode="multi",
        default=list(mix.keys()),
        key="dish_pills",
        label_visibility="collapsed",
    )
    display_df = plan_df[plan_df["Dish"].isin(dish_filter)] if dish_filter else plan_df

    edited = st.data_editor(
        display_df,
        hide_index=True,
        width="stretch",
        column_config={
            "Dish": st.column_config.TextColumn("Dish", pinned=True),
            "Expected orders": st.column_config.NumberColumn("Expected sales", disabled=True),
            "AI prep qty": st.column_config.NumberColumn("AI suggests", disabled=True),
            "Your prep qty": st.column_config.NumberColumn("You will cook", min_value=0),
        },
        key="prep_editor",
    )

    c1, c2, c3 = st.columns([1, 1, 3])
    with c1:
        if st.button("Accept prep plan", icon=":material/check_circle:", type="primary", width="stretch"):
            changes = edited[edited["Your prep qty"] != edited["AI prep qty"]]
            st.session_state.decisions.append(
                {
                    "time": datetime.now().strftime("%H:%M"),
                    "action": f"Accepted prep plan ({len(changes)} manual changes)",
                }
            )
            st.session_state.ai_plan_locked = True
            st.toast("Prep plan locked")
            st.rerun()
    with c2:
        if st.button("Reject plan", icon=":material/cancel:", width="stretch"):
            st.session_state.ai_plan_locked = False
            st.session_state.plan_generated = False
            st.session_state.prep_list = None
            st.session_state.supplier_orders = None
            st.toast("Plan rejected — regenerate when ready")
            st.rerun()

    # Supplier orders
    orders = st.session_state.supplier_orders
    threshold = cfg.get("manager_approval_threshold_gbp", 300)
    if orders is not None and len(orders) > 0:
        n_lines = len(orders)
        order_total = float(orders["total_cost_gbp"].sum()) if "total_cost_gbp" in orders else 0.0
        n_needs_approval = int(orders["needs_approval"].sum()) if "needs_approval" in orders else 0
        with st.expander(
            f"Supplier orders — {n_lines} lines · £{order_total:,.0f} "
            f"({n_needs_approval} need approval)",
            expanded=False,
        ):
            display_orders = orders.copy()
            display_orders = display_orders.rename(
                columns={
                    "ingredient": "Ingredient",
                    "order_qty_kg": "AI order (kg)",
                    "unit_cost_gbp": "Unit cost (£)",
                    "total_cost_gbp": "Total (£)",
                    "needs_approval": "Needs approval",
                }
            )
            display_orders["Your qty (kg)"] = display_orders["AI order (kg)"]
            display_orders["Approve?"] = display_orders["Needs approval"].astype(bool)
            display_orders["Needs approval"] = display_orders["Needs approval"].astype(bool)
            display_orders = display_orders[
                [
                    "Ingredient",
                    "AI order (kg)",
                    "Unit cost (£)",
                    "Total (£)",
                    "Your qty (kg)",
                    "Approve?",
                    "Needs approval",
                ]
            ]

            edited_orders = st.data_editor(
                display_orders,
                hide_index=True,
                width="stretch",
                column_config={
                    "Ingredient": st.column_config.TextColumn("Ingredient", pinned=True),
                    "AI order (kg)": st.column_config.NumberColumn(disabled=True, format="%.2f"),
                    "Unit cost (£)": st.column_config.NumberColumn(disabled=True, format="£%.2f"),
                    "Total (£)": st.column_config.NumberColumn(disabled=True, format="£%.2f"),
                    "Your qty (kg)": st.column_config.NumberColumn(min_value=0, format="%.2f"),
                    "Approve?": st.column_config.CheckboxColumn(),
                    "Needs approval": st.column_config.CheckboxColumn(disabled=True),
                },
                key="order_editor",
            )

            o1, o2 = st.columns(2)
            with o1:
                if st.button("Send approved orders", icon=":material/send:", width="stretch"):
                    approved = edited_orders[edited_orders["Approve?"] == True]  # noqa: E712
                    total_cost = float(approved["Total (£)"].sum()) if len(approved) else 0.0
                    st.session_state.decisions.append(
                        {
                            "time": datetime.now().strftime("%H:%M"),
                            "action": f"Approved {len(approved)} orders worth £{total_cost:.0f}",
                        }
                    )
                    st.toast(f"{len(approved)} order(s) sent — £{total_cost:.0f}")
                    st.rerun()
            with o2:
                if st.button("Hold all orders", icon=":material/pause:", width="stretch"):
                    st.session_state.decisions.append(
                        {"time": datetime.now().strftime("%H:%M"), "action": "Held all supplier orders"}
                    )
                    st.warning("Orders held. Check stock before service.")
            st.caption(f"Orders over £{threshold} need manager approval.")

    # Food expiring soon — only worth showing when there is stock.
    inventory = kitchen.get_inventory()
    shelf_life = {m["name"]: m.get("shelf_life_days", 1) for m in menu_items_cfg}
    if inventory:
        with st.expander("Food expiring soon", expanded=True):
            expiry_rows = []
            for ingredient, stock_kg in inventory.items():
                days_left = shelf_life.get(ingredient, 1)
                if days_left <= 1:
                    action = "Use in special"
                elif days_left <= 2:
                    action = "Use soon"
                else:
                    action = "OK"
                expiry_rows.append(
                    {
                        "Item": ingredient,
                        "Stock": f"{stock_kg:.1f} kg",
                        "Expires": f"{days_left} day(s)" if days_left <= 7 else "1+ week",
                        "Suggested action": action,
                        "Your decision": "",
                    }
                )
            edited_expiry = st.data_editor(
                pd.DataFrame(expiry_rows),
                hide_index=True,
                width="stretch",
                column_config={
                    "Your decision": st.column_config.SelectboxColumn(
                        "What will you do?",
                        options=["", "Use in special", "Discount today", "Throw away", "Move to freezer"],
                    ),
                },
                key="expiry_editor",
            )
            if st.button("Save expiry decisions", icon=":material/save:", width="stretch"):
                st.session_state.decisions.append(
                    {
                        "time": datetime.now().strftime("%H:%M"),
                        "action": "Made expiry decisions for flagged items",
                    }
                )
                st.toast("Expiry decisions saved — less waste")
                st.rerun()
            if kitchen.alerts:
                st.caption("**Active alerts:** " + "; ".join(kitchen.alerts))
    else:
        st.caption(":gray-badge[No stock on hand] Expiry checks appear when inventory is recorded.")

    # ------------------------------------------------------------------
    # Today's Log — enter and view today's waste (ADDED)
    # ------------------------------------------------------------------
    st.subheader("Today's Log", icon=":material/edit:")
    st.caption("Enter what was prepared and sold today. Leftover = Prepared − Sold.")

    log_entries = {}
    for item in [m["name"] for m in menu_items_cfg]:
        st.markdown(f"**{item}**")
        c1, c2, c3 = st.columns([1, 1, 1.5])
        with c1:
            prepared = st.number_input("Prepared", min_value=0, value=0, step=1, key=f"log_prep_{item}", label_visibility="collapsed")
        with c2:
            sold = st.number_input("Sold", min_value=0, value=0, step=1, key=f"log_sold_{item}", label_visibility="collapsed")
        with c3:
            leftover = max(0, prepared - sold)
            if leftover > 0:
                st.markdown(f":warning: **{leftover} left**")
            else:
                st.markdown(":white_check_mark: All sold")
        log_entries[item] = {"prepared": prepared, "sold": sold, "leftover": leftover}
        st.divider()

    if st.button("💾 Save Today's Log", type="primary", key="save_today_log"):
        payload = {}
        for item, e in log_entries.items():
            if e["prepared"] > 0:
                payload[item] = {
                    "prepared": float(e["prepared"]),
                    "actual": float(e["sold"]),
                    "waste": float(e["leftover"]),
                    "waste_gbp": float(e["leftover"]),
                    "reason": "Daily entry",
                }
        if payload:
            kitchen.log_leftovers(datetime.now().strftime("%Y-%m-%d"), payload)
            st.session_state.today_log_entries = payload
            st.session_state.today_log_saved = True
            st.success("Today's log saved!")
            st.rerun()
        else:
            st.warning("Enter at least one dish.")

    # View today's logged entries
    st.subheader("Today's Entries", icon=":material/history:")
    if st.session_state.today_log_saved and st.session_state.today_log_entries:
        payload = st.session_state.today_log_entries
        rows = []
        total_waste = 0
        total_cost = 0
        for item, e in payload.items():
            waste_pct = (e["waste"] / e["prepared"] * 100) if e["prepared"] else 0
            total_waste += e["waste"]
            total_cost += e["waste_gbp"]
            rows.append({
                "Dish": item,
                "Prepared": int(e["prepared"]),
                "Sold": int(e["actual"]),
                "Wasted": int(e["waste"]),
                "Waste %": f"{waste_pct:.0f}%",
                "Cost": f"£{e['waste_gbp']:.0f}",
            })
        st.write(pd.DataFrame(rows).to_html(escape=False, index=False), unsafe_allow_html=True)
        st.markdown(f"**Total wasted today: {int(total_waste)} portions (£{total_cost:.0f})**")
    else:
        st.info("No entries logged yet for today.")

    # ------------------------------------------------------------------
    # Order Inventory — check stock and order more ingredients
    # ------------------------------------------------------------------
    st.subheader("Order Inventory", icon=":material/local_shipping:")
    st.caption("Check current stock levels and order ingredients from suppliers.")

    inventory = kitchen.get_inventory() or {}
    suppliers = cfg.get("suppliers", [])

    if inventory:
        # Build order suggestions from current stock + suppliers
        order_rows = []
        for ing_name, stock_kg in inventory.items():
            # Find supplier info for this ingredient
            sup_info = next((s for s in suppliers if s["ingredient"] == ing_name), None)
            min_order = sup_info["min_order_kg"] if sup_info else 5
            unit_cost = sup_info["unit_cost_per_kg"] if sup_info else 2.0
            lead_time = sup_info["lead_time_days"] if sup_info else 2

            # Suggest order if stock is low (below 10kg)
            suggested = max(0, min_order - stock_kg) if stock_kg < 10 else 0
            est_cost = suggested * unit_cost

            order_rows.append({
                "Ingredient": ing_name,
                "Current Stock (kg)": round(stock_kg, 1),
                "Min Order (kg)": min_order,
                "Suggested Order (kg)": round(suggested, 1),
                "Unit Cost (£/kg)": unit_cost,
                "Est. Cost (£)": round(est_cost, 2),
                "Lead Time (days)": lead_time,
                "Order?": suggested > 0,
            })

        order_df = pd.DataFrame(order_rows)
        edited_orders = st.data_editor(
            order_df,
            hide_index=True,
            width="stretch",
            column_config={
                "Ingredient": st.column_config.TextColumn("Ingredient", pinned=True),
                "Current Stock (kg)": st.column_config.NumberColumn(disabled=True, format="%.1f"),
                "Min Order (kg)": st.column_config.NumberColumn(disabled=True),
                "Suggested Order (kg)": st.column_config.NumberColumn(format="%.1f"),
                "Unit Cost (£/kg)": st.column_config.NumberColumn(disabled=True, format="£%.2f"),
                "Est. Cost (£)": st.column_config.NumberColumn(disabled=True, format="£%.2f"),
                "Lead Time (days)": st.column_config.NumberColumn(disabled=True),
                "Order?": st.column_config.CheckboxColumn(),
            },
            key="inventory_order_editor",
        )

        o1, o2 = st.columns(2)
        with o1:
            if st.button("📦 Send Inventory Orders", type="primary", key="send_inv_orders", width="stretch"):
                to_order = edited_orders[edited_orders["Order?"] == True]
                total_cost = float(to_order["Est. Cost (£)"].sum()) if len(to_order) else 0.0
                total_kg = float(to_order["Suggested Order (kg)"].sum()) if len(to_order) else 0.0
                # Update inventory with ordered amounts
                for _, row in to_order.iterrows():
                    current = inventory.get(row["Ingredient"], 0)
                    new_stock = current + float(row["Suggested Order (kg)"])
                    kitchen.set_inventory(row["Ingredient"], new_stock)
                st.session_state.decisions.append(
                    {
                        "time": datetime.now().strftime("%H:%M"),
                        "action": f"Ordered {len(to_order)} ingredients ({total_kg:.1f} kg, £{total_cost:.0f})",
                    }
                )
                st.toast(f"{len(to_order)} ingredient(s) ordered — £{total_cost:.0f}")
                st.rerun()
        with o2:
            if st.button("❌ Hold all orders", key="hold_inv_orders", width="stretch"):
                st.warning("Inventory orders held.")
    else:
        st.info("No inventory data yet. Run the AI cycle to generate stock levels.")




# ---------------------------------------------------------------------------
# KITCHEN — checklist, one-tap leftovers, optional manual waste actions.
# ---------------------------------------------------------------------------
TIER_BADGE = {
    "low": ":green-badge[Low risk · auto]",
    "medium": ":orange-badge[Medium · one-tap]",
    "high": ":red-badge[High risk · manager]",
}


def render_kitchen() -> None:
    st.subheader("Kitchen checklist", icon=":material/checklist:")
    prep = st.session_state.get("prep_list")
    if prep is None or len(prep) == 0:
        st.info("No prep list yet — run the autopilot or generate a plan in the sidebar.")
    else:
        st.caption("Tick each task as it is done. The assistant keeps the plan in sync.")
        cols = st.columns(2)
        done_count = 0
        for i, (_, r) in enumerate(prep.iterrows()):
            dish = r["menu_item"]
            qty = int(round(r["prep_qty"]))
            with cols[i % 2]:
                if st.checkbox(f"Prep {qty} portions of {dish}", key=f"check_{dish}"):
                    done_count += 1
        st.progress(
            done_count / len(prep),
            text=f"{done_count} of {len(prep)} tasks done",
        )
        if st.button("Save checklist progress", icon=":material/task_alt:"):
            st.session_state.decisions.append(
                {
                    "time": datetime.now().strftime("%H:%M"),
                    "action": f"Checklist saved ({done_count}/{len(prep)} tasks done)",
                }
            )
            st.toast(f"Checklist saved — {done_count}/{len(prep)} done")
            st.rerun()

        st.subheader("Leftovers during service", icon=":material/eco:")
        st.caption(
            "Tap once per dish when you clear the counter. Optional — the autopilot "
            "already reconciles leftovers from real sales data."
        )
        for _, r in prep.iterrows():
            dish = r["menu_item"]
            qty = int(round(r["prep_qty"]))
            row = st.columns([3, 1, 1, 1], vertical_alignment="center")
            row[0].markdown(f"**{dish}** · {qty} portions")
            for j, (label, frac) in enumerate((("Low", 0.05), ("Medium", 0.15), ("High", 0.30))):
                if row[j + 1].button(label, key=f"tap_{dish}_{label}", width="stretch"):
                    waste = round(qty * frac)
                    kitchen.log_leftovers(
                        datetime.now().strftime("%Y-%m-%d"),
                        {
                            dish: {
                                "prepared": qty,
                                "actual": qty - waste,
                                "waste": waste,
                                "waste_gbp": float(waste),
                                "reason": f"Quick tap: {label}",
                            }
                        },
                    )
                    st.session_state.decisions.append(
                        {
                            "time": datetime.now().strftime("%H:%M"),
                            "action": f"Logged {waste} leftover portions of {dish} ({label})",
                        }
                    )
                    st.toast(f"Logged {waste} leftover portions of {dish}")
                    st.rerun()

    st.subheader("Waste actions", icon=":material/auto_awesome:")
    with st.expander("Log leftovers by hand (optional)", expanded=False):
        leftover_source = []
        prep_map: dict[str, int] = {}
        if st.session_state.prep_list is not None and len(st.session_state.prep_list) > 0:
            prep_map = {
                r["menu_item"]: int(round(r["prep_qty"]))
                for _, r in st.session_state.prep_list.iterrows()
            }
            leftover_source = list(prep_map)
        elif st.session_state.inventory:
            leftover_source = list(st.session_state.inventory)

        if not leftover_source:
            st.caption("Run the autopilot first — there is no plan to log leftovers against.")
        else:
            leftover_df = pd.DataFrame(
                {
                    "Dish": leftover_source,
                    "Prepared": [prep_map.get(item, 0) for item in leftover_source],
                    "Left over": [0 for _ in leftover_source],
                }
            )
            edited_left = st.data_editor(
                leftover_df,
                hide_index=True,
                width="stretch",
                column_config={
                    "Dish": st.column_config.TextColumn("Dish", disabled=True, pinned=True),
                    "Prepared": st.column_config.NumberColumn(disabled=True),
                    "Left over": st.column_config.NumberColumn(min_value=0, help="Portions not served"),
                },
                key="leftover_editor",
            )
            if st.button("Log & propose actions", icon=":material/save:", type="primary"):
                payload = {
                    row["Dish"]: {
                        "prepared": int(row["Prepared"]),
                        "actual": max(0, int(row["Prepared"]) - int(row["Left over"])),
                        "waste": int(row["Left over"]),
                        "waste_gbp": float(row["Left over"]),
                        "reason": "Manual leftover log",
                    }
                    for _, row in edited_left.iterrows()
                    if int(row["Left over"]) > 0
                }
                if payload:
                    kitchen.log_leftovers(datetime.now().strftime("%Y-%m-%d"), payload)
                total_waste = sum(v["waste"] for v in payload.values())
                st.session_state.decisions.append(
                    {
                        "time": datetime.now().strftime("%H:%M"),
                        "action": f"Logged leftovers: {total_waste} total portions",
                    }
                )
                st.session_state.last_leftovers = payload
                st.toast(f"{total_waste} portions logged")
                st.rerun()

    leftovers = st.session_state.get("last_leftovers", {})
    if leftovers and any(v.get("waste", 0) > 0 for v in leftovers.values()):
        approved_keys = {
            (d["action"], d["item"])
            for d in kitchen.decision_log(100)
            if d["decision"] == "approved"
        }

        def proposal_row(prop: dict, kind: str, label: str) -> None:
            left, right = st.columns([4, 1], vertical_alignment="center")
            with left:
                st.markdown(
                    f"{TIER_BADGE.get(prop.get('tier'), '')} "
                    f"**{kind}: {prop.get('ingredient')}** — {prop.get('reason', '')}"
                )
            with right:
                if st.button(label, key=f"{kind.lower()}_{prop.get('ingredient')}", width="stretch"):
                    kitchen.decide(prop, "approved", "manager")
                    st.session_state.decisions.append(
                        {
                            "time": datetime.now().strftime("%H:%M"),
                            "action": f"Approved {kind.lower()}: {prop.get('ingredient')}",
                        }
                    )
                    st.toast(f"{kind} approved")
                    st.rerun()

        st.caption("**Suggested actions for the leftovers you logged**")
        for prop in kitchen.propose_donation(leftovers):
            if (prop["action_type"], prop["ingredient"]) not in approved_keys:
                proposal_row(prop, "Donate", f"Approve donation — {prop['ingredient']}")
        for prop in kitchen.suggest_repurpose(leftovers):
            if (prop["action_type"], prop["ingredient"]) not in approved_keys:
                proposal_row(prop, "Repurpose", f"Approve repurpose — {prop['ingredient']}")
        surplus_source = {
            item: float(qty.get("waste", 0))
            for item, qty in leftovers.items()
            if qty.get("waste", 0) > 0
        }
        surplus = kitchen.detect_surplus(surplus_source, {}, 15)  # assume 3pm
        for prop in kitchen.propose_discounts(surplus):
            if (prop["action_type"], prop["ingredient"]) not in approved_keys:
                proposal_row(
                    prop,
                    "Discount",
                    f"Approve {prop['proposed_discount_pct']}% off — {prop['ingredient']}",
                )


# ---------------------------------------------------------------------------
# STUDENTS — menu, flash deals, pre-orders, points, voting.
# ---------------------------------------------------------------------------
def render_students() -> None:
    st.subheader("Student menu & Waste Hero", icon=":material/school:")
    st.caption("Live menu, flash deals and pre-orders — students see exactly what the AI planned.")

    top = st.columns([3, 1], vertical_alignment="bottom")
    with top[0]:
        student_name = st.text_input(
            "Your name",
            key="student_name",
            placeholder="e.g. Alex",
            help="Used for pre-orders, points and votes.",
        )
    with top[1]:
        if student_name:
            st.metric(
                "Waste Hero points",
                kitchen.student_total(student_name),
                border=True,
            )
        else:
            st.caption("Enter your name to start earning points.")

    deals = kitchen.todays_deals()
    if deals:
        st.markdown("**Flash deals**")
        deal_cols = st.columns(min(len(deals), 3))
        for i, deal in enumerate(deals):
            with deal_cols[i % len(deal_cols)]:
                left = deal["portions"] or deal["qty_kg"]
                with st.container(border=True):
                    st.markdown(f"**{deal['item']}**")
                    st.markdown(f":green-badge[{deal['discount_pct']}% off] {left:.0f} left")
                    if st.button(
                        f"Claim {deal['item']}",
                        key=f"claim_deal_{i}",
                        disabled=not student_name,
                        width="stretch",
                    ):
                        pts = kitchen.add_points(student_name, 5, f"Claimed {deal['item']} deal")
                        st.toast(f"Deal claimed — you now have {pts} points")
                        st.rerun()
    else:
        st.caption("No flash deals yet. Approved discounts appear here instantly.")

    student_menu = st.session_state.get("prep_list")
    if student_menu is not None and len(student_menu) > 0:
        menu_rows = [
            {"item": r["menu_item"], "available": int(round(r["prep_qty"]))}
            for _, r in student_menu.iterrows()
        ]
    else:
        buf_mult = 1 + st.session_state.buffer_pct / 100
        menu_rows = [
            {
                "item": dish,
                "available": int(round(st.session_state.expected_covers * pct / 100 * buf_mult)),
            }
            for dish, pct in st.session_state.menu_mix.items()
        ]

    counts = kitchen.preorder_counts()
    st.markdown("**Today's menu**")
    menu_cols = st.columns(min(len(menu_rows), 4))
    for i, row in enumerate(menu_rows):
        with menu_cols[i % len(menu_cols)]:
            left = max(0, row["available"] - counts.get(row["item"], 0))
            with st.container(border=True):
                st.markdown(f"**{row['item']}**")
                st.caption(
                    f"{left} portions left" + (" · :red[Selling fast]" if left < 10 else "")
                )
                if st.button(
                    "I'm coming",
                    key=f"preorder_{row['item']}",
                    disabled=(not student_name or left <= 0),
                    width="stretch",
                ):
                    res = kitchen.log_preorder(student_name, row["item"])
                    st.toast(f"Pre-ordered {row['item']} — {res['points']} points")
                    st.rerun()

    if student_name:
        last = kitchen.last_preorder(student_name)
        if last:
            st.caption(f"Welcome back! Last time you pre-ordered **{last['menu_item']}**.")

    board = kitchen.leaderboard()
    if board:
        with st.expander("Waste Hero leaderboard", expanded=False):
            st.dataframe(
                pd.DataFrame(board).rename(columns={"student": "Student", "points": "Points"}),
                hide_index=True,
                width="stretch",
            )

    st.markdown("**Vote for tomorrow's menu**")
    vote_options = list(st.session_state.menu_mix.keys())
    if student_name and vote_options:
        vote_counts = kitchen.vote_counts()
        vote_left, vote_right = st.columns([2, 3])
        with vote_left:
            choice = st.selectbox(
                "Pick a dish",
                options=vote_options,
                index=None,
                placeholder="Choose a dish…",
                label_visibility="collapsed",
            )
            if st.button("Cast vote", icon=":material/how_to_vote:", disabled=choice is None):
                kitchen.vote_menu(student_name, choice)
                st.toast(f"Voted for {choice} (+3 points)")
                st.rerun()
        with vote_right:
            if vote_counts:
                st.bar_chart(pd.DataFrame(
                    {"Votes": [vote_counts.get(d, 0) for d in vote_options]},
                    index=vote_options,
                ))
            else:
                st.caption("No votes yet — be the first.")
        st.caption("Votes are blended into tomorrow's demand mix before forecasting.")
    else:
        st.caption("Enter your name to vote on tomorrow's menu.")


# ---------------------------------------------------------------------------
# INSIGHTS — weekly report, notifications, decision log.
# ---------------------------------------------------------------------------
def render_insights() -> None:
    st.subheader("Weekly report", icon=":material/assessment:")
    report = kitchen.weekly_report(7)
    with st.container(border=True):
        r1, r2, r3, r4 = st.columns(4)
        with r1:
            st.metric("Waste logged", f"{report['waste_portions']:.0f} portions")
        with r2:
            st.metric("Waste cost", f"£{report['waste_gbp']:.0f}")
        with r3:
            st.metric("Meals donated", f"{report['donations_portions']:.0f}")
        with r4:
            st.metric("Food rescued", f"{report['rescued_kg']:.1f} kg")
        top = ", ".join(f"{t['item']} ({t['portions']:.0f})" for t in report["top_items"]) or "none"
        st.caption(
            f"Last 7 days, ending **{report['period_end'] or 'n/a'}** · Top wasted: {top} · "
            f"£{report['gbp_saved']:.0f} saved · {report['co2_saved_kg']:.1f} kg CO₂ avoided"
        )
        st.download_button(
            "Download weekly report",
            data=report["summary_text"],
            file_name=f"weekly_report_{datetime.now():%Y%m%d}.txt",
            mime="text/plain",
            icon=":material/download:",
        )

    st.subheader("Notifications", icon=":material/notifications:")
    notifications = kitchen.get_notifications(limit=8)
    if notifications:
        with st.container(border=True):
            for n in notifications:
                when = (n["created_at"] or "")[:16].replace("T", " ")
                status = "" if n["status"] == "sent" else f" · {n['status']}"
                st.markdown(
                    f":gray[{when}] · **{n['channel']}**{status} — {n['message']}"
                )
    else:
        st.caption("No notifications yet. Approving a discount, donation or repurpose sends one automatically.")

    st.subheader("Decision log", icon=":material/history:")
    log_tab_yours, log_tab_agent = st.tabs(["Your actions", "Agent decisions (with reasons)"])

    with log_tab_yours:
        if st.session_state.decisions:
            log_df = pd.DataFrame(st.session_state.decisions)
            st.dataframe(
                log_df,
                hide_index=True,
                width="stretch",
                column_config={
                    "time": st.column_config.TextColumn("Time"),
                    "action": st.column_config.TextColumn("Action"),
                },
            )
        else:
            st.info("No decisions yet. The autopilot and the kitchen will fill this up.")

    with log_tab_agent:
        agent_rows = kitchen.decision_log(limit=50)
        if agent_rows:
            st.dataframe(
                pd.DataFrame(agent_rows),
                hide_index=True,
                width="stretch",
                column_config={
                    "date": st.column_config.TextColumn("Date"),
                    "agent": st.column_config.TextColumn("Agent"),
                    "action": st.column_config.TextColumn("Action"),
                    "item": st.column_config.TextColumn("Item"),
                    "decision": st.column_config.TextColumn("Decision"),
                    "tier": st.column_config.TextColumn("Autonomy"),
                    "reason": st.column_config.TextColumn("Reason"),
                    "decided_by": st.column_config.TextColumn("By"),
                    "decided_at": st.column_config.TextColumn("When"),
                },
            )
        else:
            st.info("No agent decisions recorded yet. Approve a waste action to populate this log.")


# ---------------------------------------------------------------------------
# ASK AI — grounded chat with natural-language replanning.
# ---------------------------------------------------------------------------
def render_chat() -> None:
    st.subheader("Ask the AI", icon=":material/chat:")
    st.caption(
        "Grounded in your live database. Ask about waste, orders or the forecast — "
        "or tell it about a change and it replans."
    )

    prompt = None
    if not st.session_state.messages:
        selected = st.pills(
            "Try asking",
            list(SUGGESTIONS.keys()),
            label_visibility="collapsed",
            key="suggestion_pills",
        )
        if selected:
            prompt = SUGGESTIONS[selected]

    with st.container(height=440, border=True):
        if not st.session_state.messages:
            st.caption("No messages yet — try a suggestion above or ask below.")
        for msg in st.session_state.messages:
            with st.chat_message(
                msg["role"],
                avatar=":material/person:" if msg["role"] == "user" else ":material/smart_toy:",
            ):
                st.write(msg["content"])

    typed = st.chat_input("Ask about waste, orders, or say 'we have 50 extra people at 1pm'…")
    if typed:
        prompt = typed

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.spinner("Thinking…"):
            delta = _parse_covers_change(prompt)
            if delta is not None:
                resp = replan_for_change(delta)
            else:
                messages = [
                    {
                        "role": "system",
                        "content": CHAT_SYSTEM_PROMPT.format(context=kitchen.data_context(days=7)),
                    },
                    *st.session_state.messages,
                ]
                resp = st.session_state.llm_client.chat(messages)
        st.session_state.messages.append({"role": "assistant", "content": resp})
        st.rerun()


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
ap_result = st.session_state.autopilot_result
ap_on = bool(st.session_state.get("autopilot_on", AUTOPILOT_ENABLED))
st.title("Kitchen AI", icon=":material/ramen_dining:")
st.markdown(
    (":green-badge[Autopilot on] " if ap_on else ":gray-badge[Autopilot paused] ")
    + ":blue-badge[Real sales data] "
    + ":violet-badge[3 agents] "
    + (f":orange-badge[{len(pending_escalations(ap_result))} waiting on you]"
       if pending_escalations(ap_result) else ":green-badge[Nothing waiting]")
)
st.caption("Less waste, lower cost, zero busywork — the AI runs the day and asks you only for high-risk calls.")

# Show error if autopilot failed (e.g. missing data file on Streamlit Cloud)
if st.session_state.get("autopilot_error"):
    st.error(
        "⚠️ **AI cycle couldn't start — data file not found.**\n\n"
        "The app needs your sales data to run the AI agents. "
        "Please upload your `cafeteria_sales.csv` to `data/raw/` in your GitHub repo, "
        "or use the **Daily Waste Log** tab to enter data manually.\n\n"
        f"Error: {st.session_state.autopilot_error}"
    )

render_sidebar()

# ---------------------------------------------------------------------------
# Main navigation
# ---------------------------------------------------------------------------
tab_today, tab_kitchen, tab_students, tab_insights, tab_chat = st.tabs(
    ["Today", "Kitchen", "Students", "Insights", "Ask AI"]
)
with tab_today:
    render_today()
with tab_kitchen:
    render_kitchen()
with tab_students:
    render_students()
with tab_insights:
    render_insights()
with tab_chat:
    render_chat()

st.caption("Kitchen AI — the AI does the work, you make the calls. Less waste, lower cost.")

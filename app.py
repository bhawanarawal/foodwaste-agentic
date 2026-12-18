"""Kitchen AI — Simple Waste Reduction Dashboard"""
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

from agents.kitchen_agent import KitchenAgent
from agents.llm_client import LLMClient
from autopilot import Autopilot

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Kitchen AI — Waste Control",
    page_icon=":material/analytics:",
    layout="wide",
)

# Hide Streamlit's built-in Deploy button
st.markdown("""
<style>
.stDeployButton {display: none !important;}
[data-testid="stDeployButton"] {display: none !important;}
.stAppDeployButton {display: none !important;}
button[kind="secondary"][data-testid="baseButton-header"] {display: none !important;}
</style>
""", unsafe_allow_html=True)

st.components.v1.html("""
<script>
setTimeout(() => {
    const btns = window.parent.document.querySelectorAll('button');
    btns.forEach(b => {
        if (b.innerText.includes('Deploy')) {
            b.style.display = 'none';
        }
    });
}, 1000);
</script>
""", height=0, width=0)

# ---------------------------------------------------------------------------
# Config & cached resources
# ---------------------------------------------------------------------------
@st.cache_resource
def load_config() -> dict:
    with open("config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@st.cache_resource
def get_kitchen_agent() -> KitchenAgent:
    return KitchenAgent("config.yaml")


@st.cache_resource
def get_llm_client() -> LLMClient:
    return LLMClient("config.yaml")


cfg = load_config()
kitchen: KitchenAgent = get_kitchen_agent()
llm_client = get_llm_client()

menu_items_cfg = cfg.get("menu_items", [])
default_buffer_pct = int(cfg.get("safety_buffer_pct", 0.10) * 100)

# Default menu mix (equal share)
default_menu_mix = {}
if menu_items_cfg:
    n = len(menu_items_cfg)
    base_share = 100 // n
    remainder = 100 % n
    for i, m in enumerate(menu_items_cfg):
        default_menu_mix[m["name"]] = base_share + (1 if i < remainder else 0)

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
DEFAULTS = {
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
    "today_log_entries": {},
    "today_log_saved": False,
    "messages": [],
    "decided_actions": set(),
    "rescue_choice": {},
    "btn_plan_generated": False,
    "btn_prep_accepted": False,
    "btn_prep_rejected": False,
    "btn_expiry_saved": False,
    "btn_log_saved": False,
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# Seed initial inventory on first run — start empty; stock comes only from received supplier orders
if st.session_state.inventory is None or not st.session_state.inventory:
    suppliers = cfg.get("suppliers", [])
    for s in suppliers:
        ing = s["ingredient"]
        kitchen.set_inventory(ing, 0.0)
    st.session_state.inventory = kitchen.get_inventory()

if "messages" not in st.session_state:
    st.session_state.messages = []

if "kitchen" not in st.session_state:
    st.session_state.kitchen = get_kitchen_agent()

kitchen: KitchenAgent = st.session_state.kitchen

# ---------------------------------------------------------------------------
# Autopilot
# ---------------------------------------------------------------------------
AUTOPILOT_ENABLED = bool(cfg.get("autopilot", {}).get("enabled", True))


def run_autopilot(force: bool = False) -> dict:
    ap = Autopilot("config.yaml", kitchen=kitchen)
    result = ap.run(force=force)
    st.session_state.autopilot_result = result
    st.session_state.expected_covers = result["covers"]
    st.session_state.menu_mix = result["menu_mix"]
    st.session_state.mix_version = int(st.session_state.get("mix_version", 0)) + 1
    st.session_state.prep_list = result["prep_list"]
    st.session_state.supplier_orders = result["orders"]
    st.session_state.inventory = kitchen.get_inventory()
    shelf_life = {m["name"]: m.get("shelf_life_days", 1) for m in menu_items_cfg}
    kitchen.raise_alerts(st.session_state.inventory, shelf_life)
    st.session_state.kitchen_alerts = kitchen.alerts
    st.session_state.plan_generated = True
    st.session_state.ai_plan_locked = False
    return result


if AUTOPILOT_ENABLED and st.session_state.autopilot_result is None:
    try:
        run_autopilot()
    except Exception as exc:
        st.session_state.autopilot_error = str(exc)
        st.session_state.autopilot_result = None


# ---------------------------------------------------------------------------
# Chat helpers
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
    t = text.lower()
    keywords = ("people", "persons", "guests", "covers", "students", "staff", "event", "visitors")
    if not any(k in t for k in keywords):
        return None
    m = re.search(
        r"(\d+)\s*(?:[a-z]+\s*){0,2}(?:people|persons|guests|covers|students|staff|visitors)", t
    )
    if m:
        n = int(m.group(1))
    else:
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
    st.session_state.supplier_orders = kitchen.generate_orders(
        prep, recipes, kitchen.get_inventory(), cfg.get("suppliers", [])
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
    covers = int(st.session_state.expected_covers)
    mix = dict(st.session_state.menu_mix)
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

    shelf_life = {m["name"]: m.get("shelf_life_days", 1) for m in menu_items_cfg}
    kitchen.raise_alerts(current_stock, shelf_life)
    st.session_state.kitchen_alerts = kitchen.alerts

    st.session_state.ai_plan_locked = False
    st.session_state.plan_generated = True


def pending_escalations(ap_result: dict | None) -> list[dict]:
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
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## Kitchen AI")
    st.divider()
    st.caption("TODAY'S PLAN")
    st.session_state.expected_covers = st.number_input(
        "Expected customers",
        min_value=10,
        max_value=2000,
        value=int(st.session_state.expected_covers),
        step=10,
        help="How many customers do you expect today?",
    )
    st.session_state.buffer_pct = st.slider(
        "Safety buffer (% extra food)",
        min_value=0,
        max_value=40,
        value=int(st.session_state.buffer_pct),
        step=5,
        help="Extra portions cooked just in case.",
    )
    if st.session_state.btn_plan_generated:
        st.button("✓ Plan Generated", key="btn_plan", disabled=True, width="stretch")
    else:
        if st.button("Generate today's plan", icon=":material/play_arrow:", type="primary", width="stretch"):
            generate_plan_from_controls()
            st.session_state.btn_plan_generated = True
            st.toast("Plan generated")
            st.rerun()

# ---------------------------------------------------------------------------
# Tabs: Today | Insights | Ask AI
# ---------------------------------------------------------------------------
tab_today, tab_insights, tab_chat = st.tabs(["Today", "Insights", "Ask AI"])

# ===========================================================================
# TODAY TAB
# ===========================================================================
with tab_today:
    ap_result = st.session_state.autopilot_result
    pending = pending_escalations(ap_result)

    if ap_result:
        conf = ap_result.get("confidence", {})
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Planning for", ap_result.get("plan_date", "—"), f"{ap_result.get('covers', 0)} covers")
        with c2:
            st.metric("Forecast confidence", f"{conf.get('confidence', 0)}%", conf.get("label", "n/a"))
        with c3:
            st.metric("Handled by AI", len(ap_result.get("approved", [])), "actions")
        with c4:
            st.metric("Needs you", len(pending), "high-risk")

    if pending:
        st.markdown("### :material/gavel: Waiting for your decision")
        st.caption("High-risk actions (donations, large discounts) need your approval.")
        for i, p in enumerate(pending):
            esc_key = f"esc_{p.get('action_type','action')}_{p.get('ingredient')}_{i}"
            left, right = st.columns([4, 1], vertical_alignment="center")
            with left:
                st.warning(f"**{p.get('action_type','action').title()} · {p.get('ingredient')}** — {p.get('reason','')}")
            with right:
                if esc_key in st.session_state.decided_actions:
                    st.button("✓ Decided", key=esc_key, disabled=True, width="stretch")
                else:
                    if st.button("Approve", key=f"{esc_key}_approve", type="primary", width="stretch"):
                        kitchen.decide(p, "approved", "manager", date=ap_result.get("reconcile_date"))
                        st.session_state.decided_actions.add(esc_key)
                        st.toast("Approved")
                        st.rerun()
                    if st.button("Reject", key=f"{esc_key}_reject", width="stretch"):
                        kitchen.decide(p, "rejected", "manager", date=ap_result.get("reconcile_date"))
                        st.session_state.decided_actions.add(esc_key)
                        st.toast("Rejected")
                        st.rerun()

    # Impact KPIs
    impact = kitchen.impact_summary()
    k1, k2, k3, k4 = st.columns(4, border=True)
    with k1:
        st.metric("Food rescued", f"{impact['kg_saved']:.1f} kg")
    with k2:
        st.metric("Money saved", f"£{impact['gbp_saved']:.0f}")
    with k3:
        st.metric("CO₂ avoided", f"{impact['co2_saved_kg']:.1f} kg")
    with k4:
        st.metric("Meals donated", f"{impact['meals_donated']:.0f}")

    # Prep plan
    st.subheader("Prep plan — How much to prepare")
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

    edited = st.data_editor(
        plan_df,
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

    c1, c2 = st.columns(2)
    with c1:
        if st.session_state.btn_prep_accepted:
            st.button("✓ Plan Accepted", key="btn_accept_prep", disabled=True, width="stretch")
        else:
            if st.button("Accept prep plan", icon=":material/check_circle:", type="primary", width="stretch"):
                changes = edited[edited["Your prep qty"] != edited["AI prep qty"]]
                st.session_state.decisions.append(
                    {
                        "time": datetime.now().strftime("%H:%M"),
                        "action": f"Accepted prep plan ({len(changes)} manual changes)",
                    }
                )
                st.session_state.ai_plan_locked = True
                st.session_state.btn_prep_accepted = True
                st.toast("Prep plan locked")
                st.rerun()
    with c2:
        if st.session_state.btn_prep_rejected:
            st.button("✓ Plan Rejected", key="btn_reject_prep", disabled=True, width="stretch")
        else:
            if st.button("Reject plan", icon=":material/cancel:", width="stretch"):
                st.session_state.ai_plan_locked = False
                st.session_state.plan_generated = False
                st.session_state.prep_list = None
                st.session_state.supplier_orders = None
                st.session_state.btn_prep_rejected = True
                st.toast("Plan rejected — regenerate when ready")
                st.rerun()

    # Supplier orders
    orders = st.session_state.supplier_orders
    if orders is not None and len(orders) > 0:
        order_total = float(orders["total_cost_gbp"].sum()) if "total_cost_gbp" in orders else 0.0
        with st.expander(
            f"Supplier orders — {len(orders)} lines · £{order_total:,.0f}", expanded=False
        ):
            display_orders = orders.copy().rename(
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

    # Ingredient Required
    st.subheader("Ingredient Required")
    st.caption("Estimated from sales forecast × recipes (config.yaml). Not real stock levels.")
    
    prep_list = st.session_state.prep_list
    recipes = {m["name"]: m.get("ingredients", {}) for m in menu_items_cfg}
    
    if prep_list is not None and len(prep_list) > 0:
        ingredient_usage = {}
        for _, row in prep_list.iterrows():
            item = row["menu_item"]
            prep_qty = row["prep_qty"]
            item_recipes = recipes.get(item, {})
            for ingredient, per_portion in item_recipes.items():
                if ingredient not in ingredient_usage:
                    ingredient_usage[ingredient] = 0
                ingredient_usage[ingredient] += prep_qty * per_portion
        
        suppliers = {s["ingredient"]: s for s in cfg.get("suppliers", [])}
        rows = []
        for ingredient, needed_kg in sorted(ingredient_usage.items()):
            supp = suppliers.get(ingredient, {})
            min_order = supp.get("min_order_kg", 0)
            order_qty = max(min_order, round(needed_kg, 2)) if min_order > 0 else round(needed_kg, 2)
            rows.append({
                "Ingredient": ingredient,
                "Needed (kg)": round(needed_kg, 2),
                "Min Order (kg)": min_order,
                "Order (kg)": round(order_qty, 2),
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.info("Generate today's plan to see ingredient requirements.")

    # Today's Log
    st.subheader("Today's Log")
    st.caption("Enter what was prepared and sold today. Leftover = Prepared − Sold.")

    log_entries = {}
    for item in [m["name"] for m in menu_items_cfg]:
        st.markdown(f"**{item}**")
        c1, c2, c3 = st.columns([1, 1, 1.5])
        with c1:
            prepared = st.number_input(
                "Prepared",
                min_value=0,
                value=0,
                step=1,
                key=f"log_prep_{item}",
                label_visibility="collapsed",
            )
        with c2:
            sold = st.number_input(
                "Sold",
                min_value=0,
                value=0,
                step=1,
                key=f"log_sold_{item}",
                label_visibility="collapsed",
            )
        with c3:
            leftover = max(0, prepared - sold)
            if leftover > 0:
                st.markdown(f":warning: **{leftover} left**")
            else:
                st.markdown(":white_check_mark: All sold")
        log_entries[item] = {"prepared": prepared, "sold": sold, "leftover": leftover}
        st.divider()

    if st.session_state.btn_log_saved:
        st.button("✓ Log Saved", key="btn_save_log", disabled=True, width="stretch")
    else:
        if st.button("💾 Save Today's Log", type="primary", width="stretch"):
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
                st.session_state.btn_log_saved = True
                st.success("Today's log saved!")
                st.rerun()
            else:
                st.warning("Enter at least one dish.")

    # Waste Reduction
    st.subheader("Waste Reduction — Rescue Leftovers")

    leftovers = {}
    for item, e in log_entries.items():
        if e["leftover"] > 0:
            leftovers[item] = {
                "prepared": e["prepared"],
                "actual": e["sold"],
                "waste": e["leftover"],
                "waste_gbp": e["leftover"],
                "reason": "Daily entry",
            }

    if leftovers:
        st.markdown("Choose **one** rescue action per leftover item:")
        for item, q in leftovers.items():
            st.markdown(f"**{item}** — {q['waste']:.0f} portions leftover")
            choice_key = f"rescue_{item}"

            if choice_key in st.session_state.decided_actions:
                chosen = st.session_state.rescue_choice.get(item, "action")
                st.button(f"✓ {chosen.title()} Approved", key=f"done_{item}", disabled=True, width="stretch")
                st.divider()
            else:
                c1, c2, c3 = st.columns(3)

                with c1:
                    if st.button("🏷️ Discount", key=f"disc_btn_{item}", width="stretch"):
                        prop = {
                            "action_type": "discount",
                            "ingredient": item,
                            "excess_kg": q["waste"],
                            "proposed_discount_pct": 30,
                            "tier": "medium",
                            "reason": f"{q['waste']:.0f} portions of {item} leftover; suggest 30% off to clear before close.",
                            "decision": "pending",
                        }
                        kitchen.decide(prop, "approved", "manager")
                        st.session_state.decided_actions.add(choice_key)
                        st.session_state.rescue_choice[item] = "discount"
                        st.toast("Discount approved")
                        st.rerun()

                with c2:
                    if st.button("🍱 Donate", key=f"don_btn_{item}", width="stretch"):
                        prop = {
                            "action_type": "donate",
                            "ingredient": item,
                            "portions": q["waste"],
                            "recipient": "Local Food Bank",
                            "pickup_time": "17:30",
                            "tier": "high",
                            "reason": f"{q['waste']:.0f} portions of {item} will go to waste; suggest donation to Local Food Bank.",
                            "decision": "pending",
                        }
                        kitchen.decide(prop, "approved", "manager")
                        st.session_state.decided_actions.add(choice_key)
                        st.session_state.rescue_choice[item] = "donation"
                        st.toast("Donation approved")
                        st.rerun()

                with c3:
                    if st.button("♻️ Repurpose", key=f"rep_btn_{item}", width="stretch"):
                        repurpose_map = cfg.get("waste_action", {}).get("repurpose_map", {})
                        suggested = "another dish"
                        ingredient_lower = item.lower()
                        for key, dish in repurpose_map.items():
                            if key.lower().rstrip("s") in ingredient_lower:
                                suggested = dish
                                break
                        prop = {
                            "action_type": "repurpose",
                            "ingredient": item,
                            "portions": q["waste"],
                            "suggested_dish": suggested,
                            "tier": "medium",
                            "reason": f"{q['waste']:.0f} portions of {item} leftover; repurpose as {suggested} tomorrow.",
                            "decision": "pending",
                        }
                        kitchen.decide(prop, "approved", "manager")
                        st.session_state.decided_actions.add(choice_key)
                        st.session_state.rescue_choice[item] = "repurpose"
                        st.toast("Repurpose approved")
                        st.rerun()
                st.divider()
    else:
        st.info("No leftovers logged yet. Save Today's Log to see waste reduction options.")

    # Decision log
    st.subheader("Decision Log")
    if st.session_state.decisions:
        st.dataframe(pd.DataFrame(st.session_state.decisions), hide_index=True, width="stretch")
    else:
        st.caption("No decisions yet.")

# ===========================================================================
# INSIGHTS TAB — Weekly report
# ===========================================================================
with tab_insights:
    st.subheader("Weekly Report")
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

    st.divider()
    st.subheader("Agent Decision Log")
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
        st.info("No agent decisions recorded yet.")

# ===========================================================================
# ASK AI TAB — Chat with LLM
# ===========================================================================
with tab_chat:
    st.subheader("Ask the AI")
    st.caption("Ask about waste, orders, forecasts, or say 'we have 50 extra people at 1pm' to replan.")

    if not st.session_state.messages:
        selected = st.pills(
            "Try asking",
            list(SUGGESTIONS.keys()),
            label_visibility="collapsed",
            key="suggestion_pills",
        )
        if selected:
            st.session_state.messages.append({"role": "user", "content": SUGGESTIONS[selected]})
            st.rerun()

    with st.container(height=440, border=True):
        if not st.session_state.messages:
            st.caption("No messages yet — try a suggestion above or ask below.")
        for msg in st.session_state.messages:
            with st.chat_message(
                msg["role"],
                avatar=":material/person:" if msg["role"] == "user" else ":material/smart_toy:",
            ):
                st.write(msg["content"])

    typed = st.chat_input("Ask about waste, orders, or say 'we have 50 extra people at 1pm'...")
    if typed:
        st.session_state.messages.append({"role": "user", "content": typed})
        with st.spinner("Thinking..."):
            delta = _parse_covers_change(typed)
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
                resp = llm_client.chat(messages)
        st.session_state.messages.append({"role": "assistant", "content": resp})
        st.rerun()
"""Test pipeline with real Kaggle Train.csv data."""

import pandas as pd
from agents.data_agent import DataAgent
from agents.kitchen_agent import KitchenAgent
from orchestrator import Orchestrator

# Load real Kaggle data
df = pd.read_csv("data/raw/Train.csv")
df["Date"] = pd.to_datetime(df["Date"])
print(f"Loaded {len(df)} rows from Train.csv")
print(f"Date range: {df['Date'].min()} to {df['Date'].max()}")
print(f"Target (employees_count) stats: mean={df['employees_count'].mean():.1f}, min={df['employees_count'].min()}, max={df['employees_count'].max()}")
print()

# Test DataAgent
agent = DataAgent("config.yaml")
cleaned = agent.clean(df)
print(f"After clean: {len(cleaned)} rows")

featured = agent.add_features(cleaned)
print(f"After add_features: {featured.shape}")
print(f"Feature columns: {list(featured.columns)}")

warnings = agent.validate(featured)
print(f"Validation warnings: {warnings}")
print()

# Test KitchenAgent with aggregate daily forecast
kitchen = KitchenAgent("config.yaml")
forecast_df = pd.DataFrame({
    "date": ["2024-01-15"],
    "menu_item": ["default"],
    "forecast": [float(cleaned["employees_count"].mean())],
})
prep = kitchen.generate_prep_list(forecast_df, None, safety_buffer_pct=0.10)
print(f"Prep list: {len(prep)} items")
print(prep)

orders = kitchen.generate_orders(
    prep,
    {m["name"]: m.get("ingredients", {}) for m in kitchen.config["menu_items"]},
    kitchen.get_inventory(),
    kitchen.config["suppliers"],
)
print(f"Orders: {len(orders)} items")
if len(orders):
    print(orders[["ingredient", "order_qty_kg", "total_cost_gbp", "needs_approval"]].head())
print()

# Test Orchestrator
orch = Orchestrator("config.yaml")
past_data = df[df["Date"] < pd.Timestamp("2024-01-15")]
result = orch.run_day("2024-01-15", past_data)
log_row = result["log_row"]
print(f"Orchestrator run_day: date={log_row['date']}, prep_items={log_row['n_prep_items']}, orders={log_row['n_orders']}, cost=£{log_row['total_order_cost_gbp']}")

print("\nReal data pipeline test PASSED")

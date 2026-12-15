"""End-to-end integration test with sample data."""

import pandas as pd
from agents.data_agent import DataAgent
from agents.kitchen_agent import KitchenAgent
from orchestrator import Orchestrator


def test_full_pipeline():
    # Load sample data
    df = pd.read_csv("data/raw/cafeteria_sales.csv")
    df["date"] = pd.to_datetime(df["date"])
    assert len(df) > 0, "No data loaded"
    print(f"Loaded {len(df)} rows")

    # Test DataAgent
    agent = DataAgent("config.yaml")
    cleaned = agent.clean(df)
    assert len(cleaned) > 0
    print(f"After clean: {len(cleaned)} rows")

    featured = agent.add_features(cleaned)
    assert "lag_1" in featured.columns
    assert "lag_7" in featured.columns
    assert "rolling_7_mean" in featured.columns
    assert "is_holiday" in featured.columns
    print(f"After add_features: {featured.shape}")

    warnings = agent.validate(featured)
    print(f"Validation warnings: {warnings}")

    # Test KitchenAgent
    kitchen = KitchenAgent("config.yaml")
    # forecast_df with one row per menu item (as orchestrator produces)
    forecast_df = pd.DataFrame({
        "date": ["2024-01-15"] * 8,
        "menu_item": ["Pasta", "Chicken Curry", "Vegetarian Lasagne", "Fish & Chips",
                      "Beef Burger", "Jacket Potato", "Salad Bowl", "Soup of the Day"],
        "forecast": [50.0, 40.0, 25.0, 30.0, 35.0, 20.0, 15.0, 18.0],
    })
    prep = kitchen.generate_prep_list(forecast_df, None, safety_buffer_pct=0.10)
    assert len(prep) == 8  # 8 menu items, one prep entry each
    print(f"Prep list: {len(prep)} items")

    orders = kitchen.generate_orders(
        prep,
        {m["name"]: m.get("ingredients", {}) for m in kitchen.config["menu_items"]},
        kitchen.get_inventory(),
        kitchen.config["suppliers"],
    )
    print(f"Orders: {len(orders)} items")

    alerts = kitchen.raise_alerts(
        kitchen.get_inventory(),
        {m["name"]: m.get("shelf_life_days", 1) for m in kitchen.config["menu_items"]},
    )
    print(f"Alerts: {len(alerts)}")

    # Test Orchestrator
    orch = Orchestrator("config.yaml")
    past_data = df[df["date"] < pd.Timestamp("2024-01-15")]
    result = orch.run_day("2024-01-15", past_data)
    log_row = result["log_row"]
    assert log_row["date"] == "2024-01-15"
    assert log_row["n_prep_items"] > 0
    print(f"Orchestrator run_day: date={log_row['date']}, prep_items={log_row['n_prep_items']}, orders={log_row['n_orders']}")

    print("\nEnd-to-end integration test PASSED")


if __name__ == "__main__":
    test_full_pipeline()
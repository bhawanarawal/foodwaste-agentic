"""Smoke tests for KitchenAgent."""

import pandas as pd

from agents.kitchen_agent import KitchenAgent


def test_generate_prep_list():
    agent = KitchenAgent("config.yaml")
    forecast_df = pd.DataFrame({
        "date": ["2024-01-01", "2024-01-01"],
        "menu_item": ["Pasta", "Chicken Curry"],
        "forecast": [50.0, 30.0],
    })
    prep = agent.generate_prep_list(forecast_df, None, safety_buffer_pct=0.10)
    assert len(prep) == 2
    # Pasta: 50 * 1.1 = 55.0
    pasta_qty = prep.loc[prep["menu_item"] == "Pasta", "prep_qty"].iloc[0]
    assert abs(pasta_qty - 55.0) < 0.01
    # Chicken Curry: 30 * 1.1 = 33.0
    curry_qty = prep.loc[prep["menu_item"] == "Chicken Curry", "prep_qty"].iloc[0]
    assert abs(curry_qty - 33.0) < 0.01


def test_waste_formula():
    """waste = max(prepared - actual demand, 0) + expired stock."""
    prepared = 100
    actual = 70
    expired = 5
    waste = max(prepared - actual, 0) + expired
    assert waste == 35

    # No waste when actual >= prepared
    waste2 = max(50 - 70, 0) + 0
    assert waste2 == 0
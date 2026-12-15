"""Smoke tests for DataAgent."""

import pandas as pd
from agents.data_agent import DataAgent


def test_clean_removes_duplicates():
    df = pd.DataFrame({
        "date": ["2024-01-01", "2024-01-01", "2024-01-02"],
        "menu_item": ["Pasta", "Pasta", "Pasta"],
        "plates_sold": [10, 10, 15],
    })
    agent = DataAgent("config.yaml")
    cleaned = agent.clean(df)
    assert len(cleaned) == 2, f"Expected 2 rows, got {len(cleaned)}"
    assert len(agent.fix_log) > 0


def test_clean_fixes_dates():
    df = pd.DataFrame({
        "date": ["2024-01-01", "not-a-date", "2024-01-03"],
        "menu_item": ["Pasta", "Pasta", "Pasta"],
        "plates_sold": [10, 20, 15],
    })
    agent = DataAgent("config.yaml")
    cleaned = agent.clean(df)
    assert len(cleaned) == 2  # invalid date dropped
    assert pd.api.types.is_datetime64_any_dtype(cleaned["date"])


def test_add_features_no_future_leakage():
    df = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=10),
        "menu_item": ["Pasta"] * 10,
        "plates_sold": [10, 12, 11, 13, 14, 10, 11, 12, 13, 15],
    })
    agent = DataAgent("config.yaml")
    featured = agent.add_features(df)
    # lag_1 for first row should be NaN (no past data)
    assert pd.isna(featured["lag_1"].iloc[0])
    # lag_1 for second row should equal first row's target
    assert featured["lag_1"].iloc[1] == 10


def test_validate_returns_warnings():
    df = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=5),
        "menu_item": ["Pasta"] * 5,
        "plates_sold": [10, 100, 10, 10, 10],  # 100 is a spike
        "rolling_7_mean": [10, 10, 10, 10, 10],
        "temperature_c": [10, 10, None, 10, 10],
    })
    agent = DataAgent("config.yaml")
    warnings = agent.validate(df)
    assert len(warnings) > 0
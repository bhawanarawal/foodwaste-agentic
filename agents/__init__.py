"""Agentic AI agents for cafeteria food waste reduction.

All agents live in this folder:

- DataAgent      (data_agent.py)  — cleans & validates raw sales data
- DemandPredictor (demand_predictor.py) — forecasts demand & menu mix
- KitchenAgent   (kitchen_agent.py) — prep lists, supplier orders, inventory, alerts
- LLMClient      (llm_client.py)  — LLM connection for the Ask AI chat
"""

from .data_agent import DataAgent
from .demand_predictor import DemandPredictor
from .kitchen_agent import KitchenAgent
from .llm_client import LLMClient

__all__ = ["DataAgent", "DemandPredictor", "KitchenAgent", "LLMClient"]
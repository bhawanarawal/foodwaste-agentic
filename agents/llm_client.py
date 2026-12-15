"""LLM Client — connects agents to an LLM provider (OpenAI / Anthropic / Ollama / mock).

Providers:
    - openai:  OpenAI Chat Completions API (or any OpenAI-compatible endpoint)
    - anthropic: Anthropic Messages API
    - ollama:  local Ollama /api/chat endpoint
    - mock:    rule-based fallback (no API key needed, works offline)

Reads configuration from config.yaml under the ``llm`` key, falling back to
environment variables for API keys.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import requests
import yaml

logger = logging.getLogger(__name__)


class LLMClient:
    """Simple LLM client with multiple provider support."""

    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = config_path
        self.config: dict[str, Any] = {}
        self.provider = "mock"
        self.model = "mock"
        self.api_key = ""
        self.base_url = ""
        self.temperature = 0.3
        self.enabled = False
        self._load_config()

    # ------------------------------------------------------------------
    # Config
    # ------------------------------------------------------------------
    def _load_config(self) -> None:
        path = Path(self.config_path)
        if not path.exists():
            logger.warning(
                "Config %s not found — LLM running in mock mode", self.config_path
            )
            self.enabled = False
            return
        with open(path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f) or {}

        llm_cfg = self.config.get("llm", {}) or {}
        self.provider = str(llm_cfg.get("provider", "mock"))
        self.model = str(llm_cfg.get("model", "mock"))
        self.api_key = (
            llm_cfg.get("api_key", "")
            or os.getenv("OPENAI_API_KEY", "")
            or os.getenv("ANTHROPIC_API_KEY", "")
        )
        self.base_url = str(llm_cfg.get("base_url", ""))
        self.temperature = float(llm_cfg.get("temperature", 0.3))

        if self.provider == "mock" or (self.provider != "ollama" and not self.api_key):
            self.enabled = False
            logger.info("LLM client in mock mode (no live provider configured)")
        else:
            self.enabled = True
            logger.info("LLM client enabled: provider=%s model=%s", self.provider, self.model)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
    ) -> str:
        """Send a chat message and return the assistant's reply."""
        if not self.enabled:
            return self._mock_reply(messages)

        temp = self.temperature if temperature is None else temperature

        if self.provider == "openai":
            return self._chat_openai(messages, temp)
        if self.provider == "anthropic":
            return self._chat_anthropic(messages, temp)
        if self.provider == "ollama":
            return self._chat_ollama(messages, temp)

        return self._mock_reply(messages)

    def generate(self, prompt: str, temperature: float | None = None) -> str:
        """Convenience: single-prompt completion."""
        return self.chat([{"role": "user", "content": prompt}], temperature=temperature)

    # ------------------------------------------------------------------
    # Providers
    # ------------------------------------------------------------------
    def _chat_openai(self, messages, temperature):
        base = self.base_url or "https://api.openai.com"
        url = base.rstrip("/") + "/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=60)
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()
        except Exception as exc:
            logger.exception("OpenAI chat failed: %s", exc)
            # Try to surface the actual OpenAI error message
            error_detail = str(exc)
            if hasattr(exc, "response") and exc.response is not None:
                try:
                    error_detail = exc.response.json().get("error", {}).get("message", str(exc))
                except Exception:
                    error_detail = exc.response.text or str(exc)
            return (
                f"OpenAI API error: {error_detail}. "
                "Check your API key and network connection."
            )

    def _chat_anthropic(self, messages, temperature):
        url = self.base_url or "https://api.anthropic.com/v1/messages"
        system = ""
        user_messages = []
        for m in messages:
            if m["role"] == "system":
                system = m["content"]
            else:
                user_messages.append(m)
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": 1000,
            "temperature": temperature,
            "messages": user_messages,
        }
        if system:
            payload["system"] = system
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=60)
            resp.raise_for_status()
            data = resp.json()
            return data["content"][0]["text"].strip()
        except Exception as exc:
            logger.exception("Anthropic chat failed: %s", exc)
            error_detail = str(exc)
            if hasattr(exc, "response") and exc.response is not None:
                try:
                    error_detail = exc.response.json().get("error", exc.response.text or str(exc))
                except Exception:
                    error_detail = exc.response.text or str(exc)
            return (
                f"Anthropic API error: {error_detail}. "
                "Check your API key and network connection."
            )

    def _chat_ollama(self, messages, temperature):
        base = self.base_url or "http://localhost:11434"
        url = base.rstrip("/") + "/api/chat"
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        }
        try:
            resp = requests.post(url, json=payload, timeout=120)
            resp.raise_for_status()
            data = resp.json()
            return data.get("message", {}).get("content", "").strip()
        except Exception as exc:
            logger.exception("Ollama chat failed: %s", exc)
            error_detail = str(exc)
            if hasattr(exc, "response") and exc.response is not None:
                try:
                    error_detail = exc.response.json().get("error", exc.response.text or str(exc))
                except Exception:
                    error_detail = exc.response.text or str(exc)
            return (
                f"Ollama API error: {error_detail}. "
                "Make sure Ollama is running (ollama serve) and the model is pulled (ollama pull llama3.2)."
            )

    # ------------------------------------------------------------------
    # Mock fallback
    # ------------------------------------------------------------------
    def _mock_reply(self, messages, is_error: bool = False) -> str:
        """Rule-based fallback when no live LLM is configured or API call fails."""
        user_text = ""
        for m in reversed(messages):
            if m["role"] == "user":
                user_text = m["content"]
                break
        text_lower = user_text.lower()

        if "waste" in text_lower:
            return (
                "Cook closer to expected covers, keep a 10% safety buffer, "
                "check expiry dates daily, and use leftovers in tomorrow's specials."
            )
        if "order" in text_lower or "supplier" in text_lower:
            return (
                "Approve orders under the £300 manager threshold automatically; "
                "flag anything above for manual review."
            )
        if "alert" in text_lower or "expir" in text_lower:
            return (
                "Use items expiring today in today's specials; discount items "
                "expiring in 1–2 days; freeze anything with longer shelf life."
            )
        if "forecast" in text_lower or "demand" in text_lower:
            return (
                "Demand is forecast from recent sales history plus calendar, "
                "weather, and lag features. Review SHAP charts for key drivers."
            )
        if "learn" in text_lower or "retrain" in text_lower:
            return (
                "The model retrains weekly on accumulated sales data so forecasts "
                "improve over time as more history is collected."
            )
        if is_error:
            return (
                "The AI assistant is temporarily unavailable (API rate limit or "
                "connection issue). Please try again in a moment."
            )
        return (
            "I'm running in mock mode (no live LLM configured). "
            "Add an OpenAI/Anthropic/Ollama key to config.yaml for real AI responses."
        )

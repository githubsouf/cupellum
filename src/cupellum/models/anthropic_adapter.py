"""Anthropic Claude - messages API.

Two uses in this platform:
  1. a model under test, like any other adapter
  2. the engine behind the DeepEval judge (see evaluation/deepeval_metrics.py),
     which is useful when you have a Claude key and no OpenAI key
"""
from __future__ import annotations

import httpx

from ..config import settings
from .base import ModelAdapter

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2023-06-01"


class AnthropicModel(ModelAdapter):
    provider = "anthropic"

    def __init__(self, name: str | None = None, api_key: str | None = None, **kw):
        super().__init__(name or settings.anthropic_model, **kw)
        # the newest Claude models reject `temperature` outright. We do not guess
        # from the model name (that list changes every month): we send it, and if
        # the API says it is deprecated we remember it and retry without it.
        self._send_temperature = True
        self.api_key = api_key or settings.anthropic_api_key
        if not self.api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and fill it, "
                "or run against the fake model: --model fake"
            )

    def _headers(self) -> dict:
        return {
            "x-api-key": self.api_key,
            "anthropic-version": API_VERSION,
            "content-type": "application/json",
        }

    def _payload(self, prompt: str, system: str | None) -> dict:
        payload = {
            "model": self.name,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if self._send_temperature:
            payload["temperature"] = self.temperature
        if system:
            # Claude takes the system prompt as a top-level field, not as a message
            payload["system"] = system
        return payload

    def _post(self, payload: dict) -> httpx.Response:
        return httpx.post(
            API_URL, json=payload, headers=self._headers(), timeout=settings.request_timeout_s
        )

    def _complete(self, prompt: str, system: str | None) -> tuple[str, dict]:
        resp = self._post(self._payload(prompt, system))
        if resp.status_code == 400 and "temperature" in resp.text:
            self._send_temperature = False
            resp = self._post(self._payload(prompt, system))
        resp.raise_for_status()
        data = resp.json()
        # content is a list of blocks; keep the text ones
        blocks = data.get("content", [])
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        return text, {"usage": data.get("usage", {}), "id": data.get("id"),
                      "stop_reason": data.get("stop_reason")}


def list_models(api_key: str | None = None) -> list[str]:
    """Ask the API which model ids exist - handy, model names change often."""
    key = api_key or settings.anthropic_api_key
    if not key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set")
    resp = httpx.get(
        "https://api.anthropic.com/v1/models",
        headers={"x-api-key": key, "anthropic-version": API_VERSION},
        timeout=settings.request_timeout_s,
    )
    resp.raise_for_status()
    return [m["id"] for m in resp.json().get("data", [])]

"""Mistral AI chat completions."""
from __future__ import annotations

import httpx

from ..config import settings
from .base import ModelAdapter

API_URL = "https://api.mistral.ai/v1/chat/completions"


class MistralModel(ModelAdapter):
    provider = "mistral"

    def __init__(self, name: str | None = None, api_key: str | None = None, **kw):
        super().__init__(name or settings.mistral_model, **kw)
        self.api_key = api_key or settings.mistral_api_key
        if not self.api_key:
            raise RuntimeError(
                "MISTRAL_API_KEY is not set. Copy .env.example to .env and fill it, "
                "or run against the fake model: --model fake"
            )

    def _complete(self, prompt: str, system: str | None) -> tuple[str, dict]:
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        payload = {
            "model": self.name,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        resp = httpx.post(
            API_URL, json=payload, headers=headers, timeout=settings.request_timeout_s
        )
        resp.raise_for_status()
        data = resp.json()
        text = data["choices"][0]["message"]["content"]
        return text, {"usage": data.get("usage", {}), "id": data.get("id")}

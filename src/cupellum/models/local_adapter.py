"""Local models through Ollama (http://localhost:11434).

Optional. Useful to compare an API model against something that costs nothing.
"""
from __future__ import annotations

import httpx

from ..config import settings
from .base import ModelAdapter


class OllamaModel(ModelAdapter):
    provider = "ollama"

    def __init__(self, name: str = "llama3", host: str = "http://localhost:11434", **kw):
        super().__init__(name, **kw)
        self.host = host.rstrip("/")

    def _complete(self, prompt: str, system: str | None) -> tuple[str, dict]:
        payload = {
            "model": self.name,
            "prompt": prompt,
            "system": system or "",
            "stream": False,
            # num_predict caps the reply like max_tokens does for the API adapters; without
            # it a local model can write until the request times out
            "options": {"temperature": self.temperature, "num_predict": self.max_tokens},
        }
        resp = httpx.post(
            f"{self.host}/api/generate", json=payload, timeout=settings.request_timeout_s
        )
        resp.raise_for_status()
        data = resp.json()
        return data.get("response", ""), {"eval_count": data.get("eval_count")}

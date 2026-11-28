"""A deterministic offline model.

Exists so the whole pipeline - runner, metrics, storage, dashboard, CI - can be
tested with zero API key and zero cost. CI runs against this one.
"""
from __future__ import annotations

import hashlib
import json

from .base import ModelAdapter

_CANNED = {
    "capital of france": "Paris",
    "capital of morocco": "Rabat",
    "2+2": "4",
}


class FakeModel(ModelAdapter):
    provider = "fake"

    def __init__(self, name: str = "fake-v1", scripted: dict[str, str] | None = None, **kw):
        super().__init__(name, **kw)
        self.scripted = scripted or {}

    def _complete(self, prompt: str, system: str | None) -> tuple[str, dict]:
        key = prompt.strip().lower()
        if key in self.scripted:
            return self.scripted[key], {"source": "scripted"}
        for needle, answer in _CANNED.items():
            if needle in key:
                return answer, {"source": "canned"}
        if "json" in key or (system or "").lower().count("json"):
            return json.dumps({"answer": "ok", "confidence": 0.9}), {"source": "json"}
        # stable pseudo-answer: same prompt -> same text, forever
        digest = hashlib.sha256(key.encode()).hexdigest()[:8]
        return f"fake answer {digest}", {"source": "hash"}

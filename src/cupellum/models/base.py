"""The contract every model must satisfy.

One interface, so the rest of the platform never knows which vendor it is
talking to. Adding a provider = adding one file, nothing else changes.
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class ModelResponse:
    text: str
    latency_ms: float
    model: str
    raw: dict = field(default_factory=dict)
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


class ModelAdapter(ABC):
    """Base class. `name` is what gets stored in the results database."""

    provider: str = "base"

    def __init__(self, name: str, temperature: float = 0.0, max_tokens: int = 512):
        self.name = name
        self.temperature = temperature
        self.max_tokens = max_tokens

    @property
    def id(self) -> str:
        return f"{self.provider}:{self.name}"

    @abstractmethod
    def _complete(self, prompt: str, system: str | None) -> tuple[str, dict]:
        """Provider call. Returns (text, raw payload). Raises on failure."""

    def generate(self, prompt: str, system: str | None = None) -> ModelResponse:
        """Timed, never raises - a provider error becomes a failed ModelResponse.

        Latency is measured here and not inside each adapter, so the number
        means the same thing for every provider.
        """
        start = time.perf_counter()
        try:
            text, raw = self._complete(prompt, system)
            err = None
        except Exception as exc:  # noqa: BLE001 - a dead API is a result, not a crash
            text, raw, err = "", {}, f"{type(exc).__name__}: {exc}"
        elapsed = (time.perf_counter() - start) * 1000
        return ModelResponse(text=text, latency_ms=elapsed, model=self.id, raw=raw, error=err)

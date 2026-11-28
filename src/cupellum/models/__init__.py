from .anthropic_adapter import AnthropicModel
from .base import ModelAdapter, ModelResponse
from .fake_adapter import FakeModel
from .mistral_adapter import MistralModel

__all__ = ["ModelAdapter", "ModelResponse", "FakeModel", "MistralModel", "AnthropicModel",
           "get_model"]


def get_model(spec: str, **kwargs):
    """Build an adapter from a 'provider:model' string.

    fake                       -> FakeModel (no network, used by the test suite)
    mistral:mistral-small-latest
    claude:claude-haiku-5-5    (anthropic: works too)
    ollama:llama3              -> local server on http://localhost:11434
    """
    provider, _, name = spec.partition(":")
    provider = provider.lower()
    if provider == "fake":
        return FakeModel(name or "fake-v1", **kwargs)
    if provider == "mistral":
        return MistralModel(name or None, **kwargs)
    if provider in {"claude", "anthropic"}:
        return AnthropicModel(name or None, **kwargs)
    if provider == "ollama":
        from .local_adapter import OllamaModel

        return OllamaModel(name or "llama3", **kwargs)
    raise ValueError(
        f"unknown provider: {provider!r} (use fake, mistral, claude or ollama)"
    )

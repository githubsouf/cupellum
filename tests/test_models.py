import pytest

from cupellum.models import FakeModel, get_model
from cupellum.models.base import ModelAdapter


def test_fake_model_is_deterministic():
    m = FakeModel()
    a, b = m.generate("some prompt"), m.generate("some prompt")
    assert a.text == b.text and a.ok


def test_scripted_answers_win():
    m = FakeModel(scripted={"ping": "pong"})
    assert m.generate("ping").text == "pong"


def test_latency_is_measured_by_the_base_class():
    assert FakeModel().generate("x").latency_ms >= 0


def test_a_provider_error_becomes_a_failed_response_not_a_crash():
    class Broken(ModelAdapter):
        provider = "broken"

        def _complete(self, prompt, system):
            raise ConnectionError("API down")

    resp = Broken("x").generate("hello")
    assert not resp.ok and "ConnectionError" in resp.error and resp.text == ""


def test_get_model_factory():
    assert get_model("fake").provider == "fake"
    with pytest.raises(ValueError, match="unknown provider"):
        get_model("openai:gpt-4")


def test_mistral_adapter_refuses_to_start_without_a_key(monkeypatch):
    import cupellum.models.mistral_adapter as mod

    monkeypatch.setattr(mod.settings, "mistral_api_key", None, raising=False)
    with pytest.raises(RuntimeError, match="MISTRAL_API_KEY"):
        mod.MistralModel()

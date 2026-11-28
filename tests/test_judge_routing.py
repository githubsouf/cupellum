import pytest

from cupellum.evaluation.deepeval_metrics import DeepEvalJudge


def test_claude_name_routes_to_the_anthropic_backend(monkeypatch):
    pytest.importorskip("deepeval")  # optional extra: pip install -e .[judge]
    import cupellum.evaluation.deepeval_metrics as mod
    monkeypatch.setattr(mod.settings, "anthropic_api_key", "sk-test", raising=False)
    engine = DeepEvalJudge._judge_engine("claude-haiku-5-5")
    assert type(engine).__name__ == "AnthropicModel"


def test_mistral_name_routes_to_the_openai_compatible_endpoint(monkeypatch):
    pytest.importorskip("deepeval")
    import cupellum.evaluation.deepeval_metrics as mod
    monkeypatch.setattr(mod.settings, "mistral_api_key", "mstrl-test", raising=False)
    engine = DeepEvalJudge._judge_engine("mistral-small-latest")
    assert type(engine).__name__ == "LocalModel"
    assert engine.base_url == "https://api.mistral.ai/v1"


def test_an_unknown_name_is_passed_through_as_a_string():
    assert DeepEvalJudge._judge_engine("gpt-4o-mini") == "gpt-4o-mini"


def test_a_judge_without_its_key_fails_with_a_useful_message(monkeypatch):
    import cupellum.evaluation.deepeval_metrics as mod
    monkeypatch.setattr(mod.settings, "mistral_api_key", None, raising=False)
    with pytest.raises(RuntimeError, match="MISTRAL_API_KEY"):
        DeepEvalJudge._judge_engine("mistral-small-latest")

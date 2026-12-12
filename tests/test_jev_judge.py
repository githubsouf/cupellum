from types import SimpleNamespace

import httpx
import pytest

import cupellum.evaluation.jev_judge as mod
from cupellum.evaluation.jev_judge import JevJudge, is_jev_model


def _case(expected="Paris", context=None):
    return SimpleNamespace(prompt="Capital of France?", expected=expected, context=context)


class _Resp:
    def __init__(self, body, status=200):
        self._body, self.status_code = body, status

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("boom", request=None, response=None)


@pytest.fixture
def sent(monkeypatch):
    """Capture the request and answer with P(yes)=0.9."""
    calls = []

    def fake_post(url, json, headers, timeout):
        calls.append({"url": url, "json": json, "headers": headers})
        name = next(iter(json["questions"]))
        return _Resp({"answers": {name: {"type": "noul", "noul": 0.9}}})

    monkeypatch.setattr(mod.httpx, "post", fake_post)
    return calls


def test_jev_names_are_recognised():
    assert is_jev_model("jev")
    assert is_jev_model("jev-latest")
    assert is_jev_model("typesafe/jev-1.13")
    assert not is_jev_model("claude-haiku-5-5")
    assert not is_jev_model(None)


def test_aliases_resolve_to_openrouter_ids():
    assert JevJudge("jev", api_key="k").model == "typesafe/jev-1.13"
    assert JevJudge("jev-latest", api_key="k").model == "~typesafe/jev-latest"
    assert JevJudge("typesafe/jev-1.13", api_key="k").model == "typesafe/jev-1.13"


def test_missing_key_fails_with_a_useful_message(monkeypatch):
    monkeypatch.setattr(mod.settings, "openrouter_api_key", None, raising=False)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        JevJudge("jev")


def test_correctness_sends_a_noul_question_and_scores_p_yes(sent):
    r = JevJudge("jev", api_key="k")("correctness", "Paris.", _case(), {})
    req = sent[0]
    assert req["url"] == mod.SYSTEMONE_URL
    assert req["headers"]["Authorization"] == "Bearer k"
    assert req["json"]["model"] == "typesafe/jev-1.13"
    assert req["json"]["questions"]["correctness"]["type"] == "noul"
    assert req["json"]["state"]["expected_output"] == "Paris"
    assert r.metric == "deepeval:correctness"
    assert r.score == pytest.approx(0.9) and r.passed


def test_threshold_from_the_check_wins(sent):
    r = JevJudge("jev", api_key="k")("answer_relevancy", "Paris.", _case(), {"threshold": 0.95})
    assert not r.passed


def test_faithfulness_without_context_is_an_error_not_a_call(sent):
    r = JevJudge("jev", api_key="k")("faithfulness", "Paris.", _case(), {})
    assert not r.passed and "retrieval_context" in r.detail
    assert sent == []


def test_http_failure_is_data_not_a_crash(monkeypatch):
    monkeypatch.setattr(mod.httpx, "post", lambda *a, **k: _Resp({}, status=402))
    r = JevJudge("jev", api_key="k")("correctness", "Paris.", _case(), {})
    assert not r.passed and r.detail.startswith("judge error")

"""Jev (TypeSafe) as a judge, called through OpenRouter's System One API.

Jev is not a chat model. It does not write text: it takes a `state` and typed
questions and returns a probability per answer. So it cannot be dropped into
DeepEval's chat backends the way Claude or Mistral are. Instead each
`deepeval:<metric>` check is phrased as one yes/no ("noul") question, and the
score is Jev's P(yes).

Offline: any server that speaks the same API works. llm2jev (MIT) serves open
decision models such as JPT (kirp/jpt-0.8b, kirp/jpt-4b, Qwen3.5 fine-tunes)
on your own machine; set CUPELLUM_JEV_URL=http://127.0.0.1:8080/v1/systemone
and no API key is needed.

What that buys: about two orders of magnitude cheaper and faster than an LLM
judge, with calibrated probabilities. What it costs: no rationale, and on
open-ended quality questions an LLM judge tracks humans better. Use it as a
cheap first pass, or as a second opinion next to a generative judge.

API facts (OpenRouter docs, Dec 2026, endpoint marked alpha upstream):
  POST https://openrouter.ai/api/v1/systemone
  Authorization: Bearer $OPENROUTER_API_KEY
  body     {"model", "state", "questions": {name: {"type": "noul", ...}}}
  response {"answers": {name: {"type": "noul", "noul": <P(true)>}}, "usage": {...}}
"""
from __future__ import annotations

import httpx

from ..config import settings
from .metrics import MetricResult

SYSTEMONE_URL = "https://openrouter.ai/api/v1/systemone"
DEFAULT_JEV_MODEL = "typesafe/jev-1.13"
ALIASES = {"jev": DEFAULT_JEV_MODEL, "jev-latest": "~typesafe/jev-latest"}

# One yes/no question per metric. Same names as the DeepEval checks, so a
# dataset does not change when the judge does.
QUESTIONS = {
    "correctness": {
        "instructions": (
            "Does actual_output convey the same factual answer as expected_output? "
            "Wording may differ; facts may not."
        ),
        "criteria": {
            "true": "same facts as expected_output, nothing contradicting it",
            "false": "a fact is missing, wrong, or contradicts expected_output",
        },
        "needs": "expected_output",
    },
    "answer_relevancy": {
        "instructions": "Does actual_output directly answer the question in input?",
        "criteria": {
            "true": "it addresses what input asks",
            "false": "it is off-topic, evasive, or answers a different question",
        },
        "needs": None,
    },
    "faithfulness": {
        "instructions": (
            "Is every claim in actual_output supported by retrieval_context?"
        ),
        "criteria": {
            "true": "every claim can be found in retrieval_context",
            "false": "at least one claim is not in retrieval_context",
        },
        "needs": "retrieval_context",
    },
}


def is_jev_model(name: str | None) -> bool:
    return bool(name) and name.lower().startswith(
        ("jev", "typesafe/", "~typesafe/", "jpt", "kirp/jpt"))


def _is_local(url: str) -> bool:
    host = httpx.URL(url).host
    return host in ("127.0.0.1", "localhost", "::1")


class JevJudge:
    """Same call shape as DeepEvalJudge: judge(name, text, case, check) -> MetricResult."""

    def __init__(self, model: str | None = None, threshold: float = 0.7,
                 api_key: str | None = None):
        # key check first, so the error is useful before any network call
        self.url = settings.jev_url
        self.api_key = api_key or settings.openrouter_api_key
        if not self.api_key and not _is_local(self.url):
            raise RuntimeError(
                "the Jev judge needs OPENROUTER_API_KEY in .env (Jev is served via OpenRouter), "
                "or CUPELLUM_JEV_URL pointing at a local llm2jev server"
            )
        self.model = ALIASES.get(model or "jev", model)
        self.threshold = threshold

    def __call__(self, name: str, text: str, case, check: dict) -> MetricResult:
        label = f"deepeval:{name}"
        threshold = float(check.get("threshold", self.threshold))
        q = QUESTIONS.get(name)
        if q is None:
            return MetricResult(label, 0.0, False, f"judge error: unknown metric {name!r} for Jev")

        state = {"input": case.prompt, "actual_output": text}
        if case.expected:
            state["expected_output"] = case.expected
        if case.context:
            state["retrieval_context"] = case.context
        if q["needs"] and q["needs"] not in state:
            return MetricResult(label, 0.0, False, f"judge error: {name} needs {q['needs']}")

        payload = {
            "model": self.model,
            "state": state,
            "questions": {
                name: {"type": "noul", "instructions": q["instructions"],
                       "criteria": q["criteria"]},
            },
        }
        try:
            resp = httpx.post(
                self.url,
                json=payload,
                # the OpenRouter key goes to OpenRouter only, never to a custom server
                headers=({"Authorization": f"Bearer {self.api_key}"}
                         if self.api_key and httpx.URL(self.url).host == "openrouter.ai" else {}),
                timeout=settings.request_timeout_s,
            )
            resp.raise_for_status()
            p = float(resp.json()["answers"][name]["noul"])
        except Exception as exc:  # noqa: BLE001 - a judge failure is data, not a crash
            return MetricResult(label, 0.0, False, f"judge error: {exc}"[:300])
        # Jev gives no rationale; the probability is the whole verdict
        return MetricResult(label, p, p >= threshold, f"jev P(yes)={p:.3f}")

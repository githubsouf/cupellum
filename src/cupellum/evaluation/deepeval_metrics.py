"""LLM-as-a-judge metrics (DeepEval). Optional, lazy, and off by default.

Why off by default: a judge calls another model, so it costs money, it is slow,
and its score is itself an estimate with its own bias. Deterministic checks
answer most questions. Turn the judge on with --judge when the property really
is subjective (is this answer relevant? is it grounded in the context?).

Week 7 of the roadmap is about calibrating this against your own human labels.
"""
from __future__ import annotations

from ..config import settings
from .metrics import MetricResult

# Mistral exposes an OpenAI-compatible API, which is how a judge can run on it
# even though DeepEval has no dedicated Mistral backend.
MISTRAL_OPENAI_BASE_URL = "https://api.mistral.ai/v1"


class DeepEvalJudge:
    """Thin wrapper. Import of deepeval happens here, not at module import."""

    def __init__(self, model: str | None = None, threshold: float = 0.7):
        model = model or settings.judge_model
        try:
            from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric, GEval
            from deepeval.test_case import LLMTestCase, LLMTestCaseParams
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "deepeval is not installed. pip install -e .[judge]"
            ) from exc
        self._LLMTestCase = LLMTestCase
        self._params = LLMTestCaseParams
        self._GEval = GEval
        self._relevancy = AnswerRelevancyMetric
        self._faithfulness = FaithfulnessMetric
        self.model = self._judge_engine(model)
        self.threshold = threshold

    @staticmethod
    def _judge_engine(model: str):
        """Route a judge model name to the right DeepEval backend.

        claude-* / anthropic:*  -> DeepEval's AnthropicModel
        mistral-* / mistral:*   -> LocalModel pointed at Mistral's OpenAI-compatible
                                   endpoint (DeepEval ships no Mistral backend, but
                                   https://api.mistral.ai/v1 speaks the OpenAI protocol)
        anything else           -> passed through as a plain string, which DeepEval
                                   reads as an OpenAI model name (needs OPENAI_API_KEY)

        Keeping this in one place is what makes `--judge-model <anything>` work
        without the rest of the codebase knowing which vendor judges.
        """
        name = model.split(":", 1)[-1]
        if model.startswith(("claude", "anthropic")):
            # key check first: the useful error must not depend on deepeval being installed
            if not settings.anthropic_api_key:
                raise RuntimeError(
                    f"judge model {model!r} needs ANTHROPIC_API_KEY in .env"
                )
            from deepeval.models import AnthropicModel

            return AnthropicModel(model=name, api_key=settings.anthropic_api_key)
        if model.startswith("mistral"):
            if not settings.mistral_api_key:
                raise RuntimeError(
                    f"judge model {model!r} needs MISTRAL_API_KEY in .env"
                )
            from deepeval.models import LocalModel

            return LocalModel(
                model=name,
                api_key=settings.mistral_api_key,
                base_url=MISTRAL_OPENAI_BASE_URL,
            )
        return model

    def __call__(self, name: str, text: str, case, check: dict) -> MetricResult:
        threshold = float(check.get("threshold", self.threshold))
        tc = self._LLMTestCase(
            input=case.prompt,
            actual_output=text,
            expected_output=case.expected,
            retrieval_context=case.context or None,
        )
        try:
            metric = self._build(name, threshold)
            metric.measure(tc)
            score = float(metric.score or 0.0)
            return MetricResult(
                f"deepeval:{name}", score, score >= threshold,
                (metric.reason or "")[:300],
            )
        except Exception as exc:  # noqa: BLE001 - a judge failure is data, not a crash
            return MetricResult(f"deepeval:{name}", 0.0, False, f"judge error: {exc}")

    def _build(self, name: str, threshold: float):
        if name == "answer_relevancy":
            return self._relevancy(threshold=threshold, model=self.model)
        if name == "faithfulness":
            return self._faithfulness(threshold=threshold, model=self.model)
        if name == "correctness":
            return self._GEval(
                name="Correctness",
                criteria=(
                    "Decide whether the actual output conveys the same factual answer as "
                    "the expected output. Wording may differ; facts may not."
                ),
                evaluation_params=[
                    self._params.INPUT,
                    self._params.ACTUAL_OUTPUT,
                    self._params.EXPECTED_OUTPUT,
                ],
                threshold=threshold,
                model=self.model,
            )
        raise ValueError(f"unknown deepeval metric: {name}")

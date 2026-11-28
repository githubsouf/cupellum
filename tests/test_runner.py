import pytest

from cupellum.evaluation.runner import EvaluationRunner
from cupellum.models import FakeModel


@pytest.fixture
def summary(tmp_benchmark):
    model = FakeModel(scripted={
        "capital of france": "Paris",
        "give me json": '{"ok": true}',
        "impossible question": "no idea",
    })
    return EvaluationRunner(model).run(tmp_benchmark)


def test_every_case_produces_a_result(summary, tmp_benchmark):
    assert summary.n == len(tmp_benchmark)


def test_pass_rate_matches_the_cases(summary):
    assert summary.pass_rate == pytest.approx(2 / 3)
    assert [r.case.id for r in summary.failures()] == ["a3"]


def test_a_case_passes_only_if_all_its_checks_pass(tmp_benchmark):
    model = FakeModel(scripted={"capital of france": "Paris"})
    summary = EvaluationRunner(model).run(tmp_benchmark.filter(limit=1))
    (result,) = summary.results
    assert result.passed and result.score == 1.0


def test_aggregations(summary):
    assert set(summary.by_category()) == {"correctness", "json_compliance"}
    assert summary.by_category()["json_compliance"] == 1.0
    assert "contains" in summary.by_metric()
    assert summary.avg_latency_ms >= 0


def test_progress_callback_is_called_once_per_case(tmp_benchmark):
    seen = []
    EvaluationRunner(FakeModel(), on_case=lambda i, n, r: seen.append(i)).run(tmp_benchmark)
    assert seen == [1, 2, 3]


def test_call_budget_stops_an_oversized_run(tmp_benchmark, monkeypatch):
    import cupellum.evaluation.runner as mod

    monkeypatch.setattr(mod.settings, "max_calls_per_run", 2, raising=False)
    with pytest.raises(RuntimeError, match="max_calls_per_run|MAX_CALLS"):
        EvaluationRunner(FakeModel()).run(tmp_benchmark)


def test_a_dead_model_produces_failed_cases_not_an_exception(tmp_benchmark):
    class Dead(FakeModel):
        def _complete(self, prompt, system):
            raise TimeoutError("boom")

    summary = EvaluationRunner(Dead()).run(tmp_benchmark)
    assert summary.pass_rate == 0.0
    assert all(r.error for r in summary.results)

from cupellum.evaluation.regression import compare
from cupellum.evaluation.runner import EvaluationRunner
from cupellum.models import FakeModel


def _summary(benchmark, scripted):
    return EvaluationRunner(FakeModel(scripted=scripted)).run(benchmark)


GOOD = {"capital of france": "Paris", "give me json": '{"ok": true}'}
BROKEN_JSON = {"capital of france": "Paris", "give me json": "sorry, no json today"}


def test_identical_runs_pass_the_gate(tmp_benchmark):
    base = _summary(tmp_benchmark, GOOD)
    report = compare(base, _summary(tmp_benchmark, GOOD))
    assert not report.failed and report.delta == 0


def test_a_drop_fails_the_gate_and_names_the_case(tmp_benchmark):
    report = compare(_summary(tmp_benchmark, GOOD), _summary(tmp_benchmark, BROKEN_JSON))
    assert report.failed
    assert report.delta < 0
    assert "a2" in report.newly_failing
    assert "json_compliance" in report.regressed_categories
    assert "GATE FAILED" in report.as_text()


def test_improvement_never_fails_the_gate(tmp_benchmark):
    report = compare(_summary(tmp_benchmark, BROKEN_JSON), _summary(tmp_benchmark, GOOD))
    assert not report.failed and report.delta > 0


def test_a_small_drop_inside_tolerance_is_accepted(tmp_benchmark):
    base = _summary(tmp_benchmark, GOOD)
    cand = _summary(tmp_benchmark, BROKEN_JSON)
    report = compare(base, cand, tolerance=1.0, category_tolerance=1.0)
    assert not report.failed

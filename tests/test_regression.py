import pytest

from cupellum.evaluation.regression import IncompatibleRuns, compare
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


# -- compatibility (the gate must refuse apples-to-oranges comparisons) -----------

def test_runs_on_a_filtered_benchmark_have_their_own_version(tmp_benchmark):
    sub = tmp_benchmark.filter(limit=2)
    assert sub.version != tmp_benchmark.version
    assert sub.version.endswith("[limit=2]")
    assert tmp_benchmark.filter(category="correctness").version.endswith("[category=correctness]")


def test_different_dataset_versions_are_refused(tmp_benchmark):
    base = _summary(tmp_benchmark, GOOD)
    cand = _summary(tmp_benchmark.filter(limit=2), GOOD)
    with pytest.raises(IncompatibleRuns, match="dataset versions differ"):
        compare(base, cand)


def test_different_case_sets_are_refused_even_with_the_same_version(tmp_benchmark):
    base = _summary(tmp_benchmark, GOOD)
    cand = _summary(tmp_benchmark, GOOD)
    cand.results = cand.results[:2]
    with pytest.raises(IncompatibleRuns, match="case sets differ"):
        compare(base, cand)


def test_different_judges_are_refused(tmp_benchmark):
    base, cand = _summary(tmp_benchmark, GOOD), _summary(tmp_benchmark, GOOD)
    cand.judge = "claude-haiku-5-5"
    with pytest.raises(IncompatibleRuns, match="judges differ"):
        compare(base, cand)


def test_a_vanished_category_fails_the_gate(tmp_benchmark):
    # the old code skipped categories absent from the candidate: they passed silently
    base = _summary(tmp_benchmark, GOOD)
    cand = _summary(tmp_benchmark.filter(category="correctness"), GOOD)
    report = compare(base, cand, tolerance=1.0, category_tolerance=1.0, allow_mismatch=True)
    assert report.missing_categories == ["json_compliance"]
    assert report.failed
    assert report.excluded["only in baseline"] == ["a2"]
    assert "categories missing from the candidate: json_compliance" in report.as_text()


def test_mismatch_mode_compares_only_shared_cases(tmp_benchmark):
    base = _summary(tmp_benchmark, GOOD)
    cand = _summary(tmp_benchmark.filter(limit=2), GOOD)
    report = compare(base, cand, allow_mismatch=True)
    assert report.n == 2 and report.delta == 0 and not report.failed
    assert report.warnings and "dataset versions differ" in report.warnings[0]


# -- statistics in the report ------------------------------------------------------

def test_report_carries_paired_statistics(tmp_benchmark):
    report = compare(_summary(tmp_benchmark, GOOD), _summary(tmp_benchmark, BROKEN_JSON))
    assert (report.n, report.broke, report.fixed) == (3, 1, 0)
    assert report.p_value == 1.0  # one flipped case out of three proves nothing
    assert report.baseline_ci[0] < report.baseline_rate < report.baseline_ci[1]
    text = report.as_text()
    assert "McNemar exact p = 1" in text and "95% CI" in text
    assert "cannot tell a real change from noise" in text


def test_alpha_requires_a_significant_overall_drop(tmp_benchmark):
    base, cand = _summary(tmp_benchmark, GOOD), _summary(tmp_benchmark, BROKEN_JSON)
    loose = compare(base, cand, tolerance=0.0, category_tolerance=1.0)
    strict = compare(base, cand, tolerance=0.0, category_tolerance=1.0, alpha=0.05)
    assert loose.failed  # the plain tolerance gate fails on any drop
    assert not strict.failed and not strict.significant  # 1 of 3 cases is not evidence


def test_alpha_also_silences_noise_in_a_single_category(tmp_benchmark):
    # real data: qwen2.5-1.5b vs itself failed the category gate from one flaky case
    base, cand = _summary(tmp_benchmark, GOOD), _summary(tmp_benchmark, BROKEN_JSON)
    assert "json_compliance" in compare(base, cand).regressed_categories
    assert compare(base, cand, alpha=0.05).regressed_categories == {}

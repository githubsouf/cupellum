"""The shipped benchmark is itself under test - a broken dataset is a broken
platform, and this catches a typo before it costs an API call."""
import json
from pathlib import Path

import jsonschema
import pytest

from cupellum.datasets.loader import load_benchmark
from cupellum.evaluation.metrics import METRICS

BENCHMARK = Path(__file__).resolve().parents[1] / "benchmarks" / "smoke_tests.jsonl"


@pytest.fixture(scope="module")
def benchmark():
    return load_benchmark(BENCHMARK)


def test_it_loads_and_is_big_enough_for_the_mvp(benchmark):
    assert len(benchmark) >= 20


def test_every_case_declares_at_least_one_check(benchmark):
    assert [c.id for c in benchmark.cases if not c.checks] == []


def test_every_check_type_exists(benchmark):
    for c in benchmark.cases:
        for check in c.checks:
            kind = check.get("type", "")
            assert kind in METRICS or kind.startswith("deepeval:"), f"{c.id}: {kind}"


def test_every_json_schema_is_a_valid_schema(benchmark):
    for c in benchmark.cases:
        for check in c.checks:
            if check["type"] == "json_schema":
                jsonschema.Draft202012Validator.check_schema(check["schema"])


def test_categories_cover_the_reliability_dimensions(benchmark):
    assert {"correctness", "json_compliance", "instruction_following",
            "groundedness", "robustness"} <= set(benchmark.categories())


def test_file_is_one_json_object_per_line(benchmark):
    for n, line in enumerate(BENCHMARK.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            assert isinstance(json.loads(line), dict), f"line {n}"

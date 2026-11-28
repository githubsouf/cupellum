import json

import pytest

from cupellum.datasets.loader import TestCase, load_benchmark


@pytest.fixture
def case():
    return TestCase(id="t1", prompt="What is the capital of France?", expected="Paris")


@pytest.fixture
def tmp_benchmark(tmp_path):
    rows = [
        {"id": "a1", "prompt": "capital of france", "category": "correctness",
         "expected": "Paris", "checks": [{"type": "contains", "value": "Paris"}]},
        {"id": "a2", "prompt": "give me json", "category": "json_compliance",
         "checks": [{"type": "json_valid"}]},
        {"id": "a3", "prompt": "impossible question", "category": "correctness",
         "checks": [{"type": "contains", "value": "never-in-the-answer"}]},
    ]
    path = tmp_path / "mini.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return load_benchmark(path)


@pytest.fixture
def db(tmp_path):
    from cupellum.storage.database import Database

    with Database(tmp_path / "test.db") as d:
        yield d

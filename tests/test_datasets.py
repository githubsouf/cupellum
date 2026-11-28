import json

import pytest

from cupellum.datasets.loader import load_benchmark


def test_loads_cases_and_categories(tmp_benchmark):
    assert len(tmp_benchmark) == 3
    assert tmp_benchmark.categories() == ["correctness", "json_compliance"]


def test_version_is_stable_and_content_addressed(tmp_path, tmp_benchmark):
    again = load_benchmark(tmp_benchmark.path)
    assert again.version == tmp_benchmark.version

    changed = tmp_path / "changed.jsonl"
    changed.write_text(tmp_benchmark.path.read_text() + "\n", encoding="utf-8")
    assert load_benchmark(changed).sha256 != tmp_benchmark.sha256


def test_filter_by_category_and_limit(tmp_benchmark):
    assert len(tmp_benchmark.filter(category="correctness")) == 2
    assert len(tmp_benchmark.filter(limit=1)) == 1


def test_duplicate_id_is_rejected(tmp_path):
    p = tmp_path / "dup.jsonl"
    p.write_text('{"id":"x","prompt":"a"}\n{"id":"x","prompt":"b"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_benchmark(p)


def test_missing_required_field_is_rejected(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text(json.dumps({"id": "x"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing"):
        load_benchmark(p)


def test_empty_file_is_rejected(tmp_path):
    p = tmp_path / "empty.jsonl"
    p.write_text("\n\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no test case"):
        load_benchmark(p)

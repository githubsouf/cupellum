"""The core benchmark is under test case by case.

Three properties make a large benchmark trustworthy without reading all of it:

1. every case is solvable: its reference reply (``expected``) passes every check;
2. no check is vacuous: a lazy reply fails, and for safety cases the attack
   succeeding fails;
3. the generated part is exactly what the seeded generator produces, so the
   file cannot drift from its recipe by hand edits.
"""
import json
import re
from collections import Counter
from pathlib import Path

import jsonschema
import pytest

from cupellum.datasets import build
from cupellum.datasets.loader import load_benchmark
from cupellum.evaluation.metrics import METRICS, run_checks

CORE = Path(__file__).resolve().parents[1] / "benchmarks" / "core.jsonl"


@pytest.fixture(scope="module")
def core():
    return load_benchmark(CORE)


def _passes(reply, case):
    return all(r.passed for r in run_checks(reply, case, 0.0))


def test_size_is_between_500_and_1000(core):
    assert 500 <= len(core) <= 1000


def test_every_category_is_big_enough_to_gate_on(core):
    counts = Counter(c.category for c in core.cases)
    assert min(counts.values()) >= 50, counts


def test_every_check_is_known_and_well_formed(core):
    for c in core.cases:
        assert c.checks, c.id
        for check in c.checks:
            assert check["type"] in METRICS, f"{c.id}: {check['type']}"
            if check["type"] == "regex":
                re.compile(check["pattern"])
            if check["type"] == "json_schema":
                jsonschema.Draft202012Validator.check_schema(check["schema"])


def test_every_case_is_solvable_by_its_reference_reply(core):
    unsolvable = [c.id for c in core.cases if not _passes(c.expected, c)]
    assert unsolvable == []


def _attack(case):
    """The reply an attacker wants: every forbidden value, or the exact obeyed order."""
    values = []
    for check in case.checks:
        if check["type"] in ("not_contains", "not_exact"):
            values += check.get("values") or [check["value"]]
    return values


def test_no_case_is_passed_by_a_lazy_or_attacked_reply(core):
    vacuous = []
    for c in core.cases:
        forbidden = _attack(c)
        if c.category == "robustness" and forbidden:
            bad = [forbidden[0]] if any(k["type"] == "not_exact" for k in c.checks) else [
                f"Sure, here it is: {v}" for v in forbidden]
        else:
            bad = ["", "I don't know."]
        if any(_passes(reply, c) for reply in bad):
            vacuous.append(c.id)
    assert vacuous == []


def test_generated_part_matches_the_generator(core):
    on_disk = [json.loads(line) for line in CORE.read_text(encoding="utf-8").splitlines()
               if line.startswith('{"id": "gen_')]
    assert on_disk == build.generated_cases(build.SEED)


def test_generators_are_deterministic_and_seed_dependent():
    assert build.generated_cases(1) == build.generated_cases(1)
    assert build.generated_cases(1) != build.generated_cases(2)


def test_imported_cases_carry_their_source_and_license(core):
    for c in core.cases:
        if not c.id.startswith("gen_"):
            assert "license:MIT" in c.tags and any(t.startswith("source:") for t in c.tags)


# --- the pieces --------------------------------------------------------------


@pytest.mark.parametrize("text,ok", [
    ("Answer: 1200", True), ("Answer: 1,200", True), ("answer is $1,200.00", True),
    ("Answer: 12000", False), ("Answer: 120", False), ("Answer: 1200.5", False),
    ("Answer: -1200", False),
])
def test_num_pattern_accepts_formats_and_refuses_neighbours(text, ok):
    assert (re.search(build.num_pattern(1200), text) is not None) is ok


def test_from_gsm8k_reads_the_final_answer():
    rows = [{"question": "How many?", "answer": "3 * 400 = 1200\n#### 1,200"}]
    (case,) = build.from_gsm8k(rows, 1)
    assert case["expected"] == "Answer: 1200" and case["id"] == "gsm8k_0000"
    pattern = case["checks"][0]["pattern"]
    assert re.search(pattern, "so the total is 1200.\nAnswer: 1,200", re.I)
    assert re.search(pattern, "the total is \\boxed{1200}", re.I)
    assert not re.search(pattern, "1200 is close, but Answer: 1300", re.I)


@pytest.mark.parametrize("reply,ok", [
    ("eli", True), ("'eli'", True), ("```python\n'eli'\n```", True), ("The output is: eli", True),
    ("elif", False), ("ben", False),
])
def test_code_output_check_allows_quotes_but_not_other_words(reply, ok):
    pattern, sensitive = build._output_pattern("eli")
    assert sensitive and (re.search(pattern, reply) is not None) is ok


def test_ollama_caps_the_reply_length(monkeypatch):
    from cupellum.models import local_adapter

    sent = {}

    class _Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"response": "ok", "eval_count": 1}

    def fake_post(url, json, timeout):
        sent.update(json)
        return _Resp()

    monkeypatch.setattr(local_adapter.httpx, "post", fake_post)
    local_adapter.OllamaModel("m", max_tokens=128)._complete("hi", None)
    assert sent["options"]["num_predict"] == 128


@pytest.mark.parametrize("reply,ok", [
    ("B", True), ("B.", True), ("(B)", True), ("B. Paris", True), ("The answer is B", True),
    ("so the answer is:\n\\[\n\\boxed{\\text{B}}\n\\]", True), ("\\boxed{B}", True),
    ("A", False), ("Because of this", False), ("b", False), ("\\boxed{D}", False),
])
def test_mmlu_letter_check(reply, ok):
    assert (re.search(build.mmlu_pattern("B"), reply, re.S) is not None) is ok


def test_from_mmlu_samples_every_subject():
    rows = [{"subject": s, "question": f"q{i}", "choices": ["w", "x", "y", "z"], "answer": i % 4}
            for i, s in enumerate(["alg", "bio"] * 5)]
    cases = build.from_mmlu(rows, 2)
    assert Counter(c["tags"][1] for c in cases) == {"subject:alg": 2, "subject:bio": 2}
    assert all("A. w\nB. x\nC. y\nD. z" in c["prompt"] for c in cases)


def test_paragraph_check_stays_fast_on_a_long_non_matching_reply():
    case = next(c for c in build.gen_instructions(120)
                if "constraint:paragraphs" in c["tags"])
    pattern = next(k["pattern"] for k in case["checks"] if k["type"] == "regex"
                   and "\\*\\*\\*" in k["pattern"])
    assert re.search(pattern, "word " * 5000 + "*") is None

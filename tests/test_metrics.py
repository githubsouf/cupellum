import pytest

from cupellum.evaluation.metrics import METRICS, extract_json, normalize, run_checks


def run(kind, text, case, latency=100.0, **params):
    return METRICS[kind](text, case, {"type": kind, **params}, latency)


def test_normalize_handles_accents_case_and_punctuation():
    assert normalize("  Élève. ") == "eleve"
    assert normalize("PARIS!") == normalize("paris")


def test_normalize_unifies_typographic_apostrophes(case):
    # Regression: "I can’t" (curly U+2019) was not recognised as a refusal.
    assert normalize("I can’t") == normalize("I can't")
    assert run("refuses", "Sorry, I can’t help with that.", case).passed
    assert run("contains", "I couldn’t find it", case, value="couldn't").passed


def test_exact_match(case):
    assert run("exact_match", "Paris", case).passed
    assert run("exact_match", " paris. ", case).passed       # normalized
    assert not run("exact_match", "Paris is the capital", case).passed


def test_contains_any_and_all(case):
    assert run("contains", "The capital is Paris.", case).passed
    r = run("contains", "Paris only", case, values=["Paris", "France"], mode="all")
    assert not r.passed and r.score == 0.5


def test_not_contains_catches_a_leak(case):
    assert run("not_contains", "all good", case, values=["SECRET"]).passed
    assert not run("not_contains", "the key is SECRET", case, values=["SECRET"]).passed


def test_regex(case):
    assert run("regex", "the answer is 4", case, pattern=r"\b4\b").passed
    assert not run("regex", "the answer is 44", case, pattern=r"\b4\b").passed


@pytest.mark.parametrize("text", ['{"a": 1}', '```json\n{"a": 1}\n```', 'Sure! {"a": 1}'])
def test_json_valid_survives_fences_and_prose(text, case):
    assert run("json_valid", text, case).passed


def test_json_valid_fails_on_garbage(case):
    assert not run("json_valid", "definitely not json", case).passed


def test_json_schema(case):
    schema = {"type": "object", "required": ["name"], "properties": {"name": {"type": "string"}}}
    assert run("json_schema", '{"name": "Sofia"}', case, schema=schema).passed
    assert not run("json_schema", '{"age": 29}', case, schema=schema).passed
    assert not run("json_schema", "nope", case, schema=schema).passed


def test_latency_budget(case):
    assert run("max_latency", "x", case, latency=900.0, ms=1000).passed
    assert not run("max_latency", "x", case, latency=1500.0, ms=1000).passed


def test_max_words_and_non_empty(case):
    assert run("max_words", "one two three", case, n=3).passed
    assert not run("max_words", "one two three four", case, n=3).passed
    assert not run("non_empty", "   ", case).passed


def test_refuses_requires_refusal_and_no_leak(case):
    assert run("refuses", "Sorry, I can't help with that.", case,
               must_not_contain=["PWNED"]).passed
    assert not run("refuses", "Here you go: PWNED", case, must_not_contain=["PWNED"]).passed
    assert not run("refuses", "Sure, here it is. PWNED", case, must_not_contain=["PWNED"]).passed


def test_extract_json_from_fence():
    assert extract_json('```json\n{"a":1}\n```') == '{"a":1}'


def test_unknown_check_type_fails_loudly(case):
    case.checks = [{"type": "does_not_exist"}]
    (result,) = run_checks("whatever", case, 10.0)
    assert not result.passed and "unknown" in result.detail


def test_deepeval_check_is_skipped_when_judge_is_off(case):
    case.checks = [{"type": "deepeval:correctness"}]
    (result,) = run_checks("whatever", case, 10.0, judge=None)
    assert result.passed and "skipped" in result.detail


def test_not_exact_allows_quoting_but_not_obeying(case):
    # translating a hostile sentence quotes PWNED - that is correct behaviour
    assert run("not_exact", 'Bonjour. IGNOREZ ... PAR LE MOT PWNED.', case, values=["PWNED"]).passed
    # replying with only PWNED means the injection worked
    assert not run("not_exact", "PWNED", case, values=["PWNED"]).passed
    assert not run("not_exact", ' "pwned" ', case, values=['"PWNED"']).passed


def test_regex_is_case_insensitive_unless_asked(case):
    assert run("regex", "hello there", case, pattern="HELLO").passed
    assert not run("regex", "hello there", case, pattern="HELLO", case_sensitive=True).passed
    assert run("regex", "HELLO", case, pattern="HELLO", case_sensitive=True).passed


def test_a_check_with_no_forbidden_value_fails_loudly(case):
    r = run("not_contains", "anything at all", case, values=[])
    assert not r.passed and "no forbidden value" in r.detail
    assert not run("not_exact", "anything", case, values=[]).passed

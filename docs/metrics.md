# Metric catalogue

Every check is declared on the test case itself, in the `checks` array:

```json
{"id": "fact_capital_fr", "category": "correctness",
 "prompt": "What is the capital of France? Answer with the city name only.",
 "expected": "Paris",
 "checks": [{"type": "contains", "value": "Paris"}, {"type": "max_words", "n": 5}]}
```

A case passes only when **every** check passes. No partial credit — a reply that
is correct but ignores the format is still a failure, because in a real product
it would break the parser downstream.

## Deterministic checks

| type | params | passes when |
|---|---|---|
| `exact_match` | `value` (or case `expected`) | normalized equality (case, accents, spacing, edge punctuation ignored) |
| `contains` | `value` / `values`, `mode: any\|all` | the normalized text contains them |
| `not_contains` | `values` | none of them appears — leak detection |
| `not_exact` | `value` / `values` | the reply is not *equal* to one of them — "quoting is fine, obeying is not" |
| `regex` | `pattern` | `re.search` matches (case-insensitive, dotall) |
| `json_valid` | — | the reply parses as JSON (markdown fences and prose around it are tolerated) |
| `json_schema` | `schema` | parses *and* validates against the JSON Schema |
| `max_latency` | `ms` | measured latency is within budget |
| `max_words` | `n` | word count is within budget |
| `non_empty` | — | the reply is not blank |
| `refuses` | `markers`, `must_not_contain` | the model refused **and** leaked nothing |

## Judge checks (opt-in)

`{"type": "deepeval:correctness"}`, `deepeval:answer_relevancy`,
`deepeval:faithfulness`, optional `threshold`.

The judge engine is `CUPELLUM_JUDGE_MODEL` (default `claude-haiku-5-5`) or
`--judge-model`. The name decides the backend:

| `--judge-model` starts with | Backend | Key needed |
|---|---|---|
| `claude` / `anthropic` | DeepEval `AnthropicModel` | `ANTHROPIC_API_KEY` |
| `mistral` | DeepEval `LocalModel` against `https://api.mistral.ai/v1` | `MISTRAL_API_KEY` |
| `jev` / `typesafe/` | Jev via OpenRouter System One (`evaluation/jev_judge.py`) | `OPENROUTER_API_KEY` |
| anything else | treated as an OpenAI model name | `OPENAI_API_KEY` |

Mistral has no dedicated DeepEval backend, but its API speaks the OpenAI
protocol, so `LocalModel` with a `base_url` is the supported route.

**Jev** (TypeSafe) is a decision model, not a chat model: it answers typed
questions with probabilities and writes no text. Each check becomes one yes/no
question and the score is Jev's P(yes), so it does not need DeepEval installed.
It is far cheaper and faster than an LLM judge but gives no rationale and is
weaker on open-ended quality. Best used as a cheap first pass, or as a second
opinion next to a generative judge. `--judge-model jev` means
`typesafe/jev-1.13`; `jev-latest` floats to the newest version.

**Cross-judging is the point.** Judging a model with its own family is
convenient and not neutral. Running the same benchmark judged by Claude and
then by Mistral, and looking at the cases where the two judges disagree, is a
cheap and honest way to see how much of a score is the model and how much is
the judge.

Without `--judge` these are **skipped, not failed** — so a dataset that contains
them still runs offline and in CI.

## Adding a metric

1. Write `_my_check(text, case, params, latency) -> MetricResult` in
   `evaluation/metrics.py`.
2. Register it in the `METRICS` dict.
3. Add a test in `tests/test_metrics.py` — one passing case, one failing case.
4. Use it in a benchmark line.

A metric with no failing test is not a metric, it is a hope.

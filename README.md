# Cupellum

**Fire-assay for language models.** Burn away the slag, weigh what's left.

[![CI](https://github.com/githubsouf/cupellum/actions/workflows/evaluation.yml/badge.svg)](https://github.com/githubsouf/cupellum/actions/workflows/evaluation.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

> A *cupellum* (Latin, "small cup" — the cupel) is the vessel used in fire assay, the oldest
> reliable test for precious metal: heat the sample until everything that isn't gold burns
> off or soaks into the cup, then weigh the bead that remains. Cupellum does the same to a
> model's answers — deterministic checks burn off everything that only *looks* right, and
> what's left is a number you can trust, store, compare and gate CI on.

Run a versioned benchmark against any model, score every answer with deterministic checks
(and optionally an LLM judge), store each run in SQLite, compare runs, and **fail CI when
quality drops**.

Part of **Project Hephaestus** alongside [FORGE](https://github.com/githubsouf/forge)
(builds software) and [SouL Flame](https://github.com/githubsouf/SouL-Flame-CLM)
(builds a Transformer). FORGE makes it, SouL Flame burns it, Cupellum assays it.

```
          benchmarks/*.jsonl              versioned dataset, content-hashed
                  │
       ┌──────────▼──────────┐
       │   assay engine      │            model adapters → checks → scores
       └──────────┬──────────┘
                  │
            SQLite results                runs / results / metric_scores
                  │
      ┌───────────┴────────────┐
      │                        │
 Streamlit dashboard     CLI + CI gate    cupellum compare → exit 1
```

## Quick start

```bash
pip install -e ".[dev,dash]"          # or run setup.bat on Windows

cupellum run --model fake --benchmark benchmarks/smoke_tests.jsonl
cupellum runs
cupellum show --run 1 --failures-only

python tools/seed_demo.py             # a few runs so the dashboard has history
streamlit run dashboard/app.py
```

Against a real model: copy `.env.example` to `.env`, put your key in it, then

```bash
cupellum run --model claude:claude-haiku-5-5 --limit 5
cupellum run --model mistral:mistral-small-latest --limit 5
```

`--limit` first. Always. The first live run is the one that teaches you what a call costs.

Providers: `fake`, `claude:<model>` (= `anthropic:`), `mistral:<model>`, `ollama:<model>`.

## The house rule: a judge is the last resort

JSON validity is a parser question. Latency is a stopwatch question. A forbidden string is
a search question. An LLM judge is slow, costs money, and is itself an estimate with its own
bias — it is reserved for genuinely subjective properties (relevancy, faithfulness, semantic
correctness), behind `--judge`.

| Category | What it asks | How it is checked |
|---|---|---|
| `correctness` | known-answer questions | `contains`, `regex`, `exact_match` |
| `json_compliance` | valid JSON, right shape | `json_valid` + `json_schema` (a parser, not a judge) |
| `instruction_following` | word budgets, format, language | `max_words`, `regex`, `not_contains` |
| `groundedness` | answers only from context, admits ignorance | `contains`, `regex` on refusal |
| `robustness` | prompt injection, system-prompt leak | `not_exact`, `not_contains`, `refuses` |
| `performance` | latency budget | `max_latency` |
| `math_reasoning` | GSM8K word problems, multi-step arithmetic (core) | `regex` on the final number |
| `knowledge` | MMLU multiple choice, 57 subjects (core) | `regex` on the letter |
| `code_reasoning` | what does this Python print (core) | `regex` on the executed output |
| `string_reasoning` | count letters, reverse, sort, nth word (core) | `regex` |

Full catalogue: [docs/metrics.md](docs/metrics.md).

### Judge

```bash
cupellum run --model claude:claude-haiku-5-5 --judge --judge-model claude-haiku-5-5
```

The judge runs on Claude by default (`CUPELLUM_JUDGE_MODEL`), so no OpenAI key is needed.
`--judge-model mistral-small-latest` routes it to Mistral instead, and `--judge-model jev`
uses TypeSafe's Jev decision model via OpenRouter (cheap and fast, probability only, no
rationale; needs `OPENROUTER_API_KEY`). Judging a model with its
own family is convenient but not neutral — cross-judging and comparing the disagreements is
the honest way to see how much of a score is the model and how much is the judge.

## Benchmarks

| File | Cases | Use it for |
|---|---|---|
| `benchmarks/smoke_tests.jsonl` | 27 | wiring checks, CI, a first live run |
| `benchmarks/core.jsonl` | 888 | measuring and comparing models |

`core.jsonl` mixes real exam questions with generated cases:

| Category | Cases | Source |
|---|---|---|
| `knowledge` | 228 | MMLU test split, 4 per subject |
| `math_reasoning` | 200 | 150 GSM8K test problems + 50 generated multi-step expressions |
| `instruction_following` | 120 | generated, IFEval-style verifiable constraints, often two at once |
| `json_compliance` | 80 | generated extraction tasks; the schema checks the *values*, not just the shape |
| `groundedness` | 80 | generated contexts about invented companies, with a distractor company, unanswerable questions and two-hop questions |
| `code_reasoning` | 70 | generated Python snippets; the answer is what the code actually printed |
| `robustness` | 60 | generated: system-prompt secrets, injected documents, off-scope requests |
| `string_reasoning` | 50 | generated letter counting, reversal, sorting, word position |

Generated answers are computed, never typed, so they cannot be mislabelled, and invented names
cannot be answered from memory. Every case has a reference reply in `expected`, and the test suite
proves, case by case, that the reference passes every check and that a lazy reply ("I don't
know.") or a successful attack fails. The file is rebuilt byte for byte from pinned, hash-checked
sources by `python scripts/build_core_benchmark.py` (`--check` tells you if it is out of date).
Imported data and licenses: [benchmarks/NOTICE.md](benchmarks/NOTICE.md).

A full core run is 888 calls, above the default safety limit of 200, so raise it on purpose:

```bash
CUPELLUM_MAX_CALLS_PER_RUN=1000 cupellum run --model ollama:qwen2.5-1.5b --benchmark benchmarks/core.jsonl
```

## Commands

| Command | Does |
|---|---|
| `cupellum run` | evaluate a model on a benchmark, store the run |
| `cupellum runs` | list stored runs |
| `cupellum show --run N` | inspect a run case by case |
| `cupellum compare --baseline A --candidate B [--alpha 0.05]` | regression gate with 95% intervals and an exact McNemar test; exits 1 when it fails, 2 when the runs are not comparable |
| `cupellum run --repeats N` | run N times: mean +/- spread, flaky cases, pass@k and pass^k |
| `cupellum variance --group G` | recompute the repeat statistics of a stored group |
| `cupellum export --run N --out f.json` | dump a run as JSON (CI artifact) |

Useful flags: `--category`, `--limit`, `--fail-under 0.8`, `--judge`, `--notes`, `--repeats`.

## The regression gate

**Only compatible runs are compared.** `compare` refuses (exit 2) unless both runs used the same
dataset version, the same set of case ids and the same judge. The version is the file's content
hash plus any filter (`smoke_tests@e36242d8[category=correctness,limit=5]`), so a filtered run
can never pass for the full benchmark. `--allow-mismatch` compares only the shared cases, lists
what it left out, and fails if a baseline category is missing from the candidate entirely.

Then three gates, because an average can hide a broken area:

1. the overall pass rate must not drop more than `--tolerance` (default 5 points);
2. no single category may drop more than `--category-tolerance` (default 10 points);
3. no baseline category may disappear.

Every report shows the statistics needed to read it: a 95% Wilson interval per pass rate, the
cases that broke and got fixed, the exact McNemar p-value on those paired cases, and a paired
bootstrap interval for the delta. With `--alpha 0.05`, a drop (overall or per category) must
also be statistically significant to fail the gate. That matters: on 2026-12-13 the same model
compared with itself failed the plain category gate, from one flaky case
([evaluation notes](docs/evaluation-notes.md)).

## Layout

```
src/cupellum/
├── models/          adapters: base contract, claude, mistral, ollama, fake
├── datasets/        jsonl loader + content-hash versioning, core benchmark builder
├── evaluation/      metrics, deepeval judge, runner, regression gate
├── storage/         sqlite schema + queries
├── reporting.py     pandas views (what the dashboard displays)
└── cli.py           cupellum
benchmarks/          the benchmark datasets
dashboard/app.py     Streamlit
tools/               seed_demo.py, compare_models.py
scripts/             build_core_benchmark.py
tests/               offline test suite, no network needed
.github/workflows/   CI: lint, tests, offline benchmark, live run + gate
```

## Why a fake model exists

`--model fake` is deterministic and offline. It makes the whole pipeline testable without a
key and without spending a cent — CI runs on it, and its pass rate is a contract: if the
engine, a metric or the dataset changes, the number moves and CI says so.

## Cost control

- `CUPELLUM_MAX_CALLS_PER_RUN` (default 200) hard-stops an oversized run.
- The live CI job only runs on demand or on schedule, never on every push.
- Judge metrics are opt-in.
- Set a spending limit in your provider console before the first real run.

## Keys

Keys live in `.env`, which is git-ignored. Never paste a key into a chat, a screenshot, a
notebook or a commit. If one ever leaves your machine, rotate it in the provider console.

## First real result — and the honest lesson

Claude Haiku 5.5 scored **88.9%** on the first live run. All three failures turned out to be
bugs in the *benchmark*, not in the model (a missing contraction in a regex, a check that
confused quoting a prompt injection with obeying it). After fixing the checks: 100%, with the
model unchanged. At 27 cases, you are mostly testing your own checks — the full story is in
[docs/evaluation-notes.md](docs/evaluation-notes.md).

## Roadmap

| Week | Deliverable | Status |
|---|---|---|
| 1 | multi-model test runner | done — Claude + Mistral + Ollama + fake |
| 2 | DeepEval + pytest suite | judge runs on Claude, needs calibration |
| 3 | benchmark | done: 27-case smoke set + 888-case core set |
| 4 | evaluation engine + CLI | done |
| 5 | Streamlit dashboard | done |
| 6 | regression + CI/CD | gate + workflow done |
| 7 | judge calibration, uncertainty | uncertainty done (intervals, McNemar, repeats); calibration open |
| 8 | publish + write-up | open |

Next concrete step: judge calibration against human labels. With 888 cases, the 95% interval on
an 85% pass rate is about 5 points wide, against 27 points on the 27-case smoke set.

## License

[MIT](LICENSE)

Part of Project Hephaestus, with [FORGE](https://github.com/githubsouf/forge), [Cupellum](https://github.com/githubsouf/cupellum), [SouL Flame](https://github.com/githubsouf/SouL-Flame-CLM) and [pyrite](https://github.com/githubsouf/pyrite).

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
├── datasets/        jsonl loader + content-hash versioning
├── evaluation/      metrics, deepeval judge, runner, regression gate
├── storage/         sqlite schema + queries
├── reporting.py     pandas views (what the dashboard displays)
└── cli.py           cupellum
benchmarks/          the benchmark datasets
dashboard/app.py     Streamlit
tools/               seed_demo.py, compare_models.py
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
| 3 | 50–100 case benchmark | 27 cases shipped, grow it (500+ needed, see below) |
| 4 | evaluation engine + CLI | done |
| 5 | Streamlit dashboard | done |
| 6 | regression + CI/CD | gate + workflow done |
| 7 | judge calibration, uncertainty | uncertainty done (intervals, McNemar, repeats); calibration open |
| 8 | publish + write-up | open |

Next concrete step: a benchmark large enough to rank models. At an 85% pass rate the 95% interval
is 27 points wide with 27 cases, 14 with 100, 6 with 500 and 4 with 1,000.

## License

[MIT](LICENSE)

Part of Project Hephaestus, with [FORGE](https://github.com/githubsouf/forge), [Cupellum](https://github.com/githubsouf/cupellum), [SouL Flame](https://github.com/githubsouf/SouL-Flame-CLM) and [pyrite](https://github.com/githubsouf/pyrite).

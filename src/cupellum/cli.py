"""Command line interface.

    cupellum run      --model fake --benchmark benchmarks/smoke_tests.jsonl
    cupellum runs
    cupellum show     --run 3
    cupellum compare  --baseline 1 --candidate 2 --tolerance 0.05 [--alpha 0.05]
    cupellum run      --model ollama:qwen2.5-1.5b --repeats 5
    cupellum variance --group 3f2a9c1e
    cupellum export   --run 3 --out results/run3.json

Everything the dashboard shows can also be obtained here - the CLI is the
product, the dashboard is a view on it. That is what makes CI possible.
"""
from __future__ import annotations

import argparse
import sys
import uuid

from .config import settings
from .datasets.loader import load_benchmark
from .evaluation.regression import compare
from .evaluation.runner import EvaluationRunner, run_metadata, summary_from_db
from .evaluation.stats import repeat_stats, wilson_interval
from .models import get_model
from .storage.database import Database

GREEN, RED, DIM, RESET = "\033[32m", "\033[31m", "\033[2m", "\033[0m"


def _progress(i: int, total: int, cr) -> None:
    mark = f"{GREEN}PASS{RESET}" if cr.passed else f"{RED}FAIL{RESET}"
    print(f"  [{i:>3}/{total}] {mark}  {cr.case.id:<24} {cr.latency_ms:>7.0f}ms")
    if not cr.passed:
        for m in cr.metrics:
            if not m.passed:
                print(f"{DIM}          -> {m.metric}: {m.detail}{RESET}")
        if cr.error:
            print(f"{DIM}          -> error: {cr.error}{RESET}")


def cmd_run(args) -> int:
    benchmark = load_benchmark(args.benchmark)
    if args.category or args.limit:
        benchmark = benchmark.filter(args.category, args.limit)
    model = get_model(args.model, temperature=args.temperature)

    judge = None
    if args.judge:
        from .evaluation.jev_judge import JevJudge, is_jev_model

        judge_name = args.judge_model or settings.judge_model
        if is_jev_model(judge_name):
            # Jev is a decision model, not a chat model: it gets its own judge
            judge = JevJudge(model=judge_name)
        else:
            from .evaluation.deepeval_metrics import DeepEvalJudge

            # None -> DeepEvalJudge falls back to settings.judge_model (a Claude model),
            # so --judge never silently requires an OpenAI key
            judge = DeepEvalJudge(model=args.judge_model)

    print(f"\nmodel    : {model.id}")
    print(f"benchmark: {benchmark.version}  ({len(benchmark)} cases)")
    judge_label = "off (deterministic only)"
    if args.judge:
        judge_label = args.judge_model or settings.judge_model
    print(f"judge    : {judge_label}\n")

    repeats = max(1, args.repeats)
    if repeats * len(benchmark) > settings.max_calls_per_run:
        raise RuntimeError(
            f"{repeats} repeats x {len(benchmark)} cases > CUPELLUM_MAX_CALLS_PER_RUN="
            f"{settings.max_calls_per_run}. Raise it on purpose, not by accident."
        )
    group = uuid.uuid4().hex[:8] if repeats > 1 else None
    runner = EvaluationRunner(model, judge=judge, on_case=_progress)
    summaries, run_ids = [], []
    for k in range(1, repeats + 1):
        if repeats > 1:
            print(f"--- repeat {k}/{repeats} (group {group}) ---")
        summary = runner.run(benchmark)
        with Database(args.db or settings.db_path) as db:
            run_ids.append(db.save_run(
                summary,
                judge=(args.judge_model or settings.judge_model) if args.judge else None,
                git_commit=run_metadata()["git_commit"],
                notes=args.notes,
                run_group=group,
            ))
        summaries.append(summary)
    run_id = run_ids[-1]
    passed = sum(r.passed for r in summary.results)
    lo, hi = wilson_interval(passed, summary.n)
    print(f"\n{'=' * 58}")
    print(f"run #{run_id}  pass rate {summary.pass_rate:.1%}  "
          f"({passed}/{summary.n}, 95% CI {lo:.1%} - {hi:.1%})  "
          f"avg {summary.avg_latency_ms:.0f}ms")
    if repeats > 1:
        print(f"\nruns {', '.join(f'#{i}' for i in run_ids)}  (group {group})")
        per_run = [{r.case.id: r.passed for r in s.results} for s in summaries]
        print(repeat_stats(per_run).as_text())
    print("\nby category:")
    for cat, rate in summary.by_category().items():
        print(f"  {cat:<22} {rate:>6.1%}")
    print("\nby metric:")
    for metric, rate in summary.by_metric().items():
        print(f"  {metric:<22} {rate:>6.1%}")
    if summary.failures():
        print(f"\n{len(summary.failures())} failing case(s): "
              f"{', '.join(r.case.id for r in summary.failures())}")
    print(f"{'=' * 58}\n")
    if args.fail_under is not None and summary.pass_rate < args.fail_under:
        print(f"{RED}pass rate below --fail-under {args.fail_under:.0%}{RESET}")
        return 1
    return 0


def cmd_runs(args) -> int:
    with Database(args.db or settings.db_path) as db:
        rows = db.runs(args.limit)
    if not rows:
        print("no run stored yet. try: cupellum run --model fake")
        return 0
    print(f"\n{'id':>4}  {'model':<28} {'dataset':<26} {'cases':>5} {'pass':>7} "
          f"{'latency':>9}  started")
    for r in rows:
        print(f"{r['id']:>4}  {r['model']:<28} {r['dataset_version']:<26} "
              f"{r['n_cases']:>5} {r['pass_rate']:>6.1%} {r['avg_latency_ms']:>8.0f}ms  "
              f"{r['started_at']}")
    print()
    return 0


def cmd_show(args) -> int:
    with Database(args.db or settings.db_path) as db:
        data = db.export_run(args.run)
    run = data["run"]
    print(f"\nrun #{run['id']}  {run['model']}  {run['dataset_version']}  "
          f"pass {run['pass_rate']:.1%}\n")
    for r in data["results"]:
        if args.failures_only and r["passed"]:
            continue
        mark = f"{GREEN}PASS{RESET}" if r["passed"] else f"{RED}FAIL{RESET}"
        print(f"{mark}  {r['case_id']:<24} {r['latency_ms']:>7.0f}ms")
        print(f"{DIM}      prompt  : {r['prompt'][:110]}{RESET}")
        print(f"{DIM}      response: {r['response'][:110]}{RESET}")
        for m in r["metrics"]:
            flag = "ok  " if m["passed"] else "FAIL"
            print(f"{DIM}      [{flag}] {m['metric']}: {m['detail']}{RESET}")
        print()
    return 0


def cmd_compare(args) -> int:
    with Database(args.db or settings.db_path) as db:
        base = summary_from_db(db, args.baseline)
        cand = summary_from_db(db, args.candidate)
    report = compare(base, cand, args.tolerance, args.category_tolerance,
                     allow_mismatch=args.allow_mismatch, alpha=args.alpha)
    print("\n" + report.as_text() + "\n")
    return 1 if report.failed else 0


def cmd_variance(args) -> int:
    with Database(args.db or settings.db_path) as db:
        rows = db.runs_in_group(args.group)
        if not rows:
            raise ValueError(f"no runs in group {args.group!r} (see `cupellum runs`)")
        summaries = [summary_from_db(db, r["id"]) for r in rows]
    s0 = summaries[0]
    print(f"\ngroup {args.group}: {s0.model} @ {s0.dataset_version}, runs "
          + ", ".join(f"#{s.run_id}" for s in summaries))
    per_run = [{r.case.id: r.passed for r in s.results} for s in summaries]
    print(repeat_stats(per_run).as_text() + "\n")
    return 0


def cmd_export(args) -> int:
    with Database(args.db or settings.db_path) as db:
        path = db.export_json(args.run, args.out)
    print(f"written: {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cupellum", description="Cupellum")
    p.add_argument("--db", help="sqlite file (default: from .env)")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="evaluate a model against a benchmark")
    r.add_argument("--model", default="fake", help="fake | mistral:<name> | ollama:<name>")
    r.add_argument("--benchmark", default="benchmarks/smoke_tests.jsonl")
    r.add_argument("--category", help="only this category")
    r.add_argument("--limit", type=int, help="only the first N cases")
    r.add_argument("--temperature", type=float, default=0.0)
    r.add_argument("--judge", action="store_true",
                   help="enable DeepEval judge metrics (costs money)")
    r.add_argument("--judge-model", default=None,
                   help="judge engine; default CUPELLUM_JUDGE_MODEL from .env")
    r.add_argument("--fail-under", type=float, help="exit 1 if pass rate is below this (0-1)")
    r.add_argument("--repeats", type=int, default=1,
                   help="run N times; report mean, spread, flaky cases, pass@k and pass^k")
    r.add_argument("--notes")
    r.set_defaults(func=cmd_run)

    ls = sub.add_parser("runs", help="list stored runs")
    ls.add_argument("--limit", type=int, default=20)
    ls.set_defaults(func=cmd_runs)

    sh = sub.add_parser("show", help="inspect one run case by case")
    sh.add_argument("--run", type=int, required=True)
    sh.add_argument("--failures-only", action="store_true")
    sh.set_defaults(func=cmd_show)

    cp = sub.add_parser("compare", help="regression gate between two runs")
    cp.add_argument("--baseline", type=int, required=True)
    cp.add_argument("--candidate", type=int, required=True)
    cp.add_argument("--tolerance", type=float, default=0.05)
    cp.add_argument("--category-tolerance", type=float, default=0.10)
    cp.add_argument("--alpha", type=float, default=None,
                    help="also require the overall drop to be significant "
                         "(exact McNemar test, e.g. 0.05)")
    cp.add_argument("--allow-mismatch", action="store_true",
                    help="compare runs on different datasets/case sets using only shared cases")
    cp.set_defaults(func=cmd_compare)

    va = sub.add_parser("variance", help="spread and flaky cases across repeated runs")
    va.add_argument("--group", required=True, help="run group id printed by `run --repeats`")
    va.set_defaults(func=cmd_variance)

    ex = sub.add_parser("export", help="dump a run as json")
    ex.add_argument("--run", type=int, required=True)
    ex.add_argument("--out", default="results/run.json")
    ex.set_defaults(func=cmd_export)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"{RED}error:{RESET} {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

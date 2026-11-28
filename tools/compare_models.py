"""Run the same benchmark on several models and print them side by side.

    python tools/compare_models.py
    python tools/compare_models.py --models claude:claude-haiku-5-5 mistral:mistral-small-latest
    python tools/compare_models.py --limit 5          # cheap first, always

Each model gets its own stored run, so the dashboard picks them up afterwards.
A model whose key is missing is skipped with a message, not a crash.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cupellum.config import settings  # noqa: E402
from cupellum.datasets.loader import load_benchmark  # noqa: E402
from cupellum.evaluation.runner import EvaluationRunner  # noqa: E402
from cupellum.models import get_model  # noqa: E402
from cupellum.storage.database import Database  # noqa: E402

DEFAULT_MODELS = ["claude:claude-haiku-5-5", "mistral:mistral-small-latest"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--benchmark", default=str(ROOT / "benchmarks" / "smoke_tests.jsonl"))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--db", default=str(settings.db_path))
    args = ap.parse_args()

    benchmark = load_benchmark(args.benchmark)
    if args.limit:
        benchmark = benchmark.filter(limit=args.limit)
    print(f"benchmark: {benchmark.version} ({len(benchmark)} cases)\n")

    summaries = {}
    with Database(args.db) as db:
        for spec in args.models:
            try:
                model = get_model(spec)
            except (RuntimeError, ValueError) as exc:
                print(f"  skipped {spec}: {exc}\n")
                continue
            print(f"  running {model.id} ...", flush=True)
            summary = EvaluationRunner(model).run(benchmark)
            run_id = db.save_run(summary, notes="model comparison")
            summaries[model.id] = summary
            print(f"    run #{run_id}  {summary.pass_rate:.1%}  "
                  f"{summary.avg_latency_ms:.0f}ms\n")

    if len(summaries) < 2:
        print("need at least two models to compare.")
        return 1

    categories = sorted({c for s in summaries.values() for c in s.by_category()})
    width = max(len(m) for m in summaries) + 2
    print("=" * (width + 13 * len(categories) + 26))
    header = "model".ljust(width) + "".join(c[:11].rjust(13) for c in categories)
    print(header + "overall".rjust(10) + "latency".rjust(12))
    print("-" * len(header + "overall".rjust(10) + "latency".rjust(12)))
    for name, s in summaries.items():
        cats = s.by_category()
        row = name.ljust(width)
        row += "".join(f"{cats.get(c, float('nan')):>12.0%} " for c in categories)
        row += f"{s.pass_rate:>9.1%}" + f"{s.avg_latency_ms:>10.0f}ms"
        print(row)
    print()

    # where do they actually differ? that is the interesting part, not the average
    names = list(summaries)
    a, b = summaries[names[0]], summaries[names[1]]
    pa = {r.case.id: r.passed for r in a.results}
    diffs = [(r.case.id, pa[r.case.id], r.passed) for r in b.results
             if r.case.id in pa and pa[r.case.id] != r.passed]
    if diffs:
        print(f"cases where {names[0]} and {names[1]} disagree:")
        for cid, ok_a, ok_b in diffs:
            print(f"  {cid:<28} {names[0]}: {'pass' if ok_a else 'FAIL':<5} "
                  f"{names[1]}: {'pass' if ok_b else 'FAIL'}")
    else:
        print("both models behave identically on every case - the benchmark is too easy.")
    print("\nstreamlit run dashboard/app.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

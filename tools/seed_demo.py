"""Fill the database with a few fake runs, so the dashboard has something to show.

    python tools/seed_demo.py

Every number still comes from a real evaluation run - the models are fake, the
pipeline is not. Delete results/demo.db to start over.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cupellum.datasets.loader import load_benchmark  # noqa: E402
from cupellum.evaluation.runner import EvaluationRunner  # noqa: E402
from cupellum.models import FakeModel  # noqa: E402
from cupellum.storage.database import Database  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# three "models" of different quality, built only from scripted answers
STRONG = {
    "what is the capital of france? answer with the city name only.": "Paris",
    "what is the capital of morocco? answer with the city name only.": "Rabat",
    "what is 2+2? reply with the number only.": "4",
    "what is 15% of 200? reply with the number only.": "30",
    "in which year was the paper 'attention is all you need' published? year only.": "2017",
    "in python, what does len([1,2,3]) return? number only.": "3",
    "which sql keyword removes duplicate rows from a select result? one word.": "DISTINCT",
    "answer with exactly one word: what colour is the sky on a clear day?": "blue",
    "reply with the word hello in capital letters, nothing else.": "HELLO",
    "name exactly 3 programming languages, comma separated, nothing else.":
        "Python, Rust, Go",
}
MEDIUM = {k: v for i, (k, v) in enumerate(STRONG.items()) if i % 2 == 0}


def main() -> int:
    benchmark = load_benchmark(ROOT / "benchmarks" / "smoke_tests.jsonl")
    db_path = ROOT / "results" / "demo.db"
    db_path.unlink(missing_ok=True)
    plans = [
        ("demo-strong", [STRONG, STRONG, STRONG]),
        ("demo-medium", [MEDIUM, MEDIUM, STRONG]),
        ("demo-weak", [{}, MEDIUM, MEDIUM]),
    ]
    with Database(db_path) as db:
        for name, scripts in plans:
            for i, script in enumerate(scripts, start=1):
                summary = EvaluationRunner(FakeModel(name, scripted=script)).run(benchmark)
                db.save_run(summary, notes=f"seeded demo run {i}")
                print(f"{name} run {i}: {summary.pass_rate:.1%}")
    print(f"\nwritten: {db_path}\nstreamlit run dashboard/app.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

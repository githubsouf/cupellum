"""Cupellum - environment check.   python check_env.py"""
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
problems = []


def ok(m):
    print(f"  [OK]   {m}")


def bad(m):
    print(f"  [FAIL] {m}")
    problems.append(m)


print("\n=== 1. Python ===")
print(f"  version : {platform.python_version()}")
print(f"  exe     : {sys.executable}")
ok("python 3.10+") if sys.version_info >= (3, 10) else bad("need python 3.10+")
ok("inside the venv") if "venv" in sys.executable else bad(
    "NOT inside the venv -> .venv\\Scripts\\activate")

print("\n=== 2. Packages ===")
from importlib.metadata import PackageNotFoundError, version

for mod in ["httpx", "jsonschema", "pandas", "pytest", "streamlit", "altair"]:
    try:
        __import__(mod)
        ok(f"{mod} {version(mod)}")
    except (ImportError, PackageNotFoundError):
        bad(f"{mod} missing -> pip install -e \".[dev,dash]\"")

try:
    import deepeval  # noqa: F401
    ok("deepeval (judge metrics available)")
except ImportError:
    print("  [INFO] deepeval not installed - judge metrics are optional")

print("\n=== 3. API keys ===")
sys.path.insert(0, str(ROOT / "src"))
try:
    from cupellum.config import settings
    keys = [("ANTHROPIC_API_KEY", settings.anthropic_api_key, settings.anthropic_model),
            ("MISTRAL_API_KEY", settings.mistral_api_key, settings.mistral_model)]
    for label, key, model in keys:
        if key:
            ok(f"{label} set ({key[:7]}...{key[-2:]}, {len(key)} chars) -> {model}")
        else:
            print(f"  [INFO] no {label} - that provider stays unavailable")
    if not any(k for _, k, _ in keys):
        print("         copy .env.example to .env to run live models;")
        print("         the fake model needs no key: cupellum run --model fake")
    ok(f"judge model: {settings.judge_model}")
    ok(f"call budget per run: {settings.max_calls_per_run}")
except Exception as exc:  # noqa: BLE001
    bad(f"cannot import cupellum: {exc}")

print("\n=== 4. Project files ===")
for rel in ["src/cupellum/cli.py", "benchmarks/smoke_tests.jsonl",
            "dashboard/app.py", "tests", "pyproject.toml"]:
    ok(rel) if (ROOT / rel).exists() else bad(f"missing: {rel}")

print("\n=== 5. Benchmark ===")
try:
    from cupellum.datasets.loader import load_benchmark
    b = load_benchmark(ROOT / "benchmarks" / "smoke_tests.jsonl")
    ok(f"{b.version}: {len(b)} cases, categories {', '.join(b.categories())}")
except Exception as exc:  # noqa: BLE001
    bad(f"benchmark does not load: {exc}")

print("\n=== 6. End-to-end (fake model, no network) ===")
try:
    from cupellum.evaluation.runner import EvaluationRunner
    from cupellum.models import FakeModel
    s = EvaluationRunner(FakeModel()).run(b.filter(limit=3))
    ok(f"3 cases evaluated, pass rate {s.pass_rate:.0%}, pipeline alive")
except Exception as exc:  # noqa: BLE001
    bad(f"pipeline broken: {exc}")

print("\n" + "=" * 46)
if problems:
    print(f"{len(problems)} problem(s):")
    for p in problems:
        print(f"  - {p}")
    sys.exit(1)
print("environment ready.\n")
print("  cupellum run --model fake --benchmark benchmarks/smoke_tests.jsonl")
print("  python tools/seed_demo.py && streamlit run dashboard/app.py")
sys.exit(0)

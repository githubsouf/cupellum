"""The evaluation engine: benchmark + model -> scored, stored run."""
from __future__ import annotations

import platform
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone

from ..config import settings
from ..datasets.loader import Benchmark, TestCase
from ..models.base import ModelAdapter
from .metrics import MetricResult, run_checks


@dataclass
class CaseResult:
    case: TestCase
    response: str
    latency_ms: float
    metrics: list[MetricResult] = field(default_factory=list)
    error: str | None = None

    _stored_passed: bool | None = None

    @property
    def passed(self) -> bool:
        """A case passes only if EVERY one of its checks passes. No partial credit."""
        if self._stored_passed is not None:
            return self._stored_passed
        return self.error is None and bool(self.metrics) and all(m.passed for m in self.metrics)

    @property
    def score(self) -> float:
        return sum(m.score for m in self.metrics) / len(self.metrics) if self.metrics else 0.0


@dataclass
class RunSummary:
    model: str
    dataset_version: str
    started_at: str
    finished_at: str
    results: list[CaseResult]
    run_id: int | None = None
    judge: str | None = None  # judge engine, part of what makes two runs comparable

    @property
    def n(self) -> int:
        return len(self.results)

    @property
    def pass_rate(self) -> float:
        return sum(r.passed for r in self.results) / self.n if self.n else 0.0

    @property
    def avg_latency_ms(self) -> float:
        return sum(r.latency_ms for r in self.results) / self.n if self.n else 0.0

    def by_category(self) -> dict[str, float]:
        buckets: dict[str, list[bool]] = {}
        for r in self.results:
            buckets.setdefault(r.case.category, []).append(r.passed)
        return {k: sum(v) / len(v) for k, v in sorted(buckets.items())}

    def by_metric(self) -> dict[str, float]:
        buckets: dict[str, list[bool]] = {}
        for r in self.results:
            for m in r.metrics:
                buckets.setdefault(m.metric, []).append(m.passed)
        return {k: sum(v) / len(v) for k, v in sorted(buckets.items())}

    def failures(self) -> list[CaseResult]:
        return [r for r in self.results if not r.passed]


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        return out.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


class EvaluationRunner:
    def __init__(self, model: ModelAdapter, judge=None, on_case=None):
        self.model = model
        self.judge = judge
        self.on_case = on_case  # callback(i, total, CaseResult) for progress output

    def run(self, benchmark: Benchmark) -> RunSummary:
        if len(benchmark) > settings.max_calls_per_run:
            raise RuntimeError(
                f"{len(benchmark)} cases > CUPELLUM_MAX_CALLS_PER_RUN="
                f"{settings.max_calls_per_run}. Raise it on purpose, not by accident."
            )
        started = datetime.now(timezone.utc).isoformat(timespec="seconds")
        results: list[CaseResult] = []
        for i, case in enumerate(benchmark.cases, start=1):
            resp = self.model.generate(case.prompt, case.system)
            metrics = (
                run_checks(resp.text, case, resp.latency_ms, judge=self.judge)
                if resp.ok
                else []
            )
            cr = CaseResult(case, resp.text, resp.latency_ms, metrics, resp.error)
            results.append(cr)
            if self.on_case:
                self.on_case(i, len(benchmark), cr)
        return RunSummary(
            model=self.model.id,
            dataset_version=benchmark.version,
            started_at=started,
            finished_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            results=results,
        )


def run_metadata() -> dict:
    return {"git_commit": _git_commit(), "host": platform.node()}


def summary_from_db(db, run_id: int) -> RunSummary:
    """Rebuild a RunSummary from stored rows, so an old run can be compared
    against a new one without re-calling any model."""
    run = db.run(run_id)
    if run is None:
        raise ValueError(f"run {run_id} not found")
    scores: dict[int, list[MetricResult]] = {}
    for s in db.scores(run_id):
        scores.setdefault(s["result_id"], []).append(
            MetricResult(s["metric"], s["score"], bool(s["passed"]), s["detail"] or "")
        )
    results = []
    for r in db.results(run_id):
        case = TestCase(id=r["case_id"], prompt=r["prompt"], category=r["category"],
                        expected=r["expected"])
        cr = CaseResult(case, r["response"], r["latency_ms"], scores.get(r["id"], []), r["error"])
        cr._stored_passed = bool(r["passed"])  # noqa: SLF001
        results.append(cr)
    return RunSummary(run["model"], run["dataset_version"], run["started_at"],
                      run["finished_at"], results, run_id=run_id, judge=run["judge"])

"""Regression detection: is the new run worse than the reference?

This is the CI/CD quality gate. A platform that only reports a score tells you
how things are; a gate tells you when something broke.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RegressionReport:
    baseline: str
    candidate: str
    baseline_rate: float
    candidate_rate: float
    delta: float
    tolerance: float
    regressed_categories: dict[str, float]
    newly_failing: list[str]

    @property
    def failed(self) -> bool:
        return self.delta < -self.tolerance or bool(self.regressed_categories)

    def as_text(self) -> str:
        arrow = "DOWN" if self.delta < 0 else "UP"
        lines = [
            f"baseline  {self.baseline}: {self.baseline_rate:.1%}",
            f"candidate {self.candidate}: {self.candidate_rate:.1%}",
            f"delta: {self.delta:+.1%} ({arrow}), tolerance {self.tolerance:.1%}",
        ]
        if self.regressed_categories:
            lines.append("categories that got worse:")
            lines += [f"  - {k}: {v:+.1%}" for k, v in self.regressed_categories.items()]
        if self.newly_failing:
            lines.append(f"newly failing cases: {', '.join(self.newly_failing[:20])}")
        lines.append("GATE FAILED" if self.failed else "gate passed")
        return "\n".join(lines)


def compare(baseline, candidate, tolerance: float = 0.05,
            category_tolerance: float = 0.10) -> RegressionReport:
    """baseline / candidate are RunSummary-like objects.

    Two independent gates:
      1. overall pass rate must not drop more than `tolerance`
      2. no single category may drop more than `category_tolerance`
    The second one catches the case where the average hides a broken area.
    """
    base_cat, cand_cat = baseline.by_category(), candidate.by_category()
    regressed = {
        cat: cand_cat[cat] - rate
        for cat, rate in base_cat.items()
        if cat in cand_cat and cand_cat[cat] - rate < -category_tolerance
    }
    base_pass = {r.case.id for r in baseline.results if r.passed}
    cand_fail = {r.case.id for r in candidate.results if not r.passed}
    return RegressionReport(
        baseline=f"{baseline.model} @ {baseline.dataset_version}",
        candidate=f"{candidate.model} @ {candidate.dataset_version}",
        baseline_rate=baseline.pass_rate,
        candidate_rate=candidate.pass_rate,
        delta=candidate.pass_rate - baseline.pass_rate,
        tolerance=tolerance,
        regressed_categories=regressed,
        newly_failing=sorted(base_pass & cand_fail),
    )

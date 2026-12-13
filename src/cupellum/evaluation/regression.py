"""Regression detection: is the new run worse than the reference?

This is the CI/CD quality gate. A platform that only reports a score tells you
how things are; a gate tells you when something broke.

A comparison only means something between compatible runs, so ``compare``
refuses (raises ``IncompatibleRuns``) unless both runs used:

  * the same dataset version (same file content, same filter),
  * the same set of case ids,
  * the same judge (or both none).

``allow_mismatch=True`` is the explicit escape hatch: the gate then compares
only the cases both runs share, lists what was left out, and fails if a whole
category of the baseline is missing from the candidate, so a deleted or
renamed area can never pass silently.

Every report also carries the statistics needed to read it: a 95% interval per
pass rate, the exact McNemar p-value over the paired cases and a paired
bootstrap interval for the delta. ``alpha`` makes both the overall and the
per-category gates require a statistically significant drop, on top of the
tolerance.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .stats import mcnemar_exact, paired_bootstrap_delta, wilson_interval


class IncompatibleRuns(ValueError):
    """The two runs cannot be compared as they are."""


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
    n: int = 0
    baseline_ci: tuple[float, float] = (0.0, 1.0)
    candidate_ci: tuple[float, float] = (0.0, 1.0)
    delta_ci: tuple[float, float] = (0.0, 0.0)
    broke: int = 0  # passed in baseline, fails in candidate
    fixed: int = 0  # the reverse
    p_value: float = 1.0
    alpha: float | None = None
    missing_categories: list[str] = field(default_factory=list)
    excluded: dict[str, list[str]] = field(default_factory=dict)  # only with allow_mismatch
    warnings: list[str] = field(default_factory=list)

    @property
    def significant(self) -> bool:
        return self.alpha is not None and self.p_value < self.alpha

    @property
    def overall_regressed(self) -> bool:
        if self.delta >= -self.tolerance:
            return False
        return self.alpha is None or self.significant

    @property
    def failed(self) -> bool:
        return (self.overall_regressed or bool(self.regressed_categories)
                or bool(self.missing_categories))

    def as_text(self) -> str:
        arrow = "DOWN" if self.delta < 0 else "UP"
        lo, hi = self.delta_ci
        lines = [
            f"baseline  {self.baseline}: {self.baseline_rate:.1%}  "
            f"(95% CI {self.baseline_ci[0]:.1%} - {self.baseline_ci[1]:.1%})",
            f"candidate {self.candidate}: {self.candidate_rate:.1%}  "
            f"(95% CI {self.candidate_ci[0]:.1%} - {self.candidate_ci[1]:.1%})",
            f"delta: {self.delta:+.1%} ({arrow}), 95% CI {lo:+.1%} to {hi:+.1%}, "
            f"tolerance {self.tolerance:.1%}",
            f"paired cases: {self.n}  broke {self.broke}, fixed {self.fixed}, "
            f"McNemar exact p = {self.p_value:.3g}"
            + (f" ({'significant' if self.significant else 'not significant'} "
               f"at alpha {self.alpha:g})" if self.alpha is not None else ""),
        ]
        if lo <= 0 <= hi and (lo, hi) != (0.0, 0.0):
            lines.append("note: the interval for the delta includes 0, so this run cannot tell "
                         "a real change from noise at this sample size")
        lines += [f"warning: {w}" for w in self.warnings]
        for what, ids in self.excluded.items():
            if ids:
                lines.append(f"excluded ({what}): {len(ids)} case(s): {', '.join(ids[:10])}"
                             + (" ..." if len(ids) > 10 else ""))
        if self.missing_categories:
            lines.append("categories missing from the candidate: "
                         + ", ".join(self.missing_categories))
        if self.regressed_categories:
            lines.append("categories that got worse:")
            lines += [f"  - {k}: {v:+.1%}" for k, v in self.regressed_categories.items()]
        if self.newly_failing:
            lines.append(f"newly failing cases: {', '.join(self.newly_failing[:20])}")
        lines.append("GATE FAILED" if self.failed else "gate passed")
        return "\n".join(lines)


def check_compatible(baseline, candidate) -> list[str]:
    """Reasons the two runs are not directly comparable (empty list = compatible)."""
    problems = []
    if baseline.dataset_version != candidate.dataset_version:
        problems.append(f"dataset versions differ: {baseline.dataset_version} "
                        f"vs {candidate.dataset_version}")
    base_ids = {r.case.id for r in baseline.results}
    cand_ids = {r.case.id for r in candidate.results}
    if base_ids != cand_ids:
        problems.append(f"case sets differ: {len(base_ids - cand_ids)} only in the baseline, "
                        f"{len(cand_ids - base_ids)} only in the candidate")
    bj, cj = getattr(baseline, "judge", None), getattr(candidate, "judge", None)
    if bj != cj:
        problems.append(f"judges differ: {bj or 'none'} vs {cj or 'none'}")
    return problems


def compare(baseline, candidate, tolerance: float = 0.05, category_tolerance: float = 0.10,
            allow_mismatch: bool = False, alpha: float | None = None) -> RegressionReport:
    """baseline / candidate are RunSummary-like objects.

    Gates, any of which fails the comparison:
      1. overall pass rate drops more than `tolerance` (and, with `alpha`, the
         drop is significant by the exact McNemar test)
      2. a category drops more than `category_tolerance` (and, with `alpha`,
         significantly within that category)
      3. a baseline category is missing from the candidate (only possible with
         allow_mismatch, since otherwise mismatched runs are refused)
    """
    problems = check_compatible(baseline, candidate)
    if problems and not allow_mismatch:
        raise IncompatibleRuns("; ".join(problems) + ". Re-run on the same benchmark and filter, "
                               "or pass allow_mismatch to compare only the shared cases.")

    base = {r.case.id: r for r in baseline.results}
    cand = {r.case.id: r for r in candidate.results}
    shared = [cid for cid in base if cid in cand]
    excluded = {"only in baseline": sorted(set(base) - set(cand)),
                "only in candidate": sorted(set(cand) - set(base))} if problems else {}

    b_pass = [base[c].passed for c in shared]
    c_pass = [cand[c].passed for c in shared]
    n = len(shared)
    b_rate = sum(b_pass) / n if n else 0.0
    c_rate = sum(c_pass) / n if n else 0.0
    broke = sum(b and not c for b, c in zip(b_pass, c_pass, strict=True))
    fixed = sum(c and not b for b, c in zip(b_pass, c_pass, strict=True))

    def by_category(results: dict, ids: list[str]) -> dict[str, float]:
        buckets: dict[str, list[bool]] = {}
        for cid in ids:
            buckets.setdefault(results[cid].case.category, []).append(results[cid].passed)
        return {k: sum(v) / len(v) for k, v in sorted(buckets.items())}

    base_cat, cand_cat = by_category(base, shared), by_category(cand, shared)

    def category_significant(cat: str) -> bool:
        ids = [c for c in shared if base[c].case.category == cat]
        cb = sum(base[c].passed and not cand[c].passed for c in ids)
        cf = sum(cand[c].passed and not base[c].passed for c in ids)
        return mcnemar_exact(cb, cf) < alpha  # type: ignore[operator]

    # with alpha, a category must also drop significantly: one flaky case in a
    # small category is noise, not a regression
    regressed = {cat: cand_cat[cat] - rate for cat, rate in base_cat.items()
                 if cand_cat[cat] - rate < -category_tolerance
                 and (alpha is None or category_significant(cat))}
    # a category the baseline had that no longer appears at all in the candidate
    missing = sorted({r.case.category for r in base.values()}
                     - {r.case.category for r in cand.values()})

    return RegressionReport(
        baseline=f"{baseline.model} @ {baseline.dataset_version}",
        candidate=f"{candidate.model} @ {candidate.dataset_version}",
        baseline_rate=b_rate,
        candidate_rate=c_rate,
        delta=c_rate - b_rate,
        tolerance=tolerance,
        regressed_categories=regressed,
        newly_failing=sorted(c for c, b, k in zip(shared, b_pass, c_pass, strict=True)
                             if b and not k),
        n=n,
        baseline_ci=wilson_interval(sum(b_pass), n),
        candidate_ci=wilson_interval(sum(c_pass), n),
        delta_ci=paired_bootstrap_delta(b_pass, c_pass),
        broke=broke,
        fixed=fixed,
        p_value=mcnemar_exact(broke, fixed),
        alpha=alpha,
        missing_categories=missing,
        excluded=excluded,
        warnings=problems,
    )
